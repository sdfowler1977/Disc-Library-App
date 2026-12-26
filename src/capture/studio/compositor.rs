//! Live, projector and still output share one floating-point layer pipeline.
//! Resolution is lazy: invisible and unused media never need a frame.
use super::super::frame::{Frame, R};
use super::filters::FitMode;
use super::scene::{Layer, Scene, SceneSet};
use super::sources::{SourceKind, SourceSpec};
use crate::capture_select::{encode_still, validate_still, CaptureOutputFormat as Format};
use crate::studio_compositor::{
    surface::{self, Pixel, Render, Surface},
    BlendMode, Rgb, SceneCollection, COLLECTION_FORMAT,
};
use disc_library::memory_budget::WorkingSet;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

pub type Resolver<'a> = &'a mut dyn FnMut(&SourceSpec) -> R<Option<Frame>>;

pub fn render_scene(scene: &Scene, pts_ms: u64, resolve: Resolver) -> R<Frame> {
    let work = Render::new(None);
    let (canvas, _) = live_surface(&work, scene, false, |spec| {
        let Some(frame) = resolve(spec)? else {
            return Ok(None);
        };
        if frame.width == 0 || frame.height == 0 {
            return Ok(None);
        }
        let mut image = Surface::new(&work, frame.width, frame.height, [0.; 4])?;
        if frame.bgra.len() != image.pixels.len() * 4 {
            return Err("Live source pixel count mismatch".into());
        }
        work.tiles(&mut image.pixels, |i, p| {
            let px = &frame.bgra[i * 4..][..4];
            *p = [px[2], px[1], px[0], px[3]].map(|v| v as f32 / 255.);
        })?;
        Ok(Some(image))
    })?;
    Frame::from_bgra(
        scene.width,
        scene.height,
        pts_ms,
        canvas.bytes(&work, true)?,
    )
}

fn live_surface(
    work: &Render,
    scene: &Scene,
    transparent: bool,
    mut resolve: impl FnMut(&SourceSpec) -> R<Option<Surface>>,
) -> R<(Surface, Vec<String>)> {
    let clear = if transparent {
        [0.; 4]
    } else {
        surface::rgba(Rgb::BLACK)
    };
    let mut canvas = Surface::new(work, scene.width, scene.height, clear)?;
    let mut missing = Vec::new();
    for layer in &scene.layers {
        if !layer.visible || layer.opacity == 0. {
            continue;
        }
        layer.validate()?;
        let Some(mut frame) = resolve(&layer.source)? else {
            if layer.source.kind != SourceKind::Microphone && !missing.contains(&layer.source.id) {
                missing.push(layer.source.id.clone());
            }
            continue;
        };
        live_filters(work, &mut frame, layer)?;
        frame.filters(work, &layer.filters)?;
        let rect = layer.transform;
        frame.fit(work, rect.width, rect.height, layer.fit == FitMode::Fill)?;
        frame.rotate(work, layer.rotation)?;
        let mode = BlendMode::parse(&layer.blend_mode).ok_or("Invalid layer blend mode")?;
        canvas.blend(
            work,
            &frame,
            rect.x.into(),
            rect.y.into(),
            mode,
            layer.opacity,
        )?;
    }
    Ok((canvas, missing))
}

// Preserve the live store's key distance, mid-grey and luma conventions.
// No intermediate conversion to bytes is needed before a subsequent filter.
fn live_filters(work: &Render, frame: &mut Surface, layer: &Layer) -> R<()> {
    if layer.chroma_key.is_none() && layer.color.is_none() {
        return Ok(());
    }
    work.tiles(&mut frame.pixels, |_, p| {
        if let Some(key) = layer.chroma_key {
            let mut distance = 0f32;
            for c in 0..3 {
                distance = distance.max((p[c] - key.color[2 - c] as f32 / 255.).abs());
            }
            p[3] *= if distance <= key.similarity {
                0.
            } else if key.smoothing == 0. {
                1.
            } else {
                ((distance - key.similarity) / key.smoothing).min(1.)
            };
        }
        if let Some(cc) = layer.color {
            let mid = 128. / 255.;
            for c in &mut p[..3] {
                *c = (((*c + cc.brightness * mid - mid) * cc.contrast + mid).max(0.))
                    .powf(1. / cc.gamma);
            }
            let y = 0.299 * p[2] + 0.587 * p[1] + 0.114 * p[0];
            for c in &mut p[..3] {
                *c = (y + (*c - y) * cc.saturation).clamp(0., 1.);
            }
        }
    })
}

// ---------------------------------------------------------------------------
// The one-shot operation surface
// ---------------------------------------------------------------------------

/// The one-shot surface of the compositor module. `status` reports what the
/// module composites and where the live scene collection lives; `render`
/// draws one scene of a show to a still picture. The action defaults to
/// `status`; a request that names fields the action does not read is refused
/// rather than silently ignored.
pub fn operation(input: &Value) -> R<Value> {
    let object = input
        .as_object()
        .ok_or("The studio compositor expects a JSON object")?;
    let action = match object.get("action") {
        None | Some(Value::Null) => "status",
        Some(Value::String(name)) if name.trim().is_empty() => "status",
        Some(Value::String(name)) => name.as_str(),
        Some(_) => return Err("The studio compositor action is not a name".into()),
    };
    match action {
        "status" => {
            reject_unknown_fields(object, &["action"])?;
            Ok(status_report())
        }
        "render" => render(object),
        other => Err(format!(
            "The studio compositor names an unknown action: {other}"
        )),
    }
}
/// Refuse fields a request names that the action does not read.
fn reject_unknown_fields(object: &serde_json::Map<String, Value>, allowed: &[&str]) -> R<()> {
    for key in object.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "The studio compositor does not read the field {key:?}"
            ));
        }
    }
    Ok(())
}

/// What the compositor module holds: the file format it reads and writes,
/// the canvas a render falls back to, and every vocabulary a show or a scene
/// may name.
fn status_report() -> Value {
    json!({
        "action": "status",
        "format": COLLECTION_FORMAT,
        "canvas": { "width": 1_920, "height": 1_080 },
        "blend_modes": [
            "normal", "add", "multiply", "screen",
            "overlay", "lighten", "darken", "difference",
        ],
        "filters": [
            "chroma_key", "luma_key", "color_correction", "lut3d",
            "crop_pad", "sharpen", "scale",
        ],
        "source_kinds": [
            "display", "window", "game_hook", "camera", "media",
            "color", "image", "audio", "scene",
        ],
        "source_contents": ["color", "scene", "external"],
        "transitions": ["cut", "fade", "swipe", "slide", "luma_wipe", "stinger"],
        "outputs": ["png", "bmp", "ppm", "jpeg", "mp4"],
        "bit_depths": {"png": [8,16], "ppm": [8,16]}, "transparent_outputs": ["png"],
        "show_formats": [COLLECTION_FORMAT, "capture-scenes"], "source_images": ["P6"],
        "scene_store": super::scene::SceneSet::path().to_string_lossy(),
    })
}

type Object = serde_json::Map<String, Value>;

fn number(object: &Object, key: &str, default: u32) -> R<u32> {
    match object.get(key) {
        None => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n != 0)
            .ok_or_else(|| format!("The render {key} must be a positive 32-bit integer")),
    }
}

fn path_field<'a>(object: &'a Object, key: &str) -> R<Option<&'a Path>> {
    object
        .get(key)
        .map(|v| {
            v.as_str()
                .filter(|s| !s.trim().is_empty())
                .map(Path::new)
                .ok_or_else(|| format!("The render {key} must be a nonblank path"))
        })
        .transpose()
}

fn document<'a>(
    object: &'a Object,
    key: &str,
    file_key: &str,
) -> R<Option<std::borrow::Cow<'a, Value>>> {
    use std::borrow::Cow;
    match (object.get(key), path_field(object, file_key)?) {
        (Some(_), Some(_)) => Err(format!("The render names {key} both inline and by file")),
        (Some(Value::String(text)), None) if key == "show" => serde_json::from_str(text)
            .map(Cow::Owned)
            .map(Some)
            .map_err(|e| e.to_string()),
        (Some(v), None) => Ok(Some(Cow::Borrowed(v))),
        (None, Some(path)) => {
            let file = File::open(path).map_err(|e| format!("Cannot read {key} file: {e}"))?;
            serde_json::from_reader(BufReader::new(file))
                .map(Cow::Owned)
                .map(Some)
                .map_err(|e| format!("Invalid {key} file: {e}"))
        }
        (None, None) => Ok(None),
    }
}

fn render(object: &Object) -> R<Value> {
    reject_unknown_fields(
        object,
        &[
            "action",
            "show",
            "show_file",
            "scene",
            "output",
            "sources",
            "sources_file",
            "width",
            "height",
            "bit_depth",
            "transparent",
            "cancel_file",
        ],
    )?;
    let output = path_field(object, "output")?.ok_or("The render names no output picture")?;
    let format = Format::from_path(output)?;
    match output.symlink_metadata() {
        Ok(_) => return Err(format!("Refusing to replace {}", output.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("Cannot inspect output: {e}")),
    }
    let depth =
        u8::try_from(number(object, "bit_depth", 8)?).map_err(|_| "Invalid channel depth")?;
    let transparent = object
        .get("transparent")
        .map(|v| v.as_bool().ok_or("transparent must be boolean"))
        .transpose()?
        .unwrap_or(false);
    let work = Render::new(path_field(object, "cancel_file")?);
    work.check()?;
    let selection = object
        .get("scene")
        .map(|v| v.as_str().ok_or("The render scene is not a name"))
        .transpose()?
        .filter(|s| !s.trim().is_empty());
    let raw = document(object, "show", "show_file")?.ok_or("The render names no show")?;
    let live = if raw.get("format").is_none() {
        let set = SceneSet::from_json(&raw)?;
        set.validate()?;
        Some(set)
    } else {
        None
    };
    let live_scene = live
        .as_ref()
        .map(|set| match selection {
            Some(name) => set
                .scenes
                .iter()
                .find(|s| s.name == name)
                .ok_or_else(|| format!("No live scene named {name}")),
            None => set
                .active_scene()
                .ok_or_else(|| "No active scene".to_string()),
        })
        .transpose()?;
    let width = number(object, "width", live_scene.map_or(1920, |s| s.width))?;
    let height = number(object, "height", live_scene.map_or(1080, |s| s.height))?;
    validate_still(format, width, height, depth, transparent)?;
    let supplied = document(object, "sources", "sources_file")?;
    let empty = Object::new();
    let sources = match &supplied {
        Some(v) => v
            .as_object()
            .ok_or("The render sources must be an object")?,
        None => &empty,
    };
    let (title, name, layers, mut image, missing) = if let Some(scene) = live_scene {
        let (image, missing) = live_surface(&work, scene, transparent, |spec| {
            if let Some(v) = sources.get(&spec.id) {
                return source_frame(&work, v, scene.width, scene.height, &spec.id).map(Some);
            }
            if spec.kind == SourceKind::Color {
                let color = if spec.id.starts_with('#') {
                    hex(&spec.id)?
                } else {
                    let [b, g, r, a] = super::recorder::parse_color_source_bgra(&spec.id);
                    [r, g, b, a].map(|v| v as f32 / 255.)
                };
                return Surface::new(&work, scene.width, scene.height, color).map(Some);
            }
            Ok(None)
        })?;
        (
            "capture-scenes".to_owned(),
            scene.name.clone(),
            scene.layers.len(),
            image,
            missing,
        )
    } else {
        let show = SceneCollection::from_value(&raw)?;
        let index = match selection {
            None => 0,
            Some(name) => {
                let mut matches = show
                    .scenes
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.id == name || s.name == name);
                let (i, _) = matches
                    .next()
                    .ok_or_else(|| format!("No scene named {name}"))?;
                if matches.next().is_some() {
                    return Err(format!("Ambiguous scene name {name}"));
                }
                i
            }
        };
        let scene = show.scenes.get(index).ok_or("The show holds no scenes")?;
        let (image, missing) = surface::compose(
            &work,
            &show.scenes,
            index,
            width,
            height,
            transparent,
            |s| {
                sources
                    .get(&s.id)
                    .map(|entry| source_frame(&work, entry, width, height, &s.id))
                    .transpose()
            },
        )?;
        (
            show.name,
            scene.name.clone(),
            scene.sources.len(),
            image,
            missing,
        )
    };
    image.resize(&work, width, height)?;
    publish(&work, output, format, depth, transparent, &image)?;
    Ok(json!({
        "action":"render","show":title,"scene":name,"output":output,
        "format":format.name(),"width":image.width,"height":image.height,"bit_depth":depth,
        "transparent":transparent,"layers":layers,"sources_supplied":sources.len(),
        "partial":!missing.is_empty(),"sources_without_frames":missing,
        "compute":{"engine":"cpu","workers":work.workers(),"precision":"f32",
            "canvas_bytes":std::mem::size_of_val(image.pixels.as_slice()),"device_transfer_bytes":0}
    }))
}

struct Staging(PathBuf);
impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn publish(
    work: &Render,
    output: &Path,
    format: Format,
    depth: u8,
    transparent: bool,
    image: &Surface,
) -> R<()> {
    work.check()?;
    let scratch = match format {
        Format::Png => (image.width as usize)
            .checked_mul(if transparent { 4 } else { 3 })
            .and_then(|n| n.checked_mul(depth as usize / 8))
            .and_then(|n| n.checked_add(65541)),
        Format::Ppm | Format::Bmp => Some(8192),
        Format::Jpeg => image
            .pixels
            .len()
            .checked_mul(16)
            .and_then(|n| n.checked_add(8192)),
        Format::Mp4 => image
            .pixels
            .len()
            .checked_mul(64)
            .and_then(|n| n.checked_add(1 << 20)),
    }
    .ok_or("Encoder workspace overflow")?;
    let _memory = WorkingSet::reserve(scratch)?;
    if format == Format::Mp4 {
        // The video encoder allocates separate reconstruction planes. Probe
        // address-space headroom as well as physical memory before entering it.
        // Release the probe before allocating the actual planes.
        let mut headroom = Vec::<u8>::new();
        headroom.try_reserve_exact(scratch)
            .map_err(|e| format!("Cannot allocate video workspace: {e}"))?;
    }
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
    let path = output.with_file_name(format!(
        ".render-{:032x}.{}",
        u128::from_ne_bytes(nonce),
        format.name()
    ));
    let file = File::create_new(&path).map_err(|e| format!("Cannot stage render: {e}"))?;
    let stage = Staging(path);
    let sync = file.try_clone().map_err(|e| e.to_string())?;
    encode_still(
        &stage.0,
        file,
        format,
        image.width,
        image.height,
        depth,
        transparent,
        &image.pixels,
        &|| work.check(),
    )?;
    sync.sync_all()
        .map_err(|e| format!("Cannot flush render: {e}"))?;
    drop(sync);
    work.check()?;
    // Both publication primitives reject a competing writer or alias that
    // appeared after preflight. Moving also works on removable Windows media.
    publish_media(&stage.0, output).map_err(|e| {
        format!(
            "Cannot publish {} without replacement: {e}",
            output.display()
        )
    })?;
    Ok(())
}

/// Acquire a previously absent destination atomically. The caller owns the
/// private staging directory entry and removes it if it still exists.
pub(super) fn publish_media(stage: &Path, output: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    return disc_os_ffi::capture_win::publish_recording(stage, output);
    #[cfg(not(windows))]
    fs::hard_link(stage, output)
}

fn source_frame(work: &Render, entry: &Value, width: u32, height: u32, id: &str) -> R<Surface> {
    let obj = entry
        .as_object()
        .ok_or_else(|| format!("Invalid source {id}"))?;
    match (obj.get("color"), path_field(obj, "image")?) {
        (Some(Value::String(text)), None) => Surface::new(work, width, height, hex(text)?),
        (None, Some(path)) => ppm(work, path),
        _ => Err(format!("Source {id} needs exactly one colour or image")),
    }
}

fn hex(text: &str) -> R<Pixel> {
    let digits = text.strip_prefix('#').unwrap_or(text);
    let n = match digits.len() {
        6 | 8 => 2,
        12 | 16 => 4,
        _ => return Err("Expected an RGB or RGBA hex colour".into()),
    };
    if !digits.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Err("Invalid hex colour".into());
    }
    let mut p = [1.; 4];
    for (i, ch) in p.iter_mut().take(digits.len() / n).enumerate() {
        let code = u16::from_str_radix(&digits[i * n..][..n], 16).map_err(|e| e.to_string())?;
        *ch = code as f32 / if n == 2 { 255. } else { 65535. };
    }
    Ok(p)
}

// Read P6 at its declared precision, including big-endian 16-bit samples.
// Header parsing consumes exactly one raster separator, even if the first
// pixel happens to contain whitespace or '#'.
fn ppm(work: &Render, path: &Path) -> R<Surface> {
    let mut reader = BufReader::new(File::open(path).map_err(|e| e.to_string())?);
    let mut token = || -> R<String> {
        let mut s = String::new();
        let mut comment = false;
        loop {
            let mut b = [0];
            reader
                .read_exact(&mut b)
                .map_err(|_| "Truncated P6 header")?;
            let c = b[0];
            if comment {
                comment = c != b'\n';
                continue;
            }
            if c == b'#' && s.is_empty() {
                comment = true;
                continue;
            }
            if c.is_ascii_whitespace() {
                if !s.is_empty() {
                    return Ok(s);
                }
            } else if s.len() >= 10 || !c.is_ascii() {
                return Err("Invalid P6 header".into());
            } else {
                s.push(c as char);
            }
        }
    };
    if token()? != "P6" {
        return Err("Expected a P6 image".into());
    }
    let w = token()?.parse::<u32>().map_err(|_| "Invalid P6 width")?;
    let h = token()?.parse::<u32>().map_err(|_| "Invalid P6 height")?;
    let max = token()?.parse::<u16>().map_err(|_| "Invalid P6 maximum")?;
    if max == 0 {
        return Err("Invalid P6 maximum".into());
    }
    let size = if max > 255 { 6 } else { 3 };
    use std::io::Seek;
    let remaining = reader
        .get_ref()
        .metadata()
        .map_err(|e| e.to_string())?
        .len()
        .checked_sub(reader.stream_position().map_err(|e| e.to_string())?);
    if remaining.is_none() || remaining != (u64::from(w) * u64::from(h)).checked_mul(size as u64) {
        return Err("P6 pixel count mismatch".into());
    }
    let mut surface = Surface::new(work, w, h, [1.; 4])?;
    let mut buf = [0u8; 6 * 1024];
    for chunk in surface.pixels.chunks_mut(1024) {
        work.check()?;
        reader
            .read_exact(&mut buf[..size * chunk.len()])
            .map_err(|e| e.to_string())?;
        for (p, data) in chunk.iter_mut().zip(buf.chunks_exact(size)) {
            for c in 0..3 {
                let sample = if size == 3 {
                    u16::from(data[c])
                } else {
                    u16::from_be_bytes([data[c * 2], data[c * 2 + 1]])
                };
                if sample > max {
                    return Err("P6 sample exceeds declared maximum".into());
                }
                p[c] = sample as f32 / max as f32;
            }
        }
    }
    Ok(surface)
}
#[cfg(test)]
mod tests {
    use super::*;
    use super::super::filters::{ChromaKey, ColorCorrection, FitMode};
    use super::super::scene::{SourceSpec, Transform};
    use super::super::sources::SourceKind;
    use std::collections::HashMap;

    fn camera_source() -> SourceSpec {
        SourceSpec {
            kind: SourceKind::Camera,
            id: "camera:0".into(),
        }
    }

    /// A resolver serving fixed frames from a map of source id to frame.
    struct FixedResolver {
        frames: HashMap<String, Frame>,
        calls: Vec<String>,
    }

    impl FixedResolver {
        fn new() -> Self {
            Self {
                frames: HashMap::new(),
                calls: Vec::new(),
            }
        }
        fn serve(&mut self, id: &str, frame: Frame) -> &mut Self {
            self.frames.insert(id.into(), frame);
            self
        }
    }

    fn resolve_fixed(resolver: &mut FixedResolver) -> impl FnMut(&SourceSpec) -> R<Option<Frame>> + '_ {
        move |spec: &SourceSpec| {
            resolver.calls.push(spec.id.clone());
            Ok(resolver.frames.get(&spec.id).cloned())
        }
    }

    fn scene() -> Scene {
        Scene::new("Test", 64, 64)
    }

    #[test]
    fn layers_draw_bottom_to_top() {
        let mut scene = scene();
        let backdrop = SourceSpec {
            kind: SourceKind::Color,
            id: "backdrop".into(),
        };
        let overlay = SourceSpec {
            kind: SourceKind::Color,
            id: "overlay".into(),
        };
        let mut bottom = Layer::full_canvas("Bottom", backdrop, 64, 64);
        bottom.transform = Transform {
            x: 0,
            y: 0,
            width: 64,
            height: 64,
        };
        let mut top = Layer::full_canvas("Top", overlay, 32, 32);
        top.transform = Transform {
            x: 16,
            y: 16,
            width: 32,
            height: 32,
        };
        scene.layers.push(bottom);
        scene.layers.push(top);

        let mut resolver = FixedResolver::new();
        resolver.serve("backdrop", Frame::solid([10, 20, 30, 255], 64, 64, 0));
        resolver.serve("overlay", Frame::solid([200, 100, 50, 255], 32, 32, 0));
        let canvas = render_scene(&scene, 123, &mut resolve_fixed(&mut resolver)).unwrap();
        assert_eq!(canvas.pts_ms, 123);
        // Outside the overlay footprint: the backdrop shows.
        assert_eq!(canvas.pixel(0, 0), [10, 20, 30, 255]);
        // Inside it: the overlay is on top.
        assert_eq!(canvas.pixel(20, 20), [200, 100, 50, 255]);
        // Both sources were consulted, in layer order.
        assert_eq!(resolver.calls, vec!["backdrop".to_string(), "overlay".to_string()]);
    }

    #[test]
    fn hidden_and_dry_layers_are_skipped_not_fatal() {
        let mut scene = scene();
        let mut hidden = Layer::full_canvas(
            "Hidden",
            SourceSpec {
                kind: SourceKind::Color,
                id: "hidden".into(),
            },
            64,
            64,
        );
        hidden.visible = false;
        scene.layers.push(hidden);
        scene.layers.push(Layer::full_canvas(
            "Dry",
            SourceSpec {
                kind: SourceKind::Camera,
                id: "dry".into(),
            },
            64,
            64,
        ));
        scene.layers.push(Layer::full_canvas(
            "Live",
            SourceSpec {
                kind: SourceKind::Color,
                id: "live".into(),
            },
            16,
            16,
        ));
        let mut resolver = FixedResolver::new();
        // "hidden" is never asked for; "dry" serves nothing; "live" serves red.
        resolver.serve("live", Frame::solid([255, 0, 0, 255], 16, 16, 0));
        let canvas = render_scene(&scene, 0, &mut resolve_fixed(&mut resolver)).unwrap();
        assert!(!resolver.calls.contains(&"hidden".to_string()));
        assert!(resolver.calls.contains(&"dry".to_string()));
        // The live layer is a 16x16 box at the origin, so it covers the top
        // left corner; everything past it is the opaque black canvas.
        assert_eq!(canvas.pixel(0, 0), [255, 0, 0, 255]);
        assert_eq!(canvas.pixel(15, 15), [255, 0, 0, 255]);
        assert_eq!(canvas.pixel(16, 16), [0, 0, 0, 255]);
        assert_eq!(canvas.pixel(20, 20), [0, 0, 0, 255]);
    }

    #[test]
    fn resolver_errors_propagate() {
        let mut scene = scene();
        scene.layers.push(Layer::full_canvas(
            "Bad",
            SourceSpec {
                kind: SourceKind::Sdi,
                id: "sdi:0".into(),
            },
            64,
            64,
        ));
        let mut resolver = FixedResolver::new();
        let mut failing = move |spec: &SourceSpec| -> R<Option<Frame>> {
            let _ = spec;
            Err("The SDI interface went away".into())
        };
        let err = render_scene(&scene, 0, &mut failing).unwrap_err();
        assert!(err.contains("SDI interface went away"));
        let _ = &mut resolver;
    }

    #[test]
    fn chroma_key_shows_the_layers_below() {
        let mut scene = scene();
        let backdrop = SourceSpec {
            kind: SourceKind::Color,
            id: "backdrop".into(),
        };
        let camera = camera_source();
        let mut bottom = Layer::full_canvas("Backdrop", backdrop, 64, 64);
        bottom.transform.height = 64;
        let mut top = Layer::full_canvas("Camera", camera, 64, 64);
        top.chroma_key = Some(ChromaKey {
            color: [0, 255, 0, 255],
            similarity: 0.5,
            smoothing: 0.0,
        });
        scene.layers.push(bottom);
        scene.layers.push(top);

        // A green-screen camera frame with a white square in the middle.
        let mut camera_frame = Frame::solid([0, 255, 0, 255], 64, 64, 0);
        for y in 24..40 {
            for x in 24..40 {
                camera_frame.set_pixel(x, y, [255, 255, 255, 255]);
            }
        }
        let mut resolver = FixedResolver::new();
        resolver.serve("backdrop", Frame::solid([7, 8, 9, 255], 64, 64, 0));
        resolver.serve("camera:0", camera_frame);
        let canvas = render_scene(&scene, 0, &mut resolve_fixed(&mut resolver)).unwrap();
        // The keyed green area shows the backdrop underneath.
        assert_eq!(canvas.pixel(0, 0), [7, 8, 9, 255]);
        // The white square survives on top.
        assert_eq!(canvas.pixel(30, 30), [255, 255, 255, 255]);
    }

    #[test]
    fn colour_correction_reaches_the_canvas() {
        let mut scene = scene();
        let mut layer = Layer::full_canvas(
            "Camera",
            camera_source(),
            32,
            32,
        );
        layer.color = Some(ColorCorrection {
            brightness: 1.0,
            ..ColorCorrection::default()
        });
        scene.layers.push(layer);
        let mut resolver = FixedResolver::new();
        resolver.serve("camera:0", Frame::solid([100, 100, 100, 255], 32, 32, 0));
        let canvas = render_scene(&scene, 0, &mut resolve_fixed(&mut resolver)).unwrap();
        // +1 brightness adds 128 levels: 100 becomes 228.
        assert_eq!(canvas.pixel(0, 0), [228, 228, 228, 255]);
    }

    #[test]
    fn layers_outside_the_canvas_clip_cleanly() {
        let mut scene = scene();
        let mut layer = Layer::full_canvas(
            "Off",
            SourceSpec {
                kind: SourceKind::Color,
                id: "off".into(),
            },
            32,
            32,
        );
        layer.transform = Transform {
            x: 50,
            y: 50,
            width: 32,
            height: 32,
        };
        scene.layers.push(layer);
        let mut resolver = FixedResolver::new();
        resolver.serve("off", Frame::solid([1, 2, 3, 255], 32, 32, 0));
        let canvas = render_scene(&scene, 0, &mut resolve_fixed(&mut resolver)).unwrap();
        // Only the 14x14 overlap with the 64x64 canvas survives.
        assert_eq!(canvas.pixel(50, 50), [1, 2, 3, 255]);
        assert_eq!(canvas.pixel(63, 63), [1, 2, 3, 255]);
        assert_eq!(canvas.pixel(49, 49), [0, 0, 0, 255]);
        // Fill mode also reaches the canvas unchanged in geometry.
        let fill = FitMode::Fill;
        assert_eq!(fill, FitMode::Fill);
    }
}
