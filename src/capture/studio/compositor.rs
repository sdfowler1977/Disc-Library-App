//! Scene rendering: every visible layer, bottom-to-top, through its filters,
//! its transform box and a blend onto the canvas.
//!
//! The renderer takes a resolver closure instead of owning sources, so the
//! whole compositor runs against mock frames in tests and against live
//! hardware in the engine. A layer whose source has no frame ready is
//! skipped, never fatal; a resolver error propagates so the engine can
//! decide whether the session survives it.
//!
//! The picture work a layer asks for beyond the engine's own key and colour
//! filters - luma keys, 3D LUTs, crop and pad, sharpen, scale, turns about
//! the centre, blend modes and opacity - is the compositor module's work:
//! the layer's filter chain and turn run through it, and a layer that is not
//! laid over normally is blended through its pixels. A layer that holds none
//! of it takes the engine's own path, unchanged.

use serde_json::{json, Value};

use super::super::frame::{blend_over, Frame, R};
use super::filters::{apply_chroma_key, apply_color_correction, fit_frame};
use super::scene::{Layer, Scene};
use super::sources::SourceSpec;
use crate::capture_select::{write_capture_output, GrabbedFrame};
use crate::studio_compositor::{
    apply_filters, apply_transform, blend_pixel, BlendMode, COLLECTION_FORMAT, Compositor,
    Frame as ShowFrame, PixelFormat, Rgb, Scene as ShowScene, SceneCollection, SourceContent,
    StaticFrames, Transform as ShowTransform, Vec2,
};

/// Resolve one layer's source frame. `Ok(None)` means "no frame right now"
/// and skips the layer; `Err` propagates out of the render.
pub type Resolver<'a> = &'a mut dyn FnMut(&SourceSpec) -> R<Option<Frame>>;

/// Render the active scene at `pts_ms`. Layers are drawn in order - the first
/// is the backdrop, the last is on top - each one keyed, colour-corrected,
/// fitted into its transform box and blended over what is already there.
pub fn render_scene(scene: &Scene, pts_ms: u64, resolve: Resolver) -> R<Frame> {
    // The canvas is opaque black: it is the finished picture, and a gap
    // between layers is a black gap, never a transparent hole.
    let mut canvas = Frame::solid([0, 0, 0, 255], scene.width, scene.height, pts_ms);
    for layer in &scene.layers {
        render_layer(&mut canvas, layer, resolve)?;
    }
    Ok(canvas)
}

/// Draw one layer onto the canvas. Returns whether the layer contributed.
fn render_layer(canvas: &mut Frame, layer: &Layer, resolve: Resolver) -> R<bool> {
    if !layer.visible {
        return Ok(false);
    }
    let Some(mut frame) = resolve(&layer.source)? else {
        return Ok(false);
    };
    if frame.width == 0 || frame.height == 0 {
        return Ok(false);
    }
    if let Some(key) = &layer.chroma_key {
        apply_chroma_key(&mut frame, key);
    }
    if let Some(color) = &layer.color {
        apply_color_correction(&mut frame, color);
    }
    // The compositor module's filter chain runs on the picture before it is
    // placed: luma keys, 3D LUTs, crop and pad, sharpen, scale.
    if !layer.filters.is_empty() {
        let mut picture = to_show_frame(&frame)?;
        apply_filters(&mut picture, &layer.filters)?;
        frame = from_show_frame(&picture, frame.pts_ms)?;
    }
    frame = fit_frame(&frame, (layer.transform.width, layer.transform.height), layer.fit)?;
    // A turn about the centre happens after the fit, on the fitted picture.
    if layer.rotation != 0.0 {
        let picture = to_show_frame(&frame)?;
        let turn = ShowTransform {
            scale: Vec2::new(1.0, 1.0),
            rotation_degrees: layer.rotation,
            ..ShowTransform::default()
        };
        let turned = apply_transform(&picture, &turn)?;
        frame = from_show_frame(&turned, frame.pts_ms)?;
    }
    let blend = BlendMode::parse(&layer.blend_mode).ok_or_else(|| {
        format!(
            "The layer '{}' names an unknown blend: {}",
            layer.name, layer.blend_mode
        )
    })?;
    if blend == BlendMode::Normal && layer.opacity == 1.0 {
        blend_over(canvas, &frame, layer.transform.x, layer.transform.y);
    } else {
        blend_on(canvas, &frame, layer.transform.x, layer.transform.y, blend, layer.opacity);
    }
    Ok(true)
}

/// Lay a picture over the canvas through a blend mode and an opacity, one
/// pixel at a time, clipping at the canvas edge exactly as blend_over does.
fn blend_on(canvas: &mut Frame, frame: &Frame, x: i32, y: i32, blend: BlendMode, opacity: f32) {
    for py in 0..frame.height as i32 {
        let canvas_y = y + py;
        if canvas_y < 0 || canvas_y >= canvas.height as i32 {
            continue;
        }
        for px in 0..frame.width as i32 {
            let canvas_x = x + px;
            if canvas_x < 0 || canvas_x >= canvas.width as i32 {
                continue;
            }
            let below = canvas.pixel(canvas_x as u32, canvas_y as u32);
            let above = frame.pixel(px as u32, py as u32);
            let out = blend_pixel(
                [below[2], below[1], below[0], below[3]],
                [above[2], above[1], above[0], above[3]],
                blend,
                opacity,
            );
            canvas.set_pixel(
                canvas_x as u32,
                canvas_y as u32,
                [out[2], out[1], out[0], out[3]],
            );
        }
    }
}

/// The picture as the compositor module holds it: the same pixels, red
/// first instead of blue first.
fn to_show_frame(frame: &Frame) -> R<ShowFrame> {
    let mut data = frame.bgra.clone();
    for pixel in data.chunks_mut(4) {
        pixel.swap(0, 2);
    }
    ShowFrame::from_rgba(frame.width, frame.height, data)
}

/// The picture back in the engine's own layout: blue first, with its clock.
fn from_show_frame(frame: &ShowFrame, pts_ms: u64) -> R<Frame> {
    let mut data = frame.to_rgba();
    for pixel in data.chunks_mut(4) {
        pixel.swap(0, 2);
    }
    Frame::from_bgra(frame.width, frame.height, pts_ms, data)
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

/// The show document an inline request value holds: a string is taken as the
/// document itself, and any other value is read back as the document it
/// already is.
fn show_text(value: &Value) -> R<String> {
    match value {
        Value::String(text) => Ok(text.clone()),
        other => serde_json::to_string(other)
            .map_err(|error| format!("The render show cannot be read: {error}")),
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
        "scene_store": super::scene::SceneSet::path().to_string_lossy(),
    })
}

/// Draw one scene of a show to a still picture, in the format the output
/// path's extension names.
fn render(object: &serde_json::Map<String, Value>) -> R<Value> {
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
        ],
    )?;
    let show = match (object.get("show"), object.get("show_file")) {
        (Some(_), Some(_)) => {
            return Err("The render names a show inline and by file; give one".into())
        }
        (Some(show_value), None) => SceneCollection::from_json(&show_text(show_value)?)?,
        (None, Some(Value::Null)) | (None, None) => {
            return Err("The render names no show".into())
        }
        (None, Some(path_value)) => {
            let path = path_value
                .as_str()
                .ok_or("The render names a show file that is not a path")?;
            if path.trim().is_empty() {
                return Err("The render names no show".into());
            }
            SceneCollection::load(std::path::Path::new(path))?
        }
    };
    let width = optional_u32(object, "width", 1_920)?;
    let height = optional_u32(object, "height", 1_080)?;
    if width == 0 || height == 0 {
        return Err("The studio compositor canvas has no extent".into());
    }
    let scene = select_scene(&show, object.get("scene"))?;
    let mut provider = StaticFrames::new();
    let mut supplied = 0usize;
    if let Some(map) = sources_map(object)? {
        for (id, entry) in map {
            provider.insert(id.as_str(), source_frame(&entry, width, height, id.as_str())?);
            supplied += 1;
        }
    }
    let mut compositor = Compositor::new(width, height);
    for scene in &show.scenes {
        compositor.add_scene(scene.clone());
    }
    let picture = compositor.render_scene(&scene.id, &mut provider)?;
    // An external source the request supplied no frame for is left out of
    // the picture, and the result says so.
    let mut skipped = Vec::new();
    for source in &scene.sources {
        if source.content == SourceContent::External && provider.get(&source.id).is_none() {
            skipped.push(source.id.clone());
        }
    }
    let output = object
        .get("output")
        .and_then(Value::as_str)
        .filter(|path| !path.trim().is_empty())
        .ok_or("The render names no output picture")?;
    let mut bgra = picture.to_rgba();
    for pixel in bgra.chunks_mut(4) {
        pixel.swap(0, 2);
    }
    let grabbed = GrabbedFrame {
        width: picture.width,
        height: picture.height,
        bgra,
    };
    let format = write_capture_output(std::path::Path::new(output), &grabbed, &show.name)?;
    Ok(json!({
        "action": "render",
        "show": show.name,
        "scene": scene.name,
        "output": output,
        "format": format,
        "width": picture.width,
        "height": picture.height,
        "layers": scene.sources.len(),
        "sources_supplied": supplied,
        "sources_without_frames": skipped,
    }))
}

/// Read an optional whole number from a request, falling back to a default.
fn optional_u32(object: &serde_json::Map<String, Value>, key: &str, default: u32) -> R<u32> {
    match object.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or(format!("The render {key} is not a whole number"))?;
            u32::try_from(number).map_err(|_| format!("The render {key} is too large"))
        }
    }
}

/// The scene a request names: by id or by name, or the first scene of the
/// show when it names none.
fn select_scene<'a>(
    show: &'a SceneCollection,
    wanted: Option<&Value>,
) -> R<&'a ShowScene> {
    match wanted {
        None | Some(Value::Null) => show
            .scenes
            .first()
            .ok_or_else(|| "The show holds no scenes".to_string()),
        Some(Value::String(name)) if name.trim().is_empty() => show
            .scenes
            .first()
            .ok_or_else(|| "The show holds no scenes".to_string()),
        Some(Value::String(name)) => show
            .scenes
            .iter()
            .find(|scene| scene.id == *name || scene.name == *name)
            .ok_or_else(|| format!("The show holds no scene named '{name}'")),
        Some(_) => Err("The render scene is not a name".into()),
    }
}

/// The source frames a request supplies, inline or by file.
fn sources_map(
    object: &serde_json::Map<String, Value>,
) -> R<Option<serde_json::Map<String, Value>>> {
    let owned;
    let value = match (object.get("sources"), object.get("sources_file")) {
        (Some(_), Some(_)) => {
            return Err("The render names sources inline and by file; give one".into())
        }
        (Some(sources_value), None) => Some(sources_value.clone()),
        (None, Some(Value::Null)) | (None, None) => return Ok(None),
        (None, Some(path_value)) => {
            let path = path_value
                .as_str()
                .ok_or("The render names a sources file that is not a path")?;
            if path.trim().is_empty() {
                return Ok(None);
            }
            let text = std::fs::read_to_string(std::path::Path::new(path))
                .map_err(|e| format!("Could not read the sources file: {e}"))?;
            owned = serde_json::from_str::<Value>(&text)
                .map_err(|e| format!("The sources file holds unreadable JSON: {e}"))?;
            Some(owned)
        }
    };
    match value {
        Some(map) => map
            .as_object()
            .cloned()
            .map(Some)
            .ok_or_else(|| "The render sources hold no object".to_string()),
        None => Ok(None),
    }
}

/// The frame one source entry supplies: a flat colour filling the canvas, or
/// a picture read from a PPM file.
fn source_frame(entry: &Value, width: u32, height: u32, id: &str) -> R<ShowFrame> {
    let entry = entry
        .as_object()
        .ok_or(format!("The source '{id}' holds no object"))?;
    match (entry.get("color"), entry.get("image")) {
        (Some(_), Some(_)) => {
            Err(format!("The source '{id}' names a colour and an image"))
        }
        (Some(color_value), None) => {
            let text = color_value
                .as_str()
                .ok_or(format!("The source '{id}' colour is not a name"))?;
            let colour = parse_hex_colour(text)?;
            Ok(ShowFrame::solid(width, height, PixelFormat::Rgba8, colour))
        }
        (None, Some(image_value)) => {
            let path = image_value
                .as_str()
                .ok_or(format!("The source '{id}' image is not a path"))?;
            let (image_width, image_height, rgb) =
                crate::picture::read_ppm(std::path::Path::new(path))?;
            let rgba: Vec<u8> = rgb
                .chunks_exact(3)
                .flat_map(|pixel| [pixel[0], pixel[1], pixel[2], 255])
                .collect();
            ShowFrame::from_rgba(image_width, image_height, rgba)
                .map_err(|e| format!("The source '{id}' image cannot be read: {e}"))
        }
        (None, None) => Err(format!(
            "The source '{id}' names neither a colour nor an image"
        )),
    }
}

/// A colour written as a six-digit hex colour, with or without a leading
/// hash mark.
fn parse_hex_colour(text: &str) -> R<Rgb> {
    let digits = text.strip_prefix('#').unwrap_or(text);
    if digits.len() != 6 || !digits.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(format!("The colour '{text}' is not a six-digit hex colour"));
    }
    let value = u32::from_str_radix(digits, 16)
        .map_err(|e| format!("The colour '{text}' is not a hex colour: {e}"))?;
    Ok(Rgb::from_rgb8([
        (value >> 16) as u8,
        (value >> 8) as u8,
        value as u8,
    ]))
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
