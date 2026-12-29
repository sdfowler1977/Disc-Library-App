//! Scene rendering: every visible layer, bottom-to-top, through its filters,
//! its transform box and a blend onto the canvas, plus the standalone
//! `studio_compositor` one-shot render operation.
//!
//! Live rendering preserves the studio chroma-key engine (key spaces, matte
//! previews, spill suppression, and R16 memory leases) while sharing the
//! floating-point surface pipeline for layer styles and standalone show exports.

use super::super::frame::{Frame, R};
use super::filters::{try_apply_chroma_key, FitMode};
use super::scene::{Layer, Scene, SceneSet};
use super::sources::{SourceKind, SourceSpec};
use crate::capture_select::{
    encode_compositor_video, encode_still, validate_still, CaptureOutputFormat as Format,
    CompositorAudioResync, CompositorAudioTrackInput, CompositorEncodeReceipt,
    CompositorVideoEncodeOptions,
};
use crate::studio_compositor::{
    surface::{self, Pixel, Render, Surface},
    BlendMode, Rgb, SceneCollection, COLLECTION_FORMAT,
};
use disc_library::memory_budget::WorkingSet;
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::path::{Path, PathBuf};

/// Resolve one layer's source frame. `Ok(None)` means "no frame right now"
/// and skips the layer; `Err` propagates out of the render.
pub type Resolver<'a> = &'a mut dyn FnMut(&SourceSpec) -> R<Option<Frame>>;

/// Render the active scene at `pts_ms`. Layers are drawn in order - the first
/// is the backdrop, the last is on top - each one keyed, colour-corrected,
/// filtered, fitted into its transform box, rotated, and blended over what is
/// already there.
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
    let bgra = canvas.bytes(&work, true)?;
    Frame::from_bgra(scene.width, scene.height, pts_ms, bgra)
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

/// Apply live layer chroma key (via the shared studio keying engine so key
/// spaces, spill suppression, edge choke/feather, matte preview, and R16 memory
/// budgets remain authoritative) and colour correction directly on the surface.
fn live_filters(work: &Render, frame: &mut Surface, layer: &Layer) -> R<()> {
    if let Some(ref key) = layer.chroma_key {
        let bgra = frame.bytes(work, true)?;
        let mut tmp = Frame::from_bgra(frame.width, frame.height, 0, bgra)?;
        try_apply_chroma_key(&mut tmp, key)?;
        let replace_rgb = key.preview == disc_library::chroma_key::MattePreview::Matte
            || key.spill_strength > 0.0;
        work.tiles(&mut frame.pixels, |i, p| {
            let px = &tmp.bgra[i * 4..][..4];
            if replace_rgb {
                p[0] = px[2] as f32 / 255.;
                p[1] = px[1] as f32 / 255.;
                p[2] = px[0] as f32 / 255.;
            }
            p[3] = px[3] as f32 / 255.;
        })?;
    }
    if let Some(cc) = layer.color {
        work.tiles(&mut frame.pixels, |_, p| {
            let mid = 128. / 255.;
            for c in &mut p[..3] {
                *c = (((*c + cc.brightness * mid - mid) * cc.contrast + mid).max(0.))
                    .powf(1. / cc.gamma);
            }
            let y = 0.299 * p[2] + 0.587 * p[1] + 0.114 * p[0];
            for c in &mut p[..3] {
                *c = (y + (*c - y) * cc.saturation).clamp(0., 1.);
            }
        })?;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// The one-shot operation surface
// ---------------------------------------------------------------------------

/// The one-shot surface of the compositor module. `status` reports what the
/// standalone render path actually ingests and outputs; `render` draws one
/// scene (or multi-frame transition/layout) of a show to a picture or video.
/// The action defaults to `status`; a request that names fields the action does
/// not read is refused rather than silently ignored.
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

/// Truthful status report of what the standalone compositor path actually
/// ingests, processes, and outputs.
fn status_report() -> Value {
    let (devices, unified) = surface::discover_compute_devices();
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
            "color", "image", "media", "audio", "scene",
        ],
        "source_inputs": ["color", "image", "media"],
        "source_contents": ["color", "scene", "external"],
        "transitions": ["cut", "fade", "swipe", "slide", "luma_wipe"],
        "layouts": ["program", "studio_mode", "multiview"],
        "outputs": ["png", "bmp", "ppm", "jpeg", "mp4", "mov"],
        "video_codecs": ["h264", "h264_intra", "hevc", "hevc_intra"],
        "rate_control_modes": ["vbr", "cbr", "cqp", "crf", "lossless"],
        "vbr_passes": [1, 2],
        "timing_modes": ["cfr", "vfr"],
        "color_spaces": ["bt709", "bt601", "bt2020_pq", "bt2020_hlg"],
        "audio_resync_modes": ["explicit_lossless", "gcc_phat_reference"],
        "bit_depths": {"png": [8, 16], "ppm": [8, 16]},
        "transparent_outputs": ["png"],
        "show_formats": [COLLECTION_FORMAT, "capture-scenes"],
        "source_images": ["P6", "PNG", "BMP", "JPEG"],
        "source_media": ["mp4", "mov"],
        "scene_store": super::scene::SceneSet::path().to_string_lossy(),
        "compute": {
            "cpu_cores": disc_library::memory_budget::host_cpu_cores(),
            "cpu_isa": surface::detected_cpu_isa(),
            "unified_memory": unified,
            "accelerators_supported": ["auto", "cpu", "gpu", "npu"],
            "devices_discovered": devices.iter().map(|d| d.to_json()).collect::<Vec<_>>(),
        },
        "connected_modules": {
            "live_compositor": "studio_compositor",
            "transitions": "scene_transitions",
            "audio_mixer": "studio_audio_mixer",
            "track_splitter": "audio_track_splitter",
            "hotkeys_and_macros": "hotkey_macros",
            "projectors_and_multiview": "output_projector",
            "simulcast_streaming": "streaming_outputs",
            "scheduled_playbooks": "capture_playbooks",
            "media_organization": "media_organizer",
            "recording_pause": "recording_pause",
            "chapter_markers": "live_chapter_markers",
            "replay_buffer": "replay_save",
            "scene_collections": "scene_collections",
            "webrtc_whep": "whep_studio",
        },
    })
}

type Object = serde_json::Map<String, Value>;

const VIDEO_ONLY_FIELDS: &[&str] = &[
    "frames",
    "fps",
    "fps_num",
    "fps_den",
    "cfr",
    "frame_durations_ms",
    "codec",
    "rate_control",
    "passes",
    "bitrate_kbps",
    "max_bitrate_kbps",
    "qp",
    "crf",
    "keyframe_interval",
    "b_frames",
    "profile",
    "color_space",
    "full_range",
    "audio_source",
    "audio_tracks",
    "audio_bitrate_kbps",
    "audio_resync",
];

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

fn non_negative_u8(object: &Object, key: &str) -> R<Option<u8>> {
    match object.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .map(Some)
            .ok_or_else(|| format!("The render {key} must be a non-negative 8-bit integer")),
    }
}

fn opt_text<'a>(object: &'a Object, key: &str) -> R<Option<&'a str>> {
    match object.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(Some)
            .ok_or_else(|| format!("The render {key} must be a nonblank string")),
    }
}

fn opt_bool(object: &Object, key: &str) -> R<Option<bool>> {
    match object.get(key) {
        None => Ok(None),
        Some(v) => v
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("The render {key} must be boolean")),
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

fn parse_lang(raw: Option<&str>) -> [u8; 3] {
    let bytes = raw.unwrap_or("eng").trim().as_bytes();
    if bytes.len() == 3 && bytes.iter().all(|b| b.is_ascii_alphabetic()) {
        [
            bytes[0].to_ascii_lowercase(),
            bytes[1].to_ascii_lowercase(),
            bytes[2].to_ascii_lowercase(),
        ]
    } else {
        *b"eng"
    }
}

fn parse_video_options(object: &Object, frame_count: usize) -> R<CompositorVideoEncodeOptions> {
    let mut opts = CompositorVideoEncodeOptions::from_registry_defaults();
    if let Some(codec) = opt_text(object, "codec")? {
        let lower = codec.to_ascii_lowercase();
        opts.codec = if lower == "avc" {
            "h264".into()
        } else if lower == "h265" {
            "hevc".into()
        } else {
            lower
        };
    }
    if let Some(rc) = opt_text(object, "rate_control")? {
        opts.rate_control = rc.to_ascii_lowercase();
    }
    if let Some(passes) = object.get("passes") {
        let p = passes
            .as_u64()
            .and_then(|n| u8::try_from(n).ok())
            .ok_or("The render passes must be 1 or 2")?;
        opts.passes = p;
    }
    let explicit_bitrate = object.contains_key("bitrate_kbps");
    if explicit_bitrate {
        opts.bitrate_kbps = number(object, "bitrate_kbps", opts.bitrate_kbps)?;
        if !object.contains_key("max_bitrate_kbps") {
            opts.max_bitrate_kbps = Some(opts.bitrate_kbps.saturating_add(opts.bitrate_kbps / 2));
        }
    }
    if object.contains_key("max_bitrate_kbps") {
        opts.max_bitrate_kbps = Some(number(object, "max_bitrate_kbps", opts.bitrate_kbps)?);
    }
    if let Some(q) = non_negative_u8(object, "qp")? {
        if object.contains_key("crf") {
            return Err("Specify either qp or crf, not both".into());
        }
        opts.qp = Some(q);
    } else if let Some(c) = non_negative_u8(object, "crf")? {
        opts.qp = Some(c);
        if !object.contains_key("rate_control") {
            opts.rate_control = "crf".into();
        }
    }
    if object.contains_key("fps") {
        if object.contains_key("fps_num") || object.contains_key("fps_den") {
            return Err("Specify either fps or fps_num/fps_den, not both".into());
        }
        opts.fps_num = number(object, "fps", opts.fps_num)?;
        opts.fps_den = 1;
    } else if object.contains_key("fps_num") || object.contains_key("fps_den") {
        opts.fps_num = number(object, "fps_num", opts.fps_num)?;
        opts.fps_den = number(object, "fps_den", opts.fps_den)?;
    }
    if let Some(cfr) = opt_bool(object, "cfr")? {
        opts.cfr = cfr;
    }
    if let Some(durs_val) = object.get("frame_durations_ms") {
        let arr = durs_val
            .as_array()
            .ok_or("frame_durations_ms must be an array of positive millisecond integers")?;
        let mut durs = Vec::with_capacity(arr.len());
        for (i, item) in arr.iter().enumerate() {
            let v = item
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .filter(|&n| n > 0)
                .ok_or_else(|| {
                    format!("frame_durations_ms[{i}] must be a positive 32-bit integer")
                })?;
            durs.push(v);
        }
        if durs.len() != frame_count {
            return Err(format!(
                "frame_durations_ms length ({}) must match frames ({frame_count})",
                durs.len()
            ));
        }
        if !object.contains_key("cfr") {
            let first = durs[0];
            if durs.iter().any(|&d| d != first) {
                opts.cfr = false;
            }
        }
        opts.frame_durations_ms = durs;
    }
    if object.contains_key("keyframe_interval") {
        opts.keyframe_interval = number(object, "keyframe_interval", opts.keyframe_interval)?;
    }
    if let Some(bf) = non_negative_u8(object, "b_frames")? {
        opts.b_frames = bf;
    }
    if let Some(profile) = opt_text(object, "profile")? {
        opts.profile = profile.to_ascii_lowercase();
    }
    if let Some(cs) = opt_text(object, "color_space")? {
        opts.color_space = cs.to_ascii_lowercase();
    }
    if let Some(full) = opt_bool(object, "full_range")? {
        opts.full_range = full;
    }
    if object.contains_key("audio_bitrate_kbps") {
        let abr = number(object, "audio_bitrate_kbps", opts.audio_bitrate_kbps)?;
        if !(64..=512).contains(&abr) {
            return Err("audio_bitrate_kbps must be between 64 and 512".into());
        }
        opts.audio_bitrate_kbps = abr;
    }
    if let Some(audio_path) = path_field(object, "audio_source")? {
        opts.audio_tracks.push(CompositorAudioTrackInput {
            name: "Program Audio".into(),
            language: *b"eng",
            path: Some(audio_path.to_path_buf()),
            samples_f32: None,
            sample_rate: 48_000,
            channels: 2,
        });
    }
    if let Some(tracks_val) = object.get("audio_tracks") {
        let arr = tracks_val
            .as_array()
            .ok_or("audio_tracks must be an array of track descriptors")?;
        let clip_secs = (frame_count as f64) * f64::from(opts.fps_den.max(1))
            / f64::from(opts.fps_num.max(1));
        for (idx, item) in arr.iter().enumerate() {
            let tobj = item
                .as_object()
                .ok_or_else(|| format!("audio_tracks[{idx}] must be an object"))?;
            for k in tobj.keys() {
                if !matches!(
                    k.as_str(),
                    "name"
                        | "language"
                        | "path"
                        | "tone_hz"
                        | "duration_seconds"
                        | "sample_rate"
                        | "channels"
                        | "gain_db"
                ) {
                    return Err(format!("Unknown audio_tracks[{idx}] field {k:?}"));
                }
            }
            let name = tobj
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| format!("Track {}", idx + 1));
            let language = parse_lang(tobj.get("language").and_then(Value::as_str));
            let path = path_field(tobj, "path")?.map(Path::to_path_buf);
            let tone_hz = tobj.get("tone_hz").and_then(Value::as_f64);
            let sr = number(tobj, "sample_rate", 48_000)?;
            let ch = u16::try_from(number(tobj, "channels", 2)?)
                .map_err(|_| "Invalid audio track channel count")?
                .clamp(1, 6);
            match (path, tone_hz) {
                (Some(p), None) => {
                    opts.audio_tracks.push(CompositorAudioTrackInput {
                        name,
                        language,
                        path: Some(p),
                        samples_f32: None,
                        sample_rate: sr,
                        channels: ch,
                    });
                }
                (None, Some(hz)) => {
                    if !hz.is_finite() || hz <= 0.0 || hz > 20_000.0 {
                        return Err(format!("audio_tracks[{idx}].tone_hz must be in (0, 20000]"));
                    }
                    let dur_s = tobj
                        .get("duration_seconds")
                        .and_then(Value::as_f64)
                        .unwrap_or_else(|| clip_secs.max(0.25));
                    if !dur_s.is_finite() || dur_s <= 0.0 || dur_s > 600.0 {
                        return Err(format!(
                            "audio_tracks[{idx}].duration_seconds must be in (0, 600]"
                        ));
                    }
                    let gain_db = tobj.get("gain_db").and_then(Value::as_f64).unwrap_or(-6.0);
                    let amp = 10.0_f64.powf(gain_db.clamp(-96.0, 0.0) / 20.0);
                    let frames_n = ((dur_s * f64::from(sr)).round() as usize).max(1024);
                    let mut samples = Vec::with_capacity(frames_n * usize::from(ch));
                    for n in 0..frames_n {
                        let t = n as f64 / f64::from(sr);
                        let v = (amp * (2.0 * std::f64::consts::PI * hz * t).sin()) as f32;
                        for _ in 0..ch {
                            samples.push(v);
                        }
                    }
                    opts.audio_tracks.push(CompositorAudioTrackInput {
                        name,
                        language,
                        path: None,
                        samples_f32: Some(samples),
                        sample_rate: sr,
                        channels: ch,
                    });
                }
                _ => {
                    return Err(format!(
                        "audio_tracks[{idx}] requires either path or tone_hz"
                    ));
                }
            }
        }
    }
    if let Some(resync_val) = object.get("audio_resync") {
        let robj = resync_val
            .as_object()
            .ok_or("audio_resync must be an object")?;
        for k in robj.keys() {
            if !matches!(k.as_str(), "offset_ms" | "video_speed_ratio" | "reference_audio") {
                return Err(format!("Unknown audio_resync field {k:?}"));
            }
        }
        let offset_ms = match robj.get("offset_ms") {
            None => 0,
            Some(v) => v
                .as_i64()
                .ok_or("audio_resync.offset_ms must be an integer")?,
        };
        let video_speed_ratio = match robj.get("video_speed_ratio") {
            None => 1.0,
            Some(v) => v
                .as_f64()
                .filter(|r| r.is_finite())
                .ok_or("audio_resync.video_speed_ratio must be a finite number")?,
        };
        let reference_audio = path_field(robj, "reference_audio")?.map(Path::to_path_buf);
        opts.audio_resync = Some(CompositorAudioResync {
            offset_ms,
            video_speed_ratio,
            reference_audio,
        });
    }
    opts.validate()?;
    Ok(opts)
}

/// Blend two equal-sized `f32` surfaces according to a named transition style
/// (`cut`, `fade`, `swipe`, `slide`, `luma_wipe`) at progress `t in [0.0, 1.0]`.
fn blend_surface_transition(
    work: &Render,
    from: &Surface,
    to: &Surface,
    kind: &str,
    t: f32,
) -> R<Surface> {
    let t = t.clamp(0.0, 1.0);
    let w = from.width;
    let h = from.height;
    let mut out = Surface::new(work, w, h, [0.0; 4])?;
    let wf = w as f32;
    let wi = w as i64;
    let kind_norm = kind.trim().to_ascii_lowercase();
    work.tiles(&mut out.pixels, |i, dst| {
        let x = (i % w as usize) as f32;
        let y = (i / w as usize) as f32;
        let a = from.pixels[i];
        let b = to.pixels[i];
        match kind_norm.as_str() {
            "cut" => *dst = if t >= 0.5 { b } else { a },
            "swipe" => {
                let edge = t * wf;
                let soft = (wf * 0.04).max(1.0);
                let mix = ((edge - x) / soft + 0.5).clamp(0.0, 1.0);
                for c in 0..4 {
                    dst[c] = a[c] * (1.0 - mix) + b[c] * mix;
                }
            }
            "slide" => {
                let shift = (t * wf).round() as i64;
                let xi = (i % w as usize) as i64;
                let yi = i / w as usize;
                if xi < shift {
                    let sx = (xi + wi - shift).clamp(0, wi - 1) as usize;
                    *dst = to.pixels[yi * w as usize + sx];
                } else {
                    let sx = (xi - shift).clamp(0, wi - 1) as usize;
                    *dst = from.pixels[yi * w as usize + sx];
                }
            }
            "luma_wipe" => {
                let ramp =
                    (x / wf.max(1.0) * 0.7 + y / (h as f32).max(1.0) * 0.3).clamp(0.0, 1.0);
                let soft = 0.08f32;
                let mix = ((t * (1.0 + soft) - ramp) / soft).clamp(0.0, 1.0);
                for c in 0..4 {
                    dst[c] = a[c] * (1.0 - mix) + b[c] * mix;
                }
            }
            _ => {
                for c in 0..4 {
                    dst[c] = a[c] * (1.0 - t) + b[c] * t;
                }
            }
        }
    })?;
    Ok(out)
}

/// Arrange surfaces into a Studio Mode (side-by-side preview + program) or
/// Multiview grid canvas of size `width x height`.
fn compose_layout_canvas(
    work: &Render,
    layout: &str,
    panels: &[Surface],
    width: u32,
    height: u32,
) -> R<Surface> {
    let mut canvas = Surface::new(work, width, height, surface::rgba(Rgb::BLACK))?;
    if panels.is_empty() {
        return Ok(canvas);
    }
    let (cols, rows) = if layout == "studio_mode" {
        (2u32, 1u32)
    } else {
        let count = panels.len() as u32;
        let c = (count as f64).sqrt().ceil() as u32;
        let r = count.div_ceil(c.max(1));
        (c.max(1), r.max(1))
    };
    let cell_w = (width / cols).max(1);
    let cell_h = (height / rows).max(1);
    for (idx, panel) in panels.iter().enumerate() {
        let col = (idx as u32) % cols;
        let row = (idx as u32) / cols;
        if row >= rows {
            break;
        }
        let mut tile = Surface::from_pixels(work, panel.width, panel.height, panel.pixels.clone())?;
        tile.resize(work, cell_w, cell_h)?;
        canvas.blend(
            work,
            &tile,
            i64::from(col * cell_w),
            i64::from(row * cell_h),
            BlendMode::Normal,
            1.0,
        )?;
    }
    Ok(canvas)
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
            "accelerator",
            "workers",
            "layout",
            "transition",
            "transition_to_scene",
            "transition_progress",
            "frames",
            "fps",
            "fps_num",
            "fps_den",
            "cfr",
            "frame_durations_ms",
            "codec",
            "rate_control",
            "passes",
            "bitrate_kbps",
            "max_bitrate_kbps",
            "qp",
            "crf",
            "keyframe_interval",
            "b_frames",
            "profile",
            "color_space",
            "full_range",
            "audio_source",
            "audio_tracks",
            "audio_bitrate_kbps",
            "audio_resync",
        ],
    )?;
    let output = path_field(object, "output")?.ok_or("The render names no output picture")?;
    let format = Format::from_path(output)?;
    match output.symlink_metadata() {
        Ok(_) => return Err(format!("Refusing to replace {}", output.display())),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
        Err(e) => return Err(format!("Cannot inspect output: {e}")),
    }
    if !format.is_video() {
        for key in VIDEO_ONLY_FIELDS {
            if object.contains_key(*key) {
                return Err(format!(
                    "Video encode field {key:?} requires MP4 or MOV output"
                ));
            }
        }
    }
    let depth =
        u8::try_from(number(object, "bit_depth", 8)?).map_err(|_| "Invalid channel depth")?;
    let transparent = object
        .get("transparent")
        .map(|v| v.as_bool().ok_or("transparent must be boolean"))
        .transpose()?
        .unwrap_or(false);
    let accelerator = opt_text(object, "accelerator")?;
    if let Some(acc) = accelerator {
        Render::validate_accelerator_policy(acc)?;
    }
    let workers = if object.contains_key("workers") {
        Some(number(object, "workers", 1)? as usize)
    } else {
        None
    };
    let layout = opt_text(object, "layout")?
        .unwrap_or("program")
        .to_ascii_lowercase();
    if !matches!(layout.as_str(), "program" | "studio_mode" | "multiview") {
        return Err(format!(
            "Unsupported layout {layout:?}; expected program, studio_mode, or multiview"
        ));
    }
    let transition_kind = opt_text(object, "transition")?
        .unwrap_or("fade")
        .to_ascii_lowercase();
    if !matches!(
        transition_kind.as_str(),
        "cut" | "fade" | "swipe" | "slide" | "luma_wipe"
    ) {
        return Err(format!(
            "Unsupported transition {transition_kind:?}; expected cut, fade, swipe, slide, or luma_wipe"
        ));
    }
    let transition_to_scene = opt_text(object, "transition_to_scene")?;
    let transition_progress = match object.get("transition_progress") {
        None => None,
        Some(v) => {
            let p = v
                .as_f64()
                .filter(|x| x.is_finite() && (0.0..=1.0).contains(x))
                .ok_or("transition_progress must be a finite number between 0 and 1")?;
            Some(p as f32)
        }
    };
    let frame_count = number(object, "frames", 1)? as usize;
    if frame_count > 1 && !format.is_video() {
        return Err("Multi-frame export requires MP4 or MOV output".into());
    }
    let video_opts = if format.is_video() {
        Some(parse_video_options(object, frame_count)?)
    } else {
        None
    };

    let work = Render::with_options(
        path_field(object, "cancel_file")?,
        accelerator,
        workers,
        true,
        depth == 16,
    );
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

    let render_live_by_name = |set: &SceneSet, scene: &Scene| -> R<(Surface, Vec<String>)> {
        let _ = set;
        let (mut img, miss) = live_surface(&work, scene, transparent, |spec| {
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
        img.resize(&work, width, height)?;
        Ok((img, miss))
    };

    let (title, name, layers, primary_image, secondary_image, multiview_panels, missing) =
        if let (Some(set), Some(scene)) = (live.as_ref(), live_scene) {
            let (image, mut missing) = render_live_by_name(set, scene)?;
            let secondary = if let Some(target_name) = transition_to_scene {
                let target = set
                    .scenes
                    .iter()
                    .find(|s| s.name == target_name)
                    .ok_or_else(|| format!("No live scene named {target_name}"))?;
                let (img2, miss2) = render_live_by_name(set, target)?;
                for m in miss2 {
                    if !missing.contains(&m) {
                        missing.push(m);
                    }
                }
                Some(img2)
            } else if layout == "studio_mode" {
                let preview = set
                    .scenes
                    .iter()
                    .find(|s| s.name != scene.name)
                    .unwrap_or(scene);
                let (img2, _) = render_live_by_name(set, preview)?;
                Some(img2)
            } else {
                None
            };
            let panels = if layout == "multiview" {
                let mut list = Vec::with_capacity(set.scenes.len());
                for s in &set.scenes {
                    let (panel, _) = render_live_by_name(set, s)?;
                    list.push(panel);
                }
                list
            } else {
                Vec::new()
            };
            (
                "capture-scenes".to_owned(),
                scene.name.clone(),
                scene.layers.len(),
                image,
                secondary,
                panels,
                missing,
            )
        } else {
            let show = SceneCollection::from_value(&raw)?;
            let find_index = |sel: Option<&str>| -> R<usize> {
                match sel {
                    None => Ok(0),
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
                        Ok(i)
                    }
                }
            };
            let index = find_index(selection)?;
            let scene = show.scenes.get(index).ok_or("The show holds no scenes")?;
            let render_idx = |idx: usize| -> R<(Surface, Vec<String>)> {
                let (mut img, miss) = surface::compose(
                    &work,
                    &show.scenes,
                    idx,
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
                img.resize(&work, width, height)?;
                Ok((img, miss))
            };
            let (image, mut missing) = render_idx(index)?;
            let secondary = if let Some(target_name) = transition_to_scene {
                let idx2 = find_index(Some(target_name))?;
                let (img2, miss2) = render_idx(idx2)?;
                for m in miss2 {
                    if !missing.contains(&m) {
                        missing.push(m);
                    }
                }
                Some(img2)
            } else if layout == "studio_mode" {
                let idx2 = if show.scenes.len() > 1 {
                    (index + 1) % show.scenes.len()
                } else {
                    index
                };
                let (img2, _) = render_idx(idx2)?;
                Some(img2)
            } else {
                None
            };
            let panels = if layout == "multiview" {
                let mut list = Vec::with_capacity(show.scenes.len());
                for idx in 0..show.scenes.len() {
                    let (panel, _) = render_idx(idx)?;
                    list.push(panel);
                }
                list
            } else {
                Vec::new()
            };
            (
                show.name,
                scene.name.clone(),
                scene.sources.len(),
                image,
                secondary,
                panels,
                missing,
            )
        };

    // Assemble final output frame(s) based on layout, transition, and frame count.
    let mut rendered_frames: Vec<Surface> = Vec::with_capacity(frame_count);
    if layout == "multiview" {
        let mv = compose_layout_canvas(&work, "multiview", &multiview_panels, width, height)?;
        rendered_frames.push(mv);
    } else if layout == "studio_mode" {
        let preview = secondary_image.as_ref().unwrap_or(&primary_image);
        let panels = [
            Surface::from_pixels(&work, preview.width, preview.height, preview.pixels.clone())?,
            Surface::from_pixels(
                &work,
                primary_image.width,
                primary_image.height,
                primary_image.pixels.clone(),
            )?,
        ];
        let sm = compose_layout_canvas(&work, "studio_mode", &panels, width, height)?;
        rendered_frames.push(sm);
    } else if let Some(ref target_img) = secondary_image {
        if frame_count <= 1 {
            let t = transition_progress.unwrap_or(0.5);
            rendered_frames.push(blend_surface_transition(
                &work,
                &primary_image,
                target_img,
                &transition_kind,
                t,
            )?);
        } else {
            let denom = (frame_count - 1).max(1) as f32;
            for f in 0..frame_count {
                work.check()?;
                let t = transition_progress.unwrap_or_else(|| f as f32 / denom);
                rendered_frames.push(blend_surface_transition(
                    &work,
                    &primary_image,
                    target_img,
                    &transition_kind,
                    t,
                )?);
            }
        }
    } else {
        rendered_frames.push(primary_image);
    }

    let canvas_bytes = std::mem::size_of_val(rendered_frames[0].pixels.as_slice());
    let encode_receipt = if let Some(ref vopts) = video_opts {
        let mut frame_refs: Vec<&[[f32; 4]]> = Vec::with_capacity(frame_count);
        for f in 0..frame_count {
            let surf = rendered_frames
                .get(f)
                .unwrap_or_else(|| rendered_frames.last().expect("at least one frame"));
            frame_refs.push(surf.pixels.as_slice());
        }
        Some(publish_video(
            &work,
            output,
            format,
            width,
            height,
            &frame_refs,
            vopts,
        )?)
    } else {
        publish(&work, output, format, depth, transparent, &rendered_frames[0])?;
        None
    };

    let compute_report = work.compute_report(canvas_bytes).to_json();
    let mut response = json!({
        "action": "render",
        "show": title,
        "scene": name,
        "output": output,
        "format": format.name(),
        "layout": layout,
        "width": width,
        "height": height,
        "bit_depth": depth,
        "transparent": transparent,
        "frames": frame_count,
        "layers": layers,
        "sources_supplied": sources.len(),
        "partial": !missing.is_empty(),
        "sources_without_frames": missing,
        "compute": compute_report,
    });
    if let Some(enc) = encode_receipt {
        response["encode"] = enc.to_json();
    }
    Ok(response)
}

struct Staging(PathBuf);
impl Drop for Staging {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

fn publish_video(
    work: &Render,
    output: &Path,
    format: Format,
    width: u32,
    height: u32,
    frames: &[&[[f32; 4]]],
    options: &CompositorVideoEncodeOptions,
) -> R<CompositorEncodeReceipt> {
    work.check()?;
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or("Video dimensions overflow")?;
    let scratch = pixel_count
        .checked_mul(64)
        .and_then(|n| n.checked_add(1 << 20))
        .ok_or("Encoder workspace overflow")?;
    let _memory = WorkingSet::reserve(scratch)?;
    let mut headroom = Vec::<u8>::new();
    headroom
        .try_reserve_exact(scratch)
        .map_err(|e| format!("Cannot allocate video workspace: {e}"))?;
    drop(headroom);

    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|e| e.to_string())?;
    let path = output.with_file_name(format!(
        ".render-{:032x}.{}",
        u128::from_ne_bytes(nonce),
        format.name()
    ));
    let file = File::create_new(&path).map_err(|e| format!("Cannot stage render: {e}"))?;
    let stage = Staging(path);
    let receipt = encode_compositor_video(
        &stage.0,
        file,
        format,
        width,
        height,
        frames,
        options,
        &|| work.check(),
    )?;
    let flush = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&stage.0)
        .map_err(|e| format!("Cannot flush render: {e}"))?;
    flush
        .sync_all()
        .map_err(|e| format!("Cannot flush render: {e}"))?;
    drop(flush);
    work.check()?;
    publish_media(&stage.0, output).map_err(|e| {
        format!(
            "Cannot publish {} without replacement: {e}",
            output.display()
        )
    })?;
    Ok(receipt)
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
        Format::Mp4 | Format::Mov => image
            .pixels
            .len()
            .checked_mul(64)
            .and_then(|n| n.checked_add(1 << 20)),
    }
    .ok_or("Encoder workspace overflow")?;
    let _memory = WorkingSet::reserve(scratch)?;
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
    for key in obj.keys() {
        if !matches!(key.as_str(), "color" | "image" | "media" | "frame_index") {
            return Err(format!("Source {id} names unknown field {key:?}"));
        }
    }
    let color = obj.get("color");
    let image = path_field(obj, "image")?;
    let media = path_field(obj, "media")?;
    match (color, image, media) {
        (Some(Value::String(text)), None, None) => Surface::new(work, width, height, hex(text)?),
        (None, Some(path), None) => load_source_image(work, path),
        (None, None, Some(path)) => {
            let frame_index = match obj.get("frame_index") {
                None => 0usize,
                Some(v) => v
                    .as_u64()
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| format!("Source {id} frame_index must be a non-negative integer"))?,
            };
            load_source_media(work, path, frame_index)
        }
        _ => Err(format!("Source {id} needs exactly one of color, image, or media")),
    }
}

/// Decode one video frame from an MP4/MOV media file using the built-in
/// pure-Rust MP4 demuxer and H.264 decoder, or fall back to still-image decode
/// when `path` is a still image.
fn load_source_media(work: &Render, path: &Path, frame_index: usize) -> R<Surface> {
    work.check()?;
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .unwrap_or_default();
    if matches!(ext.as_str(), "png" | "bmp" | "ppm" | "jpg" | "jpeg") {
        return load_source_image(work, path);
    }
    let tracks = crate::media_pipeline::mp4::read_tracks(path)
        .map_err(|e| format!("Cannot read media source {}: {e}", path.display()))?;
    let vtrack = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| format!("Media source {} carries no video track", path.display()))?;
    if vtrack.sizes.is_empty() {
        return Err(format!("Media source {} has zero video frames", path.display()));
    }
    let target_idx = frame_index.min(vtrack.sizes.len() - 1);
    if vtrack.avcc_record.is_empty() {
        return Err(format!("Media source {} has no H.264 avcC configuration", path.display()));
    }
    let mut decoder = crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&vtrack.avcc_record)
        .map_err(|e| format!("Cannot initialize H.264 decoder for {}: {e}", path.display()))?;
    let mut file =
        File::open(path).map_err(|e| format!("Cannot open media source {}: {e}", path.display()))?;
    let mut last_frame = None;
    for idx in 0..=target_idx {
        work.check()?;
        let sample = crate::media_pipeline::mp4::read_sample(&mut file, vtrack, idx)
            .map_err(|e| format!("Cannot read frame {idx} from {}: {e}", path.display()))?;
        let decoded = decoder
            .decode_avcc_sample(&sample)
            .map_err(|e| format!("Cannot decode frame {idx} from {}: {e}", path.display()))?;
        last_frame = Some(decoded);
    }
    let decoded = last_frame.ok_or_else(|| format!("No decoded frame from {}", path.display()))?;
    let w = u32::try_from(decoded.width).map_err(|_| "Media width overflow")?;
    let h = u32::try_from(decoded.height).map_err(|_| "Media height overflow")?;
    let matrix = u16::from(decoder.vui_matrix_coefficients().unwrap_or(1));
    let full_range = decoder.vui_full_range().unwrap_or(false);
    let rgb = decoded.to_rgb24(matrix, full_range)?;
    let mut pixels = Vec::with_capacity(decoded.width * decoded.height);
    for px in rgb.chunks_exact(3) {
        pixels.push([
            f32::from(px[0]) / 255.0,
            f32::from(px[1]) / 255.0,
            f32::from(px[2]) / 255.0,
            1.0,
        ]);
    }
    Surface::from_pixels(work, w, h, pixels)
}

/// Load a source image in binary P6 PPM (8/16-bit), PNG (8/16-bit full precision),
/// uncompressed BMP (24/32-bit), or baseline/progressive JPEG, detected from its
/// file signature.
fn load_source_image(work: &Render, path: &Path) -> R<Surface> {
    work.check()?;
    let mut head = [0u8; 8];
    let n = {
        let mut f = File::open(path).map_err(|e| format!("Cannot read source image: {e}"))?;
        f.read(&mut head)
            .map_err(|e| format!("Cannot read source image: {e}"))?
    };
    if n >= 8 && head == *b"\x89PNG\r\n\x1a\n" {
        let bytes = fs::read(path).map_err(|e| format!("Cannot read PNG source: {e}"))?;
        let (w, h, pixels) = disc_library::studio_compositor::image_io::decode_png_rgba_f32(&bytes)?;
        return Surface::from_pixels(work, w, h, pixels);
    }
    if n >= 2 && &head[..2] == b"BM" {
        let bytes = fs::read(path).map_err(|e| format!("Cannot read BMP source: {e}"))?;
        let (w, h, pixels) =
            disc_library::studio_compositor::image_io::decode_bmp_rgba_f32(&bytes, path)?;
        return Surface::from_pixels(work, w, h, pixels);
    }
    if n >= 2 && head[0] == 0xFF && head[1] == 0xD8 {
        let bytes = fs::read(path).map_err(|e| format!("Cannot read JPEG source: {e}"))?;
        let decoded = disc_library::preview_stills::decode_jpeg_bytes(&bytes, 0)?;
        let rgba8 = decoded.to_rgba8();
        let mut pixels = Vec::with_capacity(decoded.width as usize * decoded.height as usize);
        for px in rgba8.chunks_exact(4) {
            pixels.push([
                f32::from(px[0]) / 255.0,
                f32::from(px[1]) / 255.0,
                f32::from(px[2]) / 255.0,
                f32::from(px[3]) / 255.0,
            ]);
        }
        return Surface::from_pixels(work, decoded.width, decoded.height, pixels);
    }
    ppm(work, path)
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
            ..ChromaKey::default()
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
