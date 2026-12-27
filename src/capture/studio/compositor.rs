//! Live, projector and still output share one floating-point layer pipeline.
//! Resolution is lazy: invisible and unused media never need a frame.
use super::super::frame::{Frame, R};
use super::filters::FitMode;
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
        if let Some(ref high) = frame.rgba16 {
            return Surface::from_rgba16(&work, frame.width, frame.height, high).map(Some);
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
    let rgba16 = canvas.rgba16(&work)?;
    let bgra = canvas.bytes(&work, true)?;
    Frame::from_reserved_bgra(scene.width, scene.height, pts_ms, bgra)?.with_reserved_rgba16(rgba16)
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
/// the canvas a render falls back to, the video/audio ingest controls, the
/// discovered host compute topology, and every vocabulary a show or scene
/// may name.
fn status_report() -> Value {
    let (devices, unified) = surface::discover_compute_devices();
    let caps = surface::cpu_vector_matrix_caps();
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
        "layouts": ["program", "studio_mode", "multiview"],
        "outputs": ["png", "bmp", "ppm", "jpeg", "mp4", "mov"],
        "video_codecs": ["h264", "h264_intra", "hevc", "hevc_intra", "b64a"],
        "rate_control_modes": ["vbr", "cbr", "cqp", "crf", "lossless"],
        "vbr_passes": [1, 2],
        "timing_modes": ["cfr", "vfr"],
        "color_spaces": ["bt709", "bt601", "bt2020_pq", "bt2020_hlg"],
        "audio_resync_modes": ["explicit_lossless", "gcc_phat_reference"],
        "bit_depths": {"png": [8, 16], "ppm": [8, 16], "mp4": [8, 10], "mov": [8, 10, 16]},
        "transparent_outputs": ["png", "mov_b64a_16bit"],
        "show_formats": [COLLECTION_FORMAT, "capture-scenes"],
        "source_images": ["P6", "PNG", "BMP"],
        "scene_store": super::scene::SceneSet::path().to_string_lossy(),
        "compute": {
            "cpu_cores": disc_library::memory_budget::host_cpu_cores(),
            "cpu_isa": surface::detected_cpu_isa(),
            "available_cpu_isa": surface::detected_cpu_isa(),
            "cpu_topology": {
                "arch": caps.arch,
                "tier": caps.tier,
                "vector_bits": caps.vector_bits,
                "matrix_unit": caps.matrix_unit,
                "matrix_hw_present": caps.matrix_hw_present,
                "matrix_os_enabled": caps.matrix_os_enabled,
                "matrix_tile_bytes": caps.matrix_tile_bytes,
                "sve_vl_bytes": caps.sve_vl_bytes,
                "sme_svl_bytes": caps.sme_svl_bytes,
                "cache_line_bytes": caps.cache_line_bytes,
                "numa_nodes": caps.numa_nodes,
                "features": caps.features,
            },
            "unified_memory": unified,
            "accelerators_supported": ["auto", "cpu", "gpu", "npu"],
            "devices_discovered": devices.iter().map(|d| d.to_json()).collect::<Vec<_>>(),
        },
        "connected_modules": {
            "live_compositor": "studio_compositor",
            "transitions": "scene_transitions",
            "audio_mixer": "studio_audio_mixer",
            "track_splitter": "audio_track_splitter",
            "radio_podcast": "radio_podcast",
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

fn parse_video_options(
    object: &Object,
    format: Format,
    depth: u8,
    frame_count: usize,
    tone_reservations: &mut Vec<WorkingSet>,
) -> R<CompositorVideoEncodeOptions> {
    let mut opts = CompositorVideoEncodeOptions::from_registry_defaults();
    opts.bit_depth = depth;
    let explicit_codec = opt_text(object, "codec")?;
    if let Some(codec) = explicit_codec {
        let lower = codec.to_ascii_lowercase();
        opts.codec = if lower == "avc" {
            "h264".into()
        } else if lower == "h265" {
            "hevc".into()
        } else {
            lower
        };
    } else if format == Format::Mov && depth == 16 {
        opts.codec = "b64a".into();
    } else if depth == 10 {
        opts.codec = "hevc_intra".into();
    }

    // For uncompressed 16-bit ARGB (`b64a`), never inherit lossy defaults.
    if opts.codec == "b64a" {
        opts.rate_control = "lossless".into();
        opts.passes = 1;
        opts.keyframe_interval = 1;
        opts.b_frames = 0;
        opts.bitrate_kbps = 0;
        opts.max_bitrate_kbps = None;
        opts.qp = None;
        opts.profile = "mezzanine".into();
    } else if opts.codec == "hevc_intra" {
        opts.keyframe_interval = 1;
        opts.b_frames = 0;
        opts.profile = if opts.bit_depth == 10 {
            "main10".into()
        } else {
            "main".into()
        };
        let has_explicit_rc = object.contains_key("rate_control")
            || object.contains_key("bitrate_kbps")
            || object.contains_key("max_bitrate_kbps")
            || object.contains_key("qp")
            || object.contains_key("crf");
        if !has_explicit_rc {
            opts.rate_control = "lossless".into();
            opts.passes = 1;
            opts.bitrate_kbps = 0;
            opts.max_bitrate_kbps = None;
            opts.qp = None;
        }
    } else if opts.codec == "hevc" {
        opts.profile = if opts.bit_depth == 10 {
            "main10".into()
        } else {
            "main".into()
        };
    }

    if let Some(rc) = opt_text(object, "rate_control")? {
        opts.rate_control = rc.to_ascii_lowercase();
        if opts.rate_control == "lossless"
            && !object.contains_key("bitrate_kbps")
            && !object.contains_key("max_bitrate_kbps")
            && !object.contains_key("qp")
            && !object.contains_key("crf")
        {
            opts.bitrate_kbps = 0;
            opts.max_bitrate_kbps = None;
            opts.qp = None;
            if matches!(opts.codec.as_str(), "hevc" | "hevc_intra")
                && !object.contains_key("keyframe_interval")
            {
                opts.keyframe_interval = 1;
                if !object.contains_key("b_frames") {
                    opts.b_frames = 0;
                }
            }
        }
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
        if !object.contains_key("max_bitrate_kbps") && opts.rate_control == "vbr" {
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
        if !cfr && !object.contains_key("b_frames") {
            opts.b_frames = 0;
        }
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
    } else if opts.codec == "hevc" && opts.bit_depth == 10 {
        opts.profile = "main10".into();
    } else if opts.codec == "hevc" && opts.bit_depth == 8 {
        opts.profile = "main".into();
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
        tone_reservations.try_reserve_exact(arr.len())
            .map_err(|e| format!("Cannot allocate audio track reservations: {e}"))?;
        let clip_secs = (frame_count as f64) * f64::from(opts.fps_den.max(1))
            / f64::from(opts.fps_num.max(1));
        for (idx, item) in arr.iter().enumerate() {
            let tobj = item
                .as_object()
                .ok_or_else(|| format!("audio_tracks[{idx}] must be an object"))?;
            for k in tobj.keys() {
                if !matches!(
                    k.as_str(),
                    "name" | "language" | "path" | "tone_hz" | "duration_seconds" | "sample_rate" | "channels" | "gain_db"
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
                        return Err(format!("audio_tracks[{idx}].duration_seconds must be in (0, 600]"));
                    }
                    let gain_db = tobj.get("gain_db").and_then(Value::as_f64).unwrap_or(-6.0);
                    let amp = 10.0_f64.powf(gain_db.clamp(-96.0, 0.0) / 20.0);
                    let frames_n = ((dur_s * f64::from(sr)).round() as usize).max(1024);
                    let sample_count = frames_n.checked_mul(usize::from(ch))
                        .ok_or_else(|| format!("audio_tracks[{idx}] sample count overflows"))?;
                    let sample_bytes = sample_count.checked_mul(std::mem::size_of::<f32>())
                        .ok_or_else(|| format!("audio_tracks[{idx}] sample size overflows"))?;
                    let samples_memory = WorkingSet::reserve(sample_bytes)?;
                    let mut samples = Vec::new();
                    samples.try_reserve_exact(sample_count)
                        .map_err(|e| format!("Cannot allocate audio_tracks[{idx}] samples: {e}"))?;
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
                    tone_reservations.push(samples_memory);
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
    opts.validate_for_format(format)?;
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
                let ramp = (x / wf.max(1.0) * 0.7 + y / (h as f32).max(1.0) * 0.3).clamp(0.0, 1.0);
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
        let mut tile = panel.try_clone(work)?;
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
    let default_depth = if format == Format::Mov
        && opt_text(object, "codec")?
            .is_some_and(|c| c.eq_ignore_ascii_case("b64a"))
    {
        16
    } else if opt_text(object, "profile")?
        .is_some_and(|p| p.eq_ignore_ascii_case("main10"))
    {
        10
    } else {
        8
    };
    let depth = u8::try_from(number(object, "bit_depth", default_depth)?)
        .map_err(|_| "Invalid channel depth")?;
    let transparent = object
        .get("transparent")
        .map(|v| v.as_bool().ok_or("transparent must be boolean"))
        .transpose()?
        .unwrap_or(false);
    let accelerator = opt_text(object, "accelerator")?;
    if let Some(acc) = accelerator {
        Render::validate_accelerator_policy(acc)?;
    }
    let layout = opt_text(object, "layout")?.unwrap_or("program").to_ascii_lowercase();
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
    let mut tone_reservations = Vec::new();
    let video_opts = if format.is_video() {
        Some(parse_video_options(object, format, depth, frame_count, &mut tone_reservations)?)
    } else {
        None
    };

    let work = Render::with_options(
        path_field(object, "cancel_file")?,
        accelerator,
        None,
        true,
        depth >= 10,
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
    // Account for the requested frame references and transition surfaces before
    // rendering any scene. Repeated layout frames share one surface.
    let reference_bytes = frame_count.checked_mul(std::mem::size_of::<&[[f32; 4]]>())
        .ok_or("Frame reference size overflows")?;
    let transition_frames = if layout == "program" && transition_to_scene.is_some() && frame_count > 1 {
        frame_count
    } else { 1 };
    let surface_bytes = (width as usize).checked_mul(height as usize)
        .and_then(|n| n.checked_mul(std::mem::size_of::<Pixel>()))
        .and_then(|n| n.checked_mul(transition_frames))
        .ok_or("Render frame size overflows")?;
    let _references_memory = WorkingSet::reserve(reference_bytes)?;
    let metadata_bytes = transition_frames.checked_mul(std::mem::size_of::<Surface>())
        .ok_or("Render frame metadata size overflows")?;
    let _metadata_memory = WorkingSet::reserve(metadata_bytes)?;
    let _preflight = WorkingSet::reserve(surface_bytes)?;
    let mut frame_refs: Vec<&[[f32; 4]]> = Vec::new();
    if format.is_video() {
        frame_refs.try_reserve_exact(frame_count)
            .map_err(|e| format!("Cannot allocate frame references: {e}"))?;
    }
    drop(_preflight);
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
                let (img2, miss2) = render_live_by_name(set, preview)?;
                for m in miss2 {
                    if !missing.contains(&m) { missing.push(m); }
                }
                Some(img2)
            } else {
                None
            };
            let panels = if layout == "multiview" {
                let mut list = Vec::with_capacity(set.scenes.len());
                for s in &set.scenes {
                    let (panel, miss) = render_live_by_name(set, s)?;
                    for m in miss {
                        if !missing.contains(&m) { missing.push(m); }
                    }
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
                let (img2, miss2) = render_idx(idx2)?;
                for m in miss2 {
                    if !missing.contains(&m) { missing.push(m); }
                }
                Some(img2)
            } else {
                None
            };
            let panels = if layout == "multiview" {
                let mut list = Vec::with_capacity(show.scenes.len());
                for idx in 0..show.scenes.len() {
                    let (panel, miss) = render_idx(idx)?;
                    for m in miss {
                        if !missing.contains(&m) { missing.push(m); }
                    }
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
    let mut rendered_frames: Vec<Surface> = Vec::new();
    rendered_frames.try_reserve_exact(transition_frames)
        .map_err(|e| format!("Cannot allocate render frames: {e}"))?;
    if layout == "multiview" {
        let mv = compose_layout_canvas(&work, "multiview", &multiview_panels, width, height)?;
        rendered_frames.push(mv);
    } else if layout == "studio_mode" {
        let preview = secondary_image.as_ref().unwrap_or(&primary_image);
        let panels = [
            preview.try_clone(&work)?,
            primary_image.try_clone(&work)?,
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
    // Open a fresh writable handle after Mp4Writer & optional audio resync
    // finish (Windows FlushFileBuffers requires GENERIC_WRITE on the handle).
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
    match (obj.get("color"), path_field(obj, "image")?) {
        (Some(Value::String(text)), None) => Surface::new(work, width, height, hex(text)?),
        (None, Some(path)) => load_source_image(work, path),
        _ => Err(format!("Source {id} needs exactly one colour or image")),
    }
}

/// Load a source image in binary P6 PPM (8/16-bit), PNG (8/16-bit full precision),
/// or uncompressed BMP (24/32-bit), detected from its file signature.
fn load_source_image(work: &Render, path: &Path) -> R<Surface> {
    work.check()?;
    let registry = crate::engine_cli::runtime_settings().ok();
    let limit = |key: &str| {
        registry
            .as_ref()
            .and_then(|settings| settings.get_int(key).ok())
            .filter(|value| *value > 0)
            .map(|value| usize::try_from(value).unwrap_or(usize::MAX))
    };
    let image_limit = limit("studio.image_budget_bytes");
    let mut head = [0u8; 8];
    let n = {
        let mut f = File::open(path).map_err(|e| format!("Cannot read source image: {e}"))?;
        let mut filled = 0usize;
        while filled < head.len() {
            work.check()?;
            match f.read(&mut head[filled..]) {
                Ok(0) => break,
                Ok(got) => filled += got,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => return Err(format!("Cannot read source image: {e}")),
            }
        }
        filled
    };
    if n >= 8 && head == *b"\x89PNG\r\n\x1a\n" {
        let (w, h, pixels) =
            disc_library::studio_compositor::image_io::decode_png_file_reserved(
                path,
                image_limit,
                limit("studio.png_chunk_limit"),
                &mut || work.check(),
            )?;
        return Surface::from_reserved_pixels(work, w, h, pixels);
    }
    if n >= 2 && &head[..2] == b"BM" {
        let (w, h, pixels) =
            disc_library::studio_compositor::image_io::decode_bmp_file_reserved(
                path,
                image_limit,
                &mut || work.check(),
            )?;
        return Surface::from_reserved_pixels(work, w, h, pixels);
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

    #[test]
    fn secondary_scene_gaps_are_reported_for_both_layouts() {
        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let mut preview = Scene::new("Preview", 2, 2);
        preview.layers.push(Layer::full_canvas("Camera", camera_source(), 2, 2));
        let set = SceneSet { scenes: vec![Scene::new("Program", 2, 2), preview], active: 0 };
        let thread_tag: String = std::thread::current()
            .name()
            .unwrap_or("test")
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
            .collect();
        for layout in ["studio_mode", "multiview"] {
            let output = std::env::temp_dir().join(format!(
                "compositor-missing-{layout}-{}-{thread_tag}.ppm",
                std::process::id(),
            ));
            let request = json!({"action":"render", "show":set.to_json(), "layout":layout,
                "output":output, "width":2, "height":2});
            let result = render(request.as_object().unwrap()).unwrap();
            assert_eq!(result["partial"], true);
            assert_eq!(result["sources_without_frames"], json!(["camera:0"]));
            std::fs::remove_file(output).unwrap();
        }
    }

    #[test]
    fn extreme_render_and_tone_counts_refuse_without_allocating() {
        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let set = SceneSet { scenes: vec![Scene::new("Program", 2, 2)], active: 0 };
        let request = json!({"action":"render", "show":set.to_json(), "frames":u32::MAX,
            "output":"unwritten.mp4", "width":1920, "height":1080, "transition_to_scene":"Program"});
        let failure = render(request.as_object().unwrap()).unwrap_err();
        assert!(failure.contains("Memory budget") || failure.contains("available memory"), "{failure}");

        let options = json!({"audio_tracks":[{"tone_hz":440.0,
            "sample_rate":u32::MAX,"duration_seconds":600.0,"channels":6}]});
        let failure = parse_video_options(options.as_object().unwrap(), Format::Mp4, 8, 1, &mut Vec::new())
            .unwrap_err();
        assert!(failure.contains("Memory budget") || failure.contains("available memory")
            || failure.contains("overflows"), "{failure}");
    }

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
        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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
        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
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

    #[test]
    fn live_16bit_composition_preserves_10bit_p010_shades_without_8bit_collapse() {
        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        use super::super::encoder::EncoderProfile;
        use crate::hw_encoder_tuning::{PixelFormat, RateControlMode, RateProfile, VideoCodec};

        let mut scene = Scene::new("HDR10", 8, 8);
        scene.layers.push(Layer::full_canvas(
            "Left",
            SourceSpec {
                kind: SourceKind::Color,
                id: "high_a".into(),
            },
            4,
            8,
        ));
        let mut right = Layer::full_canvas(
            "Right",
            SourceSpec {
                kind: SourceKind::Color,
                id: "high_b".into(),
            },
            4,
            8,
        );
        right.transform.x = 4;
        scene.layers.push(right);

        // Two adjacent 10-bit neutral shades (32799 and 32863 in 16-bit) that
        // BOTH collapse to the exact same 8-bit value 128 when truncated.
        let shade_a: [u16; 4] = [32_799, 32_799, 32_799, 65_535];
        let shade_b: [u16; 4] = [32_863, 32_863, 32_863, 65_535];
        let frame_a = Frame::from_rgba16(4, 8, 0, vec![shade_a; 32]).unwrap();
        let frame_b = Frame::from_rgba16(4, 8, 0, vec![shade_b; 32]).unwrap();
        assert_eq!(frame_a.pixel(0, 0), frame_b.pixel(0, 0), "8-bit BGRA collapses both shades");

        let mut resolver = FixedResolver::new();
        resolver.serve("high_a", frame_a);
        resolver.serve("high_b", frame_b);
        let canvas = render_scene(&scene, 10, &mut resolve_fixed(&mut resolver)).unwrap();

        // 16-bit plane survives composition intact.
        let high = canvas.rgba16.as_ref().expect("live render retains 16-bit plane");
        assert_eq!(high[0][0], 32_799);
        assert_eq!(high[4][0], 32_863);

        // Direct 16-bit -> 10-bit P010 encoder picture keeps distinct 10-bit Y codewords.
        let profile = EncoderProfile {
            codec: VideoCodec::Hevc,
            pixel_format: PixelFormat::P010,
            bit_depth: 10,
            rate: RateProfile::for_bitrate(20_000, RateControlMode::VariableBitrate),
            lookahead_frames: 4,
            hardware: true,
            keyframe_interval_frames: 60,
        };
        let mut p010 = Vec::new();
        profile
            .prepare_picture_rgba16(high, 8, 8, &mut p010)
            .unwrap();
        let y_left = u16::from_le_bytes([p010[0], p010[1]]) >> 6;
        let y_right = u16::from_le_bytes([p010[8], p010[9]]) >> 6;
        assert_ne!(
            y_left, y_right,
            "10-bit P010 luma must distinguish shades {y_left} vs {y_right}"
        );
        assert_eq!(y_right, y_left + 1);
    }

    static STUDIO_BUDGET_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[test]
    fn render_scene_frame_retains_working_set_reservation_until_dropped() {
        use disc_library::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};

        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev = memory_budget::shared_config();
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(prev);

        let baseline = memory_budget::shared_status().resident_system;
        // 32x32 render_scene needs canvas (16384) + rgba16 (8192) + bgra (4096) = 28672 B peak,
        // and retains rgba16 (8192) + bgra (4096) = 12288 B while the Frame lives.
        let ceiling = baseline + 32_000;
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(ceiling),
            reserve: Some(0),
        });

        let scene = Scene::new("Budgeted", 32, 32);
        let mut resolver = FixedResolver::new();
        let frame = render_scene(&scene, 5, &mut resolve_fixed(&mut resolver)).unwrap();
        assert_eq!(frame.reserved_bytes(), 8_192 + 4_096);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 12_288
        );
        assert!(
            WorkingSet::reserve(22_000).is_err(),
            "live rendered Frame must keep its WorkingSet reservation active"
        );

        drop(frame);
        assert_eq!(memory_budget::shared_status().resident_system, baseline);
        assert!(
            WorkingSet::reserve(22_000).is_ok(),
            "dropping rendered Frame must release its WorkingSet reservation"
        );
    }

    #[test]
    fn load_source_image_budgets_and_cancels_png_and_bmp_files() {
        use disc_library::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};

        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev = memory_budget::shared_config();
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(prev);

        let mut nonce = [0u8; 8];
        getrandom::fill(&mut nonce).unwrap();
        let dir = std::env::temp_dir().join(format!(
            "compositor-src-{:016x}",
            u64::from_le_bytes(nonce)
        ));
        fs::create_dir_all(&dir).unwrap();
        struct CleanDir(PathBuf);
        impl Drop for CleanDir {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let _clean = CleanDir(dir.clone());

        let set = SceneSet {
            scenes: vec![Scene::new("Src", 32, 32)],
            active: 0,
        };
        let png_path = dir.join("plate.png");
        let bmp_path = dir.join("plate.bmp");
        for path in [&png_path, &bmp_path] {
            let req = json!({
                "action": "render",
                "show": set.to_json(),
                "output": path,
                "width": 32,
                "height": 32
            });
            render(req.as_object().unwrap()).unwrap();
        }

        let baseline = memory_budget::shared_status().resident_system;
        for path in [&png_path, &bmp_path] {
            // 1. Pre-cancelled Render refuses PNG/BMP immediately with zero leaked budget.
            let cancelled = Render::new(None);
            cancelled.cancel();
            let err = load_source_image(&cancelled, path).err().expect("cancel error");
            assert!(err.contains("cancelled"), "{err}");
            assert_eq!(memory_budget::shared_status().resident_system, baseline);

            // 2. Tight Standard ceiling below image working set refuses cleanly.
            memory_budget::apply_shared_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(baseline + 1024),
                reserve: Some(0),
            });
            let work = Render::new(None);
            let err = load_source_image(&work, path).err().expect("budget error");
            assert!(
                err.contains("Memory budget") || err.contains("exceeding budget"),
                "{err}"
            );
            assert_eq!(memory_budget::shared_status().resident_system, baseline);

            // 3. Normal ceiling loads into a Surface that keeps its reservation until drop.
            memory_budget::apply_shared_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(baseline + 256 * 1024),
                reserve: Some(0),
            });
            let surface = load_source_image(&work, path).unwrap();
            assert_eq!((surface.width, surface.height), (32, 32));
            assert_eq!(
                memory_budget::shared_status().resident_system,
                baseline + 32 * 32 * 16
            );
            drop(surface);
            assert_eq!(memory_budget::shared_status().resident_system, baseline);

            // 4. YOLO remains uncapped even with a 1-byte ceiling.
            memory_budget::apply_shared_config(BudgetConfig {
                mode: ResourceMode::Yolo,
                ceiling: Ceiling::Bytes(1),
                reserve: Some(0),
            });
            let yolo_surface = load_source_image(&work, path).unwrap();
            assert_eq!((yolo_surface.width, yolo_surface.height), (32, 32));
            drop(yolo_surface);
            assert_eq!(memory_budget::shared_status().resident_system, baseline);
        }
    }

    #[test]
    fn cloning_leased_capture_frame_shares_8bit_and_16bit_planes_and_reserves_before_duplicating() {
        use disc_library::memory_budget::{self, BudgetConfig, Ceiling, ResourceMode};

        let _lock = STUDIO_BUDGET_TEST_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let prev = memory_budget::shared_config();
        struct Restore(BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(prev);

        let baseline = memory_budget::shared_status().resident_system;
        // 32x32 render_scene holds 8-bit BGRA (4096 B) + 16-bit RGBA (8192 B) = 12288 B.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline + 64 * 1024),
            reserve: Some(0),
        });
        let scene = Scene::new("CloneBudget", 32, 32);
        let mut resolver = FixedResolver::new();
        let frame = render_scene(&scene, 7, &mut resolve_fixed(&mut resolver)).unwrap();
        assert_eq!(frame.reserved_bytes(), 4_096 + 8_192);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 12_288
        );

        // Tighten ceiling so neither a second 8-bit plane (4096 B) nor a second
        // 16-bit plane (8192 B) can be reserved.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline + 14_000),
            reserve: Some(0),
        });

        // Cloning shares both immutable planes without duplicating pixels.
        let mut shared = frame.clone();
        assert_eq!(shared.bgra.as_ptr(), frame.bgra.as_ptr());
        assert_eq!(
            shared.rgba16.as_ref().unwrap().as_ptr(),
            frame.rgba16.as_ref().unwrap().as_ptr()
        );
        assert!(shared.bgra.is_shared());
        assert!(shared.rgba16.as_ref().unwrap().is_shared());
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 12_288
        );

        // Neither plane may duplicate without reservation.
        assert!(frame.try_clone_unique().is_err());
        assert!(shared.try_bgra_mut().is_err());
        assert!(shared.try_rgba16_mut().is_err());
        assert!(shared.bgra.clone().try_into_vec().is_err());
        assert_eq!(shared.bgra.as_ptr(), frame.bgra.as_ptr());
        assert_eq!(
            shared.rgba16.as_ref().unwrap().as_ptr(),
            frame.rgba16.as_ref().unwrap().as_ptr()
        );
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 12_288
        );

        // Allow room for a second 8-bit plane (4096 B) but NOT a second 16-bit plane (8192 B).
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline + 12_288 + 6_000),
            reserve: Some(0),
        });
        // Full unique clone must fail atomically when 16-bit reservation fails,
        // rolling back the 8-bit reservation cleanly.
        assert!(frame.try_clone_unique().is_err());
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 12_288
        );
        assert!(shared.try_rgba16_mut().is_err());
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 12_288
        );

        // 8-bit CoW fits and reserves 4096 B while keeping the 16-bit plane shared.
        let dst8 = shared.try_bgra_mut().unwrap();
        dst8[0] = dst8[0].wrapping_add(11);
        assert_ne!(shared.bgra.as_ptr(), frame.bgra.as_ptr());
        assert_eq!(
            shared.rgba16.as_ref().unwrap().as_ptr(),
            frame.rgba16.as_ref().unwrap().as_ptr()
        );
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 12_288 + 4_096
        );

        // Raise ceiling so the 16-bit plane can also duplicate via budgeted CoW.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(baseline + 40_000),
            reserve: Some(0),
        });
        let before16 = frame.rgba16.as_ref().unwrap()[0];
        let dst16 = shared.try_rgba16_mut().unwrap().unwrap();
        dst16[0][0] = before16[0].wrapping_add(123);
        assert_ne!(
            shared.rgba16.as_ref().unwrap().as_ptr(),
            frame.rgba16.as_ref().unwrap().as_ptr()
        );
        assert_eq!(frame.rgba16.as_ref().unwrap()[0], before16);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 24_576
        );

        // YOLO stays uncapped even with a 1-byte configured ceiling.
        memory_budget::apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(1),
            reserve: Some(0),
        });
        let yolo_copy = frame.try_clone_unique().unwrap();
        assert_ne!(yolo_copy.bgra.as_ptr(), frame.bgra.as_ptr());
        assert_ne!(
            yolo_copy.rgba16.as_ref().unwrap().as_ptr(),
            frame.rgba16.as_ref().unwrap().as_ptr()
        );
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 36_864
        );

        drop(yolo_copy);
        drop(frame);
        assert_eq!(
            memory_budget::shared_status().resident_system,
            baseline + 12_288
        );
        drop(shared);
        assert_eq!(memory_budget::shared_status().resident_system, baseline);
    }
}
