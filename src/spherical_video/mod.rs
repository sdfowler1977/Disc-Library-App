//! Spherical video: the operation that imports, views, levels, reframes and
//! exports pictures laid out on the sphere.
//!
//! The source picture is read as the spherical layout it carries - its own
//! playback metadata when the file has any, the settings otherwise - and the
//! rendered picture is written back out in the layout the settings name. A
//! flat picture is rendered through a view that can hold still or run
//! between keyframes; a spherical picture keeps its projection and carries
//! the horizon correction the measurement found. Titles and pictures are
//! laid at a point of the sphere, and the playback metadata rides with the
//! file.

use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

pub mod horizon;
pub mod image_io;
pub mod metadata;
pub mod overlay;
pub mod projection;

use crate::audio_mastering::Soundtrack;
use crate::footage::Clip;
use crate::media_pipeline::compute;
use crate::media_pipeline::types::MediaTags;

use projection::{EyeRect, Projection, StereoLayout, View};

/// The number a field holds: a number, a number written in a string, or a
/// flag. A field that is not there carries the default.
pub(crate) fn number(container: &Value, key: &str, default: f64) -> Result<f64, String> {
    let value = container.get(key).unwrap_or(&Value::Null);
    if value.is_null() {
        return Ok(default);
    }
    let parsed = if let Some(number) = value.as_f64() {
        number
    } else if let Some(text) = value.as_str() {
        text.trim()
            .parse::<f64>()
            .map_err(|_| format!("The field {key} does not hold a number"))?
    } else if let Some(flag) = value.as_bool() {
        if flag {
            1.0
        } else {
            0.0
        }
    } else {
        return Err(format!("The field {key} does not hold a number"));
    };
    if !parsed.is_finite() {
        return Err(format!("The field {key} holds a number that is not finite"));
    }
    Ok(parsed)
}

/// The flag a field carries, from a flag, a written flag or a number.
pub(crate) fn boolean(container: &Value, key: &str, default: bool) -> Result<bool, String> {
    match container.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" => Ok(false),
            other => Err(format!("The field {key} does not hold a flag ({other})")),
        },
        Some(Value::Number(value)) => Ok(value.as_f64().map(|v| v != 0.0).unwrap_or(default)),
        Some(other) => Err(format!("The field {key} does not hold a flag ({other})")),
    }
}

/// The text a field carries, empty when the field is not there.
pub(crate) fn text(container: &Value, key: &str) -> String {
    match container.get(key) {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    }
}

/// The whole number a field carries, zero for a field that is not there.
pub(crate) fn unsigned(container: &Value, key: &str, default: u64) -> Result<u64, String> {
    let value = container.get(key).unwrap_or(&Value::Null);
    if value.is_null() {
        return Ok(default);
    }
    let parsed = if let Some(whole) = value.as_u64() {
        whole
    } else if let Some(number) = value.as_f64() {
        if number < 0.0 || number.fract() != 0.0 {
            return Err(format!("The field {key} does not hold a whole number"));
        }
        number as u64
    } else if let Some(text) = value.as_str() {
        text.trim()
            .parse::<u64>()
            .map_err(|_| format!("The field {key} does not hold a whole number"))?
    } else {
        return Err(format!("The field {key} does not hold a whole number"));
    };
    Ok(parsed)
}

/// The settings one operation run carries, without the paths and the action
/// that belong to a single invocation.
pub(crate) struct Settings {
    projection: Projection,
    stereo: StereoLayout,
    stereo_half_size: bool,
    swapped_eyes: bool,
    view_yaw: f64,
    view_pitch: f64,
    view_roll: f64,
    view_fov: f64,
    start_seconds: f64,
    duration_seconds: f64,
    width: u64,
    height: u64,
    fps: f64,
    bitrate_kbps: u64,
    workers: u64,
    horizon_strength: f64,
    horizon_smoothing: f64,
    horizon_max_roll: f64,
    overlay_text: String,
    overlay_color: String,
    overlay_yaw: f64,
    overlay_pitch: f64,
    overlay_scale: f64,
    overlay_opacity: f64,
    overlay_image: String,
    view_keyframes: Vec<projection::ViewKeyframe>,
    write_metadata: bool,
}

/// The fields that may be persisted as saved defaults. The source, the
/// output and the action belong to one invocation and are refused here.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "projection",
    "stereo",
    "stereo_half_size",
    "swapped_eyes",
    "view_yaw",
    "view_pitch",
    "view_roll",
    "view_fov",
    "start_seconds",
    "duration_seconds",
    "width",
    "height",
    "fps",
    "bitrate_kbps",
    "workers",
    "horizon_strength",
    "horizon_smoothing",
    "horizon_max_roll",
    "keyframe_interpolation",
    "bezier_x1",
    "bezier_y1",
    "bezier_x2",
    "bezier_y2",
    "overlay_text",
    "overlay_color",
    "overlay_yaw",
    "overlay_pitch",
    "overlay_scale",
    "overlay_opacity",
    "overlay_image",
    "view_keyframes",
    "write_metadata",
];

/// The action a field names, when it names nothing at all it previews.
fn read_action(container: &Value) -> Result<String, String> {
    let action = text(container, "action");
    if action.trim().is_empty() {
        return Ok("preview".to_string());
    }
    match action.trim() {
        "inspect" | "preview" | "still" | "stabilize" | "reframe" | "convert" => {
            Ok(action.trim().to_string())
        }
        other => Err(format!(
            "spherical_video: unknown action {other:?}; expected inspect, preview, still, stabilize, reframe or convert"
        )),
    }
}

/// Read one field of a projection name, taking the built-in layout when the
/// field carries nothing.
fn read_projection(container: &Value, key: &str) -> Result<Projection, String> {
    let name = text(container, key);
    if name.trim().is_empty() {
        return Ok(Projection::Equirectangular);
    }
    Projection::parse(&name).map_err(|error| format!("spherical_video: {error}"))
}

/// Read one field of a stereo layout name, taking the single eye when the
/// field carries nothing.
fn read_stereo(container: &Value, key: &str) -> Result<StereoLayout, String> {
    let name = text(container, key);
    if name.trim().is_empty() {
        return Ok(StereoLayout::Monoscopic);
    }
    StereoLayout::parse(&name).map_err(|error| format!("spherical_video: {error}"))
}

/// Check that a size field names no size or a picture the codec carries.
fn check_size(key: &str, value: u64) -> Result<(), String> {
    if value == 0 {
        return Ok(());
    }
    if value < 16 || value > 8192 || value % 2 != 0 {
        return Err(format!(
            "spherical_video: {key} must be zero or an even size between 16 and 8192, got {value}"
        ));
    }
    Ok(())
}

/// Read the view keyframes, each one carrying the moment it sits at, the
/// view it holds and the shape of the run that leaves it.
fn read_keyframes(
    container: &Value,
    interpolation: &str,
    fallback: &View,
) -> Result<Vec<projection::ViewKeyframe>, String> {
    let entries = match container.get("view_keyframes") {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(entries)) => entries.clone(),
        Some(other) => return Err(format!("spherical_video: view_keyframes is not a list ({other})")),
    };
    let mut keyframes = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        if !entry.is_object() {
            return Err(format!(
                "spherical_video: view keyframe {index} is not an object"
            ));
        }
        let millis = number(entry, "millis", 0.0)?;
        if millis < 0.0 {
            return Err(format!(
                "spherical_video: view keyframe {index} sits at a negative moment"
            ));
        }
        let easing_name = text(entry, "easing");
        let easing_name = if easing_name.trim().is_empty() {
            interpolation.to_string()
        } else {
            easing_name
        };
        let mut key_value = entry.clone();
        if easing_name.trim().eq_ignore_ascii_case("bezier") {
            for name in ["bezier_x1", "bezier_y1", "bezier_x2", "bezier_y2"] {
                if key_value.get(name).map(|v| v.is_null()).unwrap_or(true) {
                    if let Some(value) = container.get(name) {
                        if !value.is_null() {
                            key_value[name] = value.clone();
                        }
                    }
                }
            }
        }
        let easing = projection::parse_easing(&easing_name, &key_value)
            .map_err(|error| format!("spherical_video: view keyframe {index}: {error}"))?;
        let yaw = number(entry, "yaw", fallback.yaw)?;
        let pitch = number(entry, "pitch", fallback.pitch)?;
        let roll = number(entry, "roll", fallback.roll)?;
        let fov = number(entry, "fov", fallback.fov)?;
        if !(0.0..180.0).contains(&fov) {
            return Err(format!(
                "spherical_video: view keyframe {index} carries a field of view of {fov}, which must sit between 0 and 180 degrees"
            ));
        }
        keyframes.push(projection::ViewKeyframe {
            millis,
            view: View {
                yaw,
                pitch,
                roll,
                fov,
            },
            easing,
        });
    }
    Ok(keyframes)
}

/// Read every setting, validating each one. The paths and the action are
/// read by the callers that need them.
fn read_settings(container: &Value) -> Result<Settings, String> {
    let projection = read_projection(container, "projection")?;
    let stereo = read_stereo(container, "stereo")?;
    let stereo_half_size = boolean(container, "stereo_half_size", false)?;
    let swapped_eyes = boolean(container, "swapped_eyes", false)?;
    let view_yaw = number(container, "view_yaw", 0.0)?;
    let view_pitch = number(container, "view_pitch", 0.0)?;
    let view_roll = number(container, "view_roll", 0.0)?;
    let view_fov = number(container, "view_fov", 90.0)?;
    if !(0.0..180.0).contains(&view_fov) {
        return Err(format!(
            "spherical_video: view_fov must sit between 0 and 180 degrees, got {view_fov}"
        ));
    }
    let start_seconds = number(container, "start_seconds", 0.0)?;
    if start_seconds < 0.0 {
        return Err("spherical_video: start_seconds must not be negative".into());
    }
    let duration_seconds = number(container, "duration_seconds", 0.0)?;
    if duration_seconds < 0.0 {
        return Err("spherical_video: duration_seconds must not be negative".into());
    }
    let width = unsigned(container, "width", 0)?;
    check_size("width", width)?;
    let height = unsigned(container, "height", 0)?;
    check_size("height", height)?;
    let fps = number(container, "fps", 0.0)?;
    if fps < 0.0 {
        return Err("spherical_video: fps must not be negative".into());
    }
    let bitrate_kbps = unsigned(container, "bitrate_kbps", 0)?;
    let workers = unsigned(container, "workers", 0)?;
    let horizon_strength = number(container, "horizon_strength", 1.0)?;
    if horizon_strength < 0.0 {
        return Err("spherical_video: horizon_strength must not be negative".into());
    }
    let horizon_smoothing = number(container, "horizon_smoothing", 0.9)?;
    if !(0.0..=1.0).contains(&horizon_smoothing) {
        return Err(format!(
            "spherical_video: horizon_smoothing must sit between 0 and 1, got {horizon_smoothing}"
        ));
    }
    let horizon_max_roll = number(container, "horizon_max_roll", 30.0)?;
    if horizon_max_roll <= 0.0 {
        return Err(format!(
            "spherical_video: horizon_max_roll must sit above zero, got {horizon_max_roll}"
        ));
    }
    let keyframe_interpolation = text(container, "keyframe_interpolation");
    let keyframe_interpolation = if keyframe_interpolation.trim().is_empty() {
        "smooth".to_string()
    } else {
        keyframe_interpolation
    };
    projection::parse_easing(&keyframe_interpolation, container)
        .map_err(|error| format!("spherical_video: {error}"))?;
    for (name, default) in [
        ("bezier_x1", 1.0 / 3.0),
        ("bezier_y1", 1.0 / 3.0),
        ("bezier_x2", 2.0 / 3.0),
        ("bezier_y2", 2.0 / 3.0),
    ] {
        number(container, name, default)?;
    }
    let overlay_text = text(container, "overlay_text");
    let overlay_color = text(container, "overlay_color");
    let overlay_yaw = number(container, "overlay_yaw", 0.0)?;
    let overlay_pitch = number(container, "overlay_pitch", 0.0)?;
    let overlay_scale = number(container, "overlay_scale", 1.0)?;
    if overlay_scale <= 0.0 {
        return Err(format!(
            "spherical_video: overlay_scale must sit above zero, got {overlay_scale}"
        ));
    }
    let overlay_opacity = number(container, "overlay_opacity", 1.0)?;
    if !(0.0..=1.0).contains(&overlay_opacity) {
        return Err(format!(
            "spherical_video: overlay_opacity must sit between 0 and 1, got {overlay_opacity}"
        ));
    }
    let overlay_image = text(container, "overlay_image");
    let write_metadata = boolean(container, "write_metadata", true)?;
    let fallback = View {
        yaw: view_yaw,
        pitch: view_pitch,
        roll: view_roll,
        fov: view_fov,
    };
    let view_keyframes = read_keyframes(container, &keyframe_interpolation, &fallback)?;
    Ok(Settings {
        projection,
        stereo,
        stereo_half_size,
        swapped_eyes,
        view_yaw,
        view_pitch,
        view_roll,
        view_fov,
        start_seconds,
        duration_seconds,
        width,
        height,
        fps,
        bitrate_kbps,
        workers,
        horizon_strength,
        horizon_smoothing,
        horizon_max_roll,
        overlay_text,
        overlay_color,
        overlay_yaw,
        overlay_pitch,
        overlay_scale,
        overlay_opacity,
        overlay_image,
        view_keyframes,
        write_metadata,
    })
}

/// The settings one operation run carries, with the source, the output and
/// the action.
pub struct Options {
    /// The picture the run reads.
    pub source_path: String,
    /// The file the run writes, empty when the run derives it.
    pub output: String,
    /// The action the run takes.
    pub action: String,
    /// Every operational setting.
    pub settings: Settings,
}

/// Read every field of one operation request.
fn parse_options(container: &Value) -> Result<Options, String> {
    // The source may arrive under either name; the engine folds the two
    // together before the request reaches this point, and a direct caller
    // may name it either way.
    let mut source_path = text(container, "source");
    if source_path.trim().is_empty() {
        source_path = text(container, "source_path");
    }
    if source_path.trim().is_empty() {
        return Err("spherical_video: the operation needs a source".into());
    }
    let output = text(container, "output");
    let action = read_action(container)?;
    let settings = read_settings(container)?;
    Ok(Options {
        source_path,
        output,
        action,
        settings,
    })
}

/// Validate the saved defaults of this operation without reading a picture.
pub fn validate_defaults(values: &Map<String, Value>) -> Result<(), String> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "spherical_video: unknown field `{key}` in saved defaults"
            ));
        }
        if value.is_null() {
            return Err(format!(
                "spherical_video: saved default `{key}` cannot be null"
            ));
        }
    }
    read_settings(&Value::Object(values.clone())).map(|_| ())
}

/// Validate one dotted `spherical_video.<field>` setting value with the
/// exact rules [`validate_defaults`] enforces.
pub fn validate_default_field(field: &str, value: Value) -> Result<(), String> {
    let mut single = Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// The pictures of the source the window carries: the frame at the start,
/// the frames of the window at the output rate, and the audio of the window.
struct Window<'a> {
    /// The frames the window holds, at the rate of the source.
    pub frames: Vec<&'a [u8]>,
    /// The times of those frames, in seconds from the start of the source.
    pub times: Vec<f64>,
    /// The sound tracks the window carries, trimmed to it.
    pub audio: Vec<Soundtrack>,
}

/// The frame index the source holds at the given moment.
fn frame_at(clip: &Clip, seconds: f64) -> usize {
    let rate = f64::from(clip.fps.0) / f64::from(clip.fps.1).max(1.0);
    let index = (seconds * rate).round() as i64;
    index.clamp(0, clip.frames.len() as i64 - 1) as usize
}

/// The window of the source the settings name.
fn window<'a>(clip: &'a Clip, settings: &Settings) -> Window<'a> {
    let first = frame_at(clip, settings.start_seconds);
    let output_rate = if settings.fps > 0.0 {
        settings.fps
    } else {
        f64::from(clip.fps.0) / f64::from(clip.fps.1).max(1.0)
    };
    let count = if settings.duration_seconds > 0.0 {
        (settings.duration_seconds * output_rate).round().max(1.0) as usize
    } else {
        clip.frames.len().saturating_sub(first)
    };
    let count = count.min(clip.frames.len().saturating_sub(first));
    let mut frames = Vec::with_capacity(count);
    let mut times = Vec::with_capacity(count);
    for index in 0..count {
        let seconds = settings.start_seconds + index as f64 / output_rate;
        let frame = frame_at(clip, seconds);
        frames.push(clip.frames[frame].as_slice());
        times.push(seconds);
    }
    Window {
        frames,
        times,
        audio: trimmed_audio(clip, settings.start_seconds, settings.duration_seconds),
    }
}

/// The sound tracks of the clip trimmed to the window the settings name.
fn trimmed_audio(clip: &Clip, start: f64, duration: f64) -> Vec<Soundtrack> {
    clip.audio
        .iter()
        .map(|track| {
            let channels = track.channels.max(1);
            let per_channel = track.samples.len() / channels;
            let first = ((start * f64::from(track.sample_rate))
                .round()
                .max(0.0) as usize)
                .min(per_channel);
            let last = if duration > 0.0 {
                ((start + duration) * f64::from(track.sample_rate))
                    .round()
                    .max(first as f64) as usize
            } else {
                per_channel
            }
            .min(per_channel);
            let mut trimmed = Soundtrack::new(
                track.sample_rate,
                track.channels,
                track.samples[first * channels..last * channels].to_vec(),
            );
            trimmed.name = track.name.clone();
            trimmed.language = track.language.clone();
            trimmed
        })
        .collect()
}

/// The eyes one picture carries: the left and the right, cropped out of the
/// packed frame when the picture packs a pair.
fn eyes_of(
    frame: &[u8],
    frame_width: usize,
    layout: StereoLayout,
    half: bool,
    swapped: bool,
) -> (Vec<u8>, usize, usize, Vec<u8>, usize, usize) {
    if !layout.is_stereo() {
        return (
            frame.to_vec(),
            frame_width,
            frame.len() / (frame_width * 3).max(1),
            frame.to_vec(),
            frame_width,
            frame.len() / (frame_width * 3).max(1),
        );
    }
    let height = frame.len() / (frame_width * 3).max(1);
    let first = EyeRect::of(frame_width, height, layout, half, !swapped);
    let second = EyeRect::of(frame_width, height, layout, half, swapped);
    let crop = |rect: EyeRect| -> (Vec<u8>, usize, usize) {
        let mut out = Vec::with_capacity(rect.width * rect.height * 3);
        for row in rect.y..(rect.y + rect.height) {
            let start = (row * frame_width + rect.x) * 3;
            out.extend_from_slice(&frame[start..start + rect.width * 3]);
        }
        (out, rect.width, rect.height)
    };
    let (left, lw, lh) = crop(first);
    let (right, rw, rh) = crop(second);
    (left, lw, lh, right, rw, rh)
}

/// The colour the picture holds at a point of one eye, in normalised
/// coordinates of the eye, mixed across the pixel centres. A full sphere
/// wraps through the seam; a half sphere ends at its edge.
fn sample_eye(
    eye: &[u8],
    eye_width: usize,
    eye_height: usize,
    wrap: bool,
    u: f64,
    v: f64,
) -> [u8; 3] {
    let u = if wrap {
        u.rem_euclid(1.0)
    } else {
        u.clamp(0.0, 1.0)
    };
    let v = v.clamp(0.0, 1.0);
    let span_x = (eye_width.saturating_sub(1)) as f64;
    let span_y = (eye_height.saturating_sub(1)) as f64;
    let sx = u * span_x;
    let sy = v * span_y;
    let x0 = (sx.floor() as usize).min(eye_width.saturating_sub(1));
    let y0 = (sy.floor() as usize).min(eye_height.saturating_sub(1));
    let x1 = if wrap {
        (x0 + 1) % eye_width
    } else {
        (x0 + 1).min(eye_width.saturating_sub(1))
    };
    let y1 = (y0 + 1).min(eye_height.saturating_sub(1));
    let fx = sx - x0 as f64;
    let fy = sy - y0 as f64;
    let pixel = |x: usize, y: usize| -> [f64; 3] {
        let start = (y * eye_width + x) * 3;
        [
            f64::from(eye[start]),
            f64::from(eye[start + 1]),
            f64::from(eye[start + 2]),
        ]
    };
    let top = pixel(x0, y0);
    let top_right = pixel(x1, y0);
    let bottom = pixel(x0, y1);
    let bottom_right = pixel(x1, y1);
    let mut out = [0.0f64; 3];
    for channel in 0..3 {
        let upper = top[channel] + (top_right[channel] - top[channel]) * fx;
        let lower = bottom[channel] + (bottom_right[channel] - bottom[channel]) * fx;
        out[channel] = (upper + (lower - upper) * fy).round().clamp(0.0, 255.0);
    }
    [out[0] as u8, out[1] as u8, out[2] as u8]
}

/// The flat picture the view renders at the given moment: every pixel looks
/// through the view, the horizon correction turns the picture about the
/// forward axis, and the graphic is laid at its point of the sphere.
fn render_flat(
    view: &View,
    eye: &[u8],
    eye_width: usize,
    eye_height: usize,
    source_projection: Projection,
    correction: f64,
    width: usize,
    height: usize,
    graphic: Option<&overlay::Overlay>,
) -> Vec<u8> {
    let wrap = source_projection == Projection::Equirectangular;
    let (forward, _, _) = view.basis();
    let mut out = vec![0u8; width * height * 3];
    for row in 0..height {
        for column in 0..width {
            let mut ray = view.ray(column, row, width, height);
            if correction != 0.0 {
                ray = projection::rotate_about(ray, forward, correction);
            }
            if let Some((u, v)) = source_projection.point_of(ray) {
                let start = (row * width + column) * 3;
                let colour = sample_eye(eye, eye_width, eye_height, wrap, u, v);
                out[start] = colour[0];
                out[start + 1] = colour[1];
                out[start + 2] = colour[2];
            }
        }
    }
    if let Some(graphic) = graphic {
        overlay::composite(&mut out, width, height, *view, graphic);
    }
    out
}

/// The spherical picture the layout carries: every pixel looks at the point
/// of the sphere its position names, the horizon correction turns the sphere
/// about its axis, and the picture is sampled from the eye it carries.
fn render_spherical(
    output_projection: Projection,
    source_projection: Projection,
    eye: &[u8],
    eye_width: usize,
    eye_height: usize,
    correction: f64,
    width: usize,
    height: usize,
) -> Vec<u8> {
    let wrap = source_projection == Projection::Equirectangular;
    let identical = output_projection == source_projection
        && correction == 0.0
        && width == eye_width
        && height == eye_height;
    if identical {
        return eye.to_vec();
    }
    let mut out = vec![0u8; width * height * 3];
    for row in 0..height {
        let v = (row as f64 + 0.5) / height as f64;
        for column in 0..width {
            let u = (column as f64 + 0.5) / width as f64;
            let (yaw, pitch) = output_projection.angle(u, v);
            let mut direction = projection::direction(yaw, pitch);
            if correction != 0.0 {
                direction = projection::rotate_roll(direction, correction);
            }
            if let Some((su, sv)) = source_projection.point_of(direction) {
                let start = (row * width + column) * 3;
                let colour = sample_eye(eye, eye_width, eye_height, wrap, su, sv);
                out[start] = colour[0];
                out[start + 1] = colour[1];
                out[start + 2] = colour[2];
            }
        }
    }
    out
}

/// Put one eye picture into the slot of a packed frame, at the middle of the
/// slot when the eyes sit at half size.
fn blit_eye(
    frame: &mut [u8],
    frame_width: usize,
    eye: &[u8],
    width: usize,
    height: usize,
    rect: EyeRect,
) {
    for row in 0..height {
        let from = row * width * 3;
        let to = ((rect.y + row) * frame_width + rect.x) * 3;
        let end = (to + width * 3).min(frame.len());
        let count = (eye.len().saturating_sub(from)).min(end - to);
        if count > 0 {
            frame[to..to + count].copy_from_slice(&eye[from..from + count]);
        }
    }
}

/// The file the action writes, derived from the source when the run does not
/// name one.
fn output_path(options: &Options, suffix: &str, extension: &str) -> PathBuf {
    if !options.output.trim().is_empty() {
        return PathBuf::from(options.output.trim());
    }
    let source = Path::new(&options.source_path);
    let stem = source
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .unwrap_or_else(|| "spherical".to_string());
    let parent = source.parent().filter(|p| !p.as_os_str().is_empty());
    let name = format!("{stem}{suffix}.{extension}");
    match parent {
        Some(parent) => parent.join(name),
        None => PathBuf::from(name),
    }
}

/// The frame rate a setting names, as the exact rate of the clip.
fn output_fps(settings: &Settings, clip: &Clip) -> (u32, u32) {
    if settings.fps > 0.0 {
        let scaled = (settings.fps * 1000.0).round() as u32;
        (scaled.max(1), 1000)
    } else {
        clip.fps
    }
}

/// The playback metadata the file carries, or the settings when it carries
/// none: the settings name the layout the output takes, and the file names
/// the layout the input has.
fn input_layout(
    clip_meta: Option<metadata::SphericalMeta>,
    settings: &Settings,
) -> (Projection, StereoLayout, bool, bool) {
    match clip_meta {
        Some(meta) => (
            meta.projection,
            meta.stereo,
            meta.stereo_half,
            meta.swapped_eyes,
        ),
        None => (
            settings.projection,
            settings.stereo,
            settings.stereo_half_size,
            settings.swapped_eyes,
        ),
    }
}

/// What the run writes, and the shape each action gives it.
enum Shape {
    /// A single picture, written as a PNG.
    Still,
    /// A flat picture through the view, written as a picture.
    Preview,
    /// A flat picture that runs between keyframes, written as a picture.
    Reframe,
    /// A spherical picture with the horizon measured and corrected.
    Stabilize,
    /// A spherical picture re-encoded with its playback metadata.
    Convert,
}

/// Run one spherical video operation.
///
/// The merged operation input - the built-in defaults, the persisted
/// operation settings and the explicit request fields - arrives already
/// combined; this entry point validates it, runs the requested action and
/// reports what happened. Invalid input is refused with the reason and
/// writes nothing.
pub fn operation(input: &Value) -> Result<Value, String> {
    let options = parse_options(input)?;
    let shape = match options.action.as_str() {
        "inspect" => return inspect(&options),
        "preview" => Shape::Preview,
        "still" => Shape::Still,
        "stabilize" => Shape::Stabilize,
        "reframe" => Shape::Reframe,
        "convert" => Shape::Convert,
        other => {
            return Err(format!(
                "spherical_video: unknown action {other:?}"
            ));
        }
    };
    render(&options, shape)
}

/// Report what the source carries: its geometry, its sound and the playback
/// metadata it holds.
fn inspect(options: &Options) -> Result<Value, String> {
    let source = Path::new(&options.source_path);
    let bytes = std::fs::read(source)
        .map_err(|error| format!("spherical_video: cannot read {}: {error}", source.display()))?;
    let clip = crate::footage::read(source)?;
    let carried = metadata::read_spherical_meta(&bytes);
    let settings = &options.settings;
    let (projection, stereo, stereo_half, swapped) = input_layout(carried, settings);
    let duration = clip.frames.len() as f64 * f64::from(clip.fps.1) / f64::from(clip.fps.0).max(1.0);
    Ok(json!({
        "operation": "spherical_video",
        "action": "inspect",
        "source": options.source_path,
        "output": Value::Null,
        "width": clip.width,
        "height": clip.height,
        "fps_num": clip.fps.0,
        "fps_den": clip.fps.1,
        "frames": clip.frames.len(),
        "duration_seconds": duration,
        "audio_tracks": clip.audio.len(),
        "metadata": carried.map(|meta| json!({
            "projection": meta.projection.name(),
            "stereo": meta.stereo.name(),
            "stereo_half": meta.stereo_half,
            "swapped_eyes": meta.swapped_eyes,
        })),
        "effective": {
            "projection": projection.name(),
            "stereo": stereo.name(),
            "stereo_half": stereo_half,
            "swapped_eyes": swapped,
        },
        "status": "ok",
    }))
}

/// Render the picture the settings name and write it.
fn render(options: &Options, shape: Shape) -> Result<Value, String> {
    let settings = &options.settings;
    let source = Path::new(&options.source_path);
    let bytes = std::fs::read(source)
        .map_err(|error| format!("spherical_video: cannot read {}: {error}", source.display()))?;
    let clip = crate::footage::read(source)?;
    let carried = metadata::read_spherical_meta(&bytes);
    let (input_projection, input_stereo, input_half, input_swapped) = input_layout(carried, settings);
    let wrap = input_projection == Projection::Equirectangular;

    // The geometry the output takes.
    let flat = matches!(shape, Shape::Preview | Shape::Reframe | Shape::Still);
    let (width, height) = if flat {
        let width = if settings.width > 0 {
            settings.width
        } else {
            1920
        };
        let height = if settings.height > 0 {
            settings.height
        } else {
            1080
        };
        (width as usize, height as usize)
    } else {
        let width = if settings.width > 0 {
            settings.width
        } else {
            u64::try_from(clip.width).map_err(|_| "spherical_video: the source is too wide".to_string())?
        };
        let height = if settings.height > 0 {
            settings.height
        } else {
            u64::try_from(clip.height).map_err(|_| "spherical_video: the source is too tall".to_string())?
        };
        (width as usize, height as usize)
    };
    let fps = output_fps(settings, &clip);

    // The window of the source the run renders. A still holds a single
    // picture, so only the frame at the start moment is rendered.
    let mut window = window(&clip, settings);
    if matches!(shape, Shape::Still) {
        window.frames.truncate(1);
        window.times.truncate(1);
    }
    if window.frames.is_empty() {
        return Err("spherical_video: the window holds no pictures".into());
    }

    // The eyes the input carries, one pair per picture of the window.
    let eye_pairs: Vec<(Vec<u8>, usize, usize, Vec<u8>, usize, usize)> = window
        .frames
        .iter()
        .map(|frame| eyes_of(frame, clip.width, input_stereo, input_half, input_swapped))
        .collect();

    // The horizon correction the measurement finds, for the actions that
    // level a spherical picture. The measurement reads the first eye, which
    // carries the horizon of the pair.
    let corrections = match shape {
        Shape::Stabilize => {
            let measured: Vec<Vec<u8>> = eye_pairs
                .iter()
                .map(|(left, lw, lh, _, _, _)| {
                    let mut frame = Vec::with_capacity(lw * lh * 3);
                    frame.extend_from_slice(&left[..(lw * lh * 3).min(left.len())]);
                    frame
                })
                .collect();
            let track = horizon::roll_track(
                &measured,
                eye_pairs[0].1,
                wrap,
                settings.horizon_strength,
                settings.horizon_smoothing,
                settings.horizon_max_roll,
            );
            track.corrections
        }
        _ => vec![0.0; window.frames.len()],
    };

    // The view each picture of the window renders through.
    let static_view = View {
        yaw: settings.view_yaw,
        pitch: settings.view_pitch,
        roll: settings.view_roll,
        fov: settings.view_fov,
    };
    let views = if matches!(shape, Shape::Reframe) && !settings.view_keyframes.is_empty() {
        let (angles, field) = projection::view_tracks(&settings.view_keyframes)?;
        window
            .times
            .iter()
            .map(|seconds| {
                projection::view_at(&angles, &field, *seconds).unwrap_or(static_view)
            })
            .collect::<Vec<_>>()
    } else {
        vec![static_view; window.frames.len()]
    };

    // The graphic the settings name, if any.
    let image = if settings.overlay_image.trim().is_empty() {
        None
    } else {
        let path = Path::new(settings.overlay_image.trim());
        let bytes = std::fs::read(path).map_err(|error| {
            format!(
                "spherical_video: cannot read the graphic {}: {error}",
                path.display()
            )
        })?;
        Some(bytes)
    };
    let graphic = overlay::build(
        &settings.overlay_text,
        &settings.overlay_color,
        settings.overlay_yaw,
        settings.overlay_pitch,
        settings.overlay_scale,
        settings.overlay_opacity,
        image.as_deref(),
    )?;

    // Render every picture of the window.
    let mut rendered: Vec<Vec<u8>> = vec![Vec::new(); window.frames.len()];
    let ptr = compute::SyncPtr(rendered.as_mut_ptr());
    let wave = (settings.workers.max(1)) as usize;
    for wave_start in (0..window.frames.len()).step_by(wave) {
        let wave_end = (wave_start + wave).min(window.frames.len());
        compute::parallel_for_measured(wave_end - wave_start, |index| {
            let position = wave_start + index;
            let (left, lw, lh, right, rw, rh) = &eye_pairs[position];
            let correction = corrections[position];
            let frame = if flat {
                render_flat(
                    &views[position],
                    left,
                    *lw,
                    *lh,
                    input_projection,
                    correction,
                    width,
                    height,
                    graphic.as_ref(),
                )
            } else {
                match shape {
                    Shape::Stabilize | Shape::Convert => {
                        if settings.stereo.is_stereo() {
                            // Every eye of the output is rendered at the size
                            // of its slot, then placed in the packed frame.
                            let mut out = vec![0u8; width * height * 3];
                            let first = EyeRect::of(
                                width,
                                height,
                                settings.stereo,
                                settings.stereo_half_size,
                                !settings.swapped_eyes,
                            );
                            let second = EyeRect::of(
                                width,
                                height,
                                settings.stereo,
                                settings.stereo_half_size,
                                settings.swapped_eyes,
                            );
                            let left_eye = render_spherical(
                                settings.projection,
                                input_projection,
                                left,
                                *lw,
                                *lh,
                                correction,
                                first.width,
                                first.height,
                            );
                            blit_eye(&mut out, width, &left_eye, first.width, first.height, first);
                            let (right_eye_source, right_width, right_height) =
                                if input_stereo.is_stereo() {
                                    (right.as_slice(), *rw, *rh)
                                } else {
                                    (left.as_slice(), *lw, *lh)
                                };
                            let right_eye = render_spherical(
                                settings.projection,
                                input_projection,
                                right_eye_source,
                                right_width,
                                right_height,
                                correction,
                                second.width,
                                second.height,
                            );
                            blit_eye(&mut out, width, &right_eye, second.width, second.height, second);
                            out
                        } else {
                            // A single eye fills the picture whole.
                            render_spherical(
                                settings.projection,
                                input_projection,
                                left,
                                *lw,
                                *lh,
                                correction,
                                width,
                                height,
                            )
                        }
                    }
                    _ => Vec::new(),
                }
            };
            unsafe {
                *ptr.offset(position) = frame;
            }
        });
    }

    // The still: a single picture written as a PNG.
    if matches!(shape, Shape::Still) {
        let path = output_path(options, "-still", "png");
        let frame = &rendered[0];
        let mut pixels = Vec::with_capacity(width * height);
        for chunk in frame.chunks_exact(3) {
            pixels.push(
                (u32::from(chunk[0]) << 16) | (u32::from(chunk[1]) << 8) | u32::from(chunk[2]),
            );
        }
        let png = image_io::encode_png(width, height, &pixels);
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&path, png)
            .map_err(|error| format!("spherical_video: cannot write {}: {error}", path.display()))?;
        return Ok(result_json(options, &shape, &path, width, height, fps, rendered.len(), None));
    }

    // The picture: the rendered frames with the trimmed sound, written with
    // the playback metadata when the action carries a spherical picture.
    let (suffix, extension) = match shape {
        Shape::Preview => ("-preview", "mp4"),
        Shape::Reframe => ("-reframed", "mp4"),
        Shape::Stabilize => ("-stabilized", "mp4"),
        Shape::Convert => ("-converted", "mp4"),
        Shape::Still => ("-still", "png"),
    };
    let path = output_path(options, suffix, extension);
    if path.exists() {
        std::fs::remove_file(&path).map_err(|error| {
            format!("spherical_video: cannot replace {}: {error}", path.display())
        })?;
    }
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    let frame_count = rendered.len();
    let frames: Vec<Vec<u8>> = rendered;
    let out_clip = Clip {
        width,
        height,
        fps,
        frames,
        audio: window.audio.clone(),
    };
    let xmp = match shape {
        Shape::Stabilize | Shape::Convert if settings.write_metadata => Some(
            metadata::build_xmp(&metadata::SphericalMeta::new(
                settings.projection,
                settings.stereo,
                settings.stereo_half_size,
                settings.swapped_eyes,
            ))
            .into_bytes(),
        ),
        _ => None,
    };
    let bitrate = if settings.bitrate_kbps > 0 {
        settings.bitrate_kbps as u32
    } else {
        8000
    };
    crate::footage::write_with_audio(
        &path,
        &out_clip,
        bitrate,
        &MediaTags::default(),
        None,
        xmp.as_deref(),
    )?;
    let horizon = match shape {
        Shape::Stabilize => Some(horizon_report(&corrections)),
        _ => None,
    };
    Ok(result_json(
        options,
        &shape,
        &path,
        width,
        height,
        fps,
        frame_count,
        horizon,
    ))
}

/// The report the horizon measurement carries.
fn horizon_report(corrections: &[f64]) -> Value {
    let measured = corrections
        .iter()
        .fold(0.0f64, |largest, value| largest.max(value.abs()));
    json!({
        "measured_max_degrees": measured,
        "final_degrees": corrections.last().copied().unwrap_or(0.0),
        "corrections": corrections.len(),
    })
}

/// The report one finished run carries.
fn result_json(
    options: &Options,
    shape: &Shape,
    path: &Path,
    width: usize,
    height: usize,
    fps: (u32, u32),
    frames: usize,
    horizon: Option<Value>,
) -> Value {
    let mut result = json!({
        "operation": "spherical_video",
        "action": options.action,
        "source": options.source_path,
        "output": path.display().to_string(),
        "projection": options.settings.projection.name(),
        "stereo": options.settings.stereo.name(),
        "stereo_half": options.settings.stereo_half_size,
        "swapped_eyes": options.settings.swapped_eyes,
        "width": width,
        "height": height,
        "fps_num": fps.0,
        "fps_den": fps.1,
        "frames": frames,
        "metadata_written": matches!(shape, Shape::Stabilize | Shape::Convert) && options.settings.write_metadata,
        "status": "ok",
    });
    if let Some(horizon) = horizon {
        result["horizon"] = horizon;
    }
    result
}