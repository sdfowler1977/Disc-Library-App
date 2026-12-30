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
mod mesh;
pub mod metadata;
pub mod overlay;
mod pipeline;
pub mod projection;

use crate::memory_budget::BudgetLease;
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
    source_projection: Projection,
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
    "source_projection",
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
    if value < 16 || value > u64::from(u16::MAX) || value % 2 != 0 {
        return Err(format!(
            "spherical_video: {key} must be zero or an even MP4 sample-entry size of at least 16, got {value}"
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
        Some(Value::Array(entries)) => entries,
        Some(other) => {
            return Err(format!(
                "spherical_video: view_keyframes is not a list ({other})"
            ))
        }
    };
    let mut keyframes = Vec::with_capacity(entries.len());
    for (index, entry) in entries.iter().enumerate() {
        let fields = entry
            .as_object()
            .ok_or_else(|| format!("spherical_video: view keyframe {index} is not an object"))?;
        for name in fields.keys() {
            if !matches!(
                name.as_str(),
                "millis"
                    | "yaw"
                    | "pitch"
                    | "roll"
                    | "fov"
                    | "easing"
                    | "bezier_x1"
                    | "bezier_y1"
                    | "bezier_x2"
                    | "bezier_y2"
            ) {
                return Err(format!(
                    "spherical_video: unknown field {name} in view keyframe {index}"
                ));
            }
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
        if fov <= 0.0 || fov >= 180.0 {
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
    let source_projection = match text(container, "source_projection").trim() {
        "" | "auto" => projection,
        _ => read_projection(container, "source_projection")?,
    };
    let stereo = read_stereo(container, "stereo")?;
    let stereo_half_size = boolean(container, "stereo_half_size", false)?;
    let swapped_eyes = boolean(container, "swapped_eyes", false)?;
    let view_yaw = number(container, "view_yaw", 0.0)?;
    let view_pitch = number(container, "view_pitch", 0.0)?;
    let view_roll = number(container, "view_roll", 0.0)?;
    let view_fov = number(container, "view_fov", 90.0)?;
    if view_fov <= 0.0 || view_fov >= 180.0 {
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
    let height = unsigned(container, "height", 0)?;
    if text(container, "action").trim() == "still" {
        if width > i32::MAX as u64 || height > i32::MAX as u64 {
            return Err("The dimensions exceed the PNG format range".into());
        }
    } else {
        check_size("width", width)?;
        check_size("height", height)?;
    }
    let fps = number(container, "fps", 0.0)?;
    if fps < 0.0 {
        return Err("spherical_video: fps must not be negative".into());
    }
    let bitrate_kbps = unsigned(container, "bitrate_kbps", 0)?;
    let workers = unsigned(container, "workers", 0)?;
    for (key, n) in [("workers", workers), ("bitrate_kbps", bitrate_kbps)] {
        u32::try_from(n)
            .map_err(|_| format!("spherical_video: {key} exceeds the supported integer range"))?;
    }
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
        source_projection,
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

fn zeroed<T: Default + Clone>(len: usize) -> Result<Vec<T>, String> {
    let mut out = Vec::new();
    out.try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate spherical video buffer: {e}"))?;
    out.resize(len, T::default());
    Ok(out)
}

fn reserve(bytes: u64) -> Result<BudgetLease, String> {
    BudgetLease::reserve(
        "spherical_video",
        bytes,
        crate::memory_budget::shared_mode().is_yolo(),
    )
}

impl Settings {
    fn fallback(&self) -> metadata::Mapping {
        metadata::Mapping::new(metadata::SphericalMeta::new(
            self.source_projection,
            self.stereo,
            self.stereo_half_size,
            self.swapped_eyes,
        ))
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
            return Err(format!("spherical_video: unknown action {other:?}"));
        }
    };
    let outcome = pipeline::render(&options, shape);
    if options.action == "convert" {
        disc_library::job_notifications::conversion(Path::new(&options.source_path), &outcome);
    }
    outcome
}

fn inspect(options: &Options) -> Result<Value, String> {
    let source = Path::new(&options.source_path);
    let carried = metadata::read(source)
        .map_err(|e| format!("spherical_video: cannot read {}: {e}", source.display()))?;
    let fallback = options.settings.fallback();
    let layout = carried.as_ref().unwrap_or(&fallback).layout;
    let _index = pipeline::index_budget(source, false)?;
    let info = crate::footage::probe_precision_header(source)?;
    let duration = pipeline::duration(&info);
    Ok(json!({
        "operation":"spherical_video","action":"inspect","source":options.source_path,"output":Value::Null,
        "width":info.width,"height":info.height,"fps_num":info.fps.0,"fps_den":info.fps.1,
        "frames":info.frame_count,"duration_seconds":duration,"audio_tracks":info.audio_tracks,
        "metadata":carried.as_ref().map(|m|json!({
            "projection":m.layout.projection.name(),"stereo":m.layout.stereo.name(),
            "stereo_half":m.layout.stereo_half,"swapped_eyes":m.layout.swapped_eyes,
            "pose_degrees":m.pose,"cubemap_padding":m.padding,"mesh_count":m.meshes.len(),
            "projection_bounds":if m.layout.projection==Projection::HalfEquirectangular {[0.0,0.0,0.25,0.25]} else {m.bounds}
        })),
        "effective":{"projection":layout.projection.name(),"stereo":layout.stereo.name(),
        "stereo_half":layout.stereo_half,"swapped_eyes":layout.swapped_eyes},
        "status":"ok",
    }))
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
