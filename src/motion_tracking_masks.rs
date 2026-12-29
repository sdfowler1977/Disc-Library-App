//! Motion tracking masks: track points and planar regions forward and
//! backward through a clip, draw and edit bezier and shape masks with
//! rotation, feathering, expansion, inversion and keyframes, and apply
//! tracked masks to blur, color correction, sharpening and compositing
//! effects while preserving source bit depth, alpha, colourimetry, and
//! memory budgets end to end.
//!
//! Tracking streams through `PrecisionVideoReader` with a bounded O(1)-frame
//! working set, building full-precision luma pyramids on demand and carrying
//! compact per-point reference templates so occluded points can re-detect
//! cleanly without drifting or retaining the whole clip in RAM.
//!
//! Mask rendering streams in memory-budgeted chunks at full 16-bit / f64
//! precision, preserving rectangle and ellipse rotation through tracking,
//! rasterization, and document export, and encoding into precision-preserving
//! containers (`v210`, `yuv16`, `b64a`, lossless 10/12-bit HEVC `hvc1`, or
//! 8-bit H.264 `avc1` only when 8-bit SDR without alpha is requested).

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use disc_library::keyframe_motion::BezierCurve;
use disc_library::motion_graphics::{
    BezierSegment, Contour, FillRule, Path as MaskGraphicPath, Point as MaskGraphicPoint,
};
use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, Colour, Picture, YuvPicture};
use serde_json::{json, Map, Value};

use crate::audio_mastering::Soundtrack;
use crate::container_recording::{
    ContainerEncodeOptions, PrecisionMatroskaSink, RecordingAudioCodec, RecordingContainer,
    TimedPacket,
};
use crate::disc::R;
use crate::footage::{
    pack_b64a, pack_v210, pack_yuv16, probe_precision_header, yuv16_fourcc, PrecisionFrame,
    PrecisionHeader, PrecisionVideoReader,
};
use crate::legacy_footage::hevc::HevcPrecisionIntraEncoder;
use crate::media_pipeline::{
    aac::AacEncoder,
    h264::RealH264Encoder,
    mp4::{AudioTrackSpec, Mp4Brand, Mp4Writer},
    MediaTags,
};
use crate::memory_budget::{host_cpu_cores, shared_config, AccountedVec, BudgetLease};

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// The actions the operation answers.
pub const ACTIONS: &[&str] = &["status", "track", "save_masks", "load_masks", "apply"];
/// The mask shapes the operation draws.
pub const SHAPES: &[&str] = &["bezier", "polygon", "rectangle", "ellipse"];
/// The effects a mask can carry.
pub const EFFECTS: &[&str] = &["blur", "color_correction", "composite", "sharpen"];
/// The tracking directions.
pub const DIRECTIONS: &[&str] = &["forward", "backward", "both"];
/// The keyframe easings.
pub const EASINGS: &[&str] = &["hold", "linear", "ease_in", "ease_out", "ease_in_out"];
/// The alpha preservation modes.
pub const ALPHA_MODES: &[&str] = &["preserve", "discard", "black"];
/// The output bit-depth choices.
pub const OUTPUT_DEPTH_CHOICES: &[&str] = &["source", "8", "10", "12", "16"];

/// The tracking pyramid depth default.
pub const DEFAULT_PYRAMID_LEVELS: u64 = 3;
/// The tracking match window default, in pixels.
pub const DEFAULT_WINDOW: u64 = 7;
/// The tracking search radius default, in pixels.
pub const DEFAULT_SEARCH_RADIUS: u64 = 48;
/// The tracking refinement iteration default.
pub const DEFAULT_MAX_ITERATIONS: u64 = 24;
/// The tracking confidence floor default.
pub const DEFAULT_CONFIDENCE_FLOOR: f64 = 0.05;
/// The mask feather default, in pixels.
pub const DEFAULT_FEATHER: f64 = 0.0;
/// The mask expansion default, in pixels.
pub const DEFAULT_EXPANSION: f64 = 0.0;
/// The mask opacity default.
pub const DEFAULT_OPACITY: f64 = 1.0;
/// The blur radius default, in pixels.
pub const DEFAULT_BLUR_RADIUS: u64 = 8;
/// The sharpen amount default.
pub const DEFAULT_SHARPEN_AMOUNT: f64 = 0.75;
/// The output bitrate default, in kilobits per second.
pub const DEFAULT_BITRATE_KBPS: u64 = 8000;
/// Conservative per-worker OS thread stack & TLS accounting overhead (2 MiB).
const WORKER_STACK_BYTES: u64 = 2 * 1024 * 1024;

/// The fields a saved default may carry: the operation's settings, never a
/// request field such as a source path or an action.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "step",
    "direction",
    "pyramid_levels",
    "window",
    "search_radius",
    "max_iterations",
    "confidence_floor",
    "feather",
    "expansion",
    "opacity",
    "blur_radius",
    "sharpen_amount",
    "workers",
    "bitrate_kbps",
    "output_depth",
    "alpha",
];

/// The request fields the `track` action carries.
const TRACK_REQUEST_FIELDS: [&str; 6] = [
    "source",
    "source_path",
    "points",
    "regions",
    "frame",
    "report",
];
/// The request fields the `save_masks` action carries.
const SAVE_MASKS_REQUEST_FIELDS: [&str; 2] = ["masks", "path"];
/// The request fields the `load_masks` action carries.
const LOAD_MASKS_REQUEST_FIELDS: [&str; 1] = ["path"];
/// The request fields the `apply` action carries.
const APPLY_REQUEST_FIELDS: [&str; 8] = [
    "source",
    "source_path",
    "output",
    "masks",
    "masks_file",
    "track",
    "track_file",
    "report",
];

/// The exact fields one action accepts, the shared settings included, so a
/// saved default never turns a request into an unknown-field refusal.
pub fn allowed_fields_for_action(action: &str) -> R<Vec<&'static str>> {
    let request: &[&str] = match action {
        "status" => &[],
        "track" => &TRACK_REQUEST_FIELDS,
        "save_masks" => &SAVE_MASKS_REQUEST_FIELDS,
        "load_masks" => &LOAD_MASKS_REQUEST_FIELDS,
        "apply" => &APPLY_REQUEST_FIELDS,
        other => {
            return Err(format!(
                "The motion tracking masks operation has no {other} action: {}",
                ACTIONS.join(", ")
            ))
        }
    };
    let mut allowed: Vec<&'static str> = vec!["action"];
    allowed.extend(SAVED_DEFAULT_FIELDS);
    allowed.extend(request.iter().copied());
    allowed.sort_unstable();
    allowed.dedup();
    Ok(allowed)
}

/// Validates one request object and answers the action it carries.
pub fn validate_request(fields: &Map<String, Value>) -> R<String> {
    let action = match fields.get("action") {
        None | Some(Value::Null) => "status".to_owned(),
        Some(value) => {
            let text = value
                .as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("The motion tracking masks action must be text")?;
            if !ACTIONS.contains(&text) {
                return Err(format!(
                    "The motion tracking masks operation has no {text} action: {}",
                    ACTIONS.join(", ")
                ));
            }
            text.to_owned()
        }
    };
    let allowed = allowed_fields_for_action(&action)?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "Unknown motion_tracking_masks field {key:?} for action {action:?}"
            ));
        }
    }
    validate_settings_values(fields)?;
    match action.as_str() {
        "track" => {
            source_of(fields)?;
            let _ = whole_of(fields, "frame", 0)?;
            let _ = optional_path(fields, "report")?;
            let has_points = fields
                .get("points")
                .is_some_and(|v| !v.is_null() && !is_empty_list(v));
            let has_regions = fields
                .get("regions")
                .is_some_and(|v| !v.is_null() && !is_empty_list(v));
            if !has_points && !has_regions {
                return Err(
                    "The track action needs points or regions to follow through the clip".into(),
                );
            }
            if let Some(points) = fields.get("points").filter(|v| !v.is_null()) {
                parse_track_points(points)?;
            }
            if let Some(regions) = fields.get("regions").filter(|v| !v.is_null()) {
                parse_track_regions(regions)?;
            }
        }
        "save_masks" => {
            path_of(fields, "path")?;
            let masks = fields
                .get("masks")
                .filter(|v| !v.is_null())
                .ok_or("The save_masks action needs the masks to save")?;
            parse_mask_list(masks)?;
        }
        "load_masks" => {
            path_of(fields, "path")?;
        }
        "apply" => {
            source_of(fields)?;
            path_of(fields, "output")?;
            let _ = optional_path(fields, "report")?;
            let _ = optional_path(fields, "track_file")?;
            let inline = fields.get("masks").filter(|v| !v.is_null());
            let file = fields.get("masks_file").filter(|v| !v.is_null());
            match (inline, file) {
                (None, None) => {
                    return Err("The apply action needs masks or a masks_file to render".into())
                }
                (Some(_), Some(_)) => {
                    return Err(
                        "Provide masks or masks_file with the apply action, not both".into(),
                    )
                }
                _ => {}
            }
            if let Some(masks) = inline {
                let list = parse_mask_list(masks)?;
                if list.is_empty() {
                    return Err("The apply action was given no masks".into());
                }
            } else {
                let _ = optional_path(fields, "masks_file")?;
            }
        }
        _ => {}
    }
    Ok(action)
}

/// Validates the shared settings values on both saved defaults and live
/// requests, without imposing arbitrary fixed upper caps.
fn validate_settings_values(values: &Map<String, Value>) -> R<()> {
    let step = whole_of(values, "step", 1)?;
    if step == 0 {
        return Err("The step setting must be at least one frame".into());
    }
    let _ = choice_of(values, "direction", "both", DIRECTIONS)?;
    let levels = whole_of(values, "pyramid_levels", DEFAULT_PYRAMID_LEVELS)?;
    if levels == 0 {
        return Err("The pyramid_levels setting must be at least one level".into());
    }
    let window = whole_of(values, "window", DEFAULT_WINDOW)?;
    if window < 3 {
        return Err("The window setting must be at least three pixels".into());
    }
    let radius = whole_of(values, "search_radius", DEFAULT_SEARCH_RADIUS)?;
    if radius == 0 {
        return Err("The search_radius setting must be at least one pixel".into());
    }
    let iterations = whole_of(values, "max_iterations", DEFAULT_MAX_ITERATIONS)?;
    if iterations == 0 {
        return Err("The max_iterations setting must be at least one".into());
    }
    let floor = number_of(values, "confidence_floor", DEFAULT_CONFIDENCE_FLOOR)?;
    if !(0.0..=1.0).contains(&floor) {
        return Err("The confidence_floor setting must sit between 0 and 1".into());
    }
    if let Some(feather) = optional_number(values, "feather")? {
        if feather < 0.0 {
            return Err("The feather setting must not be negative".into());
        }
    }
    let _ = optional_number(values, "expansion")?;
    if let Some(opacity) = optional_number(values, "opacity")? {
        if !(0.0..=1.0).contains(&opacity) {
            return Err("The opacity setting must sit between 0 and 1".into());
        }
    }
    let _ = whole_of(values, "blur_radius", DEFAULT_BLUR_RADIUS)?;
    if let Some(amount) = optional_number(values, "sharpen_amount")? {
        if amount < 0.0 {
            return Err("The sharpen_amount setting must not be negative".into());
        }
    }
    let _ = whole_of(values, "workers", 0)?;
    let bitrate = whole_of(values, "bitrate_kbps", DEFAULT_BITRATE_KBPS)?;
    if bitrate == 0 {
        return Err("The bitrate_kbps setting must be at least one".into());
    }
    let _ = output_depth_of(values)?;
    let _ = choice_of(values, "alpha", "preserve", ALPHA_MODES)?;
    Ok(())
}

/// The operation's saved defaults: the settings fields only, each valid.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in values.keys() {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown motion_tracking_masks field {key:?}"));
        }
    }
    validate_settings_values(values)
}

fn is_empty_list(value: &Value) -> bool {
    match value {
        Value::Array(items) => items.is_empty(),
        Value::Object(object) => {
            object.get("points").is_none()
                && object.get("regions").is_none()
                && object.get("masks").is_none()
        }
        Value::String(text) => text.trim().is_empty() || text.trim() == "[]",
        _ => false,
    }
}

// ---------------------------------------------------------------------------
// Memory budget & checked allocation helpers
// ---------------------------------------------------------------------------

fn is_yolo_active() -> bool {
    shared_config().mode.is_yolo()
}

fn reserve_budget(scope: &str, bytes: u64) -> R<BudgetLease> {
    BudgetLease::reserve(scope, bytes, is_yolo_active())
}

fn alloc_filled<T: Copy>(
    scope: &'static str,
    what: &str,
    len: usize,
    fill: T,
) -> R<AccountedVec<T>> {
    let mut vec = AccountedVec::try_with_exact_capacity(len, scope, what, is_yolo_active())?;
    vec.resize_filled(len, fill, what)?;
    Ok(vec)
}

fn checked_mul_u64(a: u64, b: u64, what: &str) -> R<u64> {
    a.checked_mul(b)
        .ok_or_else(|| format!("Memory accounting overflow for {what}"))
}

fn checked_add_u64(a: u64, b: u64, what: &str) -> R<u64> {
    a.checked_add(b)
        .ok_or_else(|| format!("Memory accounting overflow for {what}"))
}

fn checked_mul_usize(a: usize, b: usize, what: &str) -> R<usize> {
    a.checked_mul(b)
        .ok_or_else(|| format!("Allocation size overflow for {what}"))
}

fn estimated_precision_frame_bytes(header: &PrecisionHeader) -> R<u64> {
    let pixels = checked_mul_u64(header.width as u64, header.height as u64, "frame pixels")?;
    if header.is_native_yuv {
        let (cw, ch) = header
            .chroma
            .chroma_dimensions(header.width as u32, header.height as u32);
        let chroma_pixels = checked_mul_u64(u64::from(cw), u64::from(ch), "chroma pixels")?;
        let alpha_pixels = if header.has_alpha { pixels } else { 0 };
        let samples = checked_add_u64(
            checked_add_u64(
                pixels,
                checked_mul_u64(chroma_pixels, 2, "chroma planes")?,
                "yuv planes",
            )?,
            alpha_pixels,
            "yuv+alpha planes",
        )?;
        checked_mul_u64(samples, 2, "16-bit YUV frame bytes")
    } else {
        let channels = if header.has_alpha { 4u64 } else { 3u64 };
        let samples = checked_mul_u64(pixels, channels, "RGB16 samples")?;
        checked_mul_u64(samples, 2, "RGB16 frame bytes")
    }
}

fn pyramid_bytes_for(width: usize, height: usize, levels: u64) -> R<u64> {
    let mut w = width;
    let mut h = height;
    let mut total = 0u64;
    let max_levels = levels.max(1);
    for level in 0..max_levels {
        let pixels = checked_mul_u64(w as u64, h as u64, "pyramid plane pixels")?;
        let bytes = checked_mul_u64(
            pixels,
            std::mem::size_of::<f32>() as u64,
            "pyramid plane bytes",
        )?;
        total = checked_add_u64(total, bytes, "pyramid total bytes")?;
        w /= 2;
        h /= 2;
        if level + 1 < max_levels && (w < 4 || h < 4) {
            break;
        }
    }
    Ok(total)
}

/// Resolves the worker count against the active R16 memory budget without
/// imposing any arbitrary fixed ceiling.
///
/// - When `requested > 0`: honors the user's requested worker count subject
///   only to the active memory budget and YOLO mode. If the requested count's
///   working set exceeds the active budget (in Standard/Performance mode),
///   returns a truthful budget error before allocating or spawning threads.
/// - When `requested == 0`: starts from all usable CPU cores (R4) and scales
///   down to the highest worker count >= 1 that fits inside the active budget.
fn resolve_budgeted_workers(
    requested: u64,
    work_items: usize,
    fixed_bytes: u64,
    per_worker_bytes: u64,
    scope: &str,
) -> R<(usize, BudgetLease, u64)> {
    let yolo = is_yolo_active();
    let max_useful = work_items.max(1);

    let total_for = |workers: u64| -> R<u64> {
        let w = workers.max(1);
        let first = checked_add_u64(fixed_bytes, per_worker_bytes, scope)?;
        if w == 1 {
            return Ok(first);
        }
        let extra_per = checked_add_u64(per_worker_bytes, WORKER_STACK_BYTES, scope)?;
        let extra = checked_mul_u64(w - 1, extra_per, scope)?;
        checked_add_u64(first, extra, scope)
    };

    if requested > 0 {
        let required = total_for(requested)?;
        let lease = BudgetLease::reserve(scope, required, yolo)?;
        let actual_threads = usize::try_from(requested)
            .unwrap_or(usize::MAX)
            .min(max_useful)
            .max(1);
        return Ok((actual_threads, lease, required));
    }

    let auto_max = host_cpu_cores().max(1).min(max_useful);
    if yolo {
        let required = total_for(auto_max as u64)?;
        return Ok((auto_max, BudgetLease::empty(), required));
    }
    let mut last_err = String::new();
    for w in (1..=auto_max).rev() {
        let required = total_for(w as u64)?;
        match BudgetLease::reserve(scope, required, false) {
            Ok(lease) => return Ok((w, lease, required)),
            Err(err) => last_err = err,
        }
    }
    Err(last_err)
}

// ---------------------------------------------------------------------------
// Value readers
// ---------------------------------------------------------------------------

fn path_of(map: &Map<String, Value>, key: &str) -> R<PathBuf> {
    match map.get(key) {
        None | Some(Value::Null) => Err(format!("The motion tracking masks request needs {key}")),
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(PathBuf::from(text.trim())),
        Some(Value::String(_)) => Err(format!("The {key} path must not be blank")),
        Some(other) => Err(format!("The {key} path must be text, got {other}")),
    }
}

/// The source picture, under either name the operation answers.
fn source_of(map: &Map<String, Value>) -> R<PathBuf> {
    match path_of(map, "source") {
        Ok(path) => Ok(path),
        Err(first) => match path_of(map, "source_path") {
            Ok(path) => Ok(path),
            Err(_) => Err(first),
        },
    }
}

fn optional_path(map: &Map<String, Value>, key: &str) -> R<Option<PathBuf>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if !text.trim().is_empty() => {
            Ok(Some(PathBuf::from(text.trim())))
        }
        Some(Value::String(_)) => Err(format!("The {key} path must not be blank")),
        Some(other) => Err(format!("The {key} path must be text, got {other}")),
    }
}

fn number_of(map: &Map<String, Value>, key: &str, default: f64) -> R<f64> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let number = value
                .as_f64()
                .or_else(|| value.as_i64().map(|n| n as f64))
                .ok_or_else(|| format!("The {key} setting must be a number, got {value}"))?;
            if !number.is_finite() {
                return Err(format!("The {key} setting must be a finite number"));
            }
            Ok(number)
        }
    }
}

fn optional_number(map: &Map<String, Value>, key: &str) -> R<Option<f64>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_f64()
            .or_else(|| value.as_i64().map(|n| n as f64))
            .filter(|n| n.is_finite())
            .map(Some)
            .ok_or_else(|| format!("The {key} setting must be a finite number, got {value}")),
    }
}

fn whole_of(map: &Map<String, Value>, key: &str, default: u64) -> R<u64> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let whole = value
                .as_u64()
                .or_else(|| {
                    value
                        .as_f64()
                        .filter(|n| {
                            n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n <= u64::MAX as f64
                        })
                        .map(|n| n as u64)
                })
                .ok_or_else(|| format!("The {key} setting must be a whole number, got {value}"))?;
            Ok(whole)
        }
    }
}

fn optional_whole(map: &Map<String, Value>, key: &str) -> R<Option<u64>> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .or_else(|| {
                value
                    .as_f64()
                    .filter(|n| {
                        n.is_finite() && *n >= 0.0 && n.fract() == 0.0 && *n <= u64::MAX as f64
                    })
                    .map(|n| n as u64)
            })
            .map(Some)
            .ok_or_else(|| format!("The {key} setting must be a whole number, got {value}")),
    }
}

fn boolean_of(map: &Map<String, Value>, key: &str, default: bool) -> R<bool> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(format!("The {key} setting must be a boolean, got {other}")),
    }
}

fn choice_of(map: &Map<String, Value>, key: &str, default: &str, allowed: &[&str]) -> R<String> {
    match map.get(key) {
        None | Some(Value::Null) => Ok(default.to_owned()),
        Some(Value::String(text)) => {
            let lower = text.trim().to_ascii_lowercase();
            if allowed.contains(&lower.as_str()) {
                Ok(lower)
            } else {
                Err(format!(
                    "The {key} setting must be one of {}: {lower}",
                    allowed.join(", ")
                ))
            }
        }
        Some(other) => Err(format!("The {key} setting must be text, got {other}")),
    }
}

fn output_depth_of(map: &Map<String, Value>) -> R<Option<u8>> {
    match map.get("output_depth") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "source" => Ok(None),
            "8" => Ok(Some(8)),
            "10" => Ok(Some(10)),
            "12" => Ok(Some(12)),
            "16" => Ok(Some(16)),
            other => Err(format!(
                "The output_depth setting must be one of {}: {other}",
                OUTPUT_DEPTH_CHOICES.join(", ")
            )),
        },
        Some(Value::Number(num)) => match num.as_u64() {
            Some(8) => Ok(Some(8)),
            Some(10) => Ok(Some(10)),
            Some(12) => Ok(Some(12)),
            Some(16) => Ok(Some(16)),
            _ => Err(format!(
                "The output_depth setting must be one of {}: {num}",
                OUTPUT_DEPTH_CHOICES.join(", ")
            )),
        },
        Some(other) => Err(format!(
            "The output_depth setting must be one of {}: {other}",
            OUTPUT_DEPTH_CHOICES.join(", ")
        )),
    }
}

// ---------------------------------------------------------------------------
// Tracking
// ---------------------------------------------------------------------------

/// One picture plane of full-precision tracking samples, backed by a
/// budget-accounted vector.
#[derive(Debug)]
struct Plane {
    width: usize,
    height: usize,
    data: AccountedVec<f32>,
}

impl Plane {
    fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }
}

/// Compact multi-scale reference patch template for one tracked point,
/// enabling O(1)-frame streaming tracking and occlusion re-detection.
#[derive(Debug)]
struct LevelTemplate {
    half: i32,
    side: usize,
    pixels: AccountedVec<f32>,
    valid: AccountedVec<u8>,
    texture: f64,
}

#[derive(Debug)]
struct PointTemplate {
    levels: Vec<LevelTemplate>,
}

/// One tracked sample of a point.
#[derive(Clone, Debug, PartialEq)]
struct TrackSample {
    frame: u64,
    x: f64,
    y: f64,
    confidence: f64,
    visible: bool,
    redetected: bool,
}

/// The trajectory of one tracked point.
#[derive(Clone, Debug)]
struct PointTrack {
    id: String,
    anchor_x: f64,
    anchor_y: f64,
    samples: Vec<TrackSample>,
    occluded_frames: Vec<u64>,
}

/// One tracked sample of a planar region.
#[derive(Clone, Debug)]
struct RegionSample {
    frame: u64,
    corners: Vec<[f64; 2]>,
    confidence: f64,
    fit_error: f64,
    rotation_deg: f64,
    scale: f64,
}

/// The trajectory of one tracked planar region.
#[derive(Clone, Debug)]
struct RegionTrack {
    id: String,
    base: Vec<[f64; 2]>,
    samples: Vec<RegionSample>,
}

/// The result of tracking a clip.
#[derive(Clone, Debug)]
struct TrackingReport {
    source: String,
    width: usize,
    height: usize,
    fps: (u32, u32),
    bit_depth: u8,
    points: Vec<PointTrack>,
    regions: Vec<RegionTrack>,
}

/// A point asked for tracking.
#[derive(Clone, Debug)]
struct WantedPoint {
    id: String,
    x: f64,
    y: f64,
}

/// A region asked for tracking.
#[derive(Clone, Debug)]
struct WantedRegion {
    id: String,
    corners: Vec<[f64; 2]>,
}

/// A list field arrives either as JSON or as text carrying JSON, the shape a
/// panel field box produces.
fn json_list(value: &Value) -> R<Value> {
    match value {
        Value::String(text) => serde_json::from_str(text.trim())
            .map_err(|e| format!("The text does not carry valid JSON: {e}")),
        other => Ok(other.clone()),
    }
}

fn parse_track_points(value: &Value) -> R<Vec<WantedPoint>> {
    let value = json_list(value)?;
    let items: &Vec<Value> = match &value {
        Value::Array(items) => items,
        Value::Object(object) => object
            .get("points")
            .and_then(Value::as_array)
            .ok_or("The points object carries no points array")?,
        other => return Err(format!("The points to track must be a list, got {other}")),
    };
    let mut out = Vec::new();
    out.try_reserve_exact(items.len())
        .map_err(|e| format!("Could not allocate tracked points list: {e}"))?;
    for (index, item) in items.iter().enumerate() {
        let object = item
            .as_object()
            .ok_or_else(|| format!("Tracked point {index} must be an object with x and y"))?;
        let x = point_number(object, "x", index)?;
        let y = point_number(object, "y", index)?;
        let id = match object.get("id") {
            None | Some(Value::Null) => format!("p{}", index + 1),
            Some(Value::String(text)) if !text.trim().is_empty() => text.trim().to_owned(),
            Some(Value::String(_)) => return Err(format!("Tracked point {index} has a blank id")),
            Some(other) => {
                return Err(format!(
                    "The id of tracked point {index} must be text, got {other}"
                ))
            }
        };
        out.push(WantedPoint { id, x, y });
    }
    if out.is_empty() {
        return Err("The points to track carry no points".into());
    }
    Ok(out)
}

fn point_number(object: &Map<String, Value>, key: &str, index: usize) -> R<f64> {
    match object.get(key) {
        Some(value) => {
            let number = value
                .as_f64()
                .or_else(|| value.as_i64().map(|n| n as f64))
                .ok_or_else(|| format!("Tracked point {index} has a {key} that is not a number"))?;
            if !number.is_finite() {
                return Err(format!("Tracked point {index} has a non-finite {key}"));
            }
            Ok(number)
        }
        None => Err(format!("Tracked point {index} has no {key}")),
    }
}

fn parse_track_regions(value: &Value) -> R<Vec<WantedRegion>> {
    let value = json_list(value)?;
    let items: &Vec<Value> = match &value {
        Value::Array(items) => items,
        Value::Object(object) => object
            .get("regions")
            .and_then(Value::as_array)
            .ok_or("The regions object carries no regions array")?,
        other => return Err(format!("The regions to track must be a list, got {other}")),
    };
    let mut out = Vec::new();
    out.try_reserve_exact(items.len())
        .map_err(|e| format!("Could not allocate tracked regions list: {e}"))?;
    for (index, item) in items.iter().enumerate() {
        let object = item
            .as_object()
            .ok_or_else(|| format!("Tracked region {index} must be an object with points"))?;
        let corners_value = object
            .get("points")
            .or_else(|| object.get("corners"))
            .ok_or_else(|| format!("Tracked region {index} has no points"))?;
        let corners = parse_corners(corners_value, index)?;
        let id = match object.get("id") {
            None | Some(Value::Null) => format!("r{}", index + 1),
            Some(Value::String(text)) if !text.trim().is_empty() => text.trim().to_owned(),
            Some(Value::String(_)) => return Err(format!("Tracked region {index} has a blank id")),
            Some(other) => {
                return Err(format!(
                    "The id of tracked region {index} must be text, got {other}"
                ))
            }
        };
        out.push(WantedRegion { id, corners });
    }
    if out.is_empty() {
        return Err("The regions to track carry no regions".into());
    }
    Ok(out)
}

fn parse_corners(value: &Value, index: usize) -> R<Vec<[f64; 2]>> {
    let items = value
        .as_array()
        .ok_or_else(|| format!("Tracked region {index} points must be a list"))?;
    if items.len() < 3 {
        return Err(format!(
            "Tracked region {index} needs at least three corner points"
        ));
    }
    let mut corners = Vec::new();
    corners
        .try_reserve_exact(items.len())
        .map_err(|e| format!("Could not allocate region corners: {e}"))?;
    for (corner_index, item) in items.iter().enumerate() {
        let pair = item
            .as_array()
            .filter(|pair| pair.len() == 2)
            .ok_or_else(|| {
                format!("Tracked region {index} corner {corner_index} must be an [x, y] pair")
            })?;
        let x = pair[0]
            .as_f64()
            .or_else(|| pair[0].as_i64().map(|n| n as f64))
            .filter(|n| n.is_finite())
            .ok_or_else(|| {
                format!("Tracked region {index} corner {corner_index} has a non-numeric x")
            })?;
        let y = pair[1]
            .as_f64()
            .or_else(|| pair[1].as_i64().map(|n| n as f64))
            .filter(|n| n.is_finite())
            .ok_or_else(|| {
                format!("Tracked region {index} corner {corner_index} has a non-numeric y")
            })?;
        corners.push([x, y]);
    }
    Ok(corners)
}

/// The tracking settings one run honours.
struct TrackSettings {
    frame: u64,
    direction: String,
    step: u64,
    pyramid_levels: u64,
    window: u64,
    search_radius: u64,
    max_iterations: u64,
    confidence_floor: f64,
    workers: u64,
}

fn track_settings(map: &Map<String, Value>) -> R<TrackSettings> {
    let frame = whole_of(map, "frame", 0)?;
    let direction = choice_of(map, "direction", "both", DIRECTIONS)?;
    let step = whole_of(map, "step", 1)?;
    if step == 0 {
        return Err("The step setting must be at least one frame".into());
    }
    let pyramid_levels = whole_of(map, "pyramid_levels", DEFAULT_PYRAMID_LEVELS)?;
    if pyramid_levels == 0 {
        return Err("The pyramid_levels setting must be at least one level".into());
    }
    let window = whole_of(map, "window", DEFAULT_WINDOW)?;
    if window < 3 {
        return Err("The window setting must be at least three pixels".into());
    }
    let search_radius = whole_of(map, "search_radius", DEFAULT_SEARCH_RADIUS)?;
    if search_radius == 0 {
        return Err("The search_radius setting must be at least one pixel".into());
    }
    let max_iterations = whole_of(map, "max_iterations", DEFAULT_MAX_ITERATIONS)?;
    if max_iterations == 0 {
        return Err("The max_iterations setting must be at least one".into());
    }
    let confidence_floor = number_of(map, "confidence_floor", DEFAULT_CONFIDENCE_FLOOR)?;
    if !(0.0..=1.0).contains(&confidence_floor) {
        return Err("The confidence_floor setting must sit between 0 and 1".into());
    }
    let workers = whole_of(map, "workers", 0)?;
    Ok(TrackSettings {
        frame,
        direction,
        step,
        pyramid_levels,
        window,
        search_radius,
        max_iterations,
        confidence_floor,
        workers,
    })
}

fn luma_weights(color: ColorMetadata) -> (f64, f64, f64) {
    match color.matrix_coefficients {
        1 => (0.2126, 0.7152, 0.0722),
        9 | 10 => (0.2627, 0.6780, 0.0593),
        _ => (0.299, 0.587, 0.114),
    }
}

/// Extracts a full-precision luma plane (`0.0..=255.0` in `f32`, retaining all
/// 10/12/16-bit fractional distinctions) directly from a `PrecisionFrame`.
fn luma_plane_precision(frame: &PrecisionFrame, color: ColorMetadata) -> R<Plane> {
    match frame {
        PrecisionFrame::Yuv(yuv) => {
            let width = yuv.width() as usize;
            let height = yuv.height() as usize;
            let len = checked_mul_usize(width, height, "luma plane")?;
            let mut data = alloc_filled("motion_tracking_masks:luma", "luma plane", len, 0f32)?;
            let scale = 255.0f32 / f32::from(yuv.max_sample().max(1));
            for (dst, &sample) in data.iter_mut().zip(yuv.y().iter()) {
                *dst = f32::from(sample) * scale;
            }
            Ok(Plane {
                width,
                height,
                data,
            })
        }
        PrecisionFrame::Rgb16(pic) => {
            let width = pic.width() as usize;
            let height = pic.height() as usize;
            let len = checked_mul_usize(width, height, "luma plane")?;
            let mut data = alloc_filled("motion_tracking_masks:luma", "luma plane", len, 0f32)?;
            let (kr, kg, kb) = luma_weights(color);
            let scale = 255.0 / 65535.0;
            for (dst, px) in data.iter_mut().zip(pic.pixels().iter()) {
                let y =
                    (kr * f64::from(px.r) + kg * f64::from(px.g) + kb * f64::from(px.b)) * scale;
                *dst = y as f32;
            }
            Ok(Plane {
                width,
                height,
                data,
            })
        }
    }
}

fn downsample(plane: &Plane) -> R<Plane> {
    let width = plane.width / 2;
    let height = plane.height / 2;
    let len = checked_mul_usize(width, height, "pyramid downsample")?;
    let mut data = alloc_filled("motion_tracking_masks:pyramid", "pyramid level", len, 0f32)?;
    for y in 0..height {
        for x in 0..width {
            let a = plane.at(x * 2, y * 2);
            let b = plane.at(x * 2 + 1, y * 2);
            let c = plane.at(x * 2, y * 2 + 1);
            let d = plane.at(x * 2 + 1, y * 2 + 1);
            data[y * width + x] = (a + b + c + d) * 0.25;
        }
    }
    Ok(Plane {
        width,
        height,
        data,
    })
}

/// Builds the pyramid of one picture (coarsest level last), with checked
/// budget-accounted allocations.
fn build_pyramid(base: Plane, levels: usize) -> R<Vec<Plane>> {
    let mut out = Vec::new();
    out.try_reserve_exact(levels.max(1))
        .map_err(|e| format!("Could not allocate pyramid vector: {e}"))?;
    out.push(base);
    while out.len() < levels {
        let last = out.last().expect("a plane");
        if last.width / 2 < 4 || last.height / 2 < 4 {
            break;
        }
        let next = downsample(last)?;
        out.push(next);
    }
    Ok(out)
}

fn sample_plane(plane: &Plane, x: f64, y: f64) -> f32 {
    let xc = x.clamp(0.0, (plane.width - 1) as f64);
    let yc = y.clamp(0.0, (plane.height - 1) as f64);
    let x0 = xc.floor() as usize;
    let y0 = yc.floor() as usize;
    let x1 = (x0 + 1).min(plane.width - 1);
    let y1 = (y0 + 1).min(plane.height - 1);
    let fx = (xc - x0 as f64) as f32;
    let fy = (yc - y0 as f64) as f32;
    let top = plane.at(x0, y0) * (1.0 - fx) + plane.at(x1, y0) * fx;
    let bot = plane.at(x0, y1) * (1.0 - fx) + plane.at(x1, y1) * fx;
    top * (1.0 - fy) + bot * fy
}

fn window_texture(plane: &Plane, cx: f64, cy: f64, half: i32) -> f64 {
    let mut total = 0.0f64;
    let mut count = 0u32;
    for oy in -half..=half {
        for ox in -half..=half {
            let x = cx + ox as f64;
            let y = cy + oy as f64;
            if x < 1.0 || y < 1.0 || x >= (plane.width - 2) as f64 || y >= (plane.height - 2) as f64
            {
                continue;
            }
            let gx = sample_plane(plane, x + 1.0, y) - sample_plane(plane, x - 1.0, y);
            let gy = sample_plane(plane, x, y + 1.0) - sample_plane(plane, x, y - 1.0);
            total += f64::from((gx * gx + gy * gy).sqrt());
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        total / f64::from(count)
    }
}

/// Extracts a compact multi-level patch template around `(x, y)` on `pyramid`.
fn extract_template(pyramid: &[Plane], x: f64, y: f64, window: u64) -> R<PointTemplate> {
    let mut levels = Vec::new();
    levels
        .try_reserve_exact(pyramid.len())
        .map_err(|e| format!("Could not allocate patch template: {e}"))?;
    let base_half = i32::try_from(window / 2).unwrap_or(i32::MAX / 2).max(1);
    for (level, plane) in pyramid.iter().enumerate() {
        let scale = (1usize << level) as f64;
        let cx = if level == 0 { x } else { (x / scale).floor() };
        let cy = if level == 0 { y } else { (y / scale).floor() };
        let max_half = ((plane.width.min(plane.height) as i32) / 2).max(1);
        let half = (base_half >> level).max(1).min(max_half);
        let side = (half as usize) * 2 + 1;
        let len = checked_mul_usize(side, side, "patch template pixels")?;
        let mut pixels = alloc_filled(
            "motion_tracking_masks:template",
            "template pixels",
            len,
            0f32,
        )?;
        let mut valid = alloc_filled(
            "motion_tracking_masks:template",
            "template validity",
            len,
            0u8,
        )?;
        for oy in -half..=half {
            for ox in -half..=half {
                let rx = cx + ox as f64;
                let ry = cy + oy as f64;
                let idx = ((oy + half) as usize) * side + ((ox + half) as usize);
                if rx >= 0.0
                    && ry >= 0.0
                    && rx < (plane.width - 1) as f64
                    && ry < (plane.height - 1) as f64
                {
                    pixels[idx] = sample_plane(plane, rx, ry);
                    valid[idx] = 1;
                }
            }
        }
        let texture = if level == 0 {
            window_texture(plane, cx, cy, half.max(2))
        } else {
            0.0
        };
        levels.push(LevelTemplate {
            half,
            side,
            pixels,
            valid,
            texture,
        });
    }
    Ok(PointTemplate { levels })
}

/// Mean squared difference between a compact patch template and `target`
/// centred at `(cx + dx, cy + dy)`.
fn template_ssd(
    template: &LevelTemplate,
    target: &Plane,
    cx: f64,
    cy: f64,
    dx: i32,
    dy: i32,
) -> f64 {
    let half = template.half;
    let side = template.side;
    let mut total = 0.0f64;
    let mut count = 0u32;
    for oy in -half..=half {
        let row = ((oy + half) as usize) * side;
        for ox in -half..=half {
            let idx = row + ((ox + half) as usize);
            if template.valid[idx] == 0 {
                continue;
            }
            let tx = cx + ox as f64 + dx as f64;
            let ty = cy + oy as f64 + dy as f64;
            if tx < 0.0
                || ty < 0.0
                || tx >= (target.width - 1) as f64
                || ty >= (target.height - 1) as f64
            {
                total += 255.0 * 255.0;
                count += 1;
                continue;
            }
            let a = f64::from(template.pixels[idx]);
            let b = f64::from(sample_plane(target, tx, ty));
            let d = a - b;
            total += d * d;
            count += 1;
        }
    }
    if count == 0 {
        f64::INFINITY
    } else {
        total / f64::from(count)
    }
}

#[allow(clippy::too_many_arguments)]
fn best_offset_template(
    template: &LevelTemplate,
    target: &Plane,
    cx: f64,
    cy: f64,
    center_dx: i32,
    center_dy: i32,
    radius: i32,
    max_abs: i32,
) -> (i32, i32) {
    let room_x = (target.width as i32 / 2).saturating_sub(1).max(1);
    let room_y = (target.height as i32 / 2).saturating_sub(1).max(1);
    let limit = max_abs.min(room_x.max(room_y)).max(1);
    let radius = radius.min(limit).max(1);
    let cdx = center_dx.clamp(-limit, limit);
    let cdy = center_dy.clamp(-limit, limit);
    let mut best_x = cdx;
    let mut best_y = cdy;
    let mut best = template_ssd(template, target, cx, cy, cdx, cdy);
    let min_dy = (cdy - radius).max(-limit);
    let max_dy = (cdy + radius).min(limit);
    let min_dx = (cdx - radius).max(-limit);
    let max_dx = (cdx + radius).min(limit);
    for dy in min_dy..=max_dy {
        for dx in min_dx..=max_dx {
            if dx == cdx && dy == cdy {
                continue;
            }
            let ssd = template_ssd(template, target, cx, cy, dx, dy);
            if ssd < best {
                best = ssd;
                best_x = dx;
                best_y = dy;
            }
        }
    }
    (best_x, best_y)
}

fn subpixel_offset_template(
    template: &LevelTemplate,
    target: &Plane,
    cx: f64,
    cy: f64,
    bx: i32,
    by: i32,
) -> (f64, f64) {
    let centre = template_ssd(template, target, cx, cy, bx, by);
    let left = template_ssd(template, target, cx, cy, bx - 1, by);
    let right = template_ssd(template, target, cx, cy, bx + 1, by);
    let up = template_ssd(template, target, cx, cy, bx, by - 1);
    let down = template_ssd(template, target, cx, cy, bx, by + 1);
    let dx = if left - 2.0 * centre + right > 0.0 {
        0.5 * (left - right) / (left - 2.0 * centre + right)
    } else {
        0.0
    };
    let dy = if up - 2.0 * centre + down > 0.0 {
        0.5 * (up - down) / (up - 2.0 * centre + down)
    } else {
        0.0
    };
    (
        bx as f64 + dx.clamp(-0.5, 0.5),
        by as f64 + dy.clamp(-0.5, 0.5),
    )
}

/// Tracks one point template into `target` pyramid starting from seed `(x, y)`,
/// with optional search-radius multiplier for post-occlusion re-detection.
fn track_step_template(
    template: &PointTemplate,
    target: &[Plane],
    x: f64,
    y: f64,
    settings: &TrackSettings,
    radius_scale: u64,
) -> TrackSample {
    let depth = template.levels.len().min(target.len());
    let base_radius = settings
        .search_radius
        .saturating_mul(radius_scale.max(1))
        .min(i32::MAX as u64) as i32;
    let mut est_dx = 0.0f64;
    let mut est_dy = 0.0f64;
    for level in (0..depth).rev() {
        let scale = (1usize << level) as f64;
        let cx = if level == 0 { x } else { (x / scale).floor() };
        let cy = if level == 0 { y } else { (y / scale).floor() };
        let max_abs = (base_radius >> level).max(1);
        let level_radius = if level + 1 == depth {
            max_abs
        } else {
            4.min(max_abs)
        };
        let init_dx = (est_dx / scale).round() as i32;
        let init_dy = (est_dy / scale).round() as i32;
        let (bx, by) = best_offset_template(
            &template.levels[level],
            &target[level],
            cx,
            cy,
            init_dx,
            init_dy,
            level_radius,
            max_abs,
        );
        est_dx = bx as f64 * scale;
        est_dy = by as f64 * scale;
    }
    let finest_tpl = &template.levels[0];
    let finest_target = &target[0];
    // Dual-hypothesis check at full resolution: compare the coarse-to-fine
    // prediction against a local search around (0, 0) so small motions of
    // fine features are never derailed by coarse-level downsampling blur.
    let coarse_dx = est_dx.round() as i32;
    let coarse_dy = est_dy.round() as i32;
    let coarse_ssd = template_ssd(finest_tpl, finest_target, x, y, coarse_dx, coarse_dy);
    let local_r = base_radius.min(6).max(1);
    let (local_dx, local_dy) = best_offset_template(
        finest_tpl,
        finest_target,
        x,
        y,
        0,
        0,
        local_r,
        base_radius.max(1),
    );
    let local_ssd = template_ssd(finest_tpl, finest_target, x, y, local_dx, local_dy);
    let (mut offset_x, mut offset_y) = if local_ssd < coarse_ssd {
        (f64::from(local_dx), f64::from(local_dy))
    } else {
        (f64::from(coarse_dx), f64::from(coarse_dy))
    };
    for _ in 0..settings.max_iterations.max(1) {
        let bx = offset_x.round() as i32;
        let by = offset_y.round() as i32;
        let (sx, sy) = subpixel_offset_template(finest_tpl, finest_target, x, y, bx, by);
        let moved = (sx - offset_x).abs() + (sy - offset_y).abs();
        offset_x = sx;
        offset_y = sy;
        if moved < 1.0e-4 {
            break;
        }
    }
    let final_x = (x + offset_x).clamp(0.0, (finest_target.width - 1) as f64);
    let final_y = (y + offset_y).clamp(0.0, (finest_target.height - 1) as f64);
    let target_texture = window_texture(finest_target, final_x, final_y, finest_tpl.half.max(2));
    let texture = finest_tpl.texture.min(target_texture);
    let bx = offset_x.round() as i32;
    let by = offset_y.round() as i32;
    let mut centre = f64::INFINITY;
    let mut neighbour_best = f64::INFINITY;
    for dy in -1..=1i32 {
        for dx in -1..=1i32 {
            let ssd = template_ssd(finest_tpl, finest_target, x, y, bx + dx, by + dy);
            centre = centre.min(ssd);
            if dx != 0 || dy != 0 {
                neighbour_best = neighbour_best.min(ssd);
            }
        }
    }
    let sharpness = if neighbour_best.is_finite() && neighbour_best > 0.0 {
        (1.0 - centre / neighbour_best).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let texture_score = (texture / 16.0).clamp(0.0, 1.0);
    // Penalize severe absolute appearance mismatch so a wholly different
    // occluder does not score high confidence, while tolerating small sub-pixel
    // aliasing from rotating edges.
    let appearance_score = if centre.is_finite() {
        (1.0 / (1.0 + centre / (96.0 * 96.0))).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let mut confidence = (sharpness * 4.0).clamp(0.0, 1.0) * texture_score * appearance_score;
    let room = (finest_target.width as i32 / 4).max(1);
    if radius_scale == 1 && (offset_x.abs() >= room as f64 || offset_y.abs() >= room as f64) {
        confidence *= 0.5;
    }
    TrackSample {
        frame: 0,
        x: final_x,
        y: final_y,
        confidence,
        visible: true,
        redetected: false,
    }
}

/// The frames one direction visits, in order.
fn direction_frames(anchor: u64, total: u64, direction: &str, step: u64) -> Vec<u64> {
    let mut frames = Vec::new();
    match direction {
        "forward" => {
            let mut frame = anchor + step;
            while frame < total {
                frames.push(frame);
                frame += step;
            }
        }
        "backward" => {
            let mut frame = anchor;
            while frame >= step {
                frame -= step;
                frames.push(frame);
            }
        }
        _ => {
            let mut frame = anchor + step;
            while frame < total {
                frames.push(frame);
                frame += step;
            }
            let mut frame = anchor;
            while frame >= step {
                frame -= step;
                frames.push(frame);
            }
        }
    }
    frames
}

/// Streaming O(1)-frame tracker: tracks all wanted points (including region
/// corners) by loading one frame at a time from `PrecisionVideoReader`, keeping
/// only the anchor pyramid and the current frame's pyramid in RAM.
fn track_points_streaming(
    reader: &mut PrecisionVideoReader,
    color: ColorMetadata,
    anchor: u64,
    points: &[WantedPoint],
    settings: &TrackSettings,
    workers: usize,
) -> R<Vec<PointTrack>> {
    let total = reader.header().frame_count as u64;
    let levels = settings.pyramid_levels as usize;

    let anchor_frame = reader.load_frame(anchor as usize)?;
    let anchor_luma = luma_plane_precision(&anchor_frame, color)?;
    drop(anchor_frame);
    let anchor_pyramid = build_pyramid(anchor_luma, levels)?;

    let mut anchor_templates = Vec::new();
    anchor_templates
        .try_reserve_exact(points.len())
        .map_err(|e| format!("Could not allocate anchor templates: {e}"))?;
    for wanted in points {
        anchor_templates.push(extract_template(
            &anchor_pyramid,
            wanted.x,
            wanted.y,
            settings.window,
        )?);
    }

    let mut samples_per_point: Vec<Vec<TrackSample>> = vec![Vec::new(); points.len()];
    let mut occluded_per_point: Vec<Vec<u64>> = vec![Vec::new(); points.len()];

    let directions: &[&str] = match settings.direction.as_str() {
        "forward" => &["forward"],
        "backward" => &["backward"],
        _ => &["forward", "backward"],
    };

    let chunks = workers.min(points.len().max(1)).max(1);

    for direction in directions {
        let targets = direction_frames(anchor, total, direction, settings.step);
        if targets.is_empty() {
            continue;
        }
        let mut last_pos: Vec<(f64, f64)> = points.iter().map(|p| (p.x, p.y)).collect();
        let mut missed: Vec<u64> = vec![0u64; points.len()];
        let mut active_templates: Vec<PointTemplate> = Vec::new();
        active_templates
            .try_reserve_exact(points.len())
            .map_err(|e| format!("Could not allocate active templates: {e}"))?;
        for wanted in points {
            active_templates.push(extract_template(
                &anchor_pyramid,
                wanted.x,
                wanted.y,
                settings.window,
            )?);
        }

        for &frame in &targets {
            let decoded = reader.load_frame(frame as usize)?;
            let luma = luma_plane_precision(&decoded, color)?;
            drop(decoded);
            let target_pyramid = build_pyramid(luma, levels)?;

            let target_ref = &target_pyramid;
            let active_ref = &active_templates;
            let anchor_tpl_ref = &anchor_templates;
            let last_pos_ref = &last_pos;
            let missed_ref = &missed;

            let mut step_results: Vec<(usize, TrackSample)> = Vec::new();
            step_results
                .try_reserve_exact(points.len())
                .map_err(|e| format!("Could not allocate step results: {e}"))?;

            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(chunks);
                for chunk in 0..chunks {
                    handles.push(scope.spawn(move || {
                        let mut local = Vec::new();
                        for index in (chunk..points.len()).step_by(chunks) {
                            let (lx, ly) = last_pos_ref[index];
                            let miss = missed_ref[index];
                            let radius_scale = (miss + 1).min(4);
                            let mut sample = track_step_template(
                                &active_ref[index],
                                target_ref,
                                lx,
                                ly,
                                settings,
                                radius_scale,
                            );
                            if miss > 0 && sample.confidence < settings.confidence_floor {
                                let redetect = track_step_template(
                                    &anchor_tpl_ref[index],
                                    target_ref,
                                    lx,
                                    ly,
                                    settings,
                                    radius_scale,
                                );
                                if redetect.confidence > sample.confidence {
                                    sample = redetect;
                                }
                            }
                            if miss > 0 && sample.confidence >= settings.confidence_floor {
                                sample.redetected = true;
                            }
                            sample.frame = frame;
                            local.push((index, sample));
                        }
                        local
                    }));
                }
                for handle in handles {
                    if let Ok(local) = handle.join() {
                        step_results.extend(local);
                    }
                }
            });

            for (index, sample) in step_results {
                if sample.confidence < settings.confidence_floor {
                    missed[index] = missed[index].saturating_add(1);
                    occluded_per_point[index].push(frame);
                    continue;
                }
                last_pos[index] = (sample.x, sample.y);
                missed[index] = 0;
                samples_per_point[index].push(sample);
                active_templates[index] = extract_template(
                    &target_pyramid,
                    last_pos[index].0,
                    last_pos[index].1,
                    settings.window,
                )?;
            }
        }
    }

    let mut tracks = Vec::new();
    tracks
        .try_reserve_exact(points.len())
        .map_err(|e| format!("Could not allocate point tracks: {e}"))?;
    for (index, wanted) in points.iter().enumerate() {
        let mut ordered = Vec::new();
        ordered
            .try_reserve_exact(samples_per_point[index].len() + 1)
            .map_err(|e| format!("Could not allocate ordered samples: {e}"))?;
        ordered.push(TrackSample {
            frame: anchor,
            x: wanted.x,
            y: wanted.y,
            confidence: 1.0,
            visible: true,
            redetected: false,
        });
        ordered.extend(samples_per_point[index].drain(..));
        ordered.sort_by_key(|s| s.frame);
        ordered.dedup_by_key(|s| s.frame);

        let mut occluded = std::mem::take(&mut occluded_per_point[index]);
        occluded.sort_unstable();
        occluded.dedup();
        tracks.push(PointTrack {
            id: wanted.id.clone(),
            anchor_x: wanted.x,
            anchor_y: wanted.y,
            samples: ordered,
            occluded_frames: occluded,
        });
    }
    Ok(tracks)
}

/// The least-squares similarity transform that carries the base corners onto
/// the observed corners: a complex scale and rotation plus a translation.
fn fit_similarity(base: &[[f64; 2]], observed: &[[f64; 2]]) -> (f64, (f64, f64, f64, f64)) {
    let count = base.len().min(observed.len());
    if count == 0 {
        return (f64::INFINITY, (1.0, 0.0, 0.0, 0.0));
    }
    let mut base_sum = [0.0f64; 2];
    let mut observed_sum = [0.0f64; 2];
    for index in 0..count {
        base_sum[0] += base[index][0];
        base_sum[1] += base[index][1];
        observed_sum[0] += observed[index][0];
        observed_sum[1] += observed[index][1];
    }
    let base_mean = [base_sum[0] / count as f64, base_sum[1] / count as f64];
    let observed_mean = [
        observed_sum[0] / count as f64,
        observed_sum[1] / count as f64,
    ];
    let mut numerator_re = 0.0f64;
    let mut numerator_im = 0.0f64;
    let mut denominator = 0.0f64;
    for index in 0..count {
        let bz = [base[index][0] - base_mean[0], base[index][1] - base_mean[1]];
        let oz = [
            observed[index][0] - observed_mean[0],
            observed[index][1] - observed_mean[1],
        ];
        numerator_re += oz[0] * bz[0] + oz[1] * bz[1];
        numerator_im += oz[1] * bz[0] - oz[0] * bz[1];
        denominator += bz[0] * bz[0] + bz[1] * bz[1];
    }
    if denominator <= 0.0 {
        return (f64::INFINITY, (1.0, 0.0, 0.0, 0.0));
    }
    let scale_re = numerator_re / denominator;
    let scale_im = numerator_im / denominator;
    let translation_x = observed_mean[0] - (scale_re * base_mean[0] - scale_im * base_mean[1]);
    let translation_y = observed_mean[1] - (scale_re * base_mean[1] + scale_im * base_mean[0]);
    let mut error = 0.0f64;
    for index in 0..count {
        let x = scale_re * base[index][0] - scale_im * base[index][1] + translation_x;
        let y = scale_re * base[index][1] + scale_im * base[index][0] + translation_y;
        let dx = x - observed[index][0];
        let dy = y - observed[index][1];
        error += dx * dx + dy * dy;
    }
    (
        (error / count as f64).sqrt(),
        (scale_re, scale_im, translation_x, translation_y),
    )
}

fn similarity_rotation_deg(sim: (f64, f64, f64, f64)) -> f64 {
    sim.1.atan2(sim.0).to_degrees()
}

fn similarity_scale(sim: (f64, f64, f64, f64)) -> f64 {
    sim.0.hypot(sim.1)
}

fn wrap_pi(mut angle: f64) -> f64 {
    let pi = std::f64::consts::PI;
    while angle > pi {
        angle -= 2.0 * pi;
    }
    while angle < -pi {
        angle += 2.0 * pi;
    }
    angle
}

/// Assembles `RegionTrack`s from tracked corner point tracks.
fn assemble_region_tracks(
    regions: &[WantedRegion],
    corner_tracks: &[PointTrack],
) -> Vec<RegionTrack> {
    let mut out = Vec::with_capacity(regions.len());
    let mut cursor = 0usize;
    for region in regions {
        let slice = &corner_tracks[cursor..cursor + region.corners.len()];
        cursor += region.corners.len();
        let frames_seen: BTreeSet<u64> = slice
            .iter()
            .flat_map(|track| track.samples.iter().map(|sample| sample.frame))
            .collect();
        let mut samples = Vec::new();
        for frame in frames_seen {
            let mut matched_base = Vec::with_capacity(region.corners.len());
            let mut matched_obs = Vec::with_capacity(region.corners.len());
            let mut observed_slots: Vec<Option<[f64; 2]>> = vec![None; region.corners.len()];
            let mut confidence_sum = 0.0;
            let mut count = 0u32;
            for (c_idx, track) in slice.iter().enumerate() {
                if let Some(sample) = track.samples.iter().find(|sample| sample.frame == frame) {
                    let pt = [sample.x, sample.y];
                    observed_slots[c_idx] = Some(pt);
                    matched_base.push(region.corners[c_idx]);
                    matched_obs.push(pt);
                    confidence_sum += sample.confidence;
                    count += 1;
                }
            }
            if matched_base.len() < 2 {
                continue;
            }
            let (fit_error, sim) = fit_similarity(&matched_base, &matched_obs);
            let corners: Vec<[f64; 2]> = observed_slots
                .into_iter()
                .enumerate()
                .map(|(c_idx, slot)| {
                    slot.unwrap_or_else(|| {
                        let b = region.corners[c_idx];
                        [
                            sim.0 * b[0] - sim.1 * b[1] + sim.2,
                            sim.0 * b[1] + sim.1 * b[0] + sim.3,
                        ]
                    })
                })
                .collect();
            let confidence = if count == 0 {
                0.0
            } else {
                confidence_sum / f64::from(count)
            };
            samples.push(RegionSample {
                frame,
                corners,
                confidence,
                fit_error,
                rotation_deg: similarity_rotation_deg(sim),
                scale: similarity_scale(sim),
            });
        }
        samples.sort_by_key(|sample| sample.frame);
        out.push(RegionTrack {
            id: region.id.clone(),
            base: region.corners.clone(),
            samples,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// Masks
// ---------------------------------------------------------------------------

/// One control point of a bezier or polygon mask.
#[derive(Clone, Copy, Debug, PartialEq)]
struct MaskPoint {
    x: f64,
    y: f64,
    in_x: Option<f64>,
    in_y: Option<f64>,
    out_x: Option<f64>,
    out_y: Option<f64>,
}

/// One keyframe of a mask attribute run.
#[derive(Clone, Debug)]
struct MaskKeyframe {
    frame: u64,
    offset_x: f64,
    offset_y: f64,
    rotation: Option<f64>,
    feather: Option<f64>,
    expansion: Option<f64>,
    opacity: Option<f64>,
    easing: String,
}

/// The effect one mask carries.
#[derive(Clone, Debug)]
struct MaskEffect {
    kind: String,
    region: String,
    radius: Option<u64>,
    amount: Option<f64>,
    brightness: f64,
    contrast: f64,
    gamma: f64,
    temperature: f64,
    saturation: f64,
    color: [u8; 3],
}

/// One drawn mask.
#[derive(Clone, Debug)]
struct Mask {
    id: String,
    shape: String,
    closed: bool,
    points: Vec<MaskPoint>,
    rect: Option<[f64; 4]>,
    ellipse: Option<[f64; 4]>,
    rotation: f64,
    feather: Option<f64>,
    expansion: Option<f64>,
    invert: bool,
    opacity: Option<f64>,
    track_point: Option<String>,
    track_region: Option<String>,
    offset_x: f64,
    offset_y: f64,
    keyframes: Vec<MaskKeyframe>,
    effect: Option<MaskEffect>,
}

fn parse_mask_list(value: &Value) -> R<Vec<Mask>> {
    let value = json_list(value)?;
    let items: &Vec<Value> = match &value {
        Value::Array(items) => items,
        Value::Object(object) => object
            .get("masks")
            .and_then(Value::as_array)
            .ok_or("The masks object carries no masks array")?,
        other => return Err(format!("The masks to draw must be a list, got {other}")),
    };
    let mut out = Vec::new();
    out.try_reserve_exact(items.len())
        .map_err(|e| format!("Could not allocate mask list: {e}"))?;
    for (index, item) in items.iter().enumerate() {
        out.push(parse_mask(item, index)?);
    }
    Ok(out)
}

fn parse_mask(value: &Value, index: usize) -> R<Mask> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("Mask {index} must be an object"))?;
    let id = match object.get("id") {
        None | Some(Value::Null) => format!("m{}", index + 1),
        Some(Value::String(text)) if !text.trim().is_empty() => text.trim().to_owned(),
        Some(Value::String(_)) => return Err(format!("Mask {index} has a blank id")),
        Some(other) => return Err(format!("The id of mask {index} must be text, got {other}")),
    };
    let shape = match object.get("shape") {
        Some(Value::String(text)) => {
            let lower = text.trim().to_ascii_lowercase();
            if SHAPES.contains(&lower.as_str()) {
                lower
            } else {
                return Err(format!(
                    "The shape of mask {id} must be one of {}: {lower}",
                    SHAPES.join(", ")
                ));
            }
        }
        None => {
            return Err(format!(
                "Mask {id} has no shape: one of {}",
                SHAPES.join(", ")
            ))
        }
        Some(other) => return Err(format!("The shape of mask {id} must be text, got {other}")),
    };
    let closed = boolean_of(object, "closed", true)?;
    let mut points = Vec::new();
    if matches!(shape.as_str(), "bezier" | "polygon") {
        let minimum = if shape == "polygon" { 3 } else { 2 };
        let list = object
            .get("points")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("The {shape} mask {id} carries no points"))?;
        if list.len() < minimum {
            return Err(format!(
                "The {shape} mask {id} needs at least {minimum} points"
            ));
        }
        for (point_index, item) in list.iter().enumerate() {
            let point = item.as_object().ok_or_else(|| {
                format!("Mask {id} point {point_index} must be an object with x and y")
            })?;
            let x = point_number(point, "x", point_index)?;
            let y = point_number(point, "y", point_index)?;
            let (in_x, in_y) = optional_pair(point, "in")?;
            let (out_x, out_y) = optional_pair(point, "out")?;
            points.push(MaskPoint {
                x,
                y,
                in_x,
                in_y,
                out_x,
                out_y,
            });
        }
    }
    let mut shape_rotation: Option<f64> = None;
    let rect = match object.get("rect") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let rect = value
                .as_object()
                .ok_or("The rectangle of a mask must be an object")?;
            let x = number_of(rect, "x", 0.0)?;
            let y = number_of(rect, "y", 0.0)?;
            let width = number_of(rect, "width", 0.0)?;
            let height = number_of(rect, "height", 0.0)?;
            if width <= 0.0 || height <= 0.0 {
                return Err(format!(
                    "The rectangle of mask {id} must have positive size"
                ));
            }
            if let Some(rot) = optional_number(rect, "rotation")? {
                shape_rotation = Some(rot);
            }
            Some([x, y, width, height])
        }
    };
    let ellipse = match object.get("ellipse") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let ellipse = value
                .as_object()
                .ok_or("The ellipse of a mask must be an object")?;
            let cx = number_of(ellipse, "cx", 0.0)?;
            let cy = number_of(ellipse, "cy", 0.0)?;
            let rx = number_of(ellipse, "rx", 0.0)?;
            let ry = number_of(ellipse, "ry", 0.0)?;
            if rx <= 0.0 || ry <= 0.0 {
                return Err(format!("The ellipse of mask {id} must have positive radii"));
            }
            if let Some(rot) = optional_number(ellipse, "rotation")? {
                shape_rotation = Some(rot);
            }
            Some([cx, cy, rx, ry])
        }
    };
    match shape.as_str() {
        "rectangle" if rect.is_none() => {
            return Err(format!("The rectangle mask {id} carries no rect"))
        }
        "ellipse" if ellipse.is_none() => {
            return Err(format!("The ellipse mask {id} carries no ellipse"))
        }
        _ => {}
    }
    let top_rotation = optional_number(object, "rotation")?;
    let rotation = match (top_rotation, shape_rotation) {
        (Some(a), Some(b)) if (a - b).abs() > 1e-9 => {
            return Err(format!(
                "Mask {id} specifies conflicting rotation values on the mask and its shape"
            ))
        }
        (Some(a), _) => a,
        (None, Some(b)) => b,
        (None, None) => 0.0,
    };
    let feather = optional_number(object, "feather")?;
    if let Some(feather) = feather {
        if feather < 0.0 {
            return Err(format!("The feather of mask {id} must not be negative"));
        }
    }
    let expansion = optional_number(object, "expansion")?;
    let invert = boolean_of(object, "invert", false)?;
    let opacity = optional_number(object, "opacity")?;
    if let Some(opacity) = opacity {
        if !(0.0..=1.0).contains(&opacity) {
            return Err(format!("The opacity of mask {id} must sit between 0 and 1"));
        }
    }
    let (track_point, track_region) = match object.get("track") {
        None | Some(Value::Null) => (None, None),
        Some(Value::String(text)) if !text.trim().is_empty() => {
            (Some(text.trim().to_owned()), None)
        }
        Some(Value::String(_)) => return Err(format!("The track of mask {id} must not be blank")),
        Some(value) => {
            let track = value
                .as_object()
                .ok_or_else(|| format!("The track of mask {id} must be an object, got {value}"))?;
            let point = track
                .get("point")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            let region = track
                .get("region")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned);
            if point.is_none() && region.is_none() {
                return Err(format!(
                    "The track of mask {id} must name a point or a region"
                ));
            }
            if point.is_some() && region.is_some() {
                return Err(format!(
                    "The track of mask {id} must name one point or one region, not both"
                ));
            }
            (point, region)
        }
    };
    let (offset_x, offset_y) = match object.get("offset") {
        None | Some(Value::Null) => (0.0, 0.0),
        Some(value) => {
            let offset = value
                .as_object()
                .ok_or_else(|| format!("The offset of mask {id} must be an object, got {value}"))?;
            (number_of(offset, "x", 0.0)?, number_of(offset, "y", 0.0)?)
        }
    };
    let mut keyframes = Vec::new();
    if let Some(Value::Array(items)) = object.get("keyframes") {
        for (keyframe_index, item) in items.iter().enumerate() {
            let keyframe = item
                .as_object()
                .ok_or_else(|| format!("Mask {id} keyframe {keyframe_index} must be an object"))?;
            let frame = whole_of(keyframe, "frame", 0)?;
            let (offset_x, offset_y) = match keyframe.get("offset") {
                None | Some(Value::Null) => (0.0, 0.0),
                Some(value) => {
                    let offset = value.as_object().ok_or_else(|| {
                        format!(
                            "Mask {id} keyframe {keyframe_index} offset must be an object, got {value}"
                        )
                    })?;
                    (number_of(offset, "x", 0.0)?, number_of(offset, "y", 0.0)?)
                }
            };
            let rotation = optional_number(keyframe, "rotation")?;
            let feather = optional_number(keyframe, "feather")?;
            if let Some(f) = feather {
                if f < 0.0 {
                    return Err(format!(
                        "Mask {id} keyframe {keyframe_index} feather must not be negative"
                    ));
                }
            }
            let expansion = optional_number(keyframe, "expansion")?;
            let opacity = optional_number(keyframe, "opacity")?;
            if let Some(o) = opacity {
                if !(0.0..=1.0).contains(&o) {
                    return Err(format!(
                        "Mask {id} keyframe {keyframe_index} opacity must sit between 0 and 1"
                    ));
                }
            }
            let easing = match keyframe.get("easing") {
                None | Some(Value::Null) => "linear".to_owned(),
                Some(Value::String(text)) => {
                    let lower = text.trim().to_ascii_lowercase();
                    if EASINGS.contains(&lower.as_str()) {
                        lower
                    } else {
                        return Err(format!(
                            "The easing of mask {id} keyframe {keyframe_index} must be one of {}: {lower}",
                            EASINGS.join(", ")
                        ));
                    }
                }
                Some(other) => {
                    return Err(format!(
                    "The easing of mask {id} keyframe {keyframe_index} must be text, got {other}"
                ))
                }
            };
            keyframes.push(MaskKeyframe {
                frame,
                offset_x,
                offset_y,
                rotation,
                feather,
                expansion,
                opacity,
                easing,
            });
        }
        keyframes.sort_by_key(|keyframe| keyframe.frame);
        let mut previous = None;
        for keyframe in &keyframes {
            if previous == Some(keyframe.frame) {
                return Err(format!(
                    "Mask {id} carries two keyframes at frame {}",
                    keyframe.frame
                ));
            }
            previous = Some(keyframe.frame);
        }
    }
    let effect = match object.get("effect") {
        None | Some(Value::Null) => None,
        Some(value) => Some(parse_effect(value, &id)?),
    };
    Ok(Mask {
        id,
        shape,
        closed,
        points,
        rect,
        ellipse,
        rotation,
        feather,
        expansion,
        invert,
        opacity,
        track_point,
        track_region,
        offset_x,
        offset_y,
        keyframes,
        effect,
    })
}

fn optional_pair(object: &Map<String, Value>, key: &str) -> R<(Option<f64>, Option<f64>)> {
    let x_key = format!("{key}_x");
    let y_key = format!("{key}_y");
    let has_x = object.get(&x_key).is_some_and(|v| !v.is_null());
    let has_y = object.get(&y_key).is_some_and(|v| !v.is_null());
    if has_x != has_y {
        return Err(format!("The {key} handle needs both {x_key} and {y_key}"));
    }
    if has_x {
        Ok((
            Some(number_of(object, &x_key, 0.0)?),
            Some(number_of(object, &y_key, 0.0)?),
        ))
    } else {
        Ok((None, None))
    }
}

fn parse_effect(value: &Value, mask_id: &str) -> R<MaskEffect> {
    let object = value
        .as_object()
        .ok_or_else(|| format!("The effect of mask {mask_id} must be an object"))?;
    let kind = match object.get("kind") {
        Some(Value::String(text)) => {
            let lower = text.trim().to_ascii_lowercase();
            if EFFECTS.contains(&lower.as_str()) {
                lower
            } else {
                return Err(format!(
                    "The effect of mask {mask_id} must be one of {}: {lower}",
                    EFFECTS.join(", ")
                ));
            }
        }
        None => {
            return Err(format!(
                "The effect of mask {mask_id} has no kind: one of {}",
                EFFECTS.join(", ")
            ))
        }
        Some(other) => {
            return Err(format!(
                "The effect kind of mask {mask_id} must be text, got {other}"
            ))
        }
    };
    let region = choice_of(object, "region", "inside", &["inside", "outside"])?;
    let radius = optional_whole(object, "radius")?;
    let amount = optional_number(object, "amount")?;
    if let Some(amount) = amount {
        if amount < 0.0 {
            return Err(format!(
                "The sharpen amount of mask {mask_id} must not be negative"
            ));
        }
    }
    let brightness = number_of(object, "brightness", 0.0)?;
    let contrast = number_of(object, "contrast", 0.0)?;
    let gamma = number_of(object, "gamma", 1.0)?;
    if !(0.01..=10.0).contains(&gamma) {
        return Err(format!(
            "The gamma of mask {mask_id} must sit between 0.01 and 10"
        ));
    }
    let temperature = number_of(object, "temperature", 0.0)?;
    let saturation = number_of(object, "saturation", 0.0)?;
    let color = match object.get("color") {
        None | Some(Value::Null) => [255, 255, 255],
        Some(value) => {
            let color = value.as_object().ok_or_else(|| {
                format!("The color of mask {mask_id} must be an object, got {value}")
            })?;
            let red = whole_of(color, "red", 255)?;
            let green = whole_of(color, "green", 255)?;
            let blue = whole_of(color, "blue", 255)?;
            if red > 255 || green > 255 || blue > 255 {
                return Err(format!(
                    "The color channels of mask {mask_id} must sit between 0 and 255"
                ));
            }
            [red as u8, green as u8, blue as u8]
        }
    };
    Ok(MaskEffect {
        kind,
        region,
        radius,
        amount,
        brightness,
        contrast,
        gamma,
        temperature,
        saturation,
        color,
    })
}

impl Mask {
    fn to_json(&self) -> Value {
        let mut object = Map::new();
        object.insert("id".into(), json!(self.id));
        object.insert("shape".into(), json!(self.shape));
        object.insert("closed".into(), json!(self.closed));
        if !self.points.is_empty() {
            let points: Vec<Value> = self
                .points
                .iter()
                .map(|point| {
                    let mut item = Map::new();
                    item.insert("x".into(), json!(point.x));
                    item.insert("y".into(), json!(point.y));
                    if let (Some(x), Some(y)) = (point.out_x, point.out_y) {
                        item.insert("out_x".into(), json!(x));
                        item.insert("out_y".into(), json!(y));
                    }
                    if let (Some(x), Some(y)) = (point.in_x, point.in_y) {
                        item.insert("in_x".into(), json!(x));
                        item.insert("in_y".into(), json!(y));
                    }
                    Value::Object(item)
                })
                .collect();
            object.insert("points".into(), Value::Array(points));
        }
        if let Some(rect) = self.rect {
            let mut r = Map::new();
            r.insert("x".into(), json!(rect[0]));
            r.insert("y".into(), json!(rect[1]));
            r.insert("width".into(), json!(rect[2]));
            r.insert("height".into(), json!(rect[3]));
            if self.rotation != 0.0 {
                r.insert("rotation".into(), json!(self.rotation));
            }
            object.insert("rect".into(), Value::Object(r));
        }
        if let Some(ellipse) = self.ellipse {
            let mut e = Map::new();
            e.insert("cx".into(), json!(ellipse[0]));
            e.insert("cy".into(), json!(ellipse[1]));
            e.insert("rx".into(), json!(ellipse[2]));
            e.insert("ry".into(), json!(ellipse[3]));
            if self.rotation != 0.0 {
                e.insert("rotation".into(), json!(self.rotation));
            }
            object.insert("ellipse".into(), Value::Object(e));
        }
        if self.rotation != 0.0 {
            object.insert("rotation".into(), json!(self.rotation));
        }
        if let Some(feather) = self.feather {
            object.insert("feather".into(), json!(feather));
        }
        if let Some(expansion) = self.expansion {
            object.insert("expansion".into(), json!(expansion));
        }
        object.insert("invert".into(), json!(self.invert));
        if let Some(opacity) = self.opacity {
            object.insert("opacity".into(), json!(opacity));
        }
        if let Some(point) = &self.track_point {
            object.insert("track".into(), json!({"point": point}));
        }
        if let Some(region) = &self.track_region {
            object.insert("track".into(), json!({"region": region}));
        }
        if self.offset_x != 0.0 || self.offset_y != 0.0 {
            object.insert(
                "offset".into(),
                json!({"x": self.offset_x, "y": self.offset_y}),
            );
        }
        if !self.keyframes.is_empty() {
            let keyframes: Vec<Value> = self
                .keyframes
                .iter()
                .map(|keyframe| {
                    let mut item = Map::new();
                    item.insert("frame".into(), json!(keyframe.frame));
                    item.insert(
                        "offset".into(),
                        json!({"x": keyframe.offset_x, "y": keyframe.offset_y}),
                    );
                    if let Some(rotation) = keyframe.rotation {
                        item.insert("rotation".into(), json!(rotation));
                    }
                    if let Some(feather) = keyframe.feather {
                        item.insert("feather".into(), json!(feather));
                    }
                    if let Some(expansion) = keyframe.expansion {
                        item.insert("expansion".into(), json!(expansion));
                    }
                    if let Some(opacity) = keyframe.opacity {
                        item.insert("opacity".into(), json!(opacity));
                    }
                    item.insert("easing".into(), json!(keyframe.easing));
                    Value::Object(item)
                })
                .collect();
            object.insert("keyframes".into(), Value::Array(keyframes));
        }
        if let Some(effect) = &self.effect {
            let mut item = Map::new();
            item.insert("kind".into(), json!(effect.kind));
            item.insert("region".into(), json!(effect.region));
            if let Some(radius) = effect.radius {
                item.insert("radius".into(), json!(radius));
            }
            if let Some(amount) = effect.amount {
                item.insert("amount".into(), json!(amount));
            }
            item.insert("brightness".into(), json!(effect.brightness));
            item.insert("contrast".into(), json!(effect.contrast));
            item.insert("gamma".into(), json!(effect.gamma));
            item.insert("temperature".into(), json!(effect.temperature));
            item.insert("saturation".into(), json!(effect.saturation));
            item.insert(
                "color".into(),
                json!({"red": effect.color[0], "green": effect.color[1], "blue": effect.color[2]}),
            );
            object.insert("effect".into(), Value::Object(item));
        }
        Value::Object(object)
    }
}

/// The mask document on disk.
fn mask_document(masks: &[Mask]) -> Value {
    let items: Vec<Value> = masks.iter().map(Mask::to_json).collect();
    json!({"masks": items})
}

// ---------------------------------------------------------------------------
// Keyframes and tracking follow
// ---------------------------------------------------------------------------

/// The built-in mask attribute defaults one render honours.
#[derive(Clone, Copy)]
struct MaskDefaults {
    feather: f64,
    expansion: f64,
    opacity: f64,
    blur_radius: u64,
    sharpen_amount: f64,
}

/// The interpolated state of one mask at one frame.
#[derive(Clone, Copy, Debug)]
struct MaskFrameState {
    offset_x: f64,
    offset_y: f64,
    rotation_deg: f64,
    feather: f64,
    expansion: f64,
    opacity: f64,
    /// The similarity transform carried by a tracked region.
    similarity: Option<(f64, f64, f64, f64)>,
    /// The translation carried by a tracked point.
    follow: Option<(f64, f64)>,
}

impl MaskFrameState {
    fn effective_rotation_deg(&self) -> f64 {
        let sim_rot = self.similarity.map(similarity_rotation_deg).unwrap_or(0.0);
        self.rotation_deg + sim_rot
    }
}

fn easing_curve(name: &str) -> BezierCurve {
    match name {
        "hold" => BezierCurve {
            x1: 1.0,
            y1: 0.0,
            x2: 1.0,
            y2: 1.0,
        },
        "ease_in" => BezierCurve::ease_in(),
        "ease_out" => BezierCurve::ease_out(),
        "ease_in_out" => BezierCurve::ease_in_out(),
        _ => BezierCurve::linear(),
    }
}

fn interpolate(a: f64, b: f64, easing: &str, u: f64) -> f64 {
    if easing == "hold" {
        return a;
    }
    let shaped = easing_curve(easing).value_at(u.clamp(0.0, 1.0));
    a + (b - a) * shaped
}

/// The state one mask holds at one frame.
fn mask_state(
    mask: &Mask,
    frame: u64,
    points: &HashMap<String, PointTrack>,
    regions: &HashMap<String, RegionTrack>,
    defaults: &MaskDefaults,
) -> R<MaskFrameState> {
    let base_feather = mask.feather.unwrap_or(defaults.feather);
    let base_expansion = mask.expansion.unwrap_or(defaults.expansion);
    let base_opacity = mask.opacity.unwrap_or(defaults.opacity);
    let base_rotation = mask.rotation;
    let mut offset_x = mask.offset_x;
    let mut offset_y = mask.offset_y;
    let mut rotation_deg = base_rotation;
    let mut feather = base_feather;
    let mut expansion = base_expansion;
    let mut opacity = base_opacity;
    if !mask.keyframes.is_empty() {
        let keyframes = &mask.keyframes;
        if frame <= keyframes[0].frame {
            let first = &keyframes[0];
            offset_x = first.offset_x;
            offset_y = first.offset_y;
            if let Some(value) = first.rotation {
                rotation_deg = value;
            }
            if let Some(value) = first.feather {
                feather = value;
            }
            if let Some(value) = first.expansion {
                expansion = value;
            }
            if let Some(value) = first.opacity {
                opacity = value;
            }
        } else if frame >= keyframes[keyframes.len() - 1].frame {
            let last = &keyframes[keyframes.len() - 1];
            offset_x = last.offset_x;
            offset_y = last.offset_y;
            if let Some(value) = last.rotation {
                rotation_deg = value;
            }
            if let Some(value) = last.feather {
                feather = value;
            }
            if let Some(value) = last.expansion {
                expansion = value;
            }
            if let Some(value) = last.opacity {
                opacity = value;
            }
        } else {
            let position = keyframes
                .iter()
                .position(|keyframe| keyframe.frame >= frame)
                .expect("a keyframe at or after the frame");
            let start = &keyframes[position - 1];
            let end = &keyframes[position];
            let span = ((end.frame - start.frame) as f64).max(1.0);
            let u = ((frame as f64) - (start.frame as f64)) / span;
            offset_x = interpolate(start.offset_x, end.offset_x, &start.easing, u);
            offset_y = interpolate(start.offset_y, end.offset_y, &start.easing, u);
            rotation_deg = interpolate(
                start.rotation.unwrap_or(base_rotation),
                end.rotation.unwrap_or(base_rotation),
                &start.easing,
                u,
            );
            feather = interpolate(
                start.feather.unwrap_or(base_feather),
                end.feather.unwrap_or(base_feather),
                &start.easing,
                u,
            );
            expansion = interpolate(
                start.expansion.unwrap_or(base_expansion),
                end.expansion.unwrap_or(base_expansion),
                &start.easing,
                u,
            );
            opacity = interpolate(
                start.opacity.unwrap_or(base_opacity),
                end.opacity.unwrap_or(base_opacity),
                &start.easing,
                u,
            );
        }
    }
    let mut similarity = None;
    let mut follow = None;
    if let Some(point_id) = &mask.track_point {
        let track = points.get(point_id).ok_or_else(|| {
            format!(
                "Mask {} follows the tracked point {point_id}, which the track data does not carry",
                mask.id
            )
        })?;
        follow = Some(point_follow(track, frame));
    }
    if let Some(region_id) = &mask.track_region {
        let track = regions.get(region_id).ok_or_else(|| {
            format!(
                "Mask {} follows the tracked region {region_id}, which the track data does not carry",
                mask.id
            )
        })?;
        similarity = Some(region_follow(track, frame));
    }
    Ok(MaskFrameState {
        offset_x,
        offset_y,
        rotation_deg,
        feather,
        expansion,
        opacity,
        similarity,
        follow,
    })
}

/// The translation a tracked point carries at one frame.
fn point_follow(track: &PointTrack, frame: u64) -> (f64, f64) {
    let samples = &track.samples;
    if samples.is_empty() {
        return (0.0, 0.0);
    }
    let (x, y) = if frame <= samples[0].frame {
        (samples[0].x, samples[0].y)
    } else if frame >= samples[samples.len() - 1].frame {
        let last = &samples[samples.len() - 1];
        (last.x, last.y)
    } else {
        let position = samples
            .iter()
            .position(|sample| sample.frame >= frame)
            .expect("a sample at or after the frame");
        let start = &samples[position - 1];
        let end = &samples[position];
        let span = ((end.frame - start.frame) as f64).max(1.0);
        let u = ((frame as f64) - (start.frame as f64)) / span;
        (
            start.x + (end.x - start.x) * u,
            start.y + (end.y - start.y) * u,
        )
    };
    (x - track.anchor_x, y - track.anchor_y)
}

/// The similarity transform a tracked region carries at one frame, interpolating
/// scale linearly and rotation along the shortest angular arc so large rotations
/// never collapse scale.
fn region_follow(track: &RegionTrack, frame: u64) -> (f64, f64, f64, f64) {
    let samples = &track.samples;
    if samples.is_empty() {
        return (1.0, 0.0, 0.0, 0.0);
    }
    if frame <= samples[0].frame {
        return fit_similarity(&track.base, &samples[0].corners).1;
    }
    if frame >= samples[samples.len() - 1].frame {
        let last = &samples[samples.len() - 1];
        return fit_similarity(&track.base, &last.corners).1;
    }
    let position = samples
        .iter()
        .position(|sample| sample.frame >= frame)
        .expect("a sample at or after the frame");
    let start = &samples[position - 1];
    let end = &samples[position];
    let start_fit = fit_similarity(&track.base, &start.corners).1;
    let end_fit = fit_similarity(&track.base, &end.corners).1;
    let span = ((end.frame - start.frame) as f64).max(1.0);
    let u = ((frame as f64) - (start.frame as f64)) / span;

    let base_centroid = if track.base.is_empty() {
        [0.0, 0.0]
    } else {
        let n = track.base.len() as f64;
        let sx: f64 = track.base.iter().map(|p| p[0]).sum();
        let sy: f64 = track.base.iter().map(|p| p[1]).sum();
        [sx / n, sy / n]
    };
    let start_c = [
        start_fit.0 * base_centroid[0] - start_fit.1 * base_centroid[1] + start_fit.2,
        start_fit.0 * base_centroid[1] + start_fit.1 * base_centroid[0] + start_fit.3,
    ];
    let end_c = [
        end_fit.0 * base_centroid[0] - end_fit.1 * base_centroid[1] + end_fit.2,
        end_fit.0 * base_centroid[1] + end_fit.1 * base_centroid[0] + end_fit.3,
    ];
    let interp_c = [
        start_c[0] + (end_c[0] - start_c[0]) * u,
        start_c[1] + (end_c[1] - start_c[1]) * u,
    ];

    let s0 = start_fit.0.hypot(start_fit.1);
    let s1 = end_fit.0.hypot(end_fit.1);
    let scale = s0 + (s1 - s0) * u;
    let a0 = start_fit.1.atan2(start_fit.0);
    let a1 = end_fit.1.atan2(end_fit.0);
    let angle = a0 + wrap_pi(a1 - a0) * u;
    let re = scale * angle.cos();
    let im = scale * angle.sin();
    let tx = interp_c[0] - (re * base_centroid[0] - im * base_centroid[1]);
    let ty = interp_c[1] - (re * base_centroid[1] + im * base_centroid[0]);
    (re, im, tx, ty)
}

// ---------------------------------------------------------------------------
// The raster and the effects
// ---------------------------------------------------------------------------

fn rotate_around(x: f64, y: f64, cx: f64, cy: f64, rad: f64) -> (f64, f64) {
    if rad == 0.0 {
        return (x, y);
    }
    let dx = x - cx;
    let dy = y - cy;
    let c = rad.cos();
    let s = rad.sin();
    (cx + dx * c - dy * s, cy + dx * s + dy * c)
}

fn ellipse_segments(max_radius: f64, tolerance: f64) -> usize {
    if max_radius <= tolerance || max_radius <= 0.0 {
        return 16;
    }
    let ratio = (1.0 - tolerance / max_radius).clamp(-1.0, 1.0);
    let step = (2.0 * ratio.acos()).max(1e-3);
    let n = (std::f64::consts::PI * 2.0 / step).ceil() as usize;
    n.clamp(16, 4096)
}

/// The drawn shape of one mask at one frame, preserving rectangle and ellipse
/// rotation from both explicit/keyframed rotation and tracked region similarity.
fn mask_path(mask: &Mask, state: &MaskFrameState) -> MaskGraphicPath {
    let rad = state.rotation_deg.to_radians();
    let transform = |x: f64, y: f64| -> (f64, f64) {
        let (mut x, mut y) = (x, y);
        if let Some((scale_re, scale_im, translation_x, translation_y)) = state.similarity {
            let transformed_x = scale_re * x - scale_im * y + translation_x;
            let transformed_y = scale_re * y + scale_im * x + translation_y;
            x = transformed_x;
            y = transformed_y;
        }
        if let Some((follow_x, follow_y)) = state.follow {
            x += follow_x;
            y += follow_y;
        }
        (x + state.offset_x, y + state.offset_y)
    };
    match mask.shape.as_str() {
        "rectangle" => {
            let rect = mask.rect.expect("a rectangle mask carries a rect");
            let cx = rect[0] + rect[2] * 0.5;
            let cy = rect[1] + rect[3] * 0.5;
            let raw_corners = [
                (rect[0], rect[1]),
                (rect[0] + rect[2], rect[1]),
                (rect[0] + rect[2], rect[1] + rect[3]),
                (rect[0], rect[1] + rect[3]),
            ];
            let corners: Vec<MaskGraphicPoint> = raw_corners
                .into_iter()
                .map(|(px, py)| {
                    let (rx, ry) = rotate_around(px, py, cx, cy, rad);
                    let (tx, ty) = transform(rx, ry);
                    MaskGraphicPoint::new(tx, ty)
                })
                .collect();
            MaskGraphicPath::polygon(corners)
        }
        "ellipse" => {
            let ellipse = mask.ellipse.expect("an ellipse mask carries an ellipse");
            let (cx, cy, rx, ry) = (ellipse[0], ellipse[1], ellipse[2], ellipse[3]);
            let sim_scale = state
                .similarity
                .map_or(1.0, |(re, im, _, _)| re.hypot(im).max(0.1));
            let segments = ellipse_segments(rx.max(ry) * sim_scale, 0.25);
            let mut pts = Vec::with_capacity(segments);
            for index in 0..segments {
                let angle = std::f64::consts::PI * 2.0 * (index as f64) / (segments as f64);
                let px = cx + rx * angle.cos();
                let py = cy + ry * angle.sin();
                let (rot_x, rot_y) = rotate_around(px, py, cx, cy, rad);
                let (tx, ty) = transform(rot_x, rot_y);
                pts.push(MaskGraphicPoint::new(tx, ty));
            }
            MaskGraphicPath::polygon(pts)
        }
        "polygon" => {
            let n = mask.points.len().max(1) as f64;
            let cx = mask.points.iter().map(|p| p.x).sum::<f64>() / n;
            let cy = mask.points.iter().map(|p| p.y).sum::<f64>() / n;
            let contour_points: Vec<MaskGraphicPoint> = mask
                .points
                .iter()
                .map(|point| {
                    let (rx, ry) = rotate_around(point.x, point.y, cx, cy, rad);
                    let (x, y) = transform(rx, ry);
                    MaskGraphicPoint::new(x, y)
                })
                .collect();
            MaskGraphicPath {
                contours: vec![Contour::new(contour_points, mask.closed)],
            }
        }
        _ => {
            let n = mask.points.len().max(1) as f64;
            let cx = mask.points.iter().map(|p| p.x).sum::<f64>() / n;
            let cy = mask.points.iter().map(|p| p.y).sum::<f64>() / n;
            let anchors: Vec<MaskGraphicPoint> = mask
                .points
                .iter()
                .map(|point| {
                    let (rx, ry) = rotate_around(point.x, point.y, cx, cy, rad);
                    let (x, y) = transform(rx, ry);
                    MaskGraphicPoint::new(x, y)
                })
                .collect();
            let mut segments = Vec::with_capacity(anchors.len().saturating_sub(1));
            for pair in anchors.windows(2) {
                let start = pair[0];
                let end = pair[1];
                let control_a = MaskGraphicPoint::new(
                    start.x + (end.x - start.x) / 3.0,
                    start.y + (end.y - start.y) / 3.0,
                );
                let control_b = MaskGraphicPoint::new(
                    start.x + (end.x - start.x) * 2.0 / 3.0,
                    start.y + (end.y - start.y) * 2.0 / 3.0,
                );
                segments.push(BezierSegment::new(start, control_a, control_b, end));
            }
            for (index, point) in mask.points.iter().enumerate() {
                if index + 1 < anchors.len() {
                    if let (Some(out_x), Some(out_y)) = (point.out_x, point.out_y) {
                        let (rx, ry) = rotate_around(out_x, out_y, cx, cy, rad);
                        let (x, y) = transform(rx, ry);
                        if let Some(segment) = segments.get_mut(index) {
                            segment.control_a = MaskGraphicPoint::new(x, y);
                        }
                    }
                }
                if index > 0 {
                    if let (Some(in_x), Some(in_y)) = (point.in_x, point.in_y) {
                        let (rx, ry) = rotate_around(in_x, in_y, cx, cy, rad);
                        let (x, y) = transform(rx, ry);
                        if let Some(segment) = segments.get_mut(index - 1) {
                            segment.control_b = MaskGraphicPoint::new(x, y);
                        }
                    }
                }
            }
            let drawn = MaskGraphicPath::bezier(&segments, 0.25);
            let points = drawn
                .contours
                .first()
                .map(|contour| contour.points.clone())
                .unwrap_or_default();
            MaskGraphicPath {
                contours: vec![Contour::new(points, mask.closed)],
            }
        }
    }
}

/// The budget-accounted coverage plane one mask holds at one frame, after
/// expansion, feathering, inversion and opacity.
fn mask_coverage(
    mask: &Mask,
    state: &MaskFrameState,
    width: usize,
    height: usize,
) -> R<AccountedVec<f64>> {
    let pixels = checked_mul_usize(width, height, "mask coverage plane")?;
    let raster_bytes = checked_mul_u64(
        pixels as u64,
        std::mem::size_of::<f64>() as u64,
        "mask raster coverage",
    )?;
    let _raster_lease = reserve_budget("motion_tracking_masks:raster", raster_bytes)?;
    let path = mask_path(mask, state);
    let coverage = path.rasterize(width as u32, height as u32, FillRule::EvenOdd);
    let mut plane = alloc_filled(
        "motion_tracking_masks:coverage",
        "mask coverage",
        pixels,
        0.0f64,
    )?;
    for y in 0..height {
        for x in 0..width {
            plane[y * width + x] = coverage.value(x as u32, y as u32);
        }
    }
    drop(coverage);
    drop(_raster_lease);

    let expansion = state.expansion.abs();
    if expansion >= 0.5 {
        let radius = expansion.ceil().min(width.max(height) as f64) as usize;
        morphological(&mut plane, width, height, radius, state.expansion > 0.0)?;
    }
    let feather = state.feather;
    if feather >= 0.5 {
        let sigma = (feather / 2.0).max(0.25);
        gaussian_blur_plane(&mut plane, width, height, sigma)?;
    }
    if mask.invert {
        for value in plane.iter_mut() {
            *value = 1.0 - *value;
        }
    }
    for value in plane.iter_mut() {
        *value = (*value * state.opacity).clamp(0.0, 1.0);
    }
    Ok(plane)
}

/// A separable max or min filter: the square morphological dilation or
/// erosion of a budget-accounted coverage plane.
fn morphological(
    plane: &mut AccountedVec<f64>,
    width: usize,
    height: usize,
    radius: usize,
    dilate: bool,
) -> R<()> {
    let mut scratch = alloc_filled(
        "motion_tracking_masks:morph",
        "morphological scratch",
        plane.len(),
        0.0f64,
    )?;
    for pass in 0..2 {
        let horizontal = pass == 0;
        for y in 0..height {
            for x in 0..width {
                let mut extreme = plane[y * width + x];
                let (low, high) = if horizontal {
                    (x.saturating_sub(radius), (x + radius).min(width - 1))
                } else {
                    (y.saturating_sub(radius), (y + radius).min(height - 1))
                };
                for sample in low..=high {
                    let index = if horizontal {
                        y * width + sample
                    } else {
                        sample * width + x
                    };
                    let value = plane[index];
                    extreme = if dilate {
                        extreme.max(value)
                    } else {
                        extreme.min(value)
                    };
                }
                scratch[y * width + x] = extreme;
            }
        }
        std::mem::swap(plane, &mut scratch);
    }
    Ok(())
}

fn gaussian_kernel_f64(sigma: f64, radius: usize) -> R<AccountedVec<f64>> {
    let len = radius
        .checked_mul(2)
        .and_then(|n| n.checked_add(1))
        .ok_or("Gaussian kernel length overflows")?;
    let mut kernel = alloc_filled(
        "motion_tracking_masks:kernel",
        "gaussian kernel",
        len,
        0.0f64,
    )?;
    let mut total = 0.0f64;
    let denom = 2.0 * sigma * sigma;
    for (offset, weight) in kernel.iter_mut().enumerate() {
        let distance = offset as f64 - radius as f64;
        let value = (-(distance * distance) / denom).exp();
        *weight = value;
        total += value;
    }
    if total > 0.0 {
        for weight in kernel.iter_mut() {
            *weight /= total;
        }
    }
    Ok(kernel)
}

/// A separable Gaussian blur of a budget-accounted `f64` plane.
fn gaussian_blur_plane(
    plane: &mut AccountedVec<f64>,
    width: usize,
    height: usize,
    sigma: f64,
) -> R<()> {
    let radius_f = (sigma * 3.0).ceil();
    if !radius_f.is_finite() || radius_f > usize::MAX as f64 {
        return Err("Gaussian blur radius exceeds host address space".into());
    }
    let radius = radius_f as usize;
    let kernel = gaussian_kernel_f64(sigma, radius)?;
    let mut scratch = alloc_filled(
        "motion_tracking_masks:blur_scratch",
        "blur scratch plane",
        plane.len(),
        0.0f64,
    )?;
    let radius_i = i64::try_from(radius).map_err(|_| "Gaussian blur radius overflows")?;
    let max_x = (width as i64) - 1;
    let max_y = (height as i64) - 1;
    for pass in 0..2 {
        for y in 0..height {
            for x in 0..width {
                let mut total = 0.0f64;
                for (offset, &weight) in kernel.iter().enumerate() {
                    let distance = offset as i64 - radius_i;
                    let sample_x = if pass == 0 {
                        (x as i64 + distance).clamp(0, max_x) as usize
                    } else {
                        x
                    };
                    let sample_y = if pass == 0 {
                        y
                    } else {
                        (y as i64 + distance).clamp(0, max_y) as usize
                    };
                    total += plane[sample_y * width + sample_x] * weight;
                }
                scratch[y * width + x] = total;
            }
        }
        std::mem::swap(plane, &mut scratch);
    }
    Ok(())
}

/// A separable Gaussian blur of three 16-bit-scale (`0.0..=65535.0`) `f64`
/// colour planes, using checked budget-accounted allocations.
fn blur_rgb_f64(
    src_planes: &[AccountedVec<f64>; 3],
    width: usize,
    height: usize,
    radius: u64,
) -> R<[AccountedVec<f64>; 3]> {
    let radius_usize =
        usize::try_from(radius).map_err(|_| "The blur_radius exceeds host address space")?;
    let sigma = (radius as f64 / 2.0).max(0.5);
    let kernel = gaussian_kernel_f64(sigma, radius_usize)?;
    let len = src_planes[0].len();
    let mut out = [
        alloc_filled(
            "motion_tracking_masks:blur_r",
            "blur red plane",
            len,
            0.0f64,
        )?,
        alloc_filled(
            "motion_tracking_masks:blur_g",
            "blur green plane",
            len,
            0.0f64,
        )?,
        alloc_filled(
            "motion_tracking_masks:blur_b",
            "blur blue plane",
            len,
            0.0f64,
        )?,
    ];
    for ch in 0..3 {
        out[ch].copy_from_slice(&src_planes[ch]);
    }
    let mut scratch = alloc_filled(
        "motion_tracking_masks:blur_scratch",
        "blur scratch plane",
        len,
        0.0f64,
    )?;
    let radius_i = i64::try_from(radius_usize).map_err(|_| "Blur radius overflows")?;
    let max_x = (width as i64) - 1;
    let max_y = (height as i64) - 1;
    for plane in out.iter_mut() {
        for pass in 0..2 {
            for y in 0..height {
                for x in 0..width {
                    let mut total = 0.0f64;
                    for (offset, &weight) in kernel.iter().enumerate() {
                        let distance = offset as i64 - radius_i;
                        let sample_x = if pass == 0 {
                            (x as i64 + distance).clamp(0, max_x) as usize
                        } else {
                            x
                        };
                        let sample_y = if pass == 0 {
                            y
                        } else {
                            (y as i64 + distance).clamp(0, max_y) as usize
                        };
                        total += plane[sample_y * width + sample_x] * weight;
                    }
                    scratch[y * width + x] = total;
                }
            }
            std::mem::swap(plane, &mut scratch);
        }
    }
    Ok(out)
}

/// Colour correction applied at full 16-bit (`0.0..=65535.0`) floating precision.
fn corrected_channel_16(value: f64, effect: &MaskEffect) -> f64 {
    let mut c = value;
    c += effect.brightness * 65535.0;
    c = (c - 32767.5) * (1.0 + effect.contrast) + 32767.5;
    if (effect.gamma - 1.0).abs() > 1e-6 {
        c = 65535.0 * (c.clamp(0.0, 65535.0) / 65535.0).powf(effect.gamma);
    }
    c
}

// ---------------------------------------------------------------------------
// Precision output delivery plan
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputContainer {
    Mp4,
    Mov,
    Mkv,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OutputCodec {
    H264,
    HevcIntra,
    V210,
    Yuv16,
    Rgba16,
}

impl OutputCodec {
    fn label(self) -> &'static str {
        match self {
            OutputCodec::H264 => "h264",
            OutputCodec::HevcIntra => "hevc_intra",
            OutputCodec::V210 => "v210",
            OutputCodec::Yuv16 => "yuv16",
            OutputCodec::Rgba16 => "b64a",
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct OutputPlan {
    container: OutputContainer,
    codec: OutputCodec,
    bit_depth: u8,
    chroma: ChromaSubsampling,
    has_alpha: bool,
    color: ColorMetadata,
}

fn resolve_output_plan(
    output: &Path,
    header: &PrecisionHeader,
    requested_depth: Option<u8>,
    alpha_mode: &str,
) -> R<OutputPlan> {
    let ext = output
        .extension()
        .and_then(|e| e.to_str())
        .map(|s| s.to_ascii_lowercase());
    let container = match ext.as_deref() {
        Some("mp4") => OutputContainer::Mp4,
        Some("mov") => OutputContainer::Mov,
        Some("mkv") => OutputContainer::Mkv,
        Some(other) => {
            return Err(format!(
                "Unsupported motion_tracking_masks output extension '.{other}'; use .mp4, .mov, or .mkv"
            ))
        }
        None => {
            return Err(
                "The motion_tracking_masks output path needs a .mp4, .mov, or .mkv extension"
                    .into(),
            )
        }
    };

    let target_depth = requested_depth.unwrap_or(header.bit_depth).max(8);
    let want_alpha = header.has_alpha && alpha_mode == "preserve";
    let target_chroma = header.chroma;
    let color = header.color;

    if want_alpha {
        return match container {
            OutputContainer::Mov | OutputContainer::Mkv => Ok(OutputPlan {
                container,
                codec: OutputCodec::Rgba16,
                bit_depth: target_depth.max(16),
                chroma: ChromaSubsampling::Yuv444,
                has_alpha: true,
                color,
            }),
            OutputContainer::Mp4 => Err(
                "Preserving source alpha requires a .mov or .mkv output path (16-bit RGBA b64a); choose .mov/.mkv or set alpha to \"discard\" or \"black\""
                    .into(),
            ),
        };
    }

    if target_depth == 16 || (!header.is_native_yuv && target_depth > 8) {
        return match container {
            OutputContainer::Mov | OutputContainer::Mkv => {
                let codec = if header.is_native_yuv {
                    OutputCodec::Yuv16
                } else {
                    OutputCodec::Rgba16
                };
                Ok(OutputPlan {
                    container,
                    codec,
                    bit_depth: 16,
                    chroma: if codec == OutputCodec::Rgba16 {
                        ChromaSubsampling::Yuv444
                    } else {
                        target_chroma
                    },
                    has_alpha: false,
                    color,
                })
            }
            OutputContainer::Mp4 => Err(format!(
                "Preserving {target_depth}-bit precision requires a .mov or .mkv output path (yuv16/b64a), or explicitly set output_depth to 8, 10, or 12"
            )),
        };
    }

    if target_depth == 10
        && target_chroma == ChromaSubsampling::Yuv422
        && header.width % 2 == 0
        && matches!(container, OutputContainer::Mov | OutputContainer::Mkv)
    {
        return Ok(OutputPlan {
            container,
            codec: OutputCodec::V210,
            bit_depth: 10,
            chroma: ChromaSubsampling::Yuv422,
            has_alpha: false,
            color,
        });
    }

    if target_depth > 8 || target_chroma != ChromaSubsampling::Yuv420 || color.is_hdr() {
        return Ok(OutputPlan {
            container,
            codec: OutputCodec::HevcIntra,
            bit_depth: target_depth,
            chroma: target_chroma,
            has_alpha: false,
            color,
        });
    }

    if header.width < 16 || header.height < 16 || header.width % 2 != 0 || header.height % 2 != 0 {
        return match container {
            OutputContainer::Mov | OutputContainer::Mkv => Ok(OutputPlan {
                container,
                codec: OutputCodec::Rgba16,
                bit_depth: 16,
                chroma: ChromaSubsampling::Yuv444,
                has_alpha: false,
                color,
            }),
            OutputContainer::Mp4 => Err(
                "H.264 requires even picture dimensions of at least 16 pixels; use .mov or .mkv for odd or small dimensions"
                    .into(),
            ),
        };
    }

    Ok(OutputPlan {
        container,
        codec: OutputCodec::H264,
        bit_depth: 8,
        chroma: ChromaSubsampling::Yuv420,
        has_alpha: false,
        color,
    })
}

/// Estimates encoder resident state bytes for budget accounting.
fn encoder_state_bytes(width: usize, height: usize, codec: OutputCodec) -> R<u64> {
    let pixels = checked_mul_u64(width as u64, height as u64, "encoder pixels")?;
    let per_pixel = match codec {
        OutputCodec::H264 => 12u64,
        OutputCodec::HevcIntra => 24u64,
        OutputCodec::V210 | OutputCodec::Yuv16 | OutputCodec::Rgba16 => 8u64,
    };
    checked_mul_u64(pixels, per_pixel, "encoder state bytes")
}

struct StagedFile(PathBuf);

impl Drop for StagedFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn unique_staged_path(output: &Path) -> R<PathBuf> {
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|e| format!("Cannot allocate temporary file name: {e}"))?;
    let ext = output.extension().and_then(|e| e.to_str()).unwrap_or("tmp");
    let stem = output
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    Ok(output.with_file_name(format!(
        ".{stem}-mtm-{:032x}.{ext}",
        u128::from_ne_bytes(nonce)
    )))
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Runs one motion tracking masks request.
pub fn operation(x: &Value) -> R<Value> {
    let map = x
        .as_object()
        .ok_or("The motion tracking masks request must be a JSON object")?;
    let action = validate_request(map)?;
    match action.as_str() {
        "status" => status(),
        "track" => track(map),
        "save_masks" => save_masks(map),
        "load_masks" => load_masks(map),
        "apply" => apply(map),
        other => Err(format!(
            "The motion tracking masks operation has no {other} action."
        )),
    }
}

fn status() -> R<Value> {
    let workers = host_cpu_cores() as u64;
    Ok(json!({
        "action": "status",
        "actions": ACTIONS,
        "shapes": SHAPES,
        "effects": EFFECTS,
        "directions": DIRECTIONS,
        "easings": EASINGS,
        "alpha_modes": ALPHA_MODES,
        "output_depths": OUTPUT_DEPTH_CHOICES,
        "workers": workers,
        "resource_mode": shared_config().mode.key(),
        "defaults": {
            "frame": 0,
            "direction": "both",
            "step": 1,
            "pyramid_levels": DEFAULT_PYRAMID_LEVELS,
            "window": DEFAULT_WINDOW,
            "search_radius": DEFAULT_SEARCH_RADIUS,
            "max_iterations": DEFAULT_MAX_ITERATIONS,
            "confidence_floor": DEFAULT_CONFIDENCE_FLOOR,
            "feather": DEFAULT_FEATHER,
            "expansion": DEFAULT_EXPANSION,
            "opacity": DEFAULT_OPACITY,
            "blur_radius": DEFAULT_BLUR_RADIUS,
            "sharpen_amount": DEFAULT_SHARPEN_AMOUNT,
            "workers": 0,
            "bitrate_kbps": DEFAULT_BITRATE_KBPS,
            "output_depth": "source",
            "alpha": "preserve",
        },
        "tracker": "coarse-to-fine pyramid block matching with sub-pixel refinement",
        "engine": "in-house",
    }))
}

fn track(map: &Map<String, Value>) -> R<Value> {
    let source = source_of(map)?;
    let points = match map.get("points").filter(|v| !v.is_null()) {
        Some(value) => parse_track_points(value)?,
        None => Vec::new(),
    };
    let regions = match map.get("regions").filter(|v| !v.is_null()) {
        Some(value) => parse_track_regions(value)?,
        None => Vec::new(),
    };
    let settings = track_settings(map)?;
    let header = probe_precision_header(&source)
        .map_err(|e| format!("The source at {} could not be read: {e}", source.display()))?;
    if header.frame_count == 0 {
        return Err(format!(
            "The source at {} carries no pictures to track",
            source.display()
        ));
    }
    let width = header.width;
    let height = header.height;
    if width < 4 || height < 4 {
        return Err(format!(
            "The source at {} is {}x{}, too small to track",
            source.display(),
            width,
            height
        ));
    }
    let anchor = settings.frame;
    if anchor >= header.frame_count as u64 {
        return Err(format!(
            "The anchor frame {anchor} sits past the last frame of the source ({} frames)",
            header.frame_count
        ));
    }

    // Combine explicit points and region corners into one streaming pass.
    let total_corners: usize = regions.iter().map(|r| r.corners.len()).sum();
    let total_wanted = points.len().saturating_add(total_corners);
    let mut combined_points = Vec::new();
    combined_points
        .try_reserve_exact(total_wanted)
        .map_err(|e| format!("Could not allocate combined track points: {e}"))?;
    combined_points.extend(points.iter().cloned());
    for (r_idx, region) in regions.iter().enumerate() {
        for (c_idx, corner) in region.corners.iter().enumerate() {
            combined_points.push(WantedPoint {
                id: format!("{}#{r_idx}#{c_idx}", region.id),
                x: corner[0],
                y: corner[1],
            });
        }
    }

    // Account for reader working set, two live pyramids (anchor + current),
    // patch templates, and requested worker concurrency against R16 budget.
    let frame_bytes = estimated_precision_frame_bytes(&header)?;
    let reader_bytes = if header.supports_streaming {
        checked_mul_u64(frame_bytes, 2, "streaming reader cache")?
    } else {
        checked_mul_u64(frame_bytes, header.frame_count as u64, "loaded clip frames")?
    };
    let pyramid_bytes = pyramid_bytes_for(width, height, settings.pyramid_levels)?;
    let two_pyramids = checked_mul_u64(pyramid_bytes, 2, "anchor and target pyramids")?;
    let window_side = checked_add_u64(
        checked_mul_u64(settings.window / 2, 2, "template side")?,
        1,
        "template side",
    )?;
    let patch_pixels = checked_mul_u64(window_side, window_side, "template area")?;
    let patch_bytes_each = checked_mul_u64(
        checked_mul_u64(patch_pixels, 5, "template pixel+mask bytes")?,
        settings.pyramid_levels.min(16),
        "multi-level template bytes",
    )?;
    let all_templates_bytes = checked_mul_u64(
        checked_mul_u64(patch_bytes_each, 2, "anchor+active templates")?,
        total_wanted as u64,
        "all point templates",
    )?;
    let fixed_bytes = checked_add_u64(
        checked_add_u64(reader_bytes, two_pyramids, "track working set")?,
        all_templates_bytes,
        "track working set + templates",
    )?;
    let per_worker_bytes = 64 * 1024u64;
    let (workers, _budget_lease, reserved_bytes) = resolve_budgeted_workers(
        settings.workers,
        total_wanted.max(1),
        fixed_bytes,
        per_worker_bytes,
        "motion_tracking_masks:track",
    )?;

    let mut reader = PrecisionVideoReader::open(&source, 2)
        .map_err(|e| format!("The source at {} could not be read: {e}", source.display()))?;
    let color = reader.header().color;
    let bit_depth = reader.header().bit_depth;
    let frame_count = reader.header().frame_count;
    let fps = reader.header().fps;

    let all_tracks = track_points_streaming(
        &mut reader,
        color,
        anchor,
        &combined_points,
        &settings,
        workers,
    )?;
    let (point_tracks, corner_tracks) = all_tracks.split_at(points.len());
    let point_tracks = point_tracks.to_vec();
    let region_tracks = if regions.is_empty() {
        Vec::new()
    } else {
        assemble_region_tracks(&regions, corner_tracks)
    };

    let report = TrackingReport {
        source: source.display().to_string(),
        width,
        height,
        fps,
        bit_depth,
        points: point_tracks,
        regions: region_tracks,
    };
    let report_json = report_to_json(&report);
    let report_path = optional_path(map, "report")?;
    if let Some(path) = &report_path {
        write_json(path, &report_json)?;
    }
    let mut result = Map::new();
    result.insert("action".into(), json!("track"));
    result.insert("source".into(), json!(report.source));
    result.insert("width".into(), json!(report.width));
    result.insert("height".into(), json!(report.height));
    result.insert("fps".into(), json!([report.fps.0, report.fps.1]));
    result.insert("frames".into(), json!(frame_count));
    result.insert("bit_depth".into(), json!(bit_depth));
    result.insert("workers".into(), json!(workers));
    result.insert("streaming".into(), json!(header.supports_streaming));
    result.insert("reserved_bytes".into(), json!(reserved_bytes));
    result.insert("resource_mode".into(), json!(shared_config().mode.key()));
    result.insert("points".into(), report_json["points"].clone());
    result.insert("regions".into(), report_json["regions"].clone());
    result.insert(
        "track_file".into(),
        json!(report_path.map(|path| path.display().to_string())),
    );
    Ok(Value::Object(result))
}

fn report_to_json(report: &TrackingReport) -> Value {
    let points: Vec<Value> = report
        .points
        .iter()
        .map(|track| {
            let samples: Vec<Value> = track
                .samples
                .iter()
                .map(|sample| {
                    json!({
                        "frame": sample.frame,
                        "x": sample.x,
                        "y": sample.y,
                        "confidence": sample.confidence,
                        "visible": sample.visible,
                        "redetected": sample.redetected,
                    })
                })
                .collect();
            json!({
                "id": track.id,
                "anchor_x": track.anchor_x,
                "anchor_y": track.anchor_y,
                "samples": samples,
                "occluded_frames": track.occluded_frames,
            })
        })
        .collect();
    let regions: Vec<Value> = report
        .regions
        .iter()
        .map(|track| {
            let base: Vec<Value> = track
                .base
                .iter()
                .map(|corner| json!([corner[0], corner[1]]))
                .collect();
            let samples: Vec<Value> = track
                .samples
                .iter()
                .map(|sample| {
                    let corners: Vec<Value> = sample
                        .corners
                        .iter()
                        .map(|corner| json!([corner[0], corner[1]]))
                        .collect();
                    json!({
                        "frame": sample.frame,
                        "corners": corners,
                        "confidence": sample.confidence,
                        "fit_error": sample.fit_error,
                        "rotation_deg": sample.rotation_deg,
                        "scale": sample.scale,
                    })
                })
                .collect();
            json!({"id": track.id, "base": base, "samples": samples})
        })
        .collect();
    json!({
        "source": report.source,
        "width": report.width,
        "height": report.height,
        "fps": [report.fps.0, report.fps.1],
        "bit_depth": report.bit_depth,
        "points": points,
        "regions": regions,
    })
}

fn report_from_value(value: &Value) -> R<TrackingReport> {
    let width = value
        .get("width")
        .and_then(Value::as_u64)
        .ok_or("The track data carries no width")? as usize;
    let height = value
        .get("height")
        .and_then(Value::as_u64)
        .ok_or("The track data carries no height")? as usize;
    let fps = match value.get("fps").and_then(Value::as_array) {
        Some(pair) if pair.len() == 2 => (
            pair[0].as_u64().unwrap_or(0) as u32,
            pair[1].as_u64().unwrap_or(1) as u32,
        ),
        _ => (0, 1),
    };
    let bit_depth = value
        .get("bit_depth")
        .and_then(Value::as_u64)
        .map(|d| d.clamp(8, 16) as u8)
        .unwrap_or(8);
    let mut points = Vec::new();
    if let Some(items) = value.get("points").and_then(Value::as_array) {
        for item in items {
            let id = item
                .get("id")
                .and_then(Value::as_str)
                .ok_or("A tracked point carries no id")?
                .to_owned();
            let anchor_x = item
                .get("anchor_x")
                .and_then(Value::as_f64)
                .ok_or("A tracked point carries no anchor_x")?;
            let anchor_y = item
                .get("anchor_y")
                .and_then(Value::as_f64)
                .ok_or("A tracked point carries no anchor_y")?;
            let mut samples = Vec::new();
            if let Some(list) = item.get("samples").and_then(Value::as_array) {
                for sample in list {
                    samples.push(TrackSample {
                        frame: sample
                            .get("frame")
                            .and_then(Value::as_u64)
                            .ok_or("A sample carries no frame")?,
                        x: sample
                            .get("x")
                            .and_then(Value::as_f64)
                            .ok_or("A sample carries no x")?,
                        y: sample
                            .get("y")
                            .and_then(Value::as_f64)
                            .ok_or("A sample carries no y")?,
                        confidence: sample
                            .get("confidence")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                        visible: sample
                            .get("visible")
                            .and_then(Value::as_bool)
                            .unwrap_or(true),
                        redetected: sample
                            .get("redetected")
                            .and_then(Value::as_bool)
                            .unwrap_or(false),
                    });
                }
            }
            let occluded_frames = item
                .get("occluded_frames")
                .and_then(Value::as_array)
                .map(|arr| arr.iter().filter_map(Value::as_u64).collect())
                .unwrap_or_default();
            samples.sort_by_key(|sample| sample.frame);
            points.push(PointTrack {
                id,
                anchor_x,
                anchor_y,
                samples,
                occluded_frames,
            });
        }
    }
    let mut regions = Vec::new();
    if let Some(items) = value.get("regions").and_then(Value::as_array) {
        for item in items {
            let id = item
                .get("id")
                .and_then(Value::as_str)
                .ok_or("A tracked region carries no id")?
                .to_owned();
            let base = match item.get("base").and_then(Value::as_array) {
                Some(list) => parse_corners(&Value::Array(list.clone()), 0)?,
                None => Vec::new(),
            };
            let mut samples = Vec::new();
            if let Some(list) = item.get("samples").and_then(Value::as_array) {
                for sample in list {
                    let corners = match sample.get("corners").and_then(Value::as_array) {
                        Some(list) => parse_corners(&Value::Array(list.clone()), 0)?,
                        None => Vec::new(),
                    };
                    let (computed_err, sim) = if !base.is_empty() && !corners.is_empty() {
                        fit_similarity(&base, &corners)
                    } else {
                        (0.0, (1.0, 0.0, 0.0, 0.0))
                    };
                    samples.push(RegionSample {
                        frame: sample
                            .get("frame")
                            .and_then(Value::as_u64)
                            .ok_or("A region sample carries no frame")?,
                        corners,
                        confidence: sample
                            .get("confidence")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                        fit_error: sample
                            .get("fit_error")
                            .and_then(Value::as_f64)
                            .unwrap_or(computed_err),
                        rotation_deg: sample
                            .get("rotation_deg")
                            .and_then(Value::as_f64)
                            .unwrap_or_else(|| similarity_rotation_deg(sim)),
                        scale: sample
                            .get("scale")
                            .and_then(Value::as_f64)
                            .unwrap_or_else(|| similarity_scale(sim)),
                    });
                }
            }
            samples.sort_by_key(|sample| sample.frame);
            regions.push(RegionTrack { id, base, samples });
        }
    }
    Ok(TrackingReport {
        source: value
            .get("source")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_owned(),
        width,
        height,
        fps,
        bit_depth,
        points,
        regions,
    })
}

fn load_report(path: &Path) -> R<TrackingReport> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "The track report at {} could not be read: {e}",
            path.display()
        )
    })?;
    let value: Value = serde_json::from_str(&text).map_err(|e| {
        format!(
            "The track report at {} is not valid JSON: {e}",
            path.display()
        )
    })?;
    report_from_value(&value)
}

fn save_masks(map: &Map<String, Value>) -> R<Value> {
    let path = path_of(map, "path")?;
    let masks_value = map
        .get("masks")
        .filter(|v| !v.is_null())
        .ok_or("The save_masks action needs the masks to save")?;
    let masks = parse_mask_list(masks_value)?;
    write_json(&path, &mask_document(&masks))?;
    Ok(json!({
        "action": "save_masks",
        "path": path.display().to_string(),
        "masks": masks.len(),
    }))
}

fn load_masks(map: &Map<String, Value>) -> R<Value> {
    let path = path_of(map, "path")?;
    let text = std::fs::read_to_string(&path).map_err(|e| {
        format!(
            "The mask document at {} could not be read: {e}",
            path.display()
        )
    })?;
    let value: Value = serde_json::from_str(&text).map_err(|e| {
        format!(
            "The mask document at {} is not valid JSON: {e}",
            path.display()
        )
    })?;
    let masks = parse_mask_list(&value)?;
    Ok(json!({
        "action": "load_masks",
        "path": path.display().to_string(),
        "masks": masks.iter().map(Mask::to_json).collect::<Vec<_>>(),
    }))
}

#[derive(Default, Clone, Copy)]
struct MaskStats {
    covered: f64,
    inside_delta: f64,
    inside_count: f64,
    outside_delta: f64,
    outside_count: f64,
    min_rotation_deg: f64,
    max_rotation_deg: f64,
    rotation_sum: f64,
    rotation_samples: u64,
}

impl MaskStats {
    fn record_rotation(&mut self, deg: f64) {
        if self.rotation_samples == 0 {
            self.min_rotation_deg = deg;
            self.max_rotation_deg = deg;
        } else {
            self.min_rotation_deg = self.min_rotation_deg.min(deg);
            self.max_rotation_deg = self.max_rotation_deg.max(deg);
        }
        self.rotation_sum += deg;
        self.rotation_samples += 1;
    }

    fn merge(&mut self, other: &MaskStats) {
        self.covered += other.covered;
        self.inside_delta += other.inside_delta;
        self.inside_count += other.inside_count;
        self.outside_delta += other.outside_delta;
        self.outside_count += other.outside_count;
        if other.rotation_samples > 0 {
            if self.rotation_samples == 0 {
                self.min_rotation_deg = other.min_rotation_deg;
                self.max_rotation_deg = other.max_rotation_deg;
            } else {
                self.min_rotation_deg = self.min_rotation_deg.min(other.min_rotation_deg);
                self.max_rotation_deg = self.max_rotation_deg.max(other.max_rotation_deg);
            }
            self.rotation_sum += other.rotation_sum;
            self.rotation_samples += other.rotation_samples;
        }
    }
}

/// Applies all masks at full 16-bit / `f64` precision to one `PrecisionFrame`,
/// preserving untouched pixels bit-exactly in their native space (16-bit RGB+A
/// or 8/10/12/16-bit YUV + colourimetry) and never downgrading to RGB24.
#[allow(clippy::too_many_arguments)]
fn apply_masks_to_precision_frame(
    frame: PrecisionFrame,
    masks: &[Mask],
    states: &[MaskFrameState],
    defaults: &MaskDefaults,
    plan: &OutputPlan,
    alpha_mode: &str,
    stats: &mut [MaskStats],
) -> R<PrecisionFrame> {
    let (width, height, orig_yuv, mut rgb_planes, orig_alpha) = match frame {
        PrecisionFrame::Rgb16(pic) => {
            let w = pic.width() as usize;
            let h = pic.height() as usize;
            let len = checked_mul_usize(w, h, "rgb16 pixels")?;
            let mut r = alloc_filled("motion_tracking_masks:rgb_r", "red plane", len, 0.0f64)?;
            let mut g = alloc_filled("motion_tracking_masks:rgb_g", "green plane", len, 0.0f64)?;
            let mut b = alloc_filled("motion_tracking_masks:rgb_b", "blue plane", len, 0.0f64)?;
            for (i, px) in pic.pixels().iter().enumerate() {
                r[i] = f64::from(px.r);
                g[i] = f64::from(px.g);
                b[i] = f64::from(px.b);
            }
            let alpha = pic.alpha().map(|a| a.to_vec());
            (w, h, None, [r, g, b], alpha)
        }
        PrecisionFrame::Yuv(yuv) => {
            let w = yuv.width() as usize;
            let h = yuv.height() as usize;
            let pic = yuv.to_picture16();
            let len = checked_mul_usize(w, h, "yuv->rgb16 pixels")?;
            let mut r = alloc_filled("motion_tracking_masks:rgb_r", "red plane", len, 0.0f64)?;
            let mut g = alloc_filled("motion_tracking_masks:rgb_g", "green plane", len, 0.0f64)?;
            let mut b = alloc_filled("motion_tracking_masks:rgb_b", "blue plane", len, 0.0f64)?;
            for (i, px) in pic.pixels().iter().enumerate() {
                r[i] = f64::from(px.r);
                g[i] = f64::from(px.g);
                b[i] = f64::from(px.b);
            }
            let alpha = pic.alpha().map(|a| a.to_vec());
            (w, h, Some(yuv), [r, g, b], alpha)
        }
    };

    let pixels = checked_mul_usize(width, height, "frame pixels")?;
    let mut touched = alloc_filled(
        "motion_tracking_masks:touched",
        "touched pixels",
        pixels,
        0u8,
    )?;
    let (kr, kg, kb) = luma_weights(plan.color);

    for (mask_index, (mask, state)) in masks.iter().zip(states.iter()).enumerate() {
        stats[mask_index].record_rotation(state.effective_rotation_deg());
        let effect = match &mask.effect {
            Some(effect) => effect,
            None => continue,
        };
        let coverage = mask_coverage(mask, state, width, height)?;
        let outside = effect.region == "outside";
        let radius = effect.radius.unwrap_or(defaults.blur_radius);
        let amount = effect.amount.unwrap_or(defaults.sharpen_amount);
        let blurred = if matches!(effect.kind.as_str(), "blur" | "sharpen") && radius > 0 {
            Some(blur_rgb_f64(&rgb_planes, width, height, radius)?)
        } else {
            None
        };

        let stat = &mut stats[mask_index];
        for index in 0..pixels {
            let value = coverage[index];
            stat.covered += value;
            let alpha = if outside { 1.0 - value } else { value };
            if alpha <= 0.0 {
                stat.outside_count += 1.0;
                continue;
            }
            touched[index] = 1;
            if alpha >= 1.0 {
                stat.inside_count += 1.0;
            } else {
                stat.inside_count += alpha;
                stat.outside_count += 1.0 - alpha;
            }
            let before = [
                rgb_planes[0][index],
                rgb_planes[1][index],
                rgb_planes[2][index],
            ];
            let after = match effect.kind.as_str() {
                "blur" | "sharpen" => {
                    if let Some(copy) = blurred.as_ref() {
                        if effect.kind == "sharpen" {
                            let mut target = [0.0f64; 3];
                            for ch in 0..3 {
                                let detail = before[ch] - copy[ch][index];
                                target[ch] = (before[ch] + detail * amount).clamp(0.0, 65535.0);
                            }
                            blend_f64(before, target, alpha)
                        } else {
                            let target = [copy[0][index], copy[1][index], copy[2][index]];
                            blend_f64(before, target, alpha)
                        }
                    } else {
                        before
                    }
                }
                "composite" => {
                    let target = [
                        f64::from(effect.color[0]) * 257.0,
                        f64::from(effect.color[1]) * 257.0,
                        f64::from(effect.color[2]) * 257.0,
                    ];
                    blend_f64(before, target, alpha)
                }
                _ => {
                    let luma = kr * before[0] + kg * before[1] + kb * before[2];
                    let mut target = [0.0f64; 3];
                    for ch in 0..3 {
                        let mut val = corrected_channel_16(before[ch], effect);
                        if ch == 0 {
                            val += effect.temperature * 40.0 * 257.0;
                        } else if ch == 2 {
                            val -= effect.temperature * 40.0 * 257.0;
                        }
                        if effect.saturation != 0.0 {
                            val = luma + (val - luma) * (1.0 + effect.saturation);
                        }
                        target[ch] = val.clamp(0.0, 65535.0);
                    }
                    blend_f64(before, target, alpha)
                }
            };
            // Normalize delta to 8-bit scale (0..=255 per channel) so summary
            // statistics remain directly comparable across 8/10/12/16-bit media.
            let delta = ((after[0] - before[0]).abs()
                + (after[1] - before[1]).abs()
                + (after[2] - before[2]).abs())
                / 257.0;
            if alpha >= 0.5 {
                stat.inside_delta += delta;
            } else {
                stat.outside_delta += delta;
            }
            rgb_planes[0][index] = after[0];
            rgb_planes[1][index] = after[1];
            rgb_planes[2][index] = after[2];
        }
    }

    // If caller requested alpha="black" on an alpha source, premultiply over black.
    if alpha_mode == "black" {
        if let Some(ref a_plane) = orig_alpha {
            for index in 0..pixels {
                let a = f64::from(a_plane[index]) / 65535.0;
                rgb_planes[0][index] *= a;
                rgb_planes[1][index] *= a;
                rgb_planes[2][index] *= a;
            }
        }
    }

    let mut colour_pixels = Vec::new();
    colour_pixels
        .try_reserve_exact(pixels)
        .map_err(|e| format!("Could not allocate output 16-bit picture: {e}"))?;
    for index in 0..pixels {
        colour_pixels.push(Colour::new(
            rgb_planes[0][index].round().clamp(0.0, 65535.0) as u16,
            rgb_planes[1][index].round().clamp(0.0, 65535.0) as u16,
            rgb_planes[2][index].round().clamp(0.0, 65535.0) as u16,
        ));
    }
    let out_alpha = if plan.has_alpha { orig_alpha } else { None };
    let pic16 = Picture::with_alpha(width as u32, height as u32, colour_pixels, out_alpha)
        .map_err(|e| e.to_string())?;

    if plan.codec == OutputCodec::Rgba16 {
        return Ok(PrecisionFrame::Rgb16(pic16));
    }

    let converted = YuvPicture::from_picture(&pic16, plan.bit_depth, plan.chroma, plan.color);
    // Preserve untouched pixels bit-exactly in YUV space when the source was
    // native YUV so areas outside masks suffer zero RGB round-trip drift.
    if let Some(orig) = orig_yuv {
        let base = if orig.bit_depth() == plan.bit_depth && orig.chroma() == plan.chroma {
            orig
        } else {
            orig.convert(plan.bit_depth, plan.chroma)
        };
        let mut y_out = base.y().to_vec();
        let mut cb_out = base.cb().to_vec();
        let mut cr_out = base.cr().to_vec();
        let conv_y = converted.y();
        let conv_cb = converted.cb();
        let conv_cr = converted.cr();
        for i in 0..pixels {
            if touched[i] != 0 {
                y_out[i] = conv_y[i];
            }
        }
        let (cw, ch) = plan.chroma.chroma_dimensions(width as u32, height as u32);
        let cw = cw as usize;
        let ch = ch as usize;
        let (sx, sy) = match plan.chroma {
            ChromaSubsampling::Yuv420 => (2usize, 2usize),
            ChromaSubsampling::Yuv422 => (2usize, 1usize),
            ChromaSubsampling::Yuv444 => (1usize, 1usize),
        };
        for cy in 0..ch {
            for cx in 0..cw {
                let mut any_touched = false;
                for dy in 0..sy {
                    let py = (cy * sy + dy).min(height - 1);
                    for dx in 0..sx {
                        let px = (cx * sx + dx).min(width - 1);
                        if touched[py * width + px] != 0 {
                            any_touched = true;
                            break;
                        }
                    }
                    if any_touched {
                        break;
                    }
                }
                if any_touched {
                    let c_idx = cy * cw + cx;
                    cb_out[c_idx] = conv_cb[c_idx];
                    cr_out[c_idx] = conv_cr[c_idx];
                }
            }
        }
        let merged = YuvPicture::new(
            width as u32,
            height as u32,
            plan.bit_depth,
            plan.chroma,
            plan.color,
            y_out,
            cb_out,
            cr_out,
            None,
        )
        .map_err(|e| e.to_string())?;
        Ok(PrecisionFrame::Yuv(merged))
    } else {
        Ok(PrecisionFrame::Yuv(converted))
    }
}

fn blend_f64(before: [f64; 3], target: [f64; 3], alpha: f64) -> [f64; 3] {
    [
        before[0] * (1.0 - alpha) + target[0] * alpha,
        before[1] * (1.0 - alpha) + target[1] * alpha,
        before[2] * (1.0 - alpha) + target[2] * alpha,
    ]
}

fn frame_to_yuv(frame: &PrecisionFrame, plan: &OutputPlan) -> YuvPicture {
    match frame {
        PrecisionFrame::Yuv(yuv) => {
            if yuv.bit_depth() == plan.bit_depth && yuv.chroma() == plan.chroma {
                yuv.clone()
            } else {
                yuv.convert(plan.bit_depth, plan.chroma)
            }
        }
        PrecisionFrame::Rgb16(pic) => {
            YuvPicture::from_picture(pic, plan.bit_depth, plan.chroma, plan.color)
        }
    }
}

fn frame_to_rgb16(frame: &PrecisionFrame) -> Picture {
    match frame {
        PrecisionFrame::Rgb16(pic) => pic.clone(),
        PrecisionFrame::Yuv(yuv) => yuv.to_picture16(),
    }
}

fn write_mp4_audio(writer: &mut Mp4Writer, audio: &[Soundtrack], bitrate_kbps: u32) -> R<()> {
    for sound in audio {
        if !matches!(sound.channels, 1 | 2 | 6)
            || sound.sample_rate == 0
            || sound.samples.len() % sound.channels != 0
            || sound.samples.iter().any(|s| !s.is_finite())
        {
            continue;
        }
        let rate = if matches!(
            sound.sample_rate,
            32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
        ) {
            sound.sample_rate
        } else {
            48_000
        };
        let enc = AacEncoder::new(rate, sound.channels as u16, (bitrate_kbps / 8).max(64));
        let track = writer.add_audio(AudioTrackSpec::aac(
            &sound.name,
            sound.language,
            enc.sample_rate,
            enc.channels,
            enc.audio_specific_config(),
        ));
        let mut pcm: Vec<i16> = sound
            .samples
            .iter()
            .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        if enc.sample_rate != sound.sample_rate {
            pcm = crate::media_pipeline::aac::resample_pcm_i16(
                &pcm,
                sound.channels,
                sound.sample_rate,
                enc.sample_rate,
            );
        }
        let frame_len = 1024 * sound.channels;
        if pcm.len() % frame_len != 0 {
            pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
        }
        for sample in enc.encode_pcm(&pcm, 0) {
            writer.set_audio_frame_samples(track, sample.samples_per_channel as u32);
            writer.write_audio_sample(track, &sample.data)?;
        }
    }
    Ok(())
}

fn apply(map: &Map<String, Value>) -> R<Value> {
    let source = source_of(map)?;
    let output = path_of(map, "output")?;
    if std::fs::symlink_metadata(&output).is_ok() {
        return Err(format!("The output at {} already exists", output.display()));
    }
    let masks: Vec<Mask> = if let Some(value) = map.get("masks").filter(|v| !v.is_null()) {
        parse_mask_list(value)?
    } else {
        let path = optional_path(map, "masks_file")?
            .ok_or("The apply action needs masks or a masks_file to render")?;
        let text = std::fs::read_to_string(&path).map_err(|e| {
            format!(
                "The mask document at {} could not be read: {e}",
                path.display()
            )
        })?;
        let value: Value = serde_json::from_str(&text).map_err(|e| {
            format!(
                "The mask document at {} is not valid JSON: {e}",
                path.display()
            )
        })?;
        parse_mask_list(&value)?
    };
    if masks.is_empty() {
        return Err("The apply action was given no masks".into());
    }
    let track_data: Option<TrackingReport> =
        if let Some(value) = map.get("track").filter(|v| !v.is_null()) {
            Some(report_from_value(value)?)
        } else if let Some(path) = optional_path(map, "track_file")? {
            Some(load_report(&path)?)
        } else {
            None
        };
    let defaults = MaskDefaults {
        feather: number_of(map, "feather", DEFAULT_FEATHER)?,
        expansion: number_of(map, "expansion", DEFAULT_EXPANSION)?,
        opacity: number_of(map, "opacity", DEFAULT_OPACITY)?,
        blur_radius: whole_of(map, "blur_radius", DEFAULT_BLUR_RADIUS)?,
        sharpen_amount: number_of(map, "sharpen_amount", DEFAULT_SHARPEN_AMOUNT)?,
    };
    let point_map: HashMap<String, PointTrack> = track_data
        .as_ref()
        .map(|report| {
            report
                .points
                .iter()
                .cloned()
                .map(|track| (track.id.clone(), track))
                .collect()
        })
        .unwrap_or_default();
    let region_map: HashMap<String, RegionTrack> = track_data
        .as_ref()
        .map(|report| {
            report
                .regions
                .iter()
                .cloned()
                .map(|track| (track.id.clone(), track))
                .collect()
        })
        .unwrap_or_default();
    for mask in &masks {
        if let Some(point_id) = &mask.track_point {
            if !point_map.contains_key(point_id) {
                return Err(format!(
                    "Mask {} follows the tracked point {point_id}, which the track data does not carry",
                    mask.id
                ));
            }
        }
        if let Some(region_id) = &mask.track_region {
            if !region_map.contains_key(region_id) {
                return Err(format!(
                    "Mask {} follows the tracked region {region_id}, which the track data does not carry",
                    mask.id
                ));
            }
        }
    }

    let bitrate = whole_of(map, "bitrate_kbps", DEFAULT_BITRATE_KBPS)?;
    let requested_workers = whole_of(map, "workers", 0)?;
    let requested_depth = output_depth_of(map)?;
    let alpha_mode = choice_of(map, "alpha", "preserve", ALPHA_MODES)?;

    let header = probe_precision_header(&source)
        .map_err(|e| format!("The source at {} could not be read: {e}", source.display()))?;
    let width = header.width;
    let height = header.height;
    let frame_count = header.frame_count;
    if frame_count == 0 || width == 0 || height == 0 {
        return Err(format!(
            "The source at {} carries no pictures to render",
            source.display()
        ));
    }
    let plan = resolve_output_plan(&output, &header, requested_depth, &alpha_mode)?;

    // Account for streaming reader cache, encoder state, audio, and per-worker
    // 16-bit/f64 mask + effect buffers against the active R16 memory budget.
    let frame_bytes = estimated_precision_frame_bytes(&header)?;
    let reader_bytes = if header.supports_streaming {
        checked_mul_u64(frame_bytes, 2, "streaming reader cache")?
    } else {
        checked_mul_u64(frame_bytes, frame_count as u64, "loaded clip frames")?
    };
    let enc_bytes = encoder_state_bytes(width, height, plan.codec)?;
    let audio_bytes = header.estimated_audio_bytes;
    let pixels_u64 = checked_mul_u64(width as u64, height as u64, "frame pixels")?;
    let uses_blur_or_sharpen = masks.iter().any(|m| {
        m.effect
            .as_ref()
            .is_some_and(|e| matches!(e.kind.as_str(), "blur" | "sharpen"))
    });
    // Per-worker working set: 1 decoded frame + 3 f64 RGB planes (24 B/px) +
    // mask coverage/raster/scratch (24 B/px) + optional blur planes (32 B/px).
    let per_px_work: u64 = 24 + 24 + if uses_blur_or_sharpen { 32 } else { 0 };
    let worker_planes_bytes = checked_mul_u64(pixels_u64, per_px_work, "per-worker mask planes")?;
    let max_blur_radius: u64 = masks
        .iter()
        .filter_map(|m| {
            m.effect.as_ref().and_then(|e| {
                if matches!(e.kind.as_str(), "blur" | "sharpen") {
                    Some(e.radius.unwrap_or(defaults.blur_radius))
                } else {
                    None
                }
            })
        })
        .max()
        .unwrap_or(0);
    let max_feather_radius: u64 = masks
        .iter()
        .flat_map(|m| {
            let base = m.feather.unwrap_or(defaults.feather);
            std::iter::once(base).chain(m.keyframes.iter().filter_map(|k| k.feather))
        })
        .map(|f| ((f / 2.0).max(0.25) * 3.0).ceil().min(u64::MAX as f64) as u64)
        .max()
        .unwrap_or(0);
    let max_kernel_radius = max_blur_radius.max(max_feather_radius);
    let kernel_len = checked_add_u64(
        checked_mul_u64(max_kernel_radius, 2, "blur kernel length")?,
        1,
        "blur kernel length",
    )?;
    let kernel_bytes = checked_mul_u64(
        kernel_len,
        std::mem::size_of::<f64>() as u64,
        "blur kernel bytes",
    )?;
    let per_worker_bytes = checked_add_u64(
        checked_add_u64(
            frame_bytes,
            worker_planes_bytes,
            "per-worker frame+mask bytes",
        )?,
        kernel_bytes,
        "per-worker + kernel bytes",
    )?;
    let fixed_bytes = checked_add_u64(
        checked_add_u64(reader_bytes, enc_bytes, "apply fixed reader+encoder bytes")?,
        audio_bytes,
        "apply fixed + audio bytes",
    )?;

    let (workers, _budget_lease, reserved_bytes) = resolve_budgeted_workers(
        requested_workers,
        frame_count,
        fixed_bytes,
        per_worker_bytes,
        "motion_tracking_masks:apply",
    )?;

    let mut reader = PrecisionVideoReader::open(&source, 2)
        .map_err(|e| format!("The source at {} could not be read: {e}", source.display()))?;
    let fps = reader.header().fps;
    if fps.0 == 0 || fps.1 == 0 {
        return Err("The source carries an invalid frame rate".into());
    }
    let fps_rounded = ((u64::from(fps.0) + u64::from(fps.1) / 2) / u64::from(fps.1))
        .clamp(1, u64::from(u32::MAX)) as u32;
    let audio_tracks = if header.audio_tracks > 0 {
        reader.read_audio_tracks()?
    } else {
        Vec::new()
    };
    let audio_preserved = !audio_tracks.is_empty();

    let staged = unique_staged_path(&output)?;
    let stage_guard = StagedFile(staged.clone());

    let mut stats = vec![MaskStats::default(); masks.len()];
    let chunk_size = workers.max(1);
    let frame_dur_ns = ((1_000_000_000u128 * u128::from(fps.1)) / u128::from(fps.0.max(1))) as u64;
    let topology = crate::media_pipeline::active_topology(false);
    let bitrate_u32 = u32::try_from(bitrate).unwrap_or(u32::MAX);

    enum ActiveWriter {
        Mp4 {
            writer: Mp4Writer,
            h264: Option<RealH264Encoder>,
            hevc: Option<HevcPrecisionIntraEncoder>,
        },
        Mkv {
            sink: PrecisionMatroskaSink,
            h264: Option<RealH264Encoder>,
            hevc: Option<HevcPrecisionIntraEncoder>,
        },
    }

    let mut active_writer = match plan.container {
        OutputContainer::Mp4 | OutputContainer::Mov => {
            let mut writer = Mp4Writer::create_exclusive(
                &staged,
                width as u32,
                height as u32,
                fps_rounded,
                &MediaTags::default(),
                &[],
            )?;
            writer.set_yolo(is_yolo_active())?;
            writer.set_brand(if plan.container == OutputContainer::Mov {
                Mp4Brand::QuickTime
            } else {
                Mp4Brand::Isom
            });
            writer.set_picture_rate(fps.0, fps.1)?;
            writer.set_color_info(
                plan.color.primaries,
                plan.color.transfer_characteristics,
                plan.color.matrix_coefficients,
                plan.color.full_range,
            );
            let mut h264 = None;
            let mut hevc = None;
            match plan.codec {
                OutputCodec::H264 => {
                    let enc = RealH264Encoder::new(width, height, fps_rounded, bitrate_u32);
                    writer.set_video_config(enc.avcc_record());
                    h264 = Some(enc);
                }
                OutputCodec::HevcIntra => {
                    let enc = HevcPrecisionIntraEncoder::new(
                        width,
                        height,
                        fps,
                        plan.bit_depth,
                        plan.chroma,
                        plan.color,
                    )?;
                    writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
                    hevc = Some(enc);
                }
                OutputCodec::V210 => {
                    writer.set_video_codec(*b"v210", [0; 4], Vec::new());
                }
                OutputCodec::Yuv16 => {
                    writer.set_video_codec(yuv16_fourcc(plan.chroma), [0; 4], Vec::new());
                }
                OutputCodec::Rgba16 => {
                    writer.set_video_codec(*b"b64a", [0; 4], Vec::new());
                }
            }
            ActiveWriter::Mp4 { writer, h264, hevc }
        }
        OutputContainer::Mkv => {
            let mut enc_opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Matroska,
                width,
                height,
                fps,
                bitrate_u32,
                audio_tracks.first().map(|a| (a.sample_rate, a.channels)),
            );
            enc_opts.video_bit_depth = plan.bit_depth;
            enc_opts.color_primaries = plan.color.primaries;
            enc_opts.transfer_characteristics = plan.color.transfer_characteristics;
            enc_opts.matrix_coefficients = plan.color.matrix_coefficients;
            enc_opts.full_range = plan.color.full_range;
            enc_opts.write_colr_nclx = true;
            enc_opts.audio_codec = RecordingAudioCodec::Aac;
            enc_opts.audio_bitrate_kbps = (bitrate_u32 / 8).max(64);
            let audio_meta: Vec<(u32, usize, [u8; 3], String)> = audio_tracks
                .iter()
                .map(|s| (s.sample_rate, s.channels, s.language, s.name.clone()))
                .collect();
            let mut h264 = None;
            let mut hevc = None;
            let (fourcc, cfg): ([u8; 4], Vec<u8>) = match plan.codec {
                OutputCodec::H264 => {
                    let enc = RealH264Encoder::new(width, height, fps_rounded, bitrate_u32);
                    let avcc = enc.avcc_record();
                    h264 = Some(enc);
                    (*b"avc1", avcc)
                }
                OutputCodec::HevcIntra => {
                    let enc = HevcPrecisionIntraEncoder::new(
                        width,
                        height,
                        fps,
                        plan.bit_depth,
                        plan.chroma,
                        plan.color,
                    )?;
                    let hvcc = enc.hvcc();
                    hevc = Some(enc);
                    (*b"hvc1", hvcc)
                }
                OutputCodec::V210 => (*b"v210", Vec::new()),
                OutputCodec::Yuv16 => (yuv16_fourcc(plan.chroma), Vec::new()),
                OutputCodec::Rgba16 => (*b"b64a", Vec::new()),
            };
            let sink =
                PrecisionMatroskaSink::create(&staged, &enc_opts, fourcc, &cfg, &audio_meta)?;
            ActiveWriter::Mkv { sink, h264, hevc }
        }
    };

    // Process frames in bounded streaming chunks so resident memory stays O(workers)
    // regardless of clip length.
    for chunk_start in (0..frame_count).step_by(chunk_size) {
        let chunk_end = (chunk_start + chunk_size).min(frame_count);
        let len = chunk_end - chunk_start;

        let mut chunk_frames = Vec::new();
        chunk_frames
            .try_reserve_exact(len)
            .map_err(|e| format!("Could not allocate frame chunk: {e}"))?;
        let mut chunk_states = Vec::new();
        chunk_states
            .try_reserve_exact(len)
            .map_err(|e| format!("Could not allocate chunk mask states: {e}"))?;

        for frame_index in chunk_start..chunk_end {
            chunk_frames.push(reader.load_frame(frame_index)?);
            let mut per_mask = Vec::new();
            per_mask
                .try_reserve_exact(masks.len())
                .map_err(|e| format!("Could not allocate mask frame states: {e}"))?;
            for mask in &masks {
                per_mask.push(mask_state(
                    mask,
                    frame_index as u64,
                    &point_map,
                    &region_map,
                    &defaults,
                )?);
            }
            chunk_states.push(per_mask);
        }

        // Process the chunk in parallel across `workers` threads.
        let masks_ref = &masks;
        let alpha_mode_ref = alpha_mode.as_str();
        let mut processed: Vec<(usize, R<(PrecisionFrame, Vec<MaskStats>)>)> = Vec::new();
        processed
            .try_reserve_exact(len)
            .map_err(|e| format!("Could not allocate chunk results: {e}"))?;

        if workers <= 1 || len <= 1 {
            for (idx, (frame, states)) in chunk_frames
                .into_iter()
                .zip(chunk_states.iter())
                .enumerate()
            {
                let mut local = vec![MaskStats::default(); masks_ref.len()];
                let res = apply_masks_to_precision_frame(
                    frame,
                    masks_ref,
                    states,
                    &defaults,
                    &plan,
                    alpha_mode_ref,
                    &mut local,
                )
                .map(|f| (f, local));
                processed.push((idx, res));
            }
        } else {
            let indexed: Vec<(usize, PrecisionFrame, Vec<MaskFrameState>)> = chunk_frames
                .into_iter()
                .zip(chunk_states.into_iter())
                .enumerate()
                .map(|(i, (f, s))| (i, f, s))
                .collect();
            std::thread::scope(|scope| {
                let mut handles = Vec::new();
                for (i, frame, states) in indexed {
                    handles.push(scope.spawn(move || {
                        let mut local = vec![MaskStats::default(); masks_ref.len()];
                        let res = apply_masks_to_precision_frame(
                            frame,
                            masks_ref,
                            &states,
                            &defaults,
                            &plan,
                            alpha_mode_ref,
                            &mut local,
                        )
                        .map(|f| (f, local));
                        (i, res)
                    }));
                }
                for handle in handles {
                    match handle.join() {
                        Ok(item) => processed.push(item),
                        Err(_) => processed.push((
                            usize::MAX,
                            Err("A motion_tracking_masks worker thread panicked".into()),
                        )),
                    }
                }
            });
            processed.sort_by_key(|(idx, _)| *idx);
        }

        // Encode and stream the processed frames out immediately.
        for (offset, item) in processed.into_iter().enumerate() {
            let (out_frame, local_stats) = item.1?;
            for (slot, stat) in stats.iter_mut().zip(local_stats.iter()) {
                slot.merge(stat);
            }
            let frame_index = chunk_start + offset;
            let pts_us = (frame_index as u128 * 1_000_000 * u128::from(fps.1)
                / u128::from(fps.0.max(1))) as u64;
            let pts_ns = (frame_index as u128 * 1_000_000_000 * u128::from(fps.1)
                / u128::from(fps.0.max(1))) as u64;

            match &mut active_writer {
                ActiveWriter::Mp4 { writer, h264, hevc } => match plan.codec {
                    OutputCodec::H264 => {
                        let yuv = frame_to_yuv(&out_frame, &plan);
                        let (y, u, v) = yuv.to_yuv420p8();
                        let enc = h264.as_mut().expect("h264 encoder");
                        let (sample, _) =
                            enc.encode_yuv420p(&topology, &y, &u, &v, pts_us, frame_index == 0);
                        writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
                    }
                    OutputCodec::HevcIntra => {
                        let yuv = frame_to_yuv(&out_frame, &plan);
                        let enc = hevc.as_ref().expect("hevc encoder");
                        let sample = enc.encode_idr_hvcc(&yuv)?;
                        writer.write_video_sample(&sample, true)?;
                    }
                    OutputCodec::V210 => {
                        let yuv = frame_to_yuv(&out_frame, &plan);
                        let packed = pack_v210(&yuv)?;
                        writer.write_video_sample(&packed, true)?;
                    }
                    OutputCodec::Yuv16 => {
                        let yuv = frame_to_yuv(&out_frame, &plan);
                        let (_, packed) = pack_yuv16(&yuv)?;
                        writer.write_video_sample(&packed, true)?;
                    }
                    OutputCodec::Rgba16 => {
                        let pic = frame_to_rgb16(&out_frame);
                        let packed = pack_b64a(&pic);
                        writer.write_video_sample(&packed, true)?;
                    }
                },
                ActiveWriter::Mkv { sink, h264, hevc } => match plan.codec {
                    OutputCodec::H264 => {
                        let yuv = frame_to_yuv(&out_frame, &plan);
                        let (y, u, v) = yuv.to_yuv420p8();
                        let enc = h264.as_mut().expect("h264 encoder");
                        let (sample, _) =
                            enc.encode_yuv420p(&topology, &y, &u, &v, pts_us, frame_index == 0);
                        sink.write_video_packet(TimedPacket {
                            data: &sample.avcc_sample,
                            pts_ns,
                            duration_ns: frame_dur_ns,
                            keyframe: sample.keyframe,
                        })?;
                    }
                    OutputCodec::HevcIntra => {
                        let yuv = frame_to_yuv(&out_frame, &plan);
                        let enc = hevc.as_ref().expect("hevc encoder");
                        let sample = enc.encode_idr_hvcc(&yuv)?;
                        sink.write_video_packet(TimedPacket {
                            data: &sample,
                            pts_ns,
                            duration_ns: frame_dur_ns,
                            keyframe: true,
                        })?;
                    }
                    OutputCodec::V210 => {
                        let yuv = frame_to_yuv(&out_frame, &plan);
                        let packed = pack_v210(&yuv)?;
                        sink.write_video_packet(TimedPacket {
                            data: &packed,
                            pts_ns,
                            duration_ns: frame_dur_ns,
                            keyframe: true,
                        })?;
                    }
                    OutputCodec::Yuv16 => {
                        let yuv = frame_to_yuv(&out_frame, &plan);
                        let (_, packed) = pack_yuv16(&yuv)?;
                        sink.write_video_packet(TimedPacket {
                            data: &packed,
                            pts_ns,
                            duration_ns: frame_dur_ns,
                            keyframe: true,
                        })?;
                    }
                    OutputCodec::Rgba16 => {
                        let pic = frame_to_rgb16(&out_frame);
                        let packed = pack_b64a(&pic);
                        sink.write_video_packet(TimedPacket {
                            data: &packed,
                            pts_ns,
                            duration_ns: frame_dur_ns,
                            keyframe: true,
                        })?;
                    }
                },
            }
        }
    }

    match active_writer {
        ActiveWriter::Mp4 { mut writer, .. } => {
            if !audio_tracks.is_empty() {
                write_mp4_audio(&mut writer, &audio_tracks, bitrate_u32)?;
            }
            writer.finish()?;
        }
        ActiveWriter::Mkv { mut sink, .. } => {
            if !audio_tracks.is_empty() {
                let pcm_tracks: Vec<disc_library::audio_codecs::PcmTrack> = audio_tracks
                    .into_iter()
                    .map(|s| disc_library::audio_codecs::PcmTrack {
                        sample_rate: s.sample_rate,
                        channels: s.channels,
                        samples: s.samples,
                        language: s.language,
                        name: s.name,
                    })
                    .collect();
                sink.write_audio_tracks(&pcm_tracks)?;
            }
            sink.finish()?;
        }
    }

    crate::queue::publish(&staged, &output).map_err(|e| {
        format!(
            "Cannot publish {} without overwriting: {e}",
            output.display()
        )
    })?;
    drop(stage_guard);

    let report_path = optional_path(map, "report")?;
    let frames_f64 = frame_count.max(1) as f64;
    let mask_reports: Vec<Value> = masks
        .iter()
        .zip(stats.iter())
        .map(|(mask, stat)| {
            let mean_rot = if stat.rotation_samples > 0 {
                stat.rotation_sum / stat.rotation_samples as f64
            } else {
                mask.rotation
            };
            json!({
                "id": mask.id,
                "shape": mask.shape,
                "covered_mean": stat.covered / frames_f64,
                "inside_delta": if stat.inside_count > 0.0 {
                    stat.inside_delta / stat.inside_count
                } else {
                    0.0
                },
                "outside_delta": if stat.outside_count > 0.0 {
                    stat.outside_delta / stat.outside_count
                } else {
                    0.0
                },
                "rotation_deg": mean_rot,
                "rotation_range_deg": [stat.min_rotation_deg, stat.max_rotation_deg],
            })
        })
        .collect();
    let result = json!({
        "action": "apply",
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "width": width,
        "height": height,
        "frames": frame_count,
        "source_bit_depth": header.bit_depth,
        "bit_depth": plan.bit_depth,
        "codec": plan.codec.label(),
        "chroma": plan.chroma.label(),
        "has_alpha": plan.has_alpha,
        "color": {
            "primaries": plan.color.primaries,
            "transfer": plan.color.transfer_characteristics,
            "matrix": plan.color.matrix_coefficients,
            "full_range": plan.color.full_range,
        },
        "workers": workers,
        "streaming": header.supports_streaming,
        "reserved_bytes": reserved_bytes,
        "resource_mode": shared_config().mode.key(),
        "audio_preserved": audio_preserved,
        "masks": mask_reports,
    });
    if let Some(path) = &report_path {
        write_json(path, &result)?;
    }
    Ok(result)
}

fn write_json(path: &Path, value: &Value) -> R<()> {
    let text = serde_json::to_string_pretty(value)
        .map_err(|e| format!("The document could not be serialised: {e}"))?;
    std::fs::write(path, format!("{text}\n")).map_err(|e| {
        format!(
            "The document at {} could not be written: {e}",
            path.display()
        )
    })
}

// ---------------------------------------------------------------------------
// The tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn solid_rgb16(
        width: usize,
        height: usize,
        colour: [u16; 3],
        alpha: Option<u16>,
    ) -> PrecisionFrame {
        let pixels = vec![Colour::new(colour[0], colour[1], colour[2]); width * height];
        let alpha_plane = alpha.map(|a| vec![a; width * height]);
        PrecisionFrame::Rgb16(
            Picture::with_alpha(width as u32, height as u32, pixels, alpha_plane).unwrap(),
        )
    }

    fn textured_rgb16_frame(
        width: usize,
        height: usize,
        square_x: i32,
        square_y: i32,
    ) -> PrecisionFrame {
        let mut pixels = vec![Colour::default(); width * height];
        for y in 0..height {
            for x in 0..width {
                let checker = ((x / 4) + (y / 4)) % 2;
                let base = if checker == 0 { 40u16 } else { 90u16 };
                let noise = ((x * 31 + y * 17) % 23) as u16;
                pixels[y * width + x] = Colour::new(
                    (base + noise / 4) * 257,
                    (base + noise / 3) * 257,
                    (base + noise / 5) * 257,
                );
            }
        }
        for y in square_y..square_y + 10 {
            for x in square_x..square_x + 10 {
                if x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height {
                    pixels[y as usize * width + x as usize] =
                        Colour::new(240 * 257, 240 * 257, 240 * 257);
                }
            }
        }
        PrecisionFrame::Rgb16(
            Picture::with_alpha(width as u32, height as u32, pixels, None).unwrap(),
        )
    }

    fn test_settings() -> TrackSettings {
        TrackSettings {
            frame: 4,
            direction: "both".to_owned(),
            step: 1,
            pyramid_levels: 3,
            window: 9,
            search_radius: 24,
            max_iterations: 16,
            confidence_floor: 0.02,
            workers: 0,
        }
    }

    #[test]
    fn the_tracker_follows_a_moving_square() {
        let width = 96usize;
        let height = 64usize;
        let frames: Vec<PrecisionFrame> = (0..8)
            .map(|index| textured_rgb16_frame(width, height, 20 + index as i32 * 3, 30))
            .collect();
        let settings = test_settings();
        let color = ColorMetadata::bt709();
        let anchor_pyr = build_pyramid(
            luma_plane_precision(&frames[4], color).unwrap(),
            settings.pyramid_levels as usize,
        )
        .unwrap();
        let mut tpl = extract_template(&anchor_pyr, 32.5, 30.5, settings.window).unwrap();
        let mut x = 32.5;
        let mut y = 30.5;
        for frame_idx in 5..8 {
            let target_pyr = build_pyramid(
                luma_plane_precision(&frames[frame_idx], color).unwrap(),
                settings.pyramid_levels as usize,
            )
            .unwrap();
            let sample = track_step_template(&tpl, &target_pyr, x, y, &settings, 1);
            let expected_x = 20.5 + frame_idx as f64 * 3.0;
            let expected_y = 30.5;
            assert!(
                (sample.x - expected_x).abs() < 2.5,
                "frame {frame_idx} tracked to x {}, expected near {expected_x}",
                sample.x
            );
            assert!(
                (sample.y - expected_y).abs() < 2.5,
                "frame {frame_idx} tracked to y {}, expected near {expected_y}",
                sample.y
            );
            x = sample.x;
            y = sample.y;
            tpl = extract_template(&target_pyr, x, y, settings.window).unwrap();
        }
    }

    #[test]
    fn the_similarity_fit_recovers_a_translation_and_scale() {
        let base = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]];
        let observed = vec![[5.0, 5.0], [25.0, 5.0], [25.0, 25.0], [5.0, 25.0]];
        let (error, fit) = fit_similarity(&base, &observed);
        assert!(error < 1e-9, "the fit error was {error}");
        assert!((fit.0 - 2.0).abs() < 1e-9, "the scale was {}", fit.0);
        assert!(fit.1.abs() < 1e-9, "the rotation was {}", fit.1);
        assert!((fit.2 - 5.0).abs() < 1e-9, "the x shift was {}", fit.2);
        assert!((fit.3 - 5.0).abs() < 1e-9, "the y shift was {}", fit.3);
    }

    fn bare_mask(shape: &str) -> Mask {
        Mask {
            id: "box".to_owned(),
            shape: shape.to_owned(),
            closed: true,
            points: Vec::new(),
            rect: Some([10.0, 10.0, 20.0, 12.0]),
            ellipse: Some([20.0, 16.0, 10.0, 6.0]),
            rotation: 0.0,
            feather: None,
            expansion: None,
            invert: false,
            opacity: None,
            track_point: None,
            track_region: None,
            offset_x: 0.0,
            offset_y: 0.0,
            keyframes: Vec::new(),
            effect: None,
        }
    }

    fn bare_state() -> MaskFrameState {
        MaskFrameState {
            offset_x: 0.0,
            offset_y: 0.0,
            rotation_deg: 0.0,
            feather: 0.0,
            expansion: 0.0,
            opacity: 1.0,
            similarity: None,
            follow: None,
        }
    }

    fn bare_defaults() -> MaskDefaults {
        MaskDefaults {
            feather: 0.0,
            expansion: 0.0,
            opacity: 1.0,
            blur_radius: 8,
            sharpen_amount: 0.75,
        }
    }

    #[test]
    fn a_rectangle_mask_covers_its_rectangle() {
        let mask = bare_mask("rectangle");
        let coverage = mask_coverage(&mask, &bare_state(), 64, 48).unwrap();
        assert!(
            coverage[20 * 64 + 20] > 0.9,
            "the rectangle covers its middle"
        );
        assert!(
            coverage[5 * 64 + 5] < 0.1,
            "the rectangle spares the corner"
        );
    }

    #[test]
    fn rotated_rectangle_and_ellipse_preserve_orientation_and_area() {
        // 1. A 20x20 square centered at (32, 32) rotated 45 degrees by a
        //    tracked region similarity transform must NOT collapse to zero
        //    width — it must cover ~400 px as a diamond.
        let mut rect_mask = bare_mask("rectangle");
        rect_mask.rect = Some([22.0, 22.0, 20.0, 20.0]);
        let angle = std::f64::consts::FRAC_PI_4;
        let (c, s) = (angle.cos(), angle.sin());
        let cx = 32.0;
        let cy = 32.0;
        let tx = cx - (c * cx - s * cy);
        let ty = cy - (c * cy + s * cx);
        let mut state = bare_state();
        state.similarity = Some((c, s, tx, ty));

        let cov = mask_coverage(&rect_mask, &state, 64, 64).unwrap();
        let area: f64 = cov.iter().sum();
        assert!(
            (area - 400.0).abs() < 15.0,
            "45-degree rotated square area should stay ~400, got {area}"
        );
        // Original top-left corner (23, 23) is now outside the rotated diamond,
        // while the top tip (32, 20) is inside the rotated diamond.
        assert!(
            cov[23 * 64 + 23] < 0.1,
            "axis-aligned corner should be outside diamond"
        );
        assert!(
            cov[20 * 64 + 32] > 0.9,
            "rotated diamond tip should be covered"
        );

        // 2. An elongated horizontal ellipse (rx=16, ry=4) rotated 90 degrees
        //    must become a vertical ellipse covering (32, 44) and sparing (44, 32).
        let mut ell_mask = bare_mask("ellipse");
        ell_mask.ellipse = Some([32.0, 32.0, 16.0, 4.0]);
        let mut ell_state = bare_state();
        ell_state.rotation_deg = 90.0;
        let ecov = mask_coverage(&ell_mask, &ell_state, 64, 64).unwrap();
        let earea: f64 = ecov.iter().sum();
        let expected_area = std::f64::consts::PI * 16.0 * 4.0;
        assert!(
            (earea - expected_area).abs() < 12.0,
            "90-degree rotated ellipse area should stay ~{expected_area:.1}, got {earea:.1}"
        );
        assert!(
            ecov[44 * 64 + 32] > 0.9,
            "vertical tip of rotated ellipse must be covered"
        );
        assert!(
            ecov[32 * 64 + 44] < 0.1,
            "old horizontal tip must be uncovered after 90-deg rotation"
        );
    }

    #[test]
    fn expansion_grows_and_inversion_flips_a_mask() {
        let mut mask = bare_mask("rectangle");
        mask.rect = Some([28.0, 20.0, 8.0, 8.0]);
        mask.expansion = Some(4.0);
        mask.invert = true;
        let mut state = bare_state();
        state.expansion = 4.0;
        let coverage = mask_coverage(&mask, &state, 64, 48).unwrap();
        assert!(coverage[24 * 64 + 32] < 0.1, "the grown box stays clear");
        assert!(
            coverage[24 * 64 + 10] > 0.9,
            "the outside inverts to covered"
        );
    }

    #[test]
    fn keyframes_interpolate_with_the_named_easing() {
        let mut mask = bare_mask("rectangle");
        mask.feather = Some(2.0);
        mask.opacity = Some(1.0);
        mask.keyframes.push(MaskKeyframe {
            frame: 0,
            offset_x: 0.0,
            offset_y: 0.0,
            rotation: Some(0.0),
            feather: Some(0.0),
            expansion: None,
            opacity: Some(0.0),
            easing: "linear".to_owned(),
        });
        mask.keyframes.push(MaskKeyframe {
            frame: 10,
            offset_x: 10.0,
            offset_y: 0.0,
            rotation: Some(90.0),
            feather: Some(4.0),
            expansion: None,
            opacity: Some(1.0),
            easing: "linear".to_owned(),
        });
        let points: HashMap<String, PointTrack> = HashMap::new();
        let regions: HashMap<String, RegionTrack> = HashMap::new();
        let defaults = bare_defaults();
        let mid = mask_state(&mask, 5, &points, &regions, &defaults).expect("the state");
        assert!((mid.offset_x - 5.0).abs() < 1e-9);
        assert!((mid.rotation_deg - 45.0).abs() < 1e-9);
        assert!((mid.opacity - 0.5).abs() < 1e-9);
        assert!((mid.feather - 2.0).abs() < 1e-9);
        let held = mask_state(&mask, 20, &points, &regions, &defaults).expect("the state");
        assert!((held.offset_x - 10.0).abs() < 1e-9);
        assert!((held.rotation_deg - 90.0).abs() < 1e-9);
        mask.keyframes[0].easing = "hold".to_owned();
        let held_mid = mask_state(&mask, 5, &points, &regions, &defaults).expect("the state");
        assert!((held_mid.offset_x - 0.0).abs() < 1e-9);
        assert!((held_mid.rotation_deg - 0.0).abs() < 1e-9);
    }

    #[test]
    fn a_tracked_mask_follows_its_point() {
        let mut mask = bare_mask("rectangle");
        mask.track_point = Some("ball".to_owned());
        let track = PointTrack {
            id: "ball".to_owned(),
            anchor_x: 10.0,
            anchor_y: 10.0,
            samples: vec![
                TrackSample {
                    frame: 0,
                    x: 10.0,
                    y: 10.0,
                    confidence: 1.0,
                    visible: true,
                    redetected: false,
                },
                TrackSample {
                    frame: 2,
                    x: 20.0,
                    y: 10.0,
                    confidence: 1.0,
                    visible: true,
                    redetected: false,
                },
            ],
            occluded_frames: Vec::new(),
        };
        let points: HashMap<String, PointTrack> =
            std::iter::once((track.id.clone(), track)).collect();
        let regions: HashMap<String, RegionTrack> = HashMap::new();
        let state = mask_state(&mask, 1, &points, &regions, &bare_defaults()).expect("the state");
        let follow = state.follow.expect("the mask follows its point");
        assert!((follow.0 - 5.0).abs() < 1e-9 && follow.1.abs() < 1e-9);
    }

    #[test]
    fn a_composite_mask_preserves_16bit_precision_and_alpha() {
        let frame = solid_rgb16(32, 32, [10_123, 20_456, 30_789], Some(41_234));
        let mut mask = bare_mask("rectangle");
        mask.rect = Some([8.0, 8.0, 16.0, 16.0]);
        mask.effect = Some(MaskEffect {
            kind: "composite".to_owned(),
            region: "inside".to_owned(),
            radius: Some(8),
            amount: Some(0.75),
            brightness: 0.0,
            contrast: 0.0,
            gamma: 1.0,
            temperature: 0.0,
            saturation: 0.0,
            color: [200, 100, 50],
        });
        let plan = OutputPlan {
            container: OutputContainer::Mov,
            codec: OutputCodec::Rgba16,
            bit_depth: 16,
            chroma: ChromaSubsampling::Yuv444,
            has_alpha: true,
            color: ColorMetadata::bt709(),
        };
        let mut stats = vec![MaskStats::default()];
        let out = apply_masks_to_precision_frame(
            frame,
            &[mask],
            &[bare_state()],
            &bare_defaults(),
            &plan,
            "preserve",
            &mut stats,
        )
        .unwrap();
        let pic = match out {
            PrecisionFrame::Rgb16(p) => p,
            _ => panic!("expected 16-bit RGB output"),
        };
        // Inside pixel replaced by composite color at 16-bit scale
        assert_eq!(pic.rgb_at(16, 16), [200 * 257, 100 * 257, 50 * 257]);
        // Outside pixel retains exact 16-bit value without 8-bit quantization
        assert_eq!(pic.rgb_at(0, 0), [10_123, 20_456, 30_789]);
        // Alpha preserved at 16-bit precision
        assert_eq!(pic.alpha_at(0, 0), Some(41_234));
        assert_eq!(pic.alpha_at(16, 16), Some(41_234));
        assert!(stats[0].inside_count > 0.0);
        assert!(stats[0].outside_count > 0.0);
        assert!(stats[0].inside_delta > 0.0);
        assert_eq!(stats[0].outside_delta, 0.0);
    }

    #[test]
    fn a_mask_document_round_trips_with_rotation() {
        let text = r#"{"masks":[{"id":"spot","shape":"rectangle","rect":{"x":4,"y":4,"width":20,"height":10,"rotation":37.5},"feather":2.5,"expansion":-1.0,"opacity":0.8,"track":{"point":"ball"},"keyframes":[{"frame":0,"offset":{"x":1,"y":2},"rotation":15.0,"easing":"ease_in"}],"effect":{"kind":"blur","radius":5}}]}"#;
        let value: Value = serde_json::from_str(text).expect("valid json");
        let masks = parse_mask_list(&value).expect("the masks parse");
        assert_eq!(masks.len(), 1);
        assert!((masks[0].rotation - 37.5).abs() < 1e-9);
        let written = mask_document(&masks);
        let reparsed = parse_mask_list(&written).expect("the document parses");
        assert_eq!(reparsed.len(), 1);
        assert_eq!(reparsed[0].id, "spot");
        assert!((reparsed[0].rotation - 37.5).abs() < 1e-9);
        assert_eq!(reparsed[0].track_point.as_deref(), Some("ball"));
        assert!((reparsed[0].feather.expect("feather") - 2.5).abs() < 1e-9);
        assert!((reparsed[0].expansion.expect("expansion") + 1.0).abs() < 1e-9);
        assert!((reparsed[0].opacity.expect("opacity") - 0.8).abs() < 1e-9);
        assert_eq!(reparsed[0].keyframes.len(), 1);
        assert_eq!(reparsed[0].keyframes[0].rotation, Some(15.0));
        assert_eq!(reparsed[0].keyframes[0].easing, "ease_in");
        assert_eq!(
            reparsed[0].effect.as_ref().expect("an effect").radius,
            Some(5)
        );
    }

    #[test]
    fn the_request_validation_catches_bad_fields_and_values() {
        let mut map = Map::new();
        map.insert("action".into(), json!("track"));
        map.insert("source".into(), json!("/tmp/clip.mp4"));
        map.insert("points".into(), json!([{"x": 1, "y": 2}]));
        assert_eq!(validate_request(&map).expect("the request"), "track");
        map.insert("window".into(), json!(1));
        assert!(
            validate_request(&map).is_err(),
            "window < 3 must be refused at request validation"
        );
        map.insert("window".into(), json!(7));
        map.insert("nonsense".into(), json!(1));
        let error = validate_request(&map).expect_err("the field is unknown");
        assert!(
            error.contains("nonsense"),
            "the error named the field: {error}"
        );
        map.remove("nonsense");
        map.remove("points");
        let error = validate_request(&map).expect_err("the track needs inputs");
        assert!(
            error.contains("points"),
            "the error named the inputs: {error}"
        );
    }

    #[test]
    fn worker_resolution_enforces_memory_budget_without_hard_caps() {
        // An astronomical worker count exceeds the active Standard memory budget
        // truthfully via checked arithmetic + BudgetLease, without any hard cap.
        let err = resolve_budgeted_workers(
            1_000_000_000,
            10,
            64 * 1024,
            64 * 1024,
            "motion_tracking_masks:test",
        )
        .expect_err("1B workers must exceed the memory budget");
        assert!(
            err.contains("memory") || err.contains("budget") || err.contains("overflow"),
            "unexpected budget refusal: {err}"
        );
    }

    #[test]
    fn the_status_action_answers_the_surface() {
        let result = operation(&json!({"action": "status"})).expect("the status");
        assert_eq!(result["action"], json!("status"));
        assert!(result["actions"].as_array().expect("actions").len() >= 5);
        assert!(result["defaults"].is_object());
    }
}
