//! Motion tracking masks: track points and planar regions forward and
//! backward through a clip, draw and edit bezier and shape masks with
//! feathering, expansion, inversion and keyframes, and apply tracked masks
//! to blur, color correction, sharpening and compositing effects.
//!
//! The tracker is a coarse-to-fine pyramid block matcher with sub-pixel
//! refinement and an honest confidence measure: the confidence of a sample
//! comes from the sharpness of the match minimum and the texture under the
//! point, so a flat or ambiguous patch reports a low number instead of a
//! fake one. Region tracking tracks every corner and fits a similarity
//! transform to the corners, so a planar region follows scale, rotation and
//! translation together.
//!
//! Mask geometry is drawn once and edited through keyframes; every mask
//! attribute (feather, expansion, opacity, offset) is animatable, and a
//! mask can follow a tracked point or region for the whole render.

use std::collections::{BTreeSet, HashMap};
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::disc::R;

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
    match action.as_str() {
        "track" => {
            source_of(fields)?;
            let has_points = fields
                .get("points")
                .is_some_and(|v| !v.is_null() && !is_empty_list(v));
            let has_regions = fields
                .get("regions")
                .is_some_and(|v| !v.is_null() && !is_empty_list(v));
            if !has_points && !has_regions {
                return Err(
                    "The track action needs points or regions to follow through the clip".into()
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
            let inline = fields.get("masks").filter(|v| !v.is_null());
            let file = fields.get("masks_file").filter(|v| !v.is_null());
            match (inline, file) {
                (None, None) => {
                    return Err("The apply action needs masks or a masks_file to render".into())
                }
                (Some(_), Some(_)) => {
                    return Err(
                        "Provide masks or masks_file with the apply action, not both".into()
                    )
                }
                _ => {}
            }
            if let Some(masks) = inline {
                let list = parse_mask_list(masks)?;
                if list.is_empty() {
                    return Err("The apply action was given no masks".into());
                }
            }
        }
        _ => {}
    }
    Ok(action)
}

/// The operation's saved defaults: the settings fields only, each within its
/// bounds.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in values.keys() {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown motion_tracking_masks field {key:?}"));
        }
    }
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
        if !(0.0..=1.0e6).contains(&feather) {
            return Err("The feather setting must sit between 0 and 1000000 pixels".into());
        }
    }
    if let Some(expansion) = optional_number(values, "expansion")? {
        if !(-1.0e6..=1.0e6).contains(&expansion) {
            return Err(
                "The expansion setting must sit between -1000000 and 1000000 pixels".into()
            );
        }
    }
    if let Some(opacity) = optional_number(values, "opacity")? {
        if !(0.0..=1.0).contains(&opacity) {
            return Err("The opacity setting must sit between 0 and 1".into());
        }
    }
    let blur = whole_of(values, "blur_radius", DEFAULT_BLUR_RADIUS)?;
    if blur > 1.0e6 as u64 {
        return Err("The blur_radius setting must sit between 0 and 1000000 pixels".into());
    }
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
    Ok(())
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
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(Some(PathBuf::from(text.trim()))),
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
                        .filter(|n| n.fract() == 0.0)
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
                    .filter(|n| n.fract() == 0.0)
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

// ---------------------------------------------------------------------------
// Tracking
// ---------------------------------------------------------------------------

/// One picture plane of tracking samples.
#[derive(Clone, Debug)]
struct Plane {
    width: usize,
    height: usize,
    data: Vec<f32>,
}

impl Plane {
    fn at(&self, x: usize, y: usize) -> f32 {
        self.data[y * self.width + x]
    }
}

/// One tracked sample of a point.
#[derive(Clone, Debug, PartialEq)]
struct TrackSample {
    frame: u64,
    x: f64,
    y: f64,
    confidence: f64,
}

/// The trajectory of one tracked point.
#[derive(Clone, Debug)]
struct PointTrack {
    id: String,
    anchor_x: f64,
    anchor_y: f64,
    samples: Vec<TrackSample>,
}

/// One tracked sample of a planar region.
#[derive(Clone, Debug)]
struct RegionSample {
    frame: u64,
    corners: Vec<[f64; 2]>,
    confidence: f64,
    fit_error: f64,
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
    let mut out = Vec::with_capacity(items.len());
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
                .ok_or_else(|| {
                    format!("Tracked point {index} has a {key} that is not a number")
                })?;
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
    let mut out = Vec::with_capacity(items.len());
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
    let mut corners = Vec::with_capacity(items.len());
    for (corner_index, item) in items.iter().enumerate() {
        let pair = item.as_array().filter(|pair| pair.len() == 2).ok_or_else(|| {
            format!(
                "Tracked region {index} corner {corner_index} must be an [x, y] pair"
            )
        })?;
        let x = pair[0]
            .as_f64()
            .or_else(|| pair[0].as_i64().map(|n| n as f64))
            .ok_or_else(|| {
                format!(
                    "Tracked region {index} corner {corner_index} has a non-numeric x"
                )
            })?;
        let y = pair[1]
            .as_f64()
            .or_else(|| pair[1].as_i64().map(|n| n as f64))
            .ok_or_else(|| {
                format!(
                    "Tracked region {index} corner {corner_index} has a non-numeric y"
                )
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

fn luma_plane(frame: &[u8], width: usize, height: usize) -> Plane {
    let mut data = vec![0f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let index = y * width + x;
            let base = index * 3;
            let r = frame[base] as f32;
            let g = frame[base + 1] as f32;
            let b = frame[base + 2] as f32;
            data[index] = 0.299 * r + 0.587 * g + 0.114 * b;
        }
    }
    Plane {
        width,
        height,
        data,
    }
}

fn downsample(plane: &Plane) -> Plane {
    let width = plane.width / 2;
    let height = plane.height / 2;
    let mut data = vec![0f32; width * height];
    for y in 0..height {
        for x in 0..width {
            let a = plane.at(x * 2, y * 2);
            let b = plane.at(x * 2 + 1, y * 2);
            let c = plane.at(x * 2, y * 2 + 1);
            let d = plane.at(x * 2 + 1, y * 2 + 1);
            data[y * width + x] = (a + b + c + d) / 4.0;
        }
    }
    Plane {
        width,
        height,
        data,
    }
}

/// The pyramid of one picture, coarsest level last.
fn build_pyramid(plane: &Plane, levels: usize) -> Vec<Plane> {
    let mut out = vec![plane.clone()];
    while out.len() < levels {
        let next = downsample(out.last().expect("a plane"));
        if next.width < 4 || next.height < 4 {
            break;
        }
        out.push(next);
    }
    out
}

fn sample_plane(plane: &Plane, x: f64, y: f64) -> f32 {
    let xi = x.round().clamp(0.0, (plane.width - 1) as f64) as usize;
    let yi = y.round().clamp(0.0, (plane.height - 1) as f64) as usize;
    plane.at(xi, yi)
}

/// The mean squared difference between the reference window and the target
/// window shifted by the given offset, both centred on the same place. A
/// reference pixel whose counterpart falls off the target plane is charged
/// the largest possible difference rather than dropped.
fn window_ssd(
    reference: &Plane,
    target: &Plane,
    cx: f64,
    cy: f64,
    half: i32,
    dx: i32,
    dy: i32,
) -> f64 {
    let mut total = 0.0f64;
    let mut count = 0u32;
    for oy in -half..=half {
        for ox in -half..=half {
            let rx = cx + ox as f64;
            let ry = cy + oy as f64;
            if rx < 0.0
                || ry < 0.0
                || rx >= (reference.width - 1) as f64
                || ry >= (reference.height - 1) as f64
            {
                continue;
            }
            let tx = rx + dx as f64;
            let ty = ry + dy as f64;
            if tx < 0.0
                || ty < 0.0
                || tx >= (target.width - 1) as f64
                || ty >= (target.height - 1) as f64
            {
                // Dropping the pair instead lets a position that merely
                // pushes the feature off the target plane out-score the true
                // match on a periodic background, where the background alone
                // can self-match at a distant offset.
                total += 255.0 * 255.0;
                count += 1;
                continue;
            }
            let a = f64::from(sample_plane(reference, rx, ry));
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

/// The mean absolute gradient of the reference window, the texture measure.
fn window_texture(plane: &Plane, cx: f64, cy: f64, half: i32) -> f64 {
    let mut total = 0.0f64;
    let mut count = 0u32;
    for oy in -half..=half {
        for ox in -half..=half {
            let x = cx + ox as f64;
            let y = cy + oy as f64;
            if x < 1.0
                || y < 1.0
                || x >= (plane.width - 2) as f64
                || y >= (plane.height - 2) as f64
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

/// One level of the search: the integer offset that minimises the window
/// difference, clamped to the picture the search runs over.
fn best_offset(
    reference: &Plane,
    target: &Plane,
    cx: f64,
    cy: f64,
    half: i32,
    radius: i32,
) -> (i32, i32) {
    let room_x = (reference.width as i32 / 2).saturating_sub(1).max(1);
    let room_y = (reference.height as i32 / 2).saturating_sub(1).max(1);
    let radius = radius.min(room_x).min(room_y).max(1);
    let mut best_x = 0i32;
    let mut best_y = 0i32;
    let mut best = window_ssd(reference, target, cx, cy, half, 0, 0);
    for dy in -radius..=radius {
        for dx in -radius..=radius {
            if dx == 0 && dy == 0 {
                continue;
            }
            let ssd = window_ssd(reference, target, cx, cy, half, dx, dy);
            if ssd < best {
                best = ssd;
                best_x = dx;
                best_y = dy;
            }
        }
    }
    (best_x, best_y)
}

/// The sub-pixel offset around an integer minimum, from the paraboloid that
/// fits the three samples along each axis.
fn subpixel_offset(
    reference: &Plane,
    target: &Plane,
    cx: f64,
    cy: f64,
    half: i32,
    bx: i32,
    by: i32,
) -> (f64, f64) {
    let centre = window_ssd(reference, target, cx, cy, half, bx, by);
    let left = window_ssd(reference, target, cx, cy, half, bx - 1, by);
    let right = window_ssd(reference, target, cx, cy, half, bx + 1, by);
    let up = window_ssd(reference, target, cx, cy, half, bx, by - 1);
    let down = window_ssd(reference, target, cx, cy, half, bx, by + 1);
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
    // The costs are sampled one pixel apart, so a parabola fitted through
    // three of them may claim no more than half a sample of sub-pixel
    // offset; a wider clamp lets a match claim motion the picture does not
    // contain.
    (
        bx as f64 + dx.clamp(-0.5, 0.5),
        by as f64 + dy.clamp(-0.5, 0.5),
    )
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

/// Tracks every wanted point through the clip.
fn track_points(
    frames: &[Vec<u8>],
    width: usize,
    height: usize,
    anchor: u64,
    points: &[WantedPoint],
    settings: &TrackSettings,
    workers: usize,
) -> Vec<PointTrack> {
    let total = frames.len() as u64;
    let pyramids: Vec<Vec<Plane>> = frames
        .iter()
        .map(|frame| {
            build_pyramid(
                &luma_plane(frame, width, height),
                settings.pyramid_levels as usize,
            )
        })
        .collect();
    let chunks = workers.max(1);
    let pyramids = &pyramids;
    let mut results: Vec<(usize, PointTrack)> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(chunks);
        for chunk in 0..chunks {
            handles.push(scope.spawn(move || {
                let mut found: Vec<(usize, PointTrack)> = Vec::new();
                for index in (chunk..points.len()).step_by(chunks) {
                    let wanted = &points[index];
                    let mut samples: Vec<TrackSample> = Vec::new();
                    let directions: &[&str] = match settings.direction.as_str() {
                        "forward" => &["forward"],
                        "backward" => &["backward"],
                        _ => &["forward", "backward"],
                    };
                    for direction in directions {
                        let targets = direction_frames(anchor, total, direction, settings.step);
                        let mut last_x = wanted.x;
                        let mut last_y = wanted.y;
                        let mut last_frame = anchor;
                        for &frame in &targets {
                            let from = last_frame as usize;
                            let to = frame as usize;
                            if from >= pyramids.len() || to >= pyramids.len() {
                                break;
                            }
                            let sample = track_step_pyramid(
                                &pyramids[from],
                                &pyramids[to],
                                last_x,
                                last_y,
                                settings,
                            );
                            if sample.confidence < settings.confidence_floor {
                                // The match is not confident: hold the last
                                // confident position as the seed for the next
                                // search rather than drift with it.
                                continue;
                            }
                            samples.push(TrackSample {
                                frame,
                                x: sample.x,
                                y: sample.y,
                                confidence: sample.confidence,
                            });
                            last_x = sample.x;
                            last_y = sample.y;
                            last_frame = frame;
                        }
                    }
                    samples.sort_by_key(|sample| sample.frame);
                    samples.dedup_by_key(|sample| sample.frame);
                    let mut ordered: Vec<TrackSample> = Vec::with_capacity(samples.len() + 1);
                    ordered.push(TrackSample {
                        frame: anchor,
                        x: wanted.x,
                        y: wanted.y,
                        confidence: 1.0,
                    });
                    ordered.extend(samples);
                    ordered.sort_by_key(|sample| sample.frame);
                    ordered.dedup_by_key(|sample| sample.frame);
                    found.push((
                        index,
                        PointTrack {
                            id: wanted.id.clone(),
                            anchor_x: wanted.x,
                            anchor_y: wanted.y,
                            samples: ordered,
                        },
                    ));
                }
                found
            }));
        }
        for handle in handles {
            if let Ok(found) = handle.join() {
                results.extend(found);
            }
        }
    });
    results.sort_by_key(|(index, _)| *index);
    results.into_iter().map(|(_, track)| track).collect()
}

/// Tracks one point across two prebuilt pyramids.
fn track_step_pyramid(
    reference: &[Plane],
    target: &[Plane],
    x: f64,
    y: f64,
    settings: &TrackSettings,
) -> TrackSample {
    let depth = reference.len().min(target.len());
    let mut px = x;
    let mut py = y;
    for level in (0..depth).rev() {
        let scale = (1usize << level) as f64;
        let cx = (px / scale).floor();
        let cy = (py / scale).floor();
        let half = (((settings.window as i32) / 2) >> level).max(1);
        let radius = ((settings.search_radius as i32) >> (depth - 1 - level)).max(1);
        let (bx, by) = best_offset(&reference[level], &target[level], cx, cy, half, radius);
        px = (cx + bx as f64) * scale;
        py = (cy + by as f64) * scale;
    }
    let finest = &reference[0];
    let finest_target = &target[0];
    let half = ((settings.window as i32) / 2).max(1);
    // The finest-level search re-anchors at the source position (x, y), so
    // the refinement is not carried off by the coarse levels' rounding. Its
    // reach covers the motion the coarse levels estimated plus a margin.
    let reach = ((px - x).abs().max((py - y).abs()).ceil() as i32)
        .max(((settings.search_radius as i32) >> depth.saturating_sub(1)).max(1));
    let (ix, iy) = best_offset(finest, finest_target, x, y, half, reach);
    // The parabolic fit repeats around the current offset estimate until the
    // sub-pixel answer stops moving, capped by the max_iterations setting.
    // Offsets run from the reference window centre (x, y) on the source
    // plane to the matching window on the target plane.
    let mut offset_x = ix as f64;
    let mut offset_y = iy as f64;
    for _ in 0..settings.max_iterations.max(1) {
        let bx = offset_x.round() as i32;
        let by = offset_y.round() as i32;
        let (sx, sy) = subpixel_offset(finest, finest_target, x, y, half, bx, by);
        let moved = (sx - offset_x).abs() + (sy - offset_y).abs();
        offset_x = sx;
        offset_y = sy;
        if moved < 1.0e-4 {
            break;
        }
    }
    let final_x = (x + offset_x).clamp(0.0, (finest.width - 1) as f64);
    let final_y = (y + offset_y).clamp(0.0, (finest.height - 1) as f64);
    let texture = window_texture(finest, final_x, final_y, half.max(2));
    let bx = offset_x.round() as i32;
    let by = offset_y.round() as i32;
    // The centre is the best SSD of the three-by-three neighbourhood, so a
    // rounded sub-pixel offset one pixel off the integer minimum still reads
    // as a sharp match. A flat neighbourhood (every window the same) leaves
    // the match ambiguous and scores no sharpness.
    let mut centre = f64::INFINITY;
    let mut neighbour_best = f64::INFINITY;
    for dy in -1..=1i32 {
        for dx in -1..=1i32 {
            let ssd = window_ssd(finest, finest_target, x, y, half, bx + dx, by + dy);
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
    let mut confidence = (sharpness * 4.0).clamp(0.0, 1.0) * texture_score;
    let room = (finest.width as i32 / 4).max(1);
    if offset_x.abs() >= room as f64 || offset_y.abs() >= room as f64 {
        confidence *= 0.5;
    }
    TrackSample {
        frame: 0,
        x: final_x,
        y: final_y,
        confidence,
    }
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
    let observed_mean = [observed_sum[0] / count as f64, observed_sum[1] / count as f64];
    let mut numerator_re = 0.0f64;
    let mut numerator_im = 0.0f64;
    let mut denominator = 0.0f64;
    for index in 0..count {
        let bz = [base[index][0] - base_mean[0], base[index][1] - base_mean[1]];
        let oz = [observed[index][0] - observed_mean[0], observed[index][1] - observed_mean[1]];
        // Complex multiply: observed times the conjugate of base.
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

/// Tracks every wanted region through the clip by tracking its corners and
/// fitting a similarity transform to them.
fn track_regions(
    frames: &[Vec<u8>],
    width: usize,
    height: usize,
    anchor: u64,
    regions: &[WantedRegion],
    settings: &TrackSettings,
    workers: usize,
) -> Vec<RegionTrack> {
    let wanted_points: Vec<WantedPoint> = regions
        .iter()
        .enumerate()
        .flat_map(|(index, region)| {
            region
                .corners
                .iter()
                .enumerate()
                .map(move |(corner, corner_point)| WantedPoint {
                    id: format!("{}#{index}#{corner}", region.id),
                    x: corner_point[0],
                    y: corner_point[1],
                })
        })
        .collect();
    let point_tracks =
        track_points(frames, width, height, anchor, &wanted_points, settings, workers);
    let mut out = Vec::with_capacity(regions.len());
    for (index, region) in regions.iter().enumerate() {
        let mut corner_tracks: Vec<&PointTrack> = Vec::with_capacity(region.corners.len());
        for corner in 0..region.corners.len() {
            let id = format!("{}#{index}#{corner}", region.id);
            let track = point_tracks
                .iter()
                .find(|track| track.id == id)
                .expect("a corner track exists");
            corner_tracks.push(track);
        }
        let frames_seen: BTreeSet<u64> = corner_tracks
            .iter()
            .flat_map(|track| track.samples.iter().map(|sample| sample.frame))
            .collect();
        let mut samples: Vec<RegionSample> = Vec::new();
        for frame in frames_seen {
            let mut corners = Vec::with_capacity(region.corners.len());
            let mut confidence_sum = 0.0;
            let mut count = 0u32;
            let mut ok = true;
            for track in &corner_tracks {
                match track.samples.iter().find(|sample| sample.frame == frame) {
                    Some(sample) => {
                        corners.push([sample.x, sample.y]);
                        confidence_sum += sample.confidence;
                        count += 1;
                    }
                    None => {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || corners.len() != region.corners.len() {
                continue;
            }
            let (fit_error, _) = fit_similarity(&region.corners, &corners);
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
    let mut out = Vec::with_capacity(items.len());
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
        Some(other) => {
            return Err(format!("The id of mask {index} must be text, got {other}"))
        }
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
        Some(other) => {
            return Err(format!("The shape of mask {id} must be text, got {other}"))
        }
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
                return Err(format!(
                    "The ellipse of mask {id} must have positive radii"
                ));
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
    let feather = optional_number(object, "feather")?;
    if let Some(feather) = feather {
        if !(0.0..=1.0e6).contains(&feather) {
            return Err(format!(
                "The feather of mask {id} must sit between 0 and 1000000 pixels"
            ));
        }
    }
    let expansion = optional_number(object, "expansion")?;
    if let Some(expansion) = expansion {
        if !(-1.0e6..=1.0e6).contains(&expansion) {
            return Err(format!(
                "The expansion of mask {id} must sit between -1000000 and 1000000 pixels"
            ));
        }
    }
    let invert = boolean_of(object, "invert", false)?;
    let opacity = optional_number(object, "opacity")?;
    if let Some(opacity) = opacity {
        if !(0.0..=1.0).contains(&opacity) {
            return Err(format!(
                "The opacity of mask {id} must sit between 0 and 1"
            ));
        }
    }
    let (track_point, track_region) = match object.get("track") {
        None | Some(Value::Null) => (None, None),
        Some(Value::String(text)) if !text.trim().is_empty() => (Some(text.trim().to_owned()), None),
        Some(Value::String(_)) => {
            return Err(format!("The track of mask {id} must not be blank"))
        }
        Some(value) => {
            let track = value.as_object().ok_or_else(|| {
                format!("The track of mask {id} must be an object, got {value}")
            })?;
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
            let offset = value.as_object().ok_or_else(|| {
                format!("The offset of mask {id} must be an object, got {value}")
            })?;
            (number_of(offset, "x", 0.0)?, number_of(offset, "y", 0.0)?)
        }
    };
    let mut keyframes = Vec::new();
    if let Some(Value::Array(items)) = object.get("keyframes") {
        for (keyframe_index, item) in items.iter().enumerate() {
            let keyframe = item.as_object().ok_or_else(|| {
                format!("Mask {id} keyframe {keyframe_index} must be an object")
            })?;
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
            let feather = match keyframe.get("feather") {
                None | Some(Value::Null) => None,
                Some(value) => Some(
                    value
                        .as_f64()
                        .or_else(|| value.as_i64().map(|n| n as f64))
                        .filter(|n| n.is_finite())
                        .ok_or_else(|| {
                            format!(
                                "Mask {id} keyframe {keyframe_index} feather must be a number"
                            )
                        })?,
                ),
            };
            let expansion = match keyframe.get("expansion") {
                None | Some(Value::Null) => None,
                Some(value) => Some(
                    value
                        .as_f64()
                        .or_else(|| value.as_i64().map(|n| n as f64))
                        .filter(|n| n.is_finite())
                        .ok_or_else(|| {
                            format!(
                                "Mask {id} keyframe {keyframe_index} expansion must be a number"
                            )
                        })?,
                ),
            };
            let opacity = match keyframe.get("opacity") {
                None | Some(Value::Null) => None,
                Some(value) => Some(
                    value
                        .as_f64()
                        .or_else(|| value.as_i64().map(|n| n as f64))
                        .filter(|n| n.is_finite())
                        .ok_or_else(|| {
                            format!(
                                "Mask {id} keyframe {keyframe_index} opacity must be a number"
                            )
                        })?,
                ),
            };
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
        return Err(format!(
            "The {key} handle needs both {x_key} and {y_key}"
        ));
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
            object.insert(
                "rect".into(),
                json!({"x": rect[0], "y": rect[1], "width": rect[2], "height": rect[3]}),
            );
        }
        if let Some(ellipse) = self.ellipse {
            object.insert(
                "ellipse".into(),
                json!({"cx": ellipse[0], "cy": ellipse[1], "rx": ellipse[2], "ry": ellipse[3]}),
            );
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
            object.insert("offset".into(), json!({"x": self.offset_x, "y": self.offset_y}));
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
    feather: f64,
    expansion: f64,
    opacity: f64,
    /// The similarity transform carried by a tracked region.
    similarity: Option<(f64, f64, f64, f64)>,
    /// The translation carried by a tracked point.
    follow: Option<(f64, f64)>,
}

fn easing_curve(name: &str) -> disc_library::keyframe_motion::BezierCurve {
    use disc_library::keyframe_motion::BezierCurve;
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
    let mut offset_x = mask.offset_x;
    let mut offset_y = mask.offset_y;
    let mut feather = base_feather;
    let mut expansion = base_expansion;
    let mut opacity = base_opacity;
    if !mask.keyframes.is_empty() {
        let keyframes = &mask.keyframes;
        if frame <= keyframes[0].frame {
            let first = &keyframes[0];
            offset_x = first.offset_x;
            offset_y = first.offset_y;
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

/// The similarity transform a tracked region carries at one frame.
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
    (
        start_fit.0 + (end_fit.0 - start_fit.0) * u,
        start_fit.1 + (end_fit.1 - start_fit.1) * u,
        start_fit.2 + (end_fit.2 - start_fit.2) * u,
        start_fit.3 + (end_fit.3 - start_fit.3) * u,
    )
}

// ---------------------------------------------------------------------------
// The raster and the effects
// ---------------------------------------------------------------------------

/// The drawn shape of one mask at one frame.
fn mask_path(mask: &Mask, state: &MaskFrameState) -> disc_library::motion_graphics::Path {
    use disc_library::motion_graphics::{BezierSegment, Contour, Path, Point, Rect};
    let translate = |x: f64, y: f64| -> (f64, f64) {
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
            let (x, y) = translate(rect[0], rect[1]);
            let (right, bottom) = translate(rect[0] + rect[2], rect[1] + rect[3]);
            Path::rectangle(Rect::new(x, y, (right - x).abs(), (bottom - y).abs()))
        }
        "ellipse" => {
            let ellipse = mask.ellipse.expect("an ellipse mask carries an ellipse");
            let (cx, cy) = translate(ellipse[0], ellipse[1]);
            let (ex, ey) = translate(ellipse[0] + ellipse[2], ellipse[1] + ellipse[3]);
            Path::ellipse(
                Point::new(cx, cy),
                Point::new(((ex - cx).abs()).max(0.5), ((ey - cy).abs()).max(0.5)),
                0.5,
            )
        }
        "polygon" => {
            let contour_points: Vec<Point> = mask
                .points
                .iter()
                .map(|point| {
                    let (x, y) = translate(point.x, point.y);
                    Point::new(x, y)
                })
                .collect();
            Path {
                contours: vec![Contour::new(contour_points, mask.closed)],
            }
        }
        _ => {
            // The bezier mask: every anchor pair becomes one cubic segment,
            // with the smooth handles of the anchors bending the curve where
            // the document names explicit handles.
            let anchors: Vec<Point> = mask
                .points
                .iter()
                .map(|point| {
                    let (x, y) = translate(point.x, point.y);
                    Point::new(x, y)
                })
                .collect();
            let mut segments = Vec::with_capacity(anchors.len().saturating_sub(1));
            for pair in anchors.windows(2) {
                let start = pair[0];
                let end = pair[1];
                let control_a = Point::new(
                    start.x + (end.x - start.x) / 3.0,
                    start.y + (end.y - start.y) / 3.0,
                );
                let control_b = Point::new(
                    start.x + (end.x - start.x) * 2.0 / 3.0,
                    start.y + (end.y - start.y) * 2.0 / 3.0,
                );
                segments.push(BezierSegment::new(start, control_a, control_b, end));
            }
            for (index, point) in mask.points.iter().enumerate() {
                if index + 1 < anchors.len() {
                    if let (Some(out_x), Some(out_y)) = (point.out_x, point.out_y) {
                        let (x, y) = translate(out_x, out_y);
                        if let Some(segment) = segments.get_mut(index) {
                            segment.control_a = Point::new(x, y);
                        }
                    }
                }
                if index > 0 {
                    if let (Some(in_x), Some(in_y)) = (point.in_x, point.in_y) {
                        let (x, y) = translate(in_x, in_y);
                        if let Some(segment) = segments.get_mut(index - 1) {
                            segment.control_b = Point::new(x, y);
                        }
                    }
                }
            }
            let drawn = Path::bezier(&segments, 0.25);
            let points = drawn
                .contours
                .first()
                .map(|contour| contour.points.clone())
                .unwrap_or_default();
            Path {
                contours: vec![Contour::new(points, mask.closed)],
            }
        }
    }
}

/// The coverage plane one mask holds at one frame, after expansion,
/// feathering, inversion and opacity.
fn mask_coverage(
    mask: &Mask,
    state: &MaskFrameState,
    width: usize,
    height: usize,
) -> Vec<f64> {
    use disc_library::motion_graphics::FillRule;
    let path = mask_path(mask, state);
    let coverage = path.rasterize(width as u32, height as u32, FillRule::EvenOdd);
    let mut plane = vec![0.0f64; width * height];
    for y in 0..height {
        for x in 0..width {
            plane[y * width + x] = coverage.value(x as u32, y as u32);
        }
    }
    let expansion = state.expansion.abs();
    if expansion >= 0.5 {
        let radius = expansion.ceil() as usize;
        morphological(&mut plane, width, height, radius, state.expansion > 0.0);
    }
    let feather = state.feather;
    if feather >= 0.5 {
        let sigma = (feather / 2.0).max(0.25);
        gaussian_blur_plane(&mut plane, width, height, sigma);
    }
    if mask.invert {
        for value in plane.iter_mut() {
            *value = 1.0 - *value;
        }
    }
    for value in plane.iter_mut() {
        *value = (*value * state.opacity).clamp(0.0, 1.0);
    }
    plane
}

/// A separable max or min filter: the square morphological dilation or
/// erosion of a coverage plane.
fn morphological(plane: &mut Vec<f64>, width: usize, height: usize, radius: usize, dilate: bool) {
    let mut scratch = vec![0.0f64; plane.len()];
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
}

/// A separable Gaussian blur of a plane.
fn gaussian_blur_plane(plane: &mut Vec<f64>, width: usize, height: usize, sigma: f64) {
    let radius = (sigma * 3.0).ceil() as usize;
    let kernel = gaussian_kernel(sigma, radius);
    let mut scratch = vec![0.0f64; plane.len()];
    for pass in 0..2 {
        for y in 0..height {
            for x in 0..width {
                let mut total = 0.0f64;
                for (offset, weight) in kernel.iter().enumerate() {
                    let distance = offset as i32 - radius as i32;
                    let sample_x = if pass == 0 {
                        (x as i32 + distance).clamp(0, width as i32 - 1) as usize
                    } else {
                        x
                    };
                    let sample_y = if pass == 0 {
                        y
                    } else {
                        (y as i32 + distance).clamp(0, height as i32 - 1) as usize
                    };
                    total += plane[sample_y * width + sample_x] * *weight as f64;
                }
                scratch[y * width + x] = total;
            }
        }
        std::mem::swap(plane, &mut scratch);
    }
}

fn gaussian_kernel(sigma: f64, radius: usize) -> Vec<f32> {
    let mut kernel = vec![0f32; radius * 2 + 1];
    let mut total = 0.0f64;
    for (offset, weight) in kernel.iter_mut().enumerate() {
        let distance = offset as f64 - radius as f64;
        let value = (-(distance * distance) / (2.0 * sigma * sigma)).exp();
        *weight = value as f32;
        total += value;
    }
    if total > 0.0 {
        for weight in kernel.iter_mut() {
            *weight /= total as f32;
        }
    }
    kernel
}

/// A separable Gaussian blur of an RGB24 frame.
fn blur_rgb(frame: &mut [u8], width: usize, height: usize, radius: u64) {
    if radius == 0 {
        return;
    }
    let sigma = (radius as f64 / 2.0).max(0.5);
    let kernel = gaussian_kernel(sigma, radius as usize);
    let mut planes: [Vec<f32>; 3] = [
        vec![0.0; width * height],
        vec![0.0; width * height],
        vec![0.0; width * height],
    ];
    for (index, pixel) in frame.chunks_exact(3).enumerate() {
        planes[0][index] = pixel[0] as f32;
        planes[1][index] = pixel[1] as f32;
        planes[2][index] = pixel[2] as f32;
    }
    let radius_i = radius as i32;
    for pass in 0..2 {
        for plane in planes.iter_mut() {
            let mut scratch = vec![0.0f32; plane.len()];
            for y in 0..height {
                for x in 0..width {
                    let mut total = 0.0f32;
                    for (offset, weight) in kernel.iter().enumerate() {
                        let distance = offset as i32 - radius_i;
                        let sample_x = if pass == 0 {
                            (x as i32 + distance).clamp(0, width as i32 - 1) as usize
                        } else {
                            x
                        };
                        let sample_y = if pass == 0 {
                            y
                        } else {
                            (y as i32 + distance).clamp(0, height as i32 - 1) as usize
                        };
                        total += plane[sample_y * width + sample_x] * *weight;
                    }
                    scratch[y * width + x] = total;
                }
            }
            std::mem::swap(plane, &mut scratch);
        }
    }
    for (index, pixel) in frame.chunks_exact_mut(3).enumerate() {
        pixel[0] = planes[0][index].round().clamp(0.0, 255.0) as u8;
        pixel[1] = planes[1][index].round().clamp(0.0, 255.0) as u8;
        pixel[2] = planes[2][index].round().clamp(0.0, 255.0) as u8;
    }
}

/// The colour correction one effect carries, applied to one channel value.
fn corrected_channel(value: u8, effect: &MaskEffect) -> f64 {
    let mut c = f64::from(value);
    c += effect.brightness * 255.0;
    c = (c - 128.0) * (1.0 + effect.contrast) + 128.0;
    if (effect.gamma - 1.0).abs() > 1e-6 {
        c = 255.0 * (c.clamp(0.0, 255.0) / 255.0).powf(effect.gamma);
    }
    c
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
    let workers = std::thread::available_parallelism()
        .map(|count| count.get() as u64)
        .unwrap_or(1);
    Ok(json!({
        "action": "status",
        "actions": ACTIONS,
        "shapes": SHAPES,
        "effects": EFFECTS,
        "directions": DIRECTIONS,
        "easings": EASINGS,
        "workers": workers,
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
    let clip = crate::footage::read(&source).map_err(|e| {
        format!("The source at {} could not be read: {e}", source.display())
    })?;
    if clip.frames.is_empty() {
        return Err(format!(
            "The source at {} carries no pictures to track",
            source.display()
        ));
    }
    let width = clip.width;
    let height = clip.height;
    if width < 4 || height < 4 {
        return Err(format!(
            "The source at {} is {}x{}, too small to track",
            source.display(),
            width,
            height
        ));
    }
    let anchor = settings.frame;
    if anchor >= clip.frames.len() as u64 {
        return Err(format!(
            "The anchor frame {anchor} sits past the last frame of the source ({} frames)",
            clip.frames.len()
        ));
    }
    let workers = resolve_workers(settings.workers);
    let point_tracks = if points.is_empty() {
        Vec::new()
    } else {
        track_points(&clip.frames, width, height, anchor, &points, &settings, workers)
    };
    let region_tracks = if regions.is_empty() {
        Vec::new()
    } else {
        track_regions(&clip.frames, width, height, anchor, &regions, &settings, workers)
    };
    let report = TrackingReport {
        source: source.display().to_string(),
        width,
        height,
        fps: clip.fps,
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
    result.insert("frames".into(), json!(clip.frames.len()));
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
                    json!({"frame": sample.frame, "x": sample.x, "y": sample.y, "confidence": sample.confidence})
                })
                .collect();
            json!({
                "id": track.id,
                "anchor_x": track.anchor_x,
                "anchor_y": track.anchor_y,
                "samples": samples,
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
                        x: sample.get("x").and_then(Value::as_f64).ok_or("A sample carries no x")?,
                        y: sample.get("y").and_then(Value::as_f64).ok_or("A sample carries no y")?,
                        confidence: sample
                            .get("confidence")
                            .and_then(Value::as_f64)
                            .unwrap_or(0.0),
                    });
                }
            }
            samples.sort_by_key(|sample| sample.frame);
            points.push(PointTrack {
                id,
                anchor_x,
                anchor_y,
                samples,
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
                            .unwrap_or(0.0),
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

fn resolve_workers(configured: u64) -> usize {
    let available = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    if configured == 0 {
        available.max(1)
    } else {
        (configured as usize).max(1)
    }
}

#[derive(Default, Clone, Copy)]
struct MaskStats {
    covered: f64,
    inside_delta: f64,
    inside_count: f64,
    outside_delta: f64,
    outside_count: f64,
}

fn apply(map: &Map<String, Value>) -> R<Value> {
    let source = source_of(map)?;
    let output = path_of(map, "output")?;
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
    let workers = resolve_workers(whole_of(map, "workers", 0)?);
    let mut clip = crate::footage::read(&source).map_err(|e| {
        format!("The source at {} could not be read: {e}", source.display())
    })?;
    let width = clip.width;
    let height = clip.height;
    if clip.frames.is_empty() || width == 0 || height == 0 {
        return Err(format!(
            "The source at {} carries no pictures to render",
            source.display()
        ));
    }
    // The per-frame mask state is computed once; the heavy raster and blend
    // work then runs across contiguous frame blocks on every worker.
    let mut frame_states: Vec<Vec<MaskFrameState>> = Vec::with_capacity(clip.frames.len());
    for frame_index in 0..clip.frames.len() {
        let mut states = Vec::with_capacity(masks.len());
        for mask in &masks {
            states.push(mask_state(
                mask,
                frame_index as u64,
                &point_map,
                &region_map,
                &defaults,
            )?);
        }
        frame_states.push(states);
    }
    let frame_count = clip.frames.len();
    let audio_preserved = !clip.audio.is_empty();
    let block = frame_count.div_ceil(workers.max(1));
    let masks_ref = &masks;
    let mut local_stats: Vec<MaskStats> = Vec::with_capacity(workers * masks.len());
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk, frames) in clip.frames.chunks_mut(block).enumerate() {
            let start = chunk * block;
            let states = &frame_states[start..start + frames.len()];
            handles.push(scope.spawn(move || {
                let mut local = vec![MaskStats::default(); masks_ref.len()];
                for (index, frame) in frames.iter_mut().enumerate() {
                    for (mask_index, state) in states[index].iter().enumerate() {
                        render_mask(
                            frame,
                            width,
                            height,
                            &masks_ref[mask_index],
                            state,
                            &defaults,
                            &mut local[mask_index],
                        );
                    }
                }
                local
            }));
        }
        for handle in handles {
            if let Ok(local) = handle.join() {
                local_stats.extend(local);
            }
        }
    });
    // Every worker answered with one statistic per mask, in mask order.
    let mut stats = vec![MaskStats::default(); masks.len()];
    for worker_stats in local_stats.chunks(masks.len()) {
        for (slot, stat) in stats.iter_mut().zip(worker_stats) {
            slot.covered += stat.covered;
            slot.inside_delta += stat.inside_delta;
            slot.inside_count += stat.inside_count;
            slot.outside_delta += stat.outside_delta;
            slot.outside_count += stat.outside_count;
        }
    }
    crate::footage::write_with_tags(
        &output,
        &clip,
        bitrate as u32,
        &crate::media_pipeline::MediaTags::default(),
    )?;
    let report_path = optional_path(map, "report")?;
    let frames_f64 = frame_count.max(1) as f64;
    let mask_reports: Vec<Value> = masks
        .iter()
        .zip(stats.iter())
        .map(|(mask, stat)| {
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
        "audio_preserved": audio_preserved,
        "masks": mask_reports,
    });
    if let Some(path) = &report_path {
        write_json(path, &result)?;
    }
    Ok(result)
}

/// Renders one mask over one frame, accumulating the coverage and delta
/// statistics of the render.
fn render_mask(
    frame: &mut [u8],
    width: usize,
    height: usize,
    mask: &Mask,
    state: &MaskFrameState,
    defaults: &MaskDefaults,
    stats: &mut MaskStats,
) {
    let effect = match &mask.effect {
        Some(effect) => effect,
        None => return,
    };
    let coverage = mask_coverage(mask, state, width, height);
    let outside = effect.region == "outside";
    let radius = effect.radius.unwrap_or(defaults.blur_radius);
    let amount = effect.amount.unwrap_or(defaults.sharpen_amount);
    let mut blurred: Option<Vec<u8>> = None;
    if matches!(effect.kind.as_str(), "blur" | "sharpen") && radius > 0 {
        let mut copy = frame.to_vec();
        blur_rgb(&mut copy, width, height, radius);
        blurred = Some(copy);
    }
    for (index, pixel) in frame.chunks_exact_mut(3).enumerate() {
        let value = coverage[index];
        stats.covered += value;
        let alpha = if outside { 1.0 - value } else { value };
        if alpha <= 0.0 {
            stats.outside_count += 1.0;
            continue;
        }
        if alpha >= 1.0 {
            stats.inside_count += 1.0;
        } else {
            stats.inside_count += alpha;
            stats.outside_count += 1.0 - alpha;
        }
        let before = [pixel[0], pixel[1], pixel[2]];
        let after = match effect.kind.as_str() {
            "blur" | "sharpen" => {
                let copy = blurred.as_ref().expect("a blurred copy");
                if effect.kind == "sharpen" {
                    let mut result = [0u8; 3];
                    for channel in 0..3 {
                        let detail =
                            pixel[channel] as f64 - copy[index * 3 + channel] as f64;
                        result[channel] = (pixel[channel] as f64 + detail * amount)
                            .round()
                            .clamp(0.0, 255.0) as u8;
                    }
                    blend_pixel(pixel, result, alpha)
                } else {
                    blend_pixel(
                        pixel,
                        [copy[index * 3], copy[index * 3 + 1], copy[index * 3 + 2]],
                        alpha,
                    )
                }
            }
            "composite" => {
                blend_pixel(pixel, effect.color, alpha)
            }
            _ => {
                // The colour correction.
                let mut result = [0u8; 3];
                let luma = 0.299 * pixel[0] as f64
                    + 0.587 * pixel[1] as f64
                    + 0.114 * pixel[2] as f64;
                for channel in 0..3 {
                    let mut value = corrected_channel(pixel[channel], effect);
                    if channel == 0 {
                        value += effect.temperature * 40.0;
                    } else if channel == 2 {
                        value -= effect.temperature * 40.0;
                    }
                    if effect.saturation != 0.0 {
                        value = luma + (value - luma) * (1.0 + effect.saturation);
                    }
                    result[channel] = value.round().clamp(0.0, 255.0) as u8;
                }
                blend_pixel(pixel, result, alpha)
            }
        };
        let delta = (after[0] as i64 - before[0] as i64).abs()
            + (after[1] as i64 - before[1] as i64).abs()
            + (after[2] as i64 - before[2] as i64).abs();
        if alpha >= 0.5 {
            stats.inside_delta += delta as f64;
        } else {
            stats.outside_delta += delta as f64;
        }
        pixel[0] = after[0];
        pixel[1] = after[1];
        pixel[2] = after[2];
    }
}

fn blend_pixel(pixel: &[u8], source: [u8; 3], alpha: f64) -> [u8; 3] {
    let mut result = [0u8; 3];
    for channel in 0..3 {
        let value = f64::from(pixel[channel]) * (1.0 - alpha)
            + f64::from(source[channel]) * alpha;
        result[channel] = value.round().clamp(0.0, 255.0) as u8;
    }
    result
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

    fn solid_frame(width: usize, height: usize, colour: [u8; 3]) -> Vec<u8> {
        let mut frame = Vec::with_capacity(width * height * 3);
        for _ in 0..width * height {
            frame.extend_from_slice(&colour);
        }
        frame
    }

    /// A textured frame with a bright square at the given place.
    fn textured_frame(width: usize, height: usize, square_x: i32, square_y: i32) -> Vec<u8> {
        let mut frame = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let index = (y * width + x) * 3;
                // A deterministic checkerboard texture so the tracker has
                // something to lock onto.
                let checker = ((x / 4) + (y / 4)) % 2;
                let base = if checker == 0 { 40 } else { 90 };
                let noise = ((x * 31 + y * 17) % 23) as u8;
                frame[index] = base + noise / 4;
                frame[index + 1] = base + noise / 3;
                frame[index + 2] = base + noise / 5;
            }
        }
        for y in square_y..square_y + 10 {
            for x in square_x..square_x + 10 {
                if x >= 0 && y >= 0 && (x as usize) < width && (y as usize) < height {
                    let index = (y as usize * width + x as usize) * 3;
                    frame[index] = 240;
                    frame[index + 1] = 240;
                    frame[index + 2] = 240;
                }
            }
        }
        frame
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
        let frames: Vec<Vec<u8>> = (0..8)
            .map(|index| textured_frame(width, height, 20 + index as i32 * 3, 30))
            .collect();
        let settings = test_settings();
        // The square's top-left corner sits at (20.5 + 3 * frame, 30.5); the
        // anchor is frame 4, so the point starts at (32.5, 30.5). The corner
        // carries the texture the tracker needs: a window inside the uniform
        // square interior matches every offset alike and scores no confidence.
        let points = vec![WantedPoint {
            id: "square".to_owned(),
            x: 32.5,
            y: 30.5,
        }];
        let tracks = track_points(&frames, width, height, 4, &points, &settings, 2);
        assert_eq!(tracks.len(), 1);
        let track = &tracks[0];
        // The anchor plus three forward and four backward frames.
        assert_eq!(track.samples.len(), 8, "the samples were {:?}", track.samples);
        for sample in &track.samples {
            let expected_x = 20.5 + sample.frame as f64 * 3.0;
            let expected_y = 30.5;
            assert!(
                (sample.x - expected_x).abs() < 2.5,
                "frame {} tracked to x {}, expected near {expected_x}",
                sample.frame,
                sample.x
            );
            assert!(
                (sample.y - expected_y).abs() < 2.5,
                "frame {} tracked to y {}, expected near {expected_y}",
                sample.frame,
                sample.y
            );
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
        let coverage = mask_coverage(&mask, &bare_state(), 64, 48);
        assert!(
            coverage[20 * 64 + 20] > 0.9,
            "the rectangle covers its middle"
        );
        assert!(coverage[5 * 64 + 5] < 0.1, "the rectangle spares the corner");
    }

    #[test]
    fn expansion_grows_and_inversion_flips_a_mask() {
        let mut mask = bare_mask("rectangle");
        mask.rect = Some([28.0, 20.0, 8.0, 8.0]);
        mask.expansion = Some(4.0);
        mask.invert = true;
        let mut state = bare_state();
        state.expansion = 4.0;
        let coverage = mask_coverage(&mask, &state, 64, 48);
        // The rectangle spans x 28..36 and y 20..28; with four pixels of
        // expansion the inverted mask covers everything outside that grown
        // box and nothing inside it.
        assert!(coverage[24 * 64 + 32] < 0.1, "the grown box stays clear");
        assert!(coverage[24 * 64 + 10] > 0.9, "the outside inverts to covered");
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
            feather: Some(0.0),
            expansion: None,
            opacity: Some(0.0),
            easing: "linear".to_owned(),
        });
        mask.keyframes.push(MaskKeyframe {
            frame: 10,
            offset_x: 10.0,
            offset_y: 0.0,
            feather: Some(4.0),
            expansion: None,
            opacity: Some(1.0),
            easing: "linear".to_owned(),
        });
        let points: HashMap<String, PointTrack> = HashMap::new();
        let regions: HashMap<String, RegionTrack> = HashMap::new();
        let defaults = bare_defaults();
        let mid = mask_state(&mask, 5, &points, &regions, &defaults).expect("the state");
        assert!(
            (mid.offset_x - 5.0).abs() < 1e-9,
            "the offset held at {}",
            mid.offset_x
        );
        assert!(
            (mid.opacity - 0.5).abs() < 1e-9,
            "the opacity held at {}",
            mid.opacity
        );
        assert!(
            (mid.feather - 2.0).abs() < 1e-9,
            "the feather held at {}",
            mid.feather
        );
        let held = mask_state(&mask, 20, &points, &regions, &defaults).expect("the state");
        assert!(
            (held.offset_x - 10.0).abs() < 1e-9,
            "the last keyframe holds"
        );
        mask.keyframes[0].easing = "hold".to_owned();
        let held_mid = mask_state(&mask, 5, &points, &regions, &defaults).expect("the state");
        assert!(
            (held_mid.offset_x - 0.0).abs() < 1e-9,
            "a hold keyframe keeps its value, got {}",
            held_mid.offset_x
        );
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
                },
                TrackSample {
                    frame: 2,
                    x: 20.0,
                    y: 10.0,
                    confidence: 1.0,
                },
            ],
        };
        let points: HashMap<String, PointTrack> =
            std::iter::once((track.id.clone(), track)).collect();
        let regions: HashMap<String, RegionTrack> = HashMap::new();
        let state = mask_state(
            &mask,
            1,
            &points,
            &regions,
            &bare_defaults(),
        )
        .expect("the state");
        let follow = state.follow.expect("the mask follows its point");
        assert!(
            (follow.0 - 5.0).abs() < 1e-9 && follow.1.abs() < 1e-9,
            "the follow was {follow:?}"
        );
    }

    #[test]
    fn a_composite_mask_replaces_the_pixels_it_covers() {
        let mut frame = solid_frame(32, 32, [10, 20, 30]);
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
        let mut stats = MaskStats::default();
        render_mask(
            &mut frame,
            32,
            32,
            &mask,
            &bare_state(),
            &bare_defaults(),
            &mut stats,
        );
        let index = (16 * 32 + 16) * 3;
        assert_eq!(
            [frame[index], frame[index + 1], frame[index + 2]],
            [200, 100, 50],
            "the composite replaced the covered pixel"
        );
        assert_eq!(
            [frame[0], frame[1], frame[2]],
            [10, 20, 30],
            "the uncovered pixel stayed put"
        );
        assert!(stats.inside_count > 0.0, "the inside was counted");
        assert!(stats.outside_count > 0.0, "the outside was counted");
        assert!(stats.inside_delta > 0.0, "the inside changed");
        assert_eq!(stats.outside_delta, 0.0, "the outside stayed put");
    }

    #[test]
    fn a_mask_document_round_trips() {
        let text = r#"{"masks":[{"id":"spot","shape":"bezier","points":[{"x":4,"y":4},{"x":20,"y":6}],"feather":2.5,"expansion":-1.0,"opacity":0.8,"track":{"point":"ball"},"keyframes":[{"frame":0,"offset":{"x":1,"y":2},"easing":"ease_in"}],"effect":{"kind":"blur","radius":5}}]}"#;
        let value: Value = serde_json::from_str(text).expect("valid json");
        let masks = parse_mask_list(&value).expect("the masks parse");
        assert_eq!(masks.len(), 1);
        let written = mask_document(&masks);
        let reparsed = parse_mask_list(&written).expect("the document parses");
        assert_eq!(reparsed.len(), 1);
        assert_eq!(reparsed[0].id, "spot");
        assert_eq!(reparsed[0].track_point.as_deref(), Some("ball"));
        assert!((reparsed[0].feather.expect("feather") - 2.5).abs() < 1e-9);
        assert!((reparsed[0].expansion.expect("expansion") + 1.0).abs() < 1e-9);
        assert!((reparsed[0].opacity.expect("opacity") - 0.8).abs() < 1e-9);
        assert_eq!(reparsed[0].keyframes.len(), 1);
        assert_eq!(reparsed[0].keyframes[0].easing, "ease_in");
        assert_eq!(
            reparsed[0].effect.as_ref().expect("an effect").radius,
            Some(5)
        );
    }

    #[test]
    fn the_request_validation_catches_a_bad_field() {
        let mut map = Map::new();
        map.insert("action".into(), json!("track"));
        map.insert("source".into(), json!("/tmp/clip.mp4"));
        map.insert("points".into(), json!([{"x": 1, "y": 2}]));
        assert_eq!(validate_request(&map).expect("the request"), "track");
        map.insert("nonsense".into(), json!(1));
        let error = validate_request(&map).expect_err("the field is unknown");
        assert!(error.contains("nonsense"), "the error named the field: {error}");
        map.remove("nonsense");
        map.remove("points");
        let error = validate_request(&map).expect_err("the track needs inputs");
        assert!(error.contains("points"), "the error named the inputs: {error}");
    }

    #[test]
    fn the_status_action_answers_the_surface() {
        let result = operation(&json!({"action": "status"})).expect("the status");
        assert_eq!(result["action"], json!("status"));
        assert!(result["actions"].as_array().expect("actions").len() >= 5);
        assert!(result["defaults"].is_object());
    }
}