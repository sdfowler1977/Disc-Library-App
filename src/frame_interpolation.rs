//! Frame interpolation contract: the fields the operation reads, the rules a
//! stored default follows and the request the motion engine receives.
//!
//! The module reaches no engine and opens no media, so the settings
//! registry can check a stored default on its own. The engine side lives
//! with the motion search that writes the target rate.

use serde_json::{json, Map, Value};

/// The fields a frame interpolation request may carry.
const FIELDS: &[&str] = &[
    "source",
    "source_path",
    "output",
    "media",
    "format",
    "target_fps",
    "scene_cut_threshold",
    "refinements",
    "search_radius",
    "window_radius",
    "workers",
    "accelerator",
    "container",
    "video_codec",
    "audio_codec",
    "rate_control",
    "bitrate_kbps",
    "max_bitrate_kbps",
    "qp",
    "crf",
    "passes",
    "keyframe_interval",
    "bit_depth",
    "chroma",
    "preserve_alpha",
    "audio_bitrate_kbps",
    "audio_bit_depth",
];

/// The cut threshold the operation uses when a request names none.
pub const DEFAULT_SCENE_CUT_THRESHOLD: f64 = 0.2;

fn field_text<'a>(fields: &'a Map<String, Value>, key: &str) -> Result<Option<&'a str>, String> {
    match fields.get(key) {
        None => Ok(None),
        Some(value) => value
            .as_str()
            .map(Some)
            .ok_or_else(|| format!("Invalid {key}")),
    }
}

fn field_count(fields: &Map<String, Value>, key: &str) -> Result<Option<u32>, String> {
    match fields.get(key) {
        None => Ok(None),
        Some(value) => value
            .as_u64()
            .and_then(|number| u32::try_from(number).ok())
            .map(Some)
            .ok_or_else(|| format!("Invalid {key}")),
    }
}

/// The cut threshold a request asks for, or the operation's own default.
pub fn scene_cut_threshold(fields: &Map<String, Value>) -> f64 {
    fields
        .get("scene_cut_threshold")
        .and_then(Value::as_f64)
        .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
        .unwrap_or(DEFAULT_SCENE_CUT_THRESHOLD)
}

/// The worker count a request asks for. Zero leaves the choice to the
/// compute mode, which then uses every core the host offers.
pub fn requested_workers(fields: &Map<String, Value>) -> usize {
    fields
        .get("workers")
        .and_then(Value::as_u64)
        .and_then(|number| usize::try_from(number).ok())
        .unwrap_or(0)
}

/// A frame rate is a positive number, a rational pair or the source rate.
fn validate_target_fps(value: &Value) -> Result<(), String> {
    if let Some(number) = value.as_f64() {
        if !number.is_finite() || number < 0.0 {
            return Err("Invalid target_fps: must be a finite non-negative frame rate".into());
        }
        return Ok(());
    }
    let Some(text) = value.as_str() else {
        return Err("Invalid target_fps: expected a positive number or N/D rational".into());
    };
    let trimmed = text.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("source")
        || trimmed.eq_ignore_ascii_case("auto")
    {
        return Ok(());
    }
    if let Some((numerator, denominator)) = trimmed.split_once('/') {
        let numerator: u32 = numerator
            .trim()
            .parse()
            .map_err(|_| "Invalid target_fps rational numerator")?;
        let denominator: u32 = denominator
            .trim()
            .parse()
            .map_err(|_| "Invalid target_fps rational denominator")?;
        if numerator == 0 || denominator == 0 {
            return Err("Invalid target_fps rational rate".into());
        }
        return Ok(());
    }
    let number: f64 = trimmed
        .parse()
        .map_err(|_| "Invalid target_fps: expected a positive number or N/D rational")?;
    if !number.is_finite() || number <= 0.0 {
        return Err("Invalid target_fps: must be a positive finite frame rate".into());
    }
    Ok(())
}

/// Check the request against the fields the operation reads. The rules are
/// the operation's own: the shared engine carries the encoder knobs.
fn validate(fields: &Map<String, Value>) -> Result<(), String> {
    for key in fields.keys() {
        if !FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown frame_interpolation field {key:?}"));
        }
    }
    for key in ["source", "source_path", "output"] {
        if let Some(value) = field_text(fields, key)? {
            if value.trim().is_empty() || value.chars().any(char::is_control) {
                return Err(format!("Invalid {key}"));
            }
        }
    }
    if let (Some(source), Some(source_path)) = (
        field_text(fields, "source")?,
        field_text(fields, "source_path")?,
    ) {
        if source != source_path {
            return Err("Conflicting source and source_path".into());
        }
    }
    if let Some(value) = fields.get("target_fps") {
        validate_target_fps(value)?;
    }
    if let Some(value) = fields.get("scene_cut_threshold") {
        value
            .as_f64()
            .filter(|value| value.is_finite() && (0.0..=1.0).contains(value))
            .ok_or("Invalid scene_cut_threshold: expected a fraction from 0 to 1")?;
    }
    for key in ["refinements", "search_radius", "window_radius"] {
        field_count(fields, key)?;
    }
    field_count(fields, "workers")?;
    if let Some(value) = fields.get("media") {
        if !value.is_boolean() {
            return Err("Invalid media".into());
        }
    }
    if let Some(value) = fields.get("preserve_alpha") {
        if !value.is_boolean() {
            return Err("Invalid preserve_alpha".into());
        }
    }
    for key in ["bitrate_kbps", "max_bitrate_kbps", "qp", "passes", "keyframe_interval", "audio_bitrate_kbps", "audio_bit_depth"] {
        field_count(fields, key)?;
    }
    if let Some(value) = fields.get("crf") {
        value
            .as_f64()
            .filter(|value| value.is_finite() && *value >= 0.0)
            .ok_or("Invalid crf: expected a non-negative number")?;
    }
    Ok(())
}

/// Validate one persisted operation setting using the same rules as a live
/// request. A settings write carries a single field, so paths are optional.
pub fn validate_default_field(field: &str, value: Value) -> Result<(), String> {
    let mut fields = Map::new();
    fields.insert(field.to_owned(), value);
    validate(&fields)
}

pub fn validate_defaults(fields: &Map<String, Value>) -> Result<(), String> {
    validate(fields)
}

pub fn validate_request(fields: &Value) -> Result<(), String> {
    let fields = fields.as_object().ok_or("Expected a JSON object")?;
    validate(fields)
}

/// Build the motion engine request from the operation's own fields.
///
/// The engine keeps the source timing: the speed is one, the interpolation
/// is the bidirectional motion search and the target rate decides how many
/// frames the engine writes between the source frames. The cut threshold
/// travels with the request so the engine never blends across a scene cut.
pub fn plan_request(fields: &Map<String, Value>) -> Result<Map<String, Value>, String> {
    validate(fields)?;
    let mut remap = fields.clone();
    remap.remove("source_path");
    remap.remove("scene_cut_threshold");
    if let Some(source) = fields.get("source_path") {
        if !remap.contains_key("source") {
            remap.insert("source".into(), source.clone());
        }
    }
    remap.insert("speed".into(), json!(1.0));
    remap.insert("interpolation".into(), json!("motion"));
    remap.insert("cfr".into(), json!(true));
    remap.insert(
        "scene_cut_threshold".into(),
        json!(scene_cut_threshold(fields)),
    );
    // A zero radius means the picture decides the window and the range, so
    // the engine keeps the settings it derives from the frame itself.
    for key in ["search_radius", "window_radius"] {
        if remap.get(key).and_then(Value::as_u64) == Some(0) {
            remap.remove(key);
        }
    }
    Ok(remap)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frame_interpolation_settings_accept_unbounded_non_negative_worker_counts() {
        validate_default_field("workers", json!(0)).unwrap();
        validate_default_field("workers", json!(32_000)).unwrap();
        assert!(validate_default_field("workers", json!(-1)).is_err());
    }

    #[test]
    fn frame_interpolation_refuses_scoped_invalid_cut_threshold() {
        let error = validate_default_field("scene_cut_threshold", json!(1.01)).unwrap_err();
        assert!(error.contains("scene_cut_threshold"));
        assert!(validate_default_field("scene_cut_threshold", json!(0.2)).is_ok());
    }

    #[test]
    fn frame_interpolation_refuses_an_unknown_field() {
        let error = validate_default_field("speed", json!(2.0)).unwrap_err();
        assert!(error.contains("Unknown frame_interpolation field"));
    }

    #[test]
    fn the_planned_request_carries_the_motion_search_and_the_cut_threshold() {
        let fields = serde_json::from_value::<Map<String, Value>>(json!({
            "source_path": "movie.mp4",
            "output": "smooth.mp4",
            "target_fps": 60,
        }))
        .unwrap();
        let planned = plan_request(&fields).unwrap();
        assert_eq!(planned["source"], json!("movie.mp4"));
        assert_eq!(planned["speed"], json!(1.0));
        assert_eq!(planned["interpolation"], json!("motion"));
        assert_eq!(planned["cfr"], json!(true));
        assert_eq!(planned["scene_cut_threshold"], json!(0.2));
        assert!(planned.get("source_path").is_none());
    }

    #[test]
    fn a_zero_motion_radius_leaves_the_picture_to_decide() {
        let fields = serde_json::from_value::<Map<String, Value>>(json!({
            "source": "movie.mp4",
            "output": "smooth.mp4",
            "search_radius": 0,
            "window_radius": 0,
        }))
        .unwrap();
        let planned = plan_request(&fields).unwrap();
        assert!(planned.get("search_radius").is_none());
        assert!(planned.get("window_radius").is_none());

        let asked = serde_json::from_value::<Map<String, Value>>(json!({
            "source": "movie.mp4",
            "output": "smooth.mp4",
            "search_radius": 12,
        }))
        .unwrap();
        let planned = plan_request(&asked).unwrap();
        assert_eq!(planned["search_radius"], json!(12));
    }

    #[test]
    fn the_planned_request_keeps_the_source_rate_when_no_target_rate_is_named() {
        let fields = serde_json::from_value::<Map<String, Value>>(json!({
            "source": "movie.mp4",
            "output": "smooth.mp4",
            "target_fps": "source",
        }))
        .unwrap();
        let planned = plan_request(&fields).unwrap();
        assert_eq!(planned["target_fps"], json!("source"));
    }
}
