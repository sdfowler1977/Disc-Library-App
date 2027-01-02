//! The saved-default contract of the `spectral_audio_editor` operation.
//!
//! The settings registry validates an operation's persisted defaults from
//! the library crate, while the editor engine and its media readers live in
//! the binary crate; this module carries the validation half of the
//! operation so both crate roots share one authority. The runtime engine
//! (`disc_library` consumers reach it through the binary's
//! `spectral_audio_editor` module) re-exports the names below.

use serde_json::{Map, Value};

/// The fields that may be persisted as saved defaults for
/// `spectral_audio_editor`. Request-specific fields (`action`, `source`,
/// `track`, the selection bounds, `gain_db`, `output`, `format`,
/// `bitrate_kbps`, `hardware`) belong to individual invocations and are
/// refused by both persistence validation and runtime default loading
/// through this shared allowlist.
pub const SAVED_DEFAULT_FIELDS: &[&str] =
    &["fft_size", "hop_size", "fade_ms", "history_limit"];

/// Validate one saved operation document against this operation's saved
/// defaults allowlist and value bounds.
///
/// Any key outside [`SAVED_DEFAULT_FIELDS`], any null value, or any value
/// that fails type/range checks is refused here before it can be written to
/// `studio.json` or redirect a later run. The bounds mirror the runtime
/// settings checks minus the source-dependent ones, which need a decoded
/// track a saved default does not carry.
pub fn validate_defaults(values: &Map<String, Value>) -> Result<(), String> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "spectral_audio_editor: unknown field `{key}` in saved defaults"
            ));
        }
        if value.is_null() {
            return Err(format!(
                "spectral_audio_editor: saved default `{key}` cannot be null"
            ));
        }
    }
    if let Some(value) = values.get("fft_size") {
        let fft_size = parse_usize(value, "fft_size")?;
        if fft_size < 64 || !fft_size.is_power_of_two() {
            return Err(format!(
                "spectral_audio_editor: fft_size {fft_size} must be a power of two of at least 64"
            ));
        }
    }
    if let Some(value) = values.get("hop_size") {
        let hop_size = parse_usize(value, "hop_size")?;
        if hop_size == 0 {
            return Err("spectral_audio_editor: hop_size must hold at least one sample".to_string());
        }
    }
    if let Some(value) = values.get("fade_ms") {
        let fade_ms = parse_f64(value, "fade_ms")?;
        if !fade_ms.is_finite() || fade_ms < 0.0 {
            return Err(format!(
                "spectral_audio_editor: fade_ms {fade_ms} must be a finite number of at least 0"
            ));
        }
    }
    if let Some(value) = values.get("history_limit") {
        let history_limit = parse_usize(value, "history_limit")?;
        if history_limit == 0 {
            return Err(
                "spectral_audio_editor: history_limit must hold at least one edit".to_string()
            );
        }
    }
    Ok(())
}

/// Validate one dotted `spectral_audio_editor.<field>` setting value using
/// the exact same rules enforced on whole-JSON saved defaults.
pub fn validate_default_field(field: &str, value: Value) -> Result<(), String> {
    let mut single = Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

fn parse_usize(value: &Value, key: &str) -> Result<usize, String> {
    match value {
        Value::Number(number) => {
            if let Some(integer) = number.as_u64() {
                return Ok(integer as usize);
            }
            let float = number
                .as_f64()
                .ok_or_else(|| format!("spectral_audio_editor: {key} must be a whole number"))?;
            if float < 0.0 || float != float.floor() {
                return Err(format!(
                    "spectral_audio_editor: {key} must be a whole number, got {float}"
                ));
            }
            Ok(float as usize)
        }
        Value::String(text) => text.trim().parse::<usize>().map_err(|_| {
            format!("spectral_audio_editor: {key} must be a whole number, got {text:?}")
        }),
        other => Err(format!("spectral_audio_editor: {key} must be a whole number, got {other}")),
    }
}

fn parse_f64(value: &Value, key: &str) -> Result<f64, String> {
    match value {
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| format!("spectral_audio_editor: {key} must be a number")),
        Value::String(text) => text.trim().parse::<f64>().map_err(|_| {
            format!("spectral_audio_editor: {key} must be a number, got {text:?}")
        }),
        other => Err(format!("spectral_audio_editor: {key} must be a number, got {other}")),
    }
}

