//! The control-surface operation as the host runs it.
//!
//! The mapping itself lives in the library crate. This module is where the
//! host's own settings reach it: the ports the surface sends from and
//! receives on, the feedback switch, the profile the surface starts on, and
//! the studio and the library the fired actions reach.

use serde_json::{json, Value};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::time::Duration;

use disc_library::midi_control::{
    self, ActionSink, LibraryAction, MidiAction, OperationContext, StudioActions,
};

/// Where the saved mapping lives in the data folder.
fn mapping_path() -> PathBuf {
    crate::queue::home().join(midi_control::STATE_FILE)
}

/// The text a request carries under a name, when it carries one.
fn text<'a>(request: &'a Value, name: &str) -> Option<&'a str> {
    request
        .get(name)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
}

/// Runs the control-surface operation against the host's settings.
///
/// No studio is running here, so a studio action is reported rather than
/// carried out. The host that owns a studio runs the same operation through
/// [`operation_with_studio`].
pub fn operation(request: &Value) -> crate::disc::R<Value> {
    operation_with_studio(request, None)
}

/// Reads an optional non-negative millisecond value from a JSON request field.
fn optional_non_negative_ms(request: &Value, name: &str) -> crate::disc::R<Option<u64>> {
    match request.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{name} must be a non-negative whole number")),
    }
}

/// Reads an optional positive millisecond value from a JSON request field.
fn optional_positive_ms(request: &Value, name: &str) -> crate::disc::R<Option<u64>> {
    let Some(ms) = optional_non_negative_ms(request, name)? else {
        return Ok(None);
    };
    if ms == 0 {
        return Err(format!("{name} must be greater than zero"));
    }
    Ok(Some(ms))
}

/// Runs the control-surface operation, reaching the live studio when the
/// host has one.
pub fn operation_with_studio(
    request: &Value,
    studio: Option<&dyn StudioActions>,
) -> crate::disc::R<Value> {
    let path = mapping_path();
    let input = text(request, "input_device");
    let output = text(request, "output_device");
    let profile = text(request, "active_profile");
    let feedback = request.get("feedback_enabled").and_then(Value::as_bool);
    let note_hold_ms = optional_non_negative_ms(request, "note_hold_ms")?;
    let learn_timeout_ms = optional_positive_ms(request, "learn_timeout_ms")?;
    let mut sink = HostSink {
        studio,
        context: request.clone(),
    };
    let mut context = OperationContext {
        path: path.as_path(),
        input,
        output,
        feedback,
        note_hold_ms,
        learn_timeout_ms,
        profile,
        sink: &mut sink,
    };
    let result = midi_control::operation(request, &mut context)?;
    Ok(result)
}

/// Listens on the configured MIDI input port with cooperative cancellation,
/// reaching the live studio when the host has one. Used by GUI Learn to
/// capture the next incoming control-surface message without blocking the UI.
pub fn listen_with_stop(
    request: &Value,
    window: Duration,
    studio: Option<&dyn StudioActions>,
    stop: Option<&AtomicBool>,
    stop_on_learn: bool,
) -> crate::disc::R<Value> {
    let path = mapping_path();
    let input = text(request, "input_device");
    let output = text(request, "output_device");
    let profile = text(request, "active_profile");
    let feedback = request.get("feedback_enabled").and_then(Value::as_bool);
    let note_hold_ms = optional_non_negative_ms(request, "note_hold_ms")?;
    let learn_timeout_ms = optional_positive_ms(request, "learn_timeout_ms")?;
    let mut sink = HostSink {
        studio,
        context: request.clone(),
    };
    let mut context = OperationContext {
        path: path.as_path(),
        input,
        output,
        feedback,
        note_hold_ms,
        learn_timeout_ms,
        profile,
        sink: &mut sink,
    };
    midi_control::listen_with_stop(window, &mut context, stop, stop_on_learn)
}

/// Applies the actions a control surface fires.
struct HostSink<'a> {
    studio: Option<&'a dyn StudioActions>,
    context: Value,
}

impl ActionSink for HostSink<'_> {
    fn apply(&mut self, action: &MidiAction) -> Result<Value, String> {
        match action {
            MidiAction::Studio(operation) => match self.studio {
                Some(studio) => studio.run(operation, &self.context),
                None => Ok(json!({
                    "applied": false,
                    "reason": "No studio is running; the action reached the mapping only.",
                })),
            },
            MidiAction::Library(action) => library_action(action),
            MidiAction::Surface(_) => Ok(json!({ "applied": "mapping" })),
        }
    }
}

/// Runs one library action the way the library operation runs it.
///
/// The library the action works on is the one the host is configured with,
/// so a pad reaches the same catalog the library screen reaches.
fn library_action(action: &LibraryAction) -> Result<Value, String> {
    let mut request = json!({ "action": action_name(action) });
    match action {
        LibraryAction::Scan { root } => {
            let root = folder(root, "the folder to scan")?;
            request["root"] = json!(root.display().to_string());
        }
        LibraryAction::Save {
            source,
            destination,
        } => {
            let source = source.trim();
            if source.is_empty() {
                return Err("The save action names no file to copy".into());
            }
            let destination = folder(destination, "the folder to copy into")?;
            request["source"] = json!(source);
            request["destination"] = json!(destination.display().to_string());
        }
        _ => {}
    }
    crate::library_catalog::operation(&request, &crate::engine_cli::library_catalog_config())
}

/// The name the library operation knows an action by.
fn action_name(action: &LibraryAction) -> &'static str {
    match action {
        LibraryAction::Scan { .. } => "scan",
        LibraryAction::Report => "report",
        LibraryAction::Status => "status",
        LibraryAction::Save { .. } => "save",
        LibraryAction::Recover => "recover",
    }
}

/// The folder a library action works on.
///
/// The action names one, and the folder the host is configured with answers
/// when the action names none.
fn folder(named: &str, what: &str) -> Result<PathBuf, String> {
    let named = named.trim();
    if !named.is_empty() {
        return Ok(PathBuf::from(named));
    }
    let configured = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|settings| settings.get_text("disc.movie_folder").ok())
        .unwrap_or_default();
    let configured = configured.trim();
    if configured.is_empty() {
        return Err(format!(
            "The library folder is not configured; name {what} or set disc.movie_folder"
        ));
    }
    Ok(PathBuf::from(configured))
}
