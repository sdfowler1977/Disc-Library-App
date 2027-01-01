//! Audio operation boundary. Both studio and media use the same causal processor.
use crate::{engine_cli, settings_registry::SettingValue};
use disc_library::audio_codecs::{AudioFormat, FORMAT_CHOICES};
use disc_library::audio_dereverberation::{Processor, Settings};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, Weak,
};

mod media;

type R<T> = Result<T, String>;
const FILTERS: &str = "audio.source_filters_json";
const EFFECT: &str = "dereverberation";

pub fn properties() -> Value {
    json!({
        "input":{"type":["object","string"]},
        "action":{"type":"string","enum":["render","live","disable","status"]},
        "source":{"type":"string","minLength":1},
        "output":{"type":"string","minLength":1},
        "source_id":{"type":"string","minLength":1,"description":"Studio source ID, mic, desktop, app_audio:label or track:N"},
        "track":{"type":"integer","minimum":0,"description":"Zero-based soundtrack in container order. Other tracks are retained."},
        "strength":{"type":"number","minimum":0,"maximum":1},
        "mix":{"type":"number","minimum":0,"maximum":1},
        "decay_mode":{"type":"string","enum":["auto","manual"]},
        "decay_s":{"type":"number","exclusiveMinimum":0,"description":"RT60 in seconds, used as the prior in automatic mode"},
        "early_ms":{"type":"number","exclusiveMinimum":0},
        "analysis_ms":{"type":"number","exclusiveMinimum":0},
        "smoothing_ms":{"type":"number","minimum":0},
        "bands":{"type":"integer","minimum":1},
        "workers":{"type":"integer","minimum":0},
        "resource_mode":{"type":"string","enum":["auto","standard","performance","yolo"]},
        "format":{"type":"string","enum":FORMAT_CHOICES},
        "bitrate_kbps":{"type":"integer","minimum":0,"maximum":u32::MAX},
        "overwrite":{"type":"boolean"}
    })
}

pub fn visible(action: &str, key: &str) -> bool {
    match key {
        "source_id" => action != "render",
        "source" | "output" | "track" | "format" | "bitrate_kbps" | "overwrite" => {
            action == "render"
        }
        _ => matches!(action, "render" | "live"),
    }
}

pub fn validate_request(request: &Value) -> R<()> {
    let action = request["action"].as_str().unwrap_or("render");
    for field in request.as_object().ok_or("Expected an object")?.keys() {
        if field != "action" && !visible(action, field) {
            return Err(format!("The {action} action does not use {field}"));
        }
    }
    Ok(())
}

fn settings(fields: &Map<String, Value>) -> R<Settings> {
    let parameters: Map<_, _> = fields
        .iter()
        .filter(|(k, _)| visible("live", k) && !matches!(k.as_str(), "action" | "source_id"))
        .map(|(k, v)| (k.clone(), v.clone()))
        .collect();
    let settings: Settings =
        serde_json::from_value(Value::Object(parameters)).map_err(|e| e.to_string())?;
    settings.validate()?;
    Ok(settings)
}

pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    let schema = properties();
    for key in values.keys() {
        if schema.get(key).is_none()
            || matches!(
                key.as_str(),
                "source_id" | "input" | "track" | "overwrite" | "action" | "source" | "output"
            )
        {
            return Err(format!("Invalid audio_dereverberation default {key:?}"));
        }
    }
    settings(values)?;
    if let Some(format) = values.get("format").and_then(Value::as_str) {
        AudioFormat::parse_option(format)?;
    }
    Ok(())
}

fn check_cancel(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        Err("Dereverberation cancelled".into())
    } else {
        Ok(())
    }
}

pub fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    check_cancel(cancel)?;
    let action = input["action"].as_str().unwrap_or("render");
    let config = settings(input.as_object().ok_or("Expected an object")?)?;
    if action == "render" {
        media::render(input, config, cancel)
    } else {
        let id = input["source_id"]
            .as_str()
            .filter(|s| !s.trim().is_empty() && !s.contains(char::is_control))
            .ok_or("Enter a studio source_id such as mic, desktop or track:2")?;
        studio(action, id, config, cancel)
    }
}

// Keep effect selection independent of the rest of the chain. A source
// override for this effect must not mask its track's EQ or gate.
type Sources = BTreeMap<String, Settings>;
pub type Control = Arc<Mutex<Sources>>;
static ACTIVE: Mutex<Vec<Weak<Mutex<Sources>>>> = Mutex::new(Vec::new());

pub fn register(control: &Control) {
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    active.retain(|w| w.strong_count() > 0);
    active.push(Arc::downgrade(control));
}

pub fn source_settings(control: &Control, keys: &[&str]) -> Option<Settings> {
    let sources = control.lock().unwrap_or_else(|e| e.into_inner());
    keys.iter()
        .find_map(|&key| sources.get(key).copied())
        .filter(|s| !s.bypass())
}

/// Capture callbacks share the same causal state until their format or the
/// selected source's settings change. Each input owns its own processor.
pub fn filter_source(
    state: &mut Option<Processor>,
    settings: Option<Settings>,
    rate: u32,
    channels: usize,
    samples: &mut [f64],
) -> R<()> {
    let Some(settings) = settings else {
        *state = None;
        return Ok(());
    };
    if !state
        .as_ref()
        .is_some_and(|p| p.matches(rate, channels, settings))
    {
        *state = Some(Processor::new(rate, channels, settings)?);
    }
    state.as_mut().unwrap().process(samples, None)
}

pub fn split_filters(raw: &str) -> R<(Value, Control)> {
    let mut chains = parse_filters(raw)?;
    let mut sources = Sources::new();
    for (key, chain) in &mut chains {
        if let Some(value) = chain.as_object_mut().and_then(|o| o.remove(EFFECT)) {
            let config: Settings = serde_json::from_value(value).map_err(|e| e.to_string())?;
            sources.insert(key.clone(), config);
        }
    }
    chains.retain(|k, v| !sources.contains_key(k) || !v.as_object().is_some_and(Map::is_empty));
    Ok((Value::Object(chains), Arc::new(Mutex::new(sources))))
}

fn parse_filters(raw: &str) -> R<Map<String, Value>> {
    if raw.trim().is_empty() {
        return Ok(Map::new());
    }
    crate::settings_registry::validate_source_filters_json(raw)?;
    serde_json::from_str(raw).map_err(|e| e.to_string())
}

fn studio(action: &str, id: &str, config: Settings, cancel: Option<&AtomicBool>) -> R<Value> {
    let _lock = engine_cli::lock_studio_settings()?;
    let mut registry = engine_cli::runtime_settings()?;
    let mut chains = parse_filters(&registry.get_text(FILTERS).map_err(|e| e.to_string())?)?;
    match action {
        "live" => {
            chains.entry(id).or_insert_with(|| json!({}))[EFFECT] = json!(config);
        }
        "disable" => {
            if let Some(chain) = chains.get_mut(id).and_then(Value::as_object_mut) {
                chain.remove(EFFECT);
                if chain.is_empty() {
                    chains.remove(id);
                }
            }
        }
        "status" => {}
        _ => return Err(format!("Unknown dereverberation action {action}")),
    }
    let current = chains.get(id).and_then(|c| c.get(EFFECT)).cloned();
    if action != "status" {
        registry
            .set_user(
                FILTERS,
                SettingValue::Text(Value::Object(chains).to_string()),
            )
            .map_err(|e| e.to_string())?;
        check_cancel(cancel)?;
        engine_cli::save_studio_settings_unlocked(&registry, &crate::queue::home())?;
    }
    let mut active = ACTIVE.lock().unwrap_or_else(|e| e.into_inner());
    active.retain(|w| {
        let Some(handle) = w.upgrade() else {
            return false;
        };
        let mut sources = handle.lock().unwrap_or_else(|e| e.into_inner());
        if action == "live" {
            sources.insert(id.to_owned(), config);
        }
        if action == "disable" {
            sources.remove(id);
        }
        true
    });
    Ok(
        json!({"action":action, "source_id":id, "enabled":current.is_some(),
              "settings":current, "active_sessions":active.len()}),
    )
}
