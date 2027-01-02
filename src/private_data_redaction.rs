//! Studio configuration and recorded media actions.
mod live;
mod media;
#[cfg(test)]
mod tests;

use crate::screen_capture::frame::R;
use crate::settings_registry::SettingValue;
use disc_os_ffi::capture_devices;
pub(crate) use live::*;
use serde_json::{json, Map, Value};
use std::sync::atomic::{AtomicBool, Ordering};

pub fn visible(action: &str, key: &str) -> bool {
    match (action, key) {
        ("status" | "windows", _) => false,
        ("configure", "enabled" | "protected_windows") => true,
        (_, "enabled" | "protected_windows") => false,
        ("apply" | "preview", "source" | "output" | "overwrite") => true,
        ("preview", "frame") | ("apply", "bitrate_kbps") => true,
        (_, "source" | "output" | "overwrite" | "frame" | "bitrate_kbps") => false,
        _ => true,
    }
}

pub fn validate_fields(fields: &Map<String, Value>) -> R<()> {
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    if let Some(k) = fields
        .keys()
        .find(|k| *k != "action" && !visible(action, k))
    {
        return Err(format!("{k} does not apply to {action}"));
    }
    Ok(())
}

fn check_cancel(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
        return Err("Redaction cancelled".into());
    }
    Ok(())
}

pub(crate) fn operation(request: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    operation_with_preview(request, cancel, None)
}

// Only the post-mask RGBA pixels are made available to the preview consumer.
pub(crate) type Preview<'a> = &'a mut dyn FnMut(usize, usize, &[u16]) -> R<()>;

pub(crate) fn operation_with_preview(
    request: &Value,
    cancel: Option<&AtomicBool>,
    preview: Option<Preview<'_>>,
) -> R<Value> {
    check_cancel(cancel)?;
    let action = request["action"].as_str().unwrap_or("status");
    let policy = Policy::parse(request)?;
    match action {
        "preview" | "apply" => media::process(request, &policy, cancel, preview),
        "windows" => {
            let windows = capture_devices::enumerate_windows().into_iter().filter(|w| w.visible).map(|w|
                json!({"id":w.id,"monitor":w.monitor_index,"x":w.bounds.x,"y":w.bounds.y,
                       "width":w.bounds.width,"height":w.bounds.height,"protected":policy.windows.contains(&w.id)})
            ).collect::<Vec<_>>();
            Ok(json!({"operation":NAME,"action":action,"windows":windows}))
        }
        "configure" | "status" => {
            if action == "configure" {
                if policy.enabled
                    && !policy.targets()
                    && policy.windows.is_empty()
                    && policy.sources.is_empty()
                {
                    return Err("Select a category, window or region for live protection".into());
                }
                let mut config = request.clone();
                config.as_object_mut().unwrap().remove("action");
                config["protected_windows"] = json!(selected_ids(&config["protected_windows"])?);
                let _lock = crate::engine_cli::lock_studio_settings()?;
                let mut registry = crate::engine_cli::runtime_settings()?;
                registry
                    .set_user(NAME, SettingValue::Text(config.to_string()))
                    .map_err(|e| e.to_string())?;
                check_cancel(cancel)?;
                crate::engine_cli::save_studio_settings_unlocked(&registry, &crate::queue::home())?;
            }
            Ok(
                json!({"operation":NAME,"action":action,"enabled":policy.enabled,"style":request["style"],
                "emails":policy.emails,"phones":policy.phones,"cards":policy.cards,
                "protected_windows":policy.windows.len()+policy.sources.len(),"regions":policy.regions.len(),
                "workers":policy.workers}),
            )
        }
        _ => Err("Unknown redaction action".into()),
    }
}
