//! Completion actions belong to a recording or a conversion request. There
//! is deliberately no public "finished" input that can bypass the producer.
pub(crate) mod power;

use crate::disc::{self, Drive, Io, R};
use crate::{conversion_profiles, engine_cli, stream_ingest};
use power::Power;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

const ACTION_FIELDS: &[&str] = &[
    "stop_outputs",
    "eject_drive",
    "next_profile",
    "next_folder",
    "power",
    "confirm_power",
    "confirmation_seconds",
    "workers",
];

pub(crate) fn allows(action: &str, key: &str) -> bool {
    match action {
        "convert" => matches!(key, "source" | "output" | "profile") || ACTION_FIELDS.contains(&key),
        "schedule" => {
            matches!(
                key,
                "source"
                    | "title"
                    | "start"
                    | "duration"
                    | "repeat_seconds"
                    | "folder"
                    | "timeout_ms"
            ) || ACTION_FIELDS.contains(&key)
        }
        "run_due" => matches!(key, "workers" | "timeout_ms"),
        "jobs" => matches!(key, "id" | "offset" | "limit"),
        "cancel_recording" => key == "id",
        "cancel_power" => key == "request_id",
        _ => false,
    }
}

pub(crate) fn plan_schema() -> Value {
    let text = json!({"type":"string","minLength":1});
    json!({"type":"object","additionalProperties":false,"properties":{
        "stop_outputs":{"type":"boolean"}, "eject_drive":text,
        "next_profile":text, "next_folder":text,
        "power":{"type":"string","enum":["none","sleep","shutdown"]},
        "confirm_power":{"type":"boolean"},
        "confirmation_seconds":{"type":"integer","minimum":1},
        "workers":{"type":"integer","minimum":0}
    }})
}

pub(crate) fn properties() -> Value {
    let mut props = plan_schema()["properties"].take();
    props["action"] = json!({"type":"string","enum":[
        "status","convert","schedule","jobs","run_due","cancel_recording","cancel_power"
    ]});
    for key in [
        "source",
        "output",
        "profile",
        "title",
        "folder",
        "request_id",
    ] {
        props[key] = json!({"type":"string","minLength":1});
    }
    for key in [
        "start",
        "duration",
        "repeat_seconds",
        "timeout_ms",
        "id",
        "offset",
        "limit",
    ] {
        props[key] = json!({"type":"integer","minimum":u32::from(matches!(key,"duration"|"timeout_ms"|"id"))});
    }
    props
}

pub(crate) fn validate_defaults(fields: &Map<String, Value>) -> R<()> {
    for (key, value) in fields {
        match key.as_str() {
            "confirmation_seconds" => {
                power::validate_delay(value.as_u64().ok_or("Use whole seconds")?)?;
            }
            "workers" if value.as_u64().is_some_and(|n| usize::try_from(n).is_ok()) => {}
            "profile" => conversion_profiles::validate_defaults(&Map::from_iter([(key.clone(), value.clone())]))?,
            _ => return Err(format!("Only profile, workers and confirmation_seconds are preferences. Select {key} on the job")),
        }
    }
    Ok(())
}

#[derive(Default, Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
struct Plan {
    stop_outputs: bool,
    eject_drive: Option<PathBuf>,
    next_profile: Option<String>,
    next_folder: Option<PathBuf>,
    power: Power,
    confirm_power: bool,
    confirmation_seconds: Option<u64>,
    workers: Option<usize>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Prepared {
    actions: Plan,
    disc_key: Option<String>,
}

impl Plan {
    fn delay(&self) -> u64 {
        self.confirmation_seconds.unwrap_or(60)
    }

    fn validate(&self) -> R<()> {
        if self.confirm_power != (self.power != Power::None) {
            return Err(
                "Explicitly select sleep or shutdown and confirm power for this job".into(),
            );
        }
        power::validate_delay(self.delay())?;
        match (&self.next_profile, &self.next_folder) {
            (None, None) => (),
            (Some(name), Some(folder)) if !folder.to_string_lossy().trim().is_empty() => {
                conversion_profiles::load(name)?;
                if folder.exists() && !folder.is_dir() {
                    return Err("Next folder is not a directory".into());
                }
                if folder
                    .components()
                    .any(|p| p == std::path::Component::ParentDir)
                {
                    return Err("Choose a next folder without parent traversal".into());
                }
            }
            _ => return Err("Choose both a next profile and its destination folder".into()),
        }
        Ok(())
    }
}

fn drive_at(root: &Path) -> R<Drive> {
    disc::drives()
        .into_iter()
        .find(|d| d.root == root && !d.key.is_empty())
        .ok_or_else(|| format!("No identified optical disc at {}", root.display()))
}

fn prepare(request: &Value) -> R<Prepared> {
    if !request.is_object() {
        return Err("Completion actions must be an object".into());
    }
    let mut actions: Plan = serde_json::from_value(request.clone()).map_err(|e| e.to_string())?;
    actions.validate()?;
    if let Some(path) = &mut actions.next_folder {
        *path = std::path::absolute(&*path).msg()?;
    }
    let disc_key = actions
        .eject_drive
        .as_deref()
        .map(drive_at)
        .transpose()?
        .map(|d| d.key);
    Ok(Prepared { actions, disc_key })
}

fn check(stopped: &dyn Fn() -> bool) -> R<()> {
    if stopped() || disc_os_ffi::fs::shutdown_requested() {
        Err("Completion cancelled".into())
    } else {
        Ok(())
    }
}

fn finish_with_progress(
    prepared: Prepared,
    media: &[PathBuf],
    progress: &mut Value,
    checkpoint: &mut dyn FnMut(&Value) -> R<()>,
    resumed: bool,
    stopped: &dyn Fn() -> bool,
) -> R<Value> {
    check(stopped)?;
    if media.is_empty() || media.iter().any(|p| !p.is_file()) {
        return Err("A published media file is missing".into());
    }
    let plan = prepared.actions;
    plan.validate()?;
    if !progress.is_object() {
        *progress = json!({});
    }
    let mut result = json!({"state":"completed","files":media.len(),"power":plan.power});
    // Complete all writes before releasing a disc or requesting power.
    // Checkpoint each completed step so interrupted scheduled jobs resume
    // without re-executing finished side effects.
    if plan.stop_outputs {
        let outputs = if let Some(saved) = progress.get("outputs") {
            saved.clone()
        } else {
            let stopped_outputs = crate::bridge::stop_completion_outputs()?;
            progress["outputs"] = stopped_outputs.clone();
            checkpoint(progress)?;
            stopped_outputs
        };
        result["outputs"] = outputs;
    }
    if let (Some(profile), Some(folder)) = (&plan.next_profile, &plan.next_folder) {
        let next = if progress.get("next_profile").and_then(Value::as_str) == Some(profile.as_str())
            && progress.get("conversion").is_some()
        {
            progress["conversion"].clone()
        } else {
            check(stopped)?;
            let converted =
                conversion_profiles::apply_published(media, folder, profile, plan.workers, || {
                    check(stopped)
                })?;
            if converted["failed"] != 0 {
                return Err(format!(
                    "Follow-up profile {profile} failed: {}",
                    converted["errors"]
                ));
            }
            progress["next_profile"] = json!(profile);
            progress["conversion"] = converted.clone();
            checkpoint(progress)?;
            converted
        };
        result["next_profile"] = json!(profile);
        result["conversion"] = next;
    }
    if let Some(root) = &plan.eject_drive {
        let ejected = if let Some(saved) = progress.get("ejected") {
            saved.clone()
        } else {
            check(stopped)?;
            let drive = drive_at(root)?;
            if prepared.disc_key.as_ref() != Some(&drive.key) {
                return Err("Disc changed before eject".into());
            }
            disc::eject(&drive)?;
            let marker = json!(root);
            progress["ejected"] = marker.clone();
            checkpoint(progress)?;
            marker
        };
        result["ejected"] = ejected;
    }
    if plan.power != Power::None {
        if resumed {
            // An interrupted scheduled job never replays a power countdown or OS request after restart.
            result["state"] = json!("cancelled");
            result["reason"] = json!("Power action is not replayed after restart");
        } else {
            check(stopped)?;
            let submitted = power::request(plan.power, plan.delay(), || check(stopped).is_err())?;
            result["state"] = json!(if submitted {
                "power_requested"
            } else {
                "cancelled"
            });
        }
    }
    Ok(result)
}

fn finish(prepared: Prepared, media: &[PathBuf], stopped: &dyn Fn() -> bool) -> R<Value> {
    let mut progress = json!({});
    finish_with_progress(
        prepared,
        media,
        &mut progress,
        &mut |_| Ok(()),
        false,
        stopped,
    )
}

pub(crate) fn install() {
    stream_ingest::install_recording_actions(stream_ingest::RecordingActions {
        prepare: |request| serde_json::to_value(prepare(request)?).map_err(|e| e.to_string()),
        finish: |value, path, progress, checkpoint, resumed, stop| {
            let prepared = serde_json::from_value(value.clone()).map_err(|e| e.to_string())?;
            finish_with_progress(
                prepared,
                &[path.to_path_buf()],
                progress,
                checkpoint,
                resumed,
                &|| stop.load(Ordering::Acquire),
            )
        },
    });
}

pub(crate) fn convert(
    request: &Value,
    progress: &mut dyn FnMut(f32, String) -> R<()>,
    stopped: &dyn Fn() -> bool,
) -> R<Value> {
    if request["action"] != "apply" {
        return Err("Only a conversion can have completion actions".into());
    }
    let mut primary = request.clone();
    let actions = primary
        .as_object_mut()
        .and_then(|v| v.remove("completion"))
        .ok_or("Missing completion actions")?;
    let mut prepared = prepare(&actions)?;
    if prepared.actions.workers.is_none() {
        prepared.actions.workers = primary["workers"]
            .as_u64()
            .map(usize::try_from)
            .transpose()
            .map_err(|e| e.to_string())?;
    }
    check(stopped)?;
    let mut result = conversion_profiles::convert_request(&primary, |fraction, name| {
        check(stopped)?;
        progress(fraction, name)
    })?;
    if result["failed"].as_u64().unwrap_or(0) != 0 {
        result["completion_result"] =
            json!({"state":"skipped","reason":"Conversion queue has failed items"});
        return Ok(result);
    }
    let rows = result["outputs"]
        .as_array()
        .map(Vec::as_slice)
        .unwrap_or(std::slice::from_ref(&result));
    let media = rows
        .iter()
        .map(|row| {
            row["media"]
                .as_str()
                .map(PathBuf::from)
                .ok_or("Missing converted output")
        })
        .collect::<Result<Vec<_>, _>>()?;
    result["completion_result"] = finish(prepared, &media, stopped).map_err(|e| {
        format!(
            "Conversion published to {}. Completion actions: {e}",
            primary["output"]
        )
    })?;
    Ok(result)
}

pub(crate) fn operation(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    let action = input["action"].as_str().unwrap_or("status");
    let mut args = input
        .as_object()
        .ok_or("Expected a request object")?
        .clone();
    args.remove("action");
    for key in args.keys() {
        if !allows(action, key) {
            return Err(format!("Unexpected field {key} for {action}"));
        }
    }
    let stopped = || cancel.is_some_and(|flag| flag.load(Ordering::Acquire));
    match action {
        "status" => {
            let drives: Vec<_> = disc::drives()
                .into_iter()
                .filter(|d| !d.key.is_empty())
                .map(|d| d.root)
                .collect();
            Ok(json!({"action":"status","pending":power::pending()?,"drives":drives}))
        }
        "cancel_power" => {
            let notice = power::cancel(
                input["request_id"]
                    .as_str()
                    .ok_or("Supply request_id from status")?,
            )?;
            Ok(
                json!({"action":action,"state":"cancelled","request_id":notice.id,"power":notice.power}),
            )
        }
        "convert" | "schedule" | "jobs" | "run_due" | "cancel_recording" => {
            check(&stopped)?;
            if matches!(action, "convert" | "schedule") {
                let mut plan = Map::new();
                for &key in ACTION_FIELDS {
                    if let Some(value) = args.remove(key) {
                        plan.insert(key.into(), value);
                    }
                }
                if action == "convert" {
                    if let Some(workers) = plan.get("workers") {
                        args.insert("workers".into(), workers.clone());
                    }
                    // A folder picker is useful for a single input, too. Use
                    // the same output naming and collision policy as a queue.
                    if let (Some(source), Some(folder)) = (
                        args.get("source")
                            .and_then(Value::as_str)
                            .map(PathBuf::from),
                        args.get("output")
                            .and_then(Value::as_str)
                            .map(PathBuf::from),
                    ) {
                        if source.is_file() && folder.is_dir() {
                            let name = args
                                .get("profile")
                                .and_then(Value::as_str)
                                .unwrap_or("edit");
                            let profile = conversion_profiles::load(name)?;
                            let paths = conversion_profiles::batch_output_paths(
                                &[source],
                                &folder,
                                &profile.container,
                            );
                            args.insert("output".into(), json!(paths[0]));
                        }
                    }
                    args.insert("action".into(), json!("apply"));
                    args.insert("completion".into(), Value::Object(plan));
                    return convert(&Value::Object(args), &mut |_, _| Ok(()), &stopped);
                }
                args.insert("completion".into(), Value::Object(plan));
            }
            install();
            args.insert(
                "action".into(),
                json!(if action == "cancel_recording" {
                    "cancel"
                } else {
                    action
                }),
            );
            let local = AtomicBool::new(false);
            stream_ingest::radio_catalog_operation_with_cancel(
                &Value::Object(args),
                &engine_cli::runtime_settings()?,
                cancel.unwrap_or(&local),
            )
        }
        _ => Err(format!("Unknown completion action {action}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_requires_explicit_job_consent_and_valid_deadline() {
        assert_eq!(prepare(&json!({})).unwrap().actions.power, Power::None);
        for bad in [
            json!(null),
            json!({"power":"sleep"}),
            json!({"power":"shutdown","confirm_power":false}),
            json!({"confirm_power":true}),
            json!({"power":"reboot","confirm_power":true}),
            json!({"power":"sleep","confirm_power":true,"confirmation_seconds":0}),
            json!({"confirmation_seconds":u64::MAX}),
            json!({"power":"sleep","confirm_power":"true"}),
            json!({"next_profile":"edit"}),
            json!({"next_folder":"copies"}),
            json!({"stopped":true}),
        ] {
            assert!(prepare(&bad).is_err(), "{bad}");
        }
        for power in ["sleep", "shutdown"] {
            let selection = json!({"power":power,"confirm_power":true,"confirmation_seconds":301});
            let prepared = prepare(&selection).unwrap();
            assert_eq!(prepared.actions.delay(), 301);
            assert!(validate_defaults(selection.as_object().unwrap()).is_err());
        }
        assert!(validate_defaults(
            json!({"workers":327,"confirmation_seconds":5,"profile":"edit"})
                .as_object()
                .unwrap()
        )
        .is_ok());
    }

    #[test]
    fn cancellation_precedes_publication_and_every_follow_up() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("completion-cancel");
        let input = dir.path.join("input.wav");
        let output = dir.path.join("result.mov");
        let folder = dir.path.join("copies");
        crate::file_convert::write_wav(&input, 48000, 2, 16, &vec![1024; 9600]).unwrap();
        let req = json!({"action":"apply","source":input,"output":output,"completion":{
            "next_profile":"edit","next_folder":folder,"stop_outputs":true
        }});
        let result = convert(&req, &mut |_, _| Err("cancelled".into()), &|| false);
        assert!(result.unwrap_err().contains("cancelled"));
        assert!(!output.exists() && !folder.exists());
        std::fs::write(&output, b"prior output").unwrap();
        assert!(convert(&req, &mut |_, _| Ok(()), &|| true).is_err());
        assert_eq!(std::fs::read(output).unwrap(), b"prior output");
    }

    #[test]
    fn resumed_completion_reuses_checkpoints_and_never_replays_power() {
        let _lock = crate::overrides::test_env_lock();
        let dir = crate::overrides::TestDataDir::new("completion-resume");
        let input = dir.path.join("published.wav");
        let folder = dir.path.join("copies");
        crate::file_convert::write_wav(&input, 48000, 2, 16, &vec![1024; 9600]).unwrap();
        let plan = json!({
            "next_profile": "edit",
            "next_folder": folder,
            "power": "sleep",
            "confirm_power": true,
            "confirmation_seconds": 86400
        });
        let prepared = prepare(&plan).unwrap();
        let mut progress = json!({});
        let mut checkpoints = Vec::new();
        let first = finish_with_progress(
            prepared,
            std::slice::from_ref(&input),
            &mut progress,
            &mut |state| {
                checkpoints.push(state.clone());
                Ok(())
            },
            true,
            &|| false,
        )
        .unwrap();
        assert_eq!(checkpoints.len(), 1);
        assert_eq!(checkpoints[0]["next_profile"], "edit");
        assert_eq!(checkpoints[0]["conversion"]["converted"], 1);
        assert_eq!(first["next_profile"], "edit");
        assert_eq!(first["conversion"]["converted"], 1);
        assert_eq!(first["state"], "cancelled");
        assert!(first["reason"]
            .as_str()
            .unwrap_or_default()
            .contains("not replayed"));
        assert!(power::pending().unwrap().is_none());

        // Re-running with the saved checkpoint must reuse the finished follow-up
        // conversion instead of failing on the already-written destination file.
        let prepared_again = prepare(&plan).unwrap();
        let mut checkpoint_calls = 0usize;
        let second = finish_with_progress(
            prepared_again,
            std::slice::from_ref(&input),
            &mut progress,
            &mut |_| {
                checkpoint_calls += 1;
                Ok(())
            },
            true,
            &|| false,
        )
        .unwrap();
        assert_eq!(checkpoint_calls, 0);
        assert_eq!(second["conversion"], first["conversion"]);
        assert_eq!(second["state"], "cancelled");
        assert!(power::pending().unwrap().is_none());
    }

    #[test]
    fn documentation_contains_no_vendor_or_brand_links() {
        let doc = include_str!("../docs/scheduled-completion-actions.md").to_ascii_lowercase();
        for forbidden in [
            "audials",
            "bhphotovideo",
            "manualzz",
            "learn.microsoft.com",
            "freedesktop.org",
            "microsoft",
            "research references",
        ] {
            assert!(
                !doc.contains(forbidden),
                "docs/scheduled-completion-actions.md must not reference `{forbidden}`"
            );
        }
    }
}
