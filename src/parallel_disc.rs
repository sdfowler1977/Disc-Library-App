//! Concurrent intake for independently configured optical drives and disc images.

use crate::{
    disc::{self, Drive},
    queue::{self, Config, DuplicateResolution, Job, JobScheduler},
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::HashSet,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::Duration,
};

pub(crate) const OPERATION: &str = "parallel_disc_intake";

#[derive(Clone, Debug)]
pub(crate) struct IntakeFailure {
    pub drive_id: String,
    pub message: String,
}

#[derive(Debug)]
pub(crate) struct PlannedJob {
    pub job: Job,
    pub config: Config,
    pub approved: bool,
    pub drive_id: String,
}

#[derive(Debug)]
pub(crate) struct BatchPlan {
    pub jobs: Vec<PlannedJob>,
    pub failures: Vec<IntakeFailure>,
    pub workers: usize,
    pub yolo: bool,
}

fn available_workers() -> usize {
    std::thread::available_parallelism()
        .map(usize::from)
        .unwrap_or(1)
        .max(1)
}

fn configured_workers() -> Result<usize, String> {
    let registry = crate::engine_cli::runtime_settings()?;
    let value = registry.get_int("disc.parallel_workers").unwrap_or(0);
    if value < 0 {
        return Err("disc.parallel_workers cannot be negative".into());
    }
    usize::try_from(value)
        .map_err(|_| "disc.parallel_workers exceeds the host integer range".into())
}

fn worker_policy(input: &Value) -> Result<(usize, bool), String> {
    let yolo = crate::memory_budget::shared_config().mode.is_yolo();
    let requested = match input.get("workers") {
        Some(value) => value
            .as_u64()
            .ok_or("workers must be a nonnegative integer")?
            .try_into()
            .map_err(|_| "workers exceeds the host integer range")?,
        None => configured_workers()?,
    };
    let workers = if requested == 0 {
        available_workers()
    } else {
        requested
    };
    if workers == 0 {
        return Err("At least one disc worker is required".into());
    }
    Ok((workers, yolo))
}

fn all_drive_entries() -> Vec<Value> {
    disc::drives()
        .into_iter()
        .map(|drive| json!({"drive_id": drive.root.to_string_lossy()}))
        .collect()
}

fn resolve_drive(id: &str) -> Result<Drive, String> {
    let drive = disc::drives()
        .into_iter()
        .find(|drive| drive.root.to_string_lossy() == id)
        .ok_or_else(|| format!("Optical drive {id:?} is not currently enumerated"))?;
    if drive.key.is_empty() {
        return Err(format!(
            "{} has no mounted readable disc",
            drive.root.display()
        ));
    }
    Ok(drive)
}

fn disc_image_path(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| {
                matches!(
                    ext.to_ascii_lowercase().as_str(),
                    "iso" | "img" | "udf" | "iso9660"
                )
            })
}

fn disc_tree_path(path: &Path) -> bool {
    path.is_dir()
        && (path.join("VIDEO_TS/VIDEO_TS.IFO").is_file()
            || path.join("VIDEO_TS").is_dir()
            || path.join("BDMV/index.bdmv").is_file()
            || path.join("BDMV").is_dir()
            || path.join("VIDEO_TS.IFO").is_file()
            || path.join("PLAYLIST").is_dir()
            || path.join("CLIPINF").is_dir()
            || path.join("STREAM").is_dir())
}

fn source_path(item: &Value) -> Result<(PathBuf, Option<Drive>, String), String> {
    match (item.get("drive_id"), item.get("source")) {
        (Some(Value::String(id)), None) if !id.trim().is_empty() => {
            let drive = resolve_drive(id.trim())?;
            Ok((drive.root.clone(), Some(drive), id.trim().to_owned()))
        }
        (None, Some(Value::String(raw))) if !raw.trim().is_empty() => {
            let path = PathBuf::from(raw.trim());
            if !path.is_absolute() {
                return Err("Disc image or folder source paths must be absolute".into());
            }
            if !disc_image_path(&path) && !disc_tree_path(&path) {
                return Err(format!(
                    "{} is not a readable disc image or VIDEO_TS/BDMV folder",
                    path.display()
                ));
            }
            Ok((path.clone(), None, path.display().to_string()))
        }
        (Some(_), Some(_)) => Err("Provide drive_id or source for each disc, not both".into()),
        _ => Err("Each disc requires a drive_id or source".into()),
    }
}

fn update_config(config: &mut Config, item: &Value) -> Result<(), String> {
    if let Some(title) = item.get("title") {
        // The cleaned title is applied to the job itself by the planner.
        title.as_str().ok_or("title must be text")?;
    }
    if let Some(height) = item.get("height") {
        config.height = match height.as_u64() {
            Some(0) => 0,
            Some(1080) => 1080,
            Some(2160) => 2160,
            _ => return Err("height must be 0, 1080 or 2160".into()),
        };
    }
    if item.get("bitrate").is_some() || item.get("cleanup").is_some() {
        let rate = item
            .get("bitrate")
            .and_then(Value::as_str)
            .unwrap_or(config.quality.rate());
        let cleanup = item
            .get("cleanup")
            .and_then(Value::as_str)
            .unwrap_or(config.quality.texture());
        config.quality = crate::quality::Quality::parse(rate, cleanup)?;
    }
    if let Some(eject) = item.get("eject") {
        config.eject = eject.as_bool().ok_or("eject must be boolean")?;
    }
    if let Some(hardware) = item.get("hardware") {
        config.hw = hardware.as_bool().ok_or("hardware must be boolean")?;
    }
    if let Some(engine) = item.get("engine").and_then(Value::as_str) {
        match engine {
            "standard" => {
                config.queen = false;
                config.detail = false;
                config.remote = false;
            }
            "adaptive" => {
                config.queen = false;
                config.detail = true;
                config.remote = false;
            }
            "queen" => {
                config.queen = true;
                config.detail = false;
                config.remote = false;
            }
            _ => return Err("engine must be standard, adaptive or queen".into()),
        }
    }
    if let Some(device) = item.get("device").and_then(Value::as_str) {
        if !matches!(device, "cpu" | "auto")
            && !crate::accelerator::devices()
                .iter()
                .any(|entry| entry["id"] == device && entry["available"] == true)
        {
            return Err(format!("Device {device:?} is unavailable"));
        }
        config.device = device.to_owned();
    }
    if let Some(output_dir) = item.get("output_dir") {
        let output_dir = output_dir.as_str().ok_or("output_dir must be text")?;
        if !Path::new(output_dir).is_absolute() {
            return Err("output_dir must be an absolute path".into());
        }
        config.dest = output_dir.to_owned();
    }
    config.validate()
}

fn drive_tag(id: &str) -> String {
    let component = id
        .trim_end_matches(['/', '\\', ':'])
        .rsplit(['/', '\\', ':'])
        .find(|part| !part.is_empty())
        .unwrap_or("disc");
    let readable: String = component
        .chars()
        .filter(|ch| ch.is_ascii_alphanumeric() || *ch == '-')
        .take(18)
        .collect();
    let digest = Sha256::digest(id.as_bytes());
    let hash = digest[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    if readable.is_empty() {
        hash
    } else {
        format!("{readable}-{hash}")
    }
}

fn output_key(config: &Config, title: &str) -> String {
    if cfg!(windows) {
        format!("{}\0{}", config.dest.to_lowercase(), title.to_lowercase())
    } else {
        format!("{}\0{}", config.dest, title)
    }
}

pub(crate) fn detect() -> Value {
    let drives = disc::drives();
    let items: Vec<_> = drives
        .iter()
        .map(|drive| {
            let title = if drive.key.is_empty() {
                String::new()
            } else {
                let reader = queue::reader_lock(drive);
                let title = match reader.try_lock() {
                    Ok(_permit) => queue::drive_title(&drive.root, &drive.label, drive),
                    Err(_) => String::new(),
                };
                title
            };
            json!({
                "drive_id": drive.root,
                "kind": drive.kind,
                "has_disc": !drive.key.is_empty(),
                "title": title,
            })
        })
        .collect();
    json!({"drives": items, "count": items.len()})
}

pub(crate) fn prepare(input: &Value, base_config: Config) -> Result<BatchPlan, String> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("start");
    if action != "start" {
        return Err("parallel_disc_intake start requests are required here".into());
    }
    let (workers, yolo) = worker_policy(input)?;
    if input.get("all_drives").and_then(Value::as_bool) == Some(true)
        && input
            .get("drives")
            .and_then(Value::as_array)
            .is_some_and(|drives| !drives.is_empty())
    {
        return Err("Use all_drives or drives, not both".into());
    }
    let raw_items = if input.get("all_drives").and_then(Value::as_bool) == Some(true) {
        all_drive_entries()
    } else {
        input
            .get("drives")
            .and_then(Value::as_array)
            .ok_or("drives must be an array, or set all_drives to true")?
            .clone()
    };
    if raw_items.is_empty() {
        return Err("Select at least one drive or disc image".into());
    }
    let mut seen_sources = HashSet::new();
    let mut jobs = Vec::new();
    let mut failures = Vec::new();
    let mut output_names = HashSet::new();
    for item in raw_items {
        let drive_id = item
            .get("drive_id")
            .and_then(Value::as_str)
            .or_else(|| item.get("source").and_then(Value::as_str))
            .unwrap_or("<missing source>")
            .to_owned();
        let (source, drive, source_key) = match source_path(&item) {
            Ok(value) => value,
            Err(message) => {
                failures.push(IntakeFailure { drive_id, message });
                continue;
            }
        };
        if !seen_sources.insert(source_key.clone()) {
            failures.push(IntakeFailure {
                drive_id,
                message: "The same drive or disc image appears more than once".into(),
            });
            continue;
        }
        let mut config = base_config.clone();
        if let Err(message) = update_config(&mut config, &item) {
            failures.push(IntakeFailure { drive_id, message });
            continue;
        }
        let mut job = Job::new(source, drive);
        if let Some(title) = item.get("title").and_then(Value::as_str) {
            job.name = disc::clean(title);
            if job.name.is_empty() {
                failures.push(IntakeFailure {
                    drive_id,
                    message: "title is not a valid movie name".into(),
                });
                continue;
            }
        }
        if let Some(feature) = item.get("feature") {
            let feature = feature
                .as_u64()
                .and_then(|value| value.checked_sub(1))
                .and_then(|value| usize::try_from(value).ok());
            let Some(feature) = feature else {
                failures.push(IntakeFailure {
                    drive_id,
                    message: "feature must be a positive 1-based number".into(),
                });
                continue;
            };
            job.pick = feature;
        }
        let approved = !job.name.is_empty() && item.get("feature").is_some();
        job.duplicate_resolution = DuplicateResolution::SaveSideBySide;
        let key = output_key(&config, &job.name);
        if !output_names.insert(key) {
            let suffix = drive_tag(&source_key);
            let name = disc::clean(&format!("{} ({suffix})", job.name));
            if name.is_empty() {
                failures.push(IntakeFailure {
                    drive_id,
                    message: "Could not create a collision-free output title".into(),
                });
                continue;
            }
            job.name = name;
            let unique = output_key(&config, &job.name);
            if !output_names.insert(unique) {
                failures.push(IntakeFailure {
                    drive_id,
                    message: "Output title conflicts with another selected disc".into(),
                });
                continue;
            }
        }
        job.trigger = "parallel";
        jobs.push(PlannedJob {
            job,
            config,
            approved,
            drive_id,
        });
    }
    Ok(BatchPlan {
        jobs,
        failures,
        workers,
        yolo,
    })
}

fn job_json(job: &Job) -> Value {
    json!({
        "job_id": job.id,
        "drive_id": job.drive.as_ref().map(|drive| drive.root.to_string_lossy().into_owned()).unwrap_or_else(|| job.source.to_string_lossy().into_owned()),
        "title": job.title(),
        "phase": job.phase,
        "progress": job.pct,
        "message": job.note,
        "output": if job.saved.as_os_str().is_empty() { Value::Null } else { json!(job.saved) },
    })
}

fn failure_json(failure: &IntakeFailure) -> Value {
    json!({"drive_id": failure.drive_id, "phase": "Unavailable", "message": failure.message})
}

pub(crate) fn run_sync(input: &Value, cancelled: Option<&AtomicBool>) -> Result<Value, String> {
    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err("Cancelled".into());
    }
    if input.get("action").and_then(Value::as_str) == Some("detect") {
        return Ok(detect());
    }
    let plan = prepare(input, Config::load())?;
    if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        return Err("Cancelled".into());
    }
    let scheduler = JobScheduler::new(plan.workers)?;
    let (tx, rx) = mpsc::channel();
    let mut jobs = Vec::new();
    let mut responses = plan.failures.iter().map(failure_json).collect::<Vec<_>>();
    for planned in plan.jobs {
        let mut fallback = planned.job.clone();
        let _ = tx.send(fallback.clone());
        match planned.job.spawn_with_scheduler(
            tx.clone(),
            planned.config,
            planned.approved,
            Arc::clone(&scheduler),
        ) {
            Ok(()) => jobs.push((planned.drive_id, fallback.id.clone(), fallback.stop.clone())),
            Err(error) => {
                fallback.phase = "Attention".into();
                fallback.note = format!("Cannot start disc worker: {error}");
                responses.push(job_json(&fallback));
            }
        }
    }
    drop(tx);
    let mut latest = std::collections::BTreeMap::<String, Job>::new();
    while latest.len() < jobs.len() || latest.values().any(Job::active) {
        if cancelled.is_some_and(|flag| flag.load(Ordering::Acquire)) {
            for (_, _, stop) in &jobs {
                stop.store(true, Ordering::Release);
            }
        }
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(job) => {
                latest.insert(job.id.clone(), job);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => {
                if jobs.is_empty() {
                    break;
                }
            }
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    for (drive_id, job_id, _) in jobs {
        if let Some(job) = latest.get(&job_id) {
            let mut result = job_json(job);
            result["drive_id"] = json!(drive_id);
            responses.push(result);
        } else {
            responses.push(json!({"drive_id": drive_id, "job_id": job_id, "phase": "Attention", "message": "Worker ended without a final status"}));
        }
    }
    let completed = responses
        .iter()
        .filter(|response| response["phase"] == "Saved")
        .count();
    let failed = responses.len().saturating_sub(completed);
    Ok(json!({
        "workers": scheduler.limit(),
        "yolo": plan.yolo,
        "completed": completed,
        "failed": failed,
        "results": responses,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::overrides::{test_env_lock, TestDataDir};
    use std::fs;

    fn base_config(dest: &Path) -> Config {
        Config {
            dest: dest.display().to_string(),
            ..Config::load()
        }
    }

    fn disc_tree(root: &Path, name: &str) -> PathBuf {
        let tree = root.join(name);
        fs::create_dir_all(tree.join("VIDEO_TS")).unwrap();
        fs::write(tree.join("VIDEO_TS/VIDEO_TS.IFO"), b"VIDEO FO").unwrap();
        tree
    }

    #[test]
    fn detect_reports_every_enumerated_drive() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-detect");
        let response = detect();
        let drives = response["drives"].as_array().unwrap();
        assert_eq!(response["count"].as_u64().unwrap() as usize, drives.len());
        for drive in drives {
            assert!(drive["drive_id"].as_str().is_some());
            assert!(drive["kind"].as_str().is_some());
            assert!(drive["has_disc"].is_boolean());
            assert!(drive["title"].is_string());
        }
    }

    #[test]
    fn worker_policy_honours_an_explicit_request() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-policy");
        let (workers, _yolo) = worker_policy(&json!({"workers": 2})).unwrap();
        assert_eq!(workers, 2);
        let (workers, _yolo) = worker_policy(&json!({})).unwrap();
        assert!(workers >= 1);
        assert!(worker_policy(&json!({"workers": -1})).is_err());
        assert!(worker_policy(&json!({"workers": "two"})).is_err());
    }

    #[test]
    fn source_path_rejects_ambiguous_and_missing_discs() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-source");
        assert!(source_path(&json!({}))
            .unwrap_err()
            .contains("Each disc requires a drive_id or source"));
        assert!(
            source_path(&json!({"drive_id": "/dev/sr0", "source": "/tmp/x.iso"}))
                .unwrap_err()
                .contains("not both")
        );
        assert!(
            source_path(&json!({"source": "relative.iso"}))
                .unwrap_err()
                .contains("absolute")
        );
        assert!(
            source_path(&json!({"source": "/definitely/not/a/disc"}))
                .unwrap_err()
                .contains("not a readable disc image")
        );
        assert!(
            source_path(&json!({"drive_id": "/not/enumerated"}))
                .unwrap_err()
                .contains("not currently enumerated")
        );
    }

    #[test]
    fn disc_images_and_trees_are_recognised() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-kinds");
        let root = data.path.join("kinds");
        fs::create_dir_all(&root).unwrap();
        let image = root.join("movie.iso");
        fs::write(&image, b"ISO").unwrap();
        assert!(disc_image_path(&image));
        assert!(!disc_tree_path(&image));
        let text = root.join("notes.txt");
        fs::write(&text, b"x").unwrap();
        assert!(!disc_image_path(&text));
        assert!(!disc_tree_path(&text));
        let dvd = disc_tree(&root, "dvd");
        assert!(disc_tree_path(&dvd));
        assert!(!disc_image_path(&dvd));
        let bluray = root.join("bluray");
        fs::create_dir_all(bluray.join("BDMV/STREAM")).unwrap();
        fs::write(bluray.join("BDMV/index.bdmv"), b"INDX").unwrap();
        assert!(disc_tree_path(&bluray));
        let empty = root.join("empty");
        fs::create_dir_all(&empty).unwrap();
        assert!(!disc_tree_path(&empty));
        assert!(!disc_image_path(&empty));
    }

    #[test]
    fn drive_tags_use_the_last_path_component() {
        let tag = drive_tag("/run/media/shawn/MOVIE");
        assert!(tag.starts_with("MOVIE-"));
        assert_eq!(tag.len(), "MOVIE-".len() + 16);
        assert!(drive_tag("///").starts_with("disc-"));
        assert!(drive_tag("D:").starts_with("D-"));
        assert_eq!(drive_tag("D:").len(), "D-".len() + 16);
    }

    #[test]
    fn prepare_validates_action_and_selection() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-validate");
        let base = base_config(&data.path);
        assert_eq!(
            prepare(&json!({"action": "detect"}), base.clone()).unwrap_err(),
            "parallel_disc_intake start requests are required here"
        );
        assert!(
            prepare(&json!({"action": "start"}), base.clone())
                .unwrap_err()
                .contains("drives must be an array")
        );
        assert!(
            prepare(&json!({"action": "start", "drives": []}), base.clone())
                .unwrap_err()
                .contains("at least one drive")
        );
        assert!(
            prepare(
                &json!({"action": "start", "all_drives": true, "drives": [{"source": "/x.iso"}]}),
                base,
            )
            .unwrap_err()
            .contains("not both")
        );
    }

    #[test]
    fn prepare_isolates_unavailable_and_invalid_discs() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-isolate");
        let good = disc_tree(&data.path, "good");
        let bad_height = disc_tree(&data.path, "bad-height");
        let out = data.path.join("out");
        fs::create_dir_all(&out).unwrap();
        let base = base_config(&out);
        let plan = prepare(
            &json!({
                "action": "start",
                "workers": 1,
                "drives": [
                    {"source": good.display().to_string(), "title": "Good Movie", "feature": 1,
                     "height": 1080, "engine": "standard", "hardware": false,
                     "output_dir": out.display().to_string()},
                    {"source": "/definitely/not/a/disc"},
                    {"source": good.display().to_string(), "title": "Duplicate"},
                    {"source": bad_height.display().to_string(), "title": "Bad Height", "height": 720}
                ]
            }),
            base,
        )
        .unwrap();
        assert_eq!(plan.jobs.len(), 1);
        assert_eq!(plan.failures.len(), 3);
        assert!(plan
            .failures
            .iter()
            .any(|f| f.message.contains("not a readable disc image")));
        assert!(plan
            .failures
            .iter()
            .any(|f| f.message.contains("more than once")));
        assert!(plan
            .failures
            .iter()
            .any(|f| f.message.contains("height must be 0, 1080 or 2160")));
        assert_eq!(plan.jobs[0].job.name, "Good Movie");
        assert!(plan.jobs[0].approved);
        assert_eq!(plan.workers, 1);
    }

    #[test]
    fn colliding_output_titles_receive_drive_tags() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-collision");
        let first = disc_tree(&data.path, "drive-a");
        let second = disc_tree(&data.path, "drive-b");
        let out = data.path.join("out");
        fs::create_dir_all(&out).unwrap();
        let base = base_config(&out);
        let plan = prepare(
            &json!({
                "action": "start",
                "workers": 2,
                "drives": [
                    {"source": first.display().to_string(), "title": "Same Movie", "feature": 1,
                     "output_dir": out.display().to_string()},
                    {"source": second.display().to_string(), "title": "Same Movie", "feature": 1,
                     "output_dir": out.display().to_string()}
                ]
            }),
            base,
        )
        .unwrap();
        assert_eq!(plan.jobs.len(), 2);
        assert_eq!(plan.jobs[0].job.name, "Same Movie");
        assert!(plan.jobs[1].job.name.starts_with("Same Movie ("));
        assert_ne!(plan.jobs[0].job.name, plan.jobs[1].job.name);
    }

    #[test]
    fn prepare_reports_scoped_field_errors() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-fields");
        let out = data.path.join("out");
        fs::create_dir_all(&out).unwrap();
        let base = base_config(&out);
        let sources: Vec<Value> = (0..6)
            .map(|index| json!({"source": disc_tree(&data.path, &format!("tree{index}")).display().to_string()}))
            .collect();
        let plan = prepare(
            &json!({
                "action": "start",
                "workers": 1,
                "drives": [
                    {"title": 42, "source": sources[0]["source"]},
                    {"feature": 0, "source": sources[1]["source"]},
                    {"engine": "bogus", "source": sources[2]["source"]},
                    {"output_dir": "relative/out", "source": sources[3]["source"]},
                    {"eject": "yes", "source": sources[4]["source"]},
                    {"hardware": 1, "source": sources[5]["source"]}
                ]
            }),
            base,
        )
        .unwrap();
        assert!(plan.jobs.is_empty());
        assert_eq!(plan.failures.len(), 6);
        let messages: Vec<&str> = plan.failures.iter().map(|f| f.message.as_str()).collect();
        assert!(messages.contains(&"title must be text"));
        assert!(messages.contains(&"feature must be a positive 1-based number"));
        assert!(messages.contains(&"engine must be standard, adaptive or queen"));
        assert!(messages.contains(&"output_dir must be an absolute path"));
        assert!(messages.contains(&"eject must be boolean"));
        assert!(messages.contains(&"hardware must be boolean"));
    }
}
