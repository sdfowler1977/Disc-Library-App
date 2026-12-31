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

fn canonical_source_key(path: &Path) -> String {
    let resolved = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let text = resolved.to_string_lossy();
    if cfg!(windows) {
        text.to_lowercase()
    } else {
        text.into_owned()
    }
}

fn disc_tree_root(path: &Path) -> PathBuf {
    if !path.is_dir() {
        return path.to_path_buf();
    }
    let Some(name) = path.file_name().map(|n| n.to_string_lossy()) else {
        return path.to_path_buf();
    };
    if name.eq_ignore_ascii_case("VIDEO_TS") || name.eq_ignore_ascii_case("BDMV") {
        return path
            .parent()
            .map(Path::to_path_buf)
            .unwrap_or_else(|| path.to_path_buf());
    }
    if name.eq_ignore_ascii_case("PLAYLIST")
        || name.eq_ignore_ascii_case("CLIPINF")
        || name.eq_ignore_ascii_case("STREAM")
    {
        if let Some(parent) = path.parent() {
            if parent
                .file_name()
                .is_some_and(|n| n.to_string_lossy().eq_ignore_ascii_case("BDMV"))
            {
                return parent
                    .parent()
                    .map(Path::to_path_buf)
                    .unwrap_or_else(|| parent.to_path_buf());
            }
        }
    }
    path.to_path_buf()
}

fn resolve_drive(id: &str) -> Result<Drive, String> {
    let candidate = Path::new(id);
    let canon_candidate = std::fs::canonicalize(candidate).ok();
    let drive = disc::drives()
        .into_iter()
        .find(|drive| {
            drive.root.to_string_lossy() == id
                || canon_candidate.as_ref().is_some_and(|target| {
                    std::fs::canonicalize(&drive.root)
                        .ok()
                        .is_some_and(|root| root == *target)
                })
        })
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
            let key = canonical_source_key(&drive.root);
            Ok((drive.root.clone(), Some(drive), key))
        }
        (None, Some(Value::String(raw))) if !raw.trim().is_empty() => {
            let path = PathBuf::from(raw.trim());
            if !path.is_absolute() {
                return Err("Disc image or folder source paths must be absolute".into());
            }
            let is_image = disc_image_path(&path);
            let is_tree = !is_image && disc_tree_path(&path);
            if !is_image && !is_tree {
                return Err(format!(
                    "{} is not a readable disc image or VIDEO_TS/BDMV folder",
                    path.display()
                ));
            }
            if let Some(drive) = disc::drive_for_path(&path) {
                if is_image {
                    let key = canonical_source_key(&path);
                    return Ok((path, Some(drive), key));
                }
                let key = canonical_source_key(&drive.root);
                return Ok((drive.root.clone(), Some(drive), key));
            }
            if is_image {
                let key = canonical_source_key(&path);
                return Ok((path, None, key));
            }
            let root = disc_tree_root(&path);
            let key = canonical_source_key(&root);
            Ok((root, None, key))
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

/// Full FIPS 180-4 256-bit SHA-256 hex digest of a source identifier (64 hex
/// characters, untruncated).
fn drive_hash(id: &str) -> String {
    let digest = Sha256::digest(id.as_bytes());
    digest
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>()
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
        .collect();
    let hash = drive_hash(id);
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
            let mut name = disc::clean(&format!("{} ({suffix})", job.name));
            if name.is_empty() {
                let hash = drive_hash(&source_key);
                name = disc::clean(&format!("{} ({hash})", job.name));
            }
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
    run_sync_with_scheduler(input, cancelled, queue::default_job_scheduler())
}

pub(crate) fn run_sync_with_scheduler(
    input: &Value,
    cancelled: Option<&AtomicBool>,
    scheduler: Arc<JobScheduler>,
) -> Result<Value, String> {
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
    let batch = scheduler.register_batch(plan.workers);
    let (tx, rx) = mpsc::channel();
    let mut jobs = Vec::new();
    let mut responses = plan.failures.iter().map(failure_json).collect::<Vec<_>>();
    for planned in plan.jobs {
        let mut fallback = planned.job.clone();
        let _ = tx.send(fallback.clone());
        match planned.job.spawn_in_batch(
            tx.clone(),
            planned.config,
            planned.approved,
            Arc::clone(&scheduler),
            Some(batch.id()),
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
            scheduler.drain_stopped();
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
        "workers": batch.limit(),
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
        let missing = data.path.join("definitely-not-a-disc");
        let sample_iso = data.path.join("x.iso");
        assert!(source_path(&json!({}))
            .unwrap_err()
            .contains("Each disc requires a drive_id or source"));
        assert!(source_path(&json!({
            "drive_id": "/dev/sr0",
            "source": sample_iso.display().to_string()
        }))
        .unwrap_err()
        .contains("not both"));
        assert!(source_path(&json!({"source": "relative.iso"}))
            .unwrap_err()
            .contains("absolute"));
        assert!(
            source_path(&json!({"source": missing.display().to_string()}))
                .unwrap_err()
                .contains("not a readable disc image")
        );
        assert!(source_path(&json!({"drive_id": "/not/enumerated"}))
            .unwrap_err()
            .contains("not currently enumerated"));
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
        assert_eq!(tag.len(), "MOVIE-".len() + 64);
        assert!(drive_tag("///").starts_with("disc-"));
        assert!(drive_tag("D:").starts_with("D-"));
        assert_eq!(drive_tag("D:").len(), "D-".len() + 64);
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
        assert!(prepare(&json!({"action": "start"}), base.clone())
            .unwrap_err()
            .contains("drives must be an array"));
        assert!(
            prepare(&json!({"action": "start", "drives": []}), base.clone())
                .unwrap_err()
                .contains("at least one drive")
        );
        assert!(prepare(
            &json!({"action": "start", "all_drives": true, "drives": [{"source": "/x.iso"}]}),
            base,
        )
        .unwrap_err()
        .contains("not both"));
    }

    #[test]
    fn prepare_isolates_unavailable_and_invalid_discs() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-isolate");
        let good = disc_tree(&data.path, "good");
        let bad_height = disc_tree(&data.path, "bad-height");
        let missing = data.path.join("definitely-not-a-disc");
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
                    {"source": missing.display().to_string()},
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

    #[test]
    fn bounded_worker_pool_never_spawns_threads_before_acquiring_a_permit() {
        use std::sync::atomic::AtomicUsize;

        let scheduler = JobScheduler::new(2).unwrap();
        let hold_stop = AtomicBool::new(false);
        let permit1 = scheduler.acquire(&hold_stop).unwrap();
        let permit2 = scheduler.acquire(&hold_stop).unwrap();

        let (done_tx, done_rx) = mpsc::channel();
        let running = Arc::new(AtomicUsize::new(0));
        let peak_running = Arc::new(AtomicUsize::new(0));

        for idx in 0..8usize {
            let stop = Arc::new(AtomicBool::new(false));
            let running = Arc::clone(&running);
            let peak_running = Arc::clone(&peak_running);
            let done_tx = done_tx.clone();
            scheduler
                .submit_task(
                    None,
                    stop,
                    move |_permit| {
                        let cur = running.fetch_add(1, Ordering::SeqCst) + 1;
                        peak_running.fetch_max(cur, Ordering::SeqCst);
                        std::thread::sleep(Duration::from_millis(20));
                        running.fetch_sub(1, Ordering::SeqCst);
                        let _ = done_tx.send(idx);
                    },
                    || {},
                    |err| panic!("unexpected worker spawn failure: {err}"),
                )
                .unwrap();
        }
        drop(done_tx);

        // Both permits are still held: all 8 tasks must sit queued with zero worker threads spawned.
        let (live, spawned, peak_live, _peak_active, queued) = scheduler.stats();
        assert_eq!(
            live, 0,
            "no worker thread may exist while all permits are held"
        );
        assert_eq!(
            spawned, 0,
            "no worker thread may be spawned before acquiring a permit"
        );
        assert_eq!(peak_live, 0);
        assert_eq!(queued, 8);

        drop(permit1);
        drop(permit2);

        let mut finished = Vec::new();
        while let Ok(idx) = done_rx.recv_timeout(Duration::from_secs(5)) {
            finished.push(idx);
        }
        assert_eq!(finished.len(), 8);

        // Wait briefly for worker threads to finish exiting after the final task.
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while scheduler.stats().0 != 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }

        let (live, spawned, peak_live, peak_active, queued) = scheduler.stats();
        assert_eq!(live, 0);
        assert_eq!(queued, 0);
        assert!(
            peak_live <= 2,
            "live threads exceeded pool bound: {peak_live}"
        );
        assert!(
            spawned <= 2,
            "worker pool spawned more threads than its bound: {spawned}"
        );
        assert!(
            peak_active <= 2,
            "active permits exceeded pool bound: {peak_active}"
        );
        assert!(
            peak_running.load(Ordering::SeqCst) <= 2,
            "concurrent executions exceeded pool bound"
        );
    }

    #[test]
    fn shared_worker_pool_bounds_concurrent_batches_without_oversubscription() {
        use std::sync::atomic::AtomicUsize;

        let shared_pool = JobScheduler::new(2).unwrap();
        let running = Arc::new(AtomicUsize::new(0));
        let peak_running = Arc::new(AtomicUsize::new(0));

        // Simulate two concurrent RPC requests sharing one bounded pool, each requesting 2 workers.
        let mut handles = Vec::new();
        for req in 0..2usize {
            let pool = Arc::clone(&shared_pool);
            let running = Arc::clone(&running);
            let peak_running = Arc::clone(&peak_running);
            handles.push(std::thread::spawn(move || {
                let batch = pool.register_batch(2);
                assert_eq!(batch.limit(), 2);
                let (tx, rx) = mpsc::channel();
                for job_idx in 0..4usize {
                    let stop = Arc::new(AtomicBool::new(false));
                    let running = Arc::clone(&running);
                    let peak_running = Arc::clone(&peak_running);
                    let tx = tx.clone();
                    pool.submit_task(
                        Some(batch.id()),
                        stop,
                        move |_permit| {
                            let cur = running.fetch_add(1, Ordering::SeqCst) + 1;
                            peak_running.fetch_max(cur, Ordering::SeqCst);
                            std::thread::sleep(Duration::from_millis(25));
                            running.fetch_sub(1, Ordering::SeqCst);
                            let _ = tx.send((req, job_idx));
                        },
                        || {},
                        |err| panic!("unexpected worker spawn failure: {err}"),
                    )
                    .unwrap();
                }
                drop(tx);
                let mut count = 0usize;
                while rx.recv_timeout(Duration::from_secs(5)).is_ok() {
                    count += 1;
                }
                assert_eq!(count, 4);
            }));
        }

        for handle in handles {
            handle.join().unwrap();
        }

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while shared_pool.stats().0 != 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }

        let (live, _spawned, peak_live, peak_active, queued) = shared_pool.stats();
        assert_eq!(live, 0);
        assert_eq!(queued, 0);
        assert!(
            peak_live <= 2,
            "concurrent batches oversubscribed live worker threads: {peak_live}"
        );
        assert!(
            peak_active <= 2,
            "concurrent batches oversubscribed active permits: {peak_active}"
        );
        assert!(
            peak_running.load(Ordering::SeqCst) <= 2,
            "concurrent batches ran more than 2 jobs simultaneously"
        );
    }

    #[test]
    fn cancelled_queued_tasks_stop_without_spawning_threads() {
        let scheduler = JobScheduler::new(1).unwrap();
        let hold_stop = AtomicBool::new(false);
        let permit = scheduler.acquire(&hold_stop).unwrap();

        let (tx, rx) = mpsc::channel();
        let mut stops = Vec::new();
        for idx in 0..4usize {
            let stop = Arc::new(AtomicBool::new(false));
            stops.push(Arc::clone(&stop));
            let tx_run = tx.clone();
            let tx_stop = tx.clone();
            scheduler
                .submit_task(
                    None,
                    stop,
                    move |_permit| {
                        let _ = tx_run.send(("ran", idx));
                    },
                    move || {
                        let _ = tx_stop.send(("stopped", idx));
                    },
                    |err| panic!("unexpected worker spawn failure: {err}"),
                )
                .unwrap();
        }
        drop(tx);

        for stop in &stops {
            stop.store(true, Ordering::Release);
        }
        scheduler.drain_stopped();
        drop(permit);

        let mut events = Vec::new();
        while let Ok(ev) = rx.recv_timeout(Duration::from_secs(2)) {
            events.push(ev);
        }
        assert_eq!(events.len(), 4);
        assert!(events.iter().all(|(kind, _)| *kind == "stopped"));
        let (live, spawned, peak_live, _peak_active, queued) = scheduler.stats();
        assert_eq!(live, 0);
        assert_eq!(
            spawned, 0,
            "cancelled queued tasks must not spawn any worker threads"
        );
        assert_eq!(peak_live, 0);
        assert_eq!(queued, 0);
    }

    #[test]
    fn product_authored_dvd_vob_intakes_through_in_house_rust_path() {
        use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-vob-rust");
        let clip = data.path.join("tiny.m2v");
        fs::write(
            &clip,
            generate_mpeg2_clip(&Mpeg2ClipSpec {
                width: 64,
                height: 32,
                aspect: VideoAspect::Ratio4x3,
                frame_count: 3,
                telecined: false,
                letterboxed: false,
                luma_level: 100,
            }),
        )
        .unwrap();
        let dvd = data.path.join("authored-dvd");
        let authored = crate::disc_mastering::operation(&json!({
            "action": "author_dvd",
            "source": clip.to_str().unwrap(),
            "output": dvd.to_str().unwrap(),
            "include_menu": false,
        }))
        .expect("author_dvd must succeed");
        assert_eq!(authored["verified"], json!(true));
        let vob = dvd.join("VIDEO_TS/VTS_01_1.VOB");
        assert!(vob.is_file());

        // Probing the product-authored VOB must succeed via in-house Rust demuxer
        // rather than failing with Windows Media Foundation C00D36E5.
        let info = crate::media::probe(&vob).expect("in-house probe of authored VOB must succeed");
        assert!(info.size.0 >= 16 && info.size.1 >= 16);

        let out = data.path.join("library");
        fs::create_dir_all(&out).unwrap();
        let scheduler = JobScheduler::new(1).unwrap();
        let receipt = run_sync_with_scheduler(
            &json!({
                "action": "start",
                "workers": 1,
                "drives": [{
                    "source": dvd.display().to_string(),
                    "title": "Authored VOB",
                    "feature": 1,
                    "height": 1080,
                    "output_dir": out.display().to_string()
                }]
            }),
            None,
            Arc::clone(&scheduler),
        )
        .expect("run_sync must complete");
        assert_eq!(receipt["completed"], json!(1), "{receipt}");
        assert_eq!(receipt["failed"], json!(0), "{receipt}");
        let saved_path = PathBuf::from(receipt["results"][0]["output"].as_str().unwrap());
        assert!(saved_path.is_file());
        let (_live, spawned, peak_live, peak_active, queued) = scheduler.stats();
        assert_eq!(queued, 0);
        assert!(spawned <= 1 && peak_live <= 1 && peak_active <= 1);
    }

    #[test]
    fn default_scheduler_honours_explicit_workers_above_host_parallelism() {
        use std::sync::{atomic::AtomicUsize, Barrier};

        let host_cpus = available_workers();
        let requested = host_cpus.saturating_add(4);
        let default_batch = queue::default_job_scheduler().register_batch(requested);
        assert_eq!(
            default_batch.limit(),
            requested,
            "default_job_scheduler must honour explicit worker counts above host CPU parallelism"
        );
        drop(default_batch);

        // An unbounded pool with unbatched_limit = 1 must still execute all 4
        // workers of an explicit batch concurrently (exceeding unbatched_limit)
        // while enforcing the batch's own limit of 4 on extra queued tasks.
        let scheduler = JobScheduler::unbounded(1).unwrap();
        let batch = scheduler.register_batch(4);
        assert_eq!(batch.limit(), 4);

        let barrier = Arc::new(Barrier::new(4));
        let running = Arc::new(AtomicUsize::new(0));
        let peak_running = Arc::new(AtomicUsize::new(0));
        let (done_tx, done_rx) = mpsc::channel();

        for idx in 0..6usize {
            let stop = Arc::new(AtomicBool::new(false));
            let barrier = (idx < 4).then(|| Arc::clone(&barrier));
            let running = Arc::clone(&running);
            let peak_running = Arc::clone(&peak_running);
            let done_tx = done_tx.clone();
            scheduler
                .submit_task(
                    Some(batch.id()),
                    stop,
                    move |_permit| {
                        let cur = running.fetch_add(1, Ordering::SeqCst) + 1;
                        peak_running.fetch_max(cur, Ordering::SeqCst);
                        if let Some(gate) = barrier {
                            gate.wait();
                        } else {
                            std::thread::sleep(Duration::from_millis(10));
                        }
                        running.fetch_sub(1, Ordering::SeqCst);
                        let _ = done_tx.send(idx);
                    },
                    || {},
                    |err| panic!("unexpected worker spawn failure: {err}"),
                )
                .unwrap();
        }
        drop(done_tx);

        let mut finished = Vec::new();
        while let Ok(idx) = done_rx.recv_timeout(Duration::from_secs(5)) {
            finished.push(idx);
        }
        assert_eq!(finished.len(), 6);
        assert_eq!(
            peak_running.load(Ordering::SeqCst),
            4,
            "all 4 requested batch workers must run concurrently without exceeding batch limit"
        );

        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while scheduler.stats().0 != 0 && std::time::Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(10));
        }
        let (live, _spawned, _peak_live, peak_active, queued) = scheduler.stats();
        assert_eq!(live, 0);
        assert_eq!(queued, 0);
        assert_eq!(peak_active, 4);
    }

    #[test]
    fn worker_policy_honours_explicit_workers_above_host_cpus_and_yolo_default() {
        let _lock = test_env_lock();
        let _budget_lock = crate::memory_budget::shared_budget_test_lock();
        let data = TestDataDir::new("parallel-disc-policy-uncapped");
        let saved_budget = crate::memory_budget::shared_config();
        struct RestoreBudget(crate::memory_budget::BudgetConfig);
        impl Drop for RestoreBudget {
            fn drop(&mut self) {
                crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = RestoreBudget(saved_budget);

        let host_cpus = available_workers();
        let above_host = host_cpus.saturating_add(4);

        let (workers, _yolo) = worker_policy(&json!({"workers": above_host})).unwrap();
        assert_eq!(
            workers, above_host,
            "explicit workers above host CPU count must not be clamped"
        );

        let mut settings_cfg = crate::memory_budget::BudgetConfig::default();
        settings_cfg.mode = crate::memory_budget::ResourceMode::Yolo;
        crate::memory_budget::apply_shared_config(settings_cfg);

        let (yolo_default, yolo_flag) = worker_policy(&json!({})).unwrap();
        assert!(yolo_flag);
        assert_eq!(
            yolo_default, host_cpus,
            "YOLO without an explicit worker count uses all available host CPU workers"
        );

        let (yolo_explicit, yolo_flag) = worker_policy(&json!({"workers": above_host})).unwrap();
        assert!(yolo_flag);
        assert_eq!(yolo_explicit, above_host);

        // A configured disc.parallel_workers value above host CPU count is also honoured.
        let mut reg = crate::engine_cli::runtime_settings().unwrap();
        reg.set_user(
            "disc.parallel_workers",
            crate::settings_registry::SettingValue::Int(above_host as i128),
        )
        .unwrap();
        fs::write(data.path.join("studio.json"), reg.to_json_string()).unwrap();
        let (configured, _) = worker_policy(&json!({})).unwrap();
        assert_eq!(configured, above_host);
    }

    #[test]
    fn operations_widget_declares_parallel_disc_intake_and_merged_controls() {
        let raw = include_str!("../design/widgets/widget.disc-library.operations.dzv3");
        let doc: Value = serde_json::from_str(raw).expect("operations widget must parse as JSON");
        let declared = doc["content_digest"]
            .as_str()
            .expect("operations widget must declare content_digest");
        let mut canonical = doc.clone();
        canonical.as_object_mut().unwrap().remove("content_digest");
        let canonical_json = serde_json::to_string(&canonical).unwrap();
        let computed = format!("sha256:{:x}", Sha256::digest(canonical_json.as_bytes()));
        assert_eq!(
            declared, computed,
            "operations widget content_digest must match"
        );

        let intake = &doc["controls"]["parallel_disc_intake"];
        assert_eq!(intake["label"], json!("Parallel disc intake"));
        let fields = intake["fields"]
            .as_array()
            .expect("parallel_disc_intake fields");
        assert!(fields.iter().any(|f| f == "workers:uint"));
        assert!(fields.iter().any(|f| f == "all_drives:bool"));
        let drives_spec = fields
            .iter()
            .filter_map(Value::as_str)
            .find(|s| s.starts_with("drives:list:"))
            .expect("parallel_disc_intake must declare drives list");
        for required in [
            "drive_id.",
            "source.",
            "title.",
            "feature.",
            "height.",
            "bitrate.",
            "cleanup.",
            "eject.",
            "hardware.",
            "engine.",
            "device.",
            "output_dir.",
        ] {
            assert!(
                drives_spec.contains(required),
                "drives list spec missing per-drive setting {required}: {drives_spec}"
            );
        }

        let intro = &doc["controls"]["intro_credits_markers"];
        assert_eq!(intro["label"], json!("Intro/credits markers"));
    }

    struct MountRootsGuard {
        previous: Option<(String, String)>,
    }

    impl MountRootsGuard {
        fn set(roots: &[&Path]) -> Self {
            let previous = crate::overrides::get_cli_override("mount_roots");
            let joined = std::env::join_paths(roots)
                .unwrap()
                .to_string_lossy()
                .into_owned();
            crate::overrides::set_cli_override("mount_roots", "--mounts", &joined);
            Self { previous }
        }

        fn clear(&self) {
            crate::overrides::remove_cli_override("mount_roots");
        }
    }

    impl Drop for MountRootsGuard {
        fn drop(&mut self) {
            match &self.previous {
                Some((flag, value)) => {
                    crate::overrides::set_cli_override("mount_roots", flag, value)
                }
                None => crate::overrides::remove_cli_override("mount_roots"),
            }
        }
    }

    #[test]
    fn queen_dvd_jobs_hold_batch_permit_when_workers_is_one() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-queen-permit");
        let out = data.path.join("movies");
        fs::create_dir_all(&out).unwrap();

        // Two distinct DVD drives that are intentionally not currently mounted
        // in `disc::drives()`, so `queen_program` acquires `reader_lock(&drive)`
        // and enters its mount-wait loop inside Queen DVD processing.
        let root_a = disc_tree(&data.path, "queen-a");
        let root_b = disc_tree(&data.path, "queen-b");
        let drive_a = Drive {
            root: root_a.clone(),
            label: "QUEEN_A".into(),
            key: "0000000000000001-QUEEN_A".into(),
            kind: "DVD".into(),
        };
        let drive_b = Drive {
            root: root_b.clone(),
            label: "QUEEN_B".into(),
            key: "0000000000000002-QUEEN_B".into(),
            kind: "DVD".into(),
        };

        let mut cfg = base_config(&out);
        cfg.queen = true;
        cfg.height = 1080;
        cfg.detail = false;
        cfg.remote = false;

        let scheduler = JobScheduler::unbounded(4).unwrap();
        let batch = scheduler.register_batch(1);
        assert_eq!(batch.limit(), 1);

        let (tx, rx) = mpsc::channel();
        let mut job_a = Job::new(root_a, Some(drive_a));
        job_a.name = "Queen Movie A".into();
        let stop_a = Arc::clone(&job_a.stop);
        let id_a = job_a.id.clone();

        let mut job_b = Job::new(root_b, Some(drive_b));
        job_b.name = "Queen Movie B".into();
        let stop_b = Arc::clone(&job_b.stop);
        let id_b = job_b.id.clone();

        job_a
            .spawn_in_batch(
                tx.clone(),
                cfg.clone(),
                true,
                Arc::clone(&scheduler),
                Some(batch.id()),
            )
            .unwrap();

        // Wait until Job A is actively inside `queen_dvd` -> `queen_program`.
        let entered_deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut a_in_queen = false;
        while std::time::Instant::now() < entered_deadline {
            if let Ok(update) = rx.recv_timeout(Duration::from_millis(50)) {
                if update.id == id_a && update.note == "Waiting for the original DVD to mount" {
                    a_in_queen = true;
                    break;
                }
            }
        }
        assert!(
            a_in_queen,
            "first Queen DVD job must enter queen_program and hold its batch permit"
        );

        // Submit Job B into the same workers=1 batch while Job A is active in queen_dvd.
        job_b
            .spawn_in_batch(tx, cfg, true, Arc::clone(&scheduler), Some(batch.id()))
            .unwrap();

        // Job B must stay queued with no second worker started while Job A runs.
        let observe_until = std::time::Instant::now() + Duration::from_millis(300);
        let mut b_started_early = false;
        while std::time::Instant::now() < observe_until {
            if let Ok(update) = rx.recv_timeout(Duration::from_millis(25)) {
                if update.id == id_b {
                    b_started_early = true;
                    break;
                }
            }
        }
        let (live, _spawned, peak_live, peak_active, queued) = scheduler.stats();
        assert!(
            !b_started_early,
            "second Queen DVD job started concurrently inside a workers=1 batch"
        );
        assert_eq!(
            live, 1,
            "only one worker thread may run in a workers=1 batch"
        );
        assert_eq!(peak_live, 1, "peak live worker threads must stay at 1");
        assert_eq!(
            peak_active, 1,
            "batch permit must stay held throughout queen_dvd"
        );
        assert_eq!(
            queued, 1,
            "second Queen DVD job must remain queued until first exits"
        );

        // Stop Job A and verify Job B only enters queen_dvd afterwards.
        stop_a.store(true, Ordering::Release);
        let mut a_done = false;
        let mut b_in_queen = false;
        let finish_deadline = std::time::Instant::now() + Duration::from_secs(5);
        while (!a_done || !b_in_queen) && std::time::Instant::now() < finish_deadline {
            if let Ok(update) = rx.recv_timeout(Duration::from_millis(50)) {
                if update.id == id_a && !update.active() {
                    a_done = true;
                } else if update.id == id_b
                    && update.note == "Waiting for the original DVD to mount"
                {
                    assert!(
                        a_done,
                        "Job B must not enter queen_dvd before Job A finishes"
                    );
                    b_in_queen = true;
                }
            }
        }
        assert!(
            a_done && b_in_queen,
            "Job B must run after Job A releases its permit"
        );

        stop_b.store(true, Ordering::Release);
        let drain_deadline = std::time::Instant::now() + Duration::from_secs(5);
        while scheduler.stats().0 != 0 && std::time::Instant::now() < drain_deadline {
            let _ = rx.recv_timeout(Duration::from_millis(25));
        }
        let (live, _spawned, peak_live, peak_active, queued) = scheduler.stats();
        assert_eq!(live, 0);
        assert_eq!(queued, 0);
        assert_eq!(peak_live, 1);
        assert_eq!(peak_active, 1);
    }

    #[test]
    fn mounted_video_ts_path_shares_physical_drive_identity_and_deduplicates() {
        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-mounted-video-ts");
        let out = data.path.join("out");
        fs::create_dir_all(&out).unwrap();
        let mounted = disc_tree(&data.path, "optical-dvd");
        let video_ts = mounted.join("VIDEO_TS");
        let local_copy = disc_tree(&data.path, "local-dvd");
        let _mounts = MountRootsGuard::set(&[&mounted]);

        let expected_drive = disc::drives()
            .into_iter()
            .find(|d| d.root == mounted)
            .expect("mounted optical drive must be enumerated");
        assert_eq!(expected_drive.kind, "DVD");
        assert!(!expected_drive.key.is_empty());

        // 1. Submitting drive_id and its mounted VIDEO_TS folder in the same batch deduplicates.
        let base = base_config(&out);
        let plan = prepare(
            &json!({
                "action": "start",
                "workers": 2,
                "drives": [
                    {"drive_id": mounted.display().to_string(), "title": "Mounted A", "feature": 1},
                    {"source": video_ts.display().to_string(), "title": "Mounted B", "feature": 1}
                ]
            }),
            base.clone(),
        )
        .unwrap();
        assert_eq!(plan.jobs.len(), 1);
        assert_eq!(plan.failures.len(), 1);
        assert!(plan.failures[0].message.contains("more than once"));
        assert_eq!(plan.jobs[0].job.drive.as_ref(), Some(&expected_drive));
        assert_eq!(plan.jobs[0].job.source, expected_drive.root);

        // 2. Reverse order (source VIDEO_TS first, drive_id second) also attaches the physical
        //    drive and rejects the duplicate drive_id.
        let reverse = prepare(
            &json!({
                "action": "start",
                "workers": 2,
                "drives": [
                    {"source": video_ts.display().to_string(), "title": "Mounted B", "feature": 1},
                    {"drive_id": mounted.display().to_string(), "title": "Mounted A", "feature": 1}
                ]
            }),
            base.clone(),
        )
        .unwrap();
        assert_eq!(reverse.jobs.len(), 1);
        assert_eq!(reverse.failures.len(), 1);
        assert!(reverse.failures[0].message.contains("more than once"));
        assert_eq!(reverse.jobs[0].job.drive.as_ref(), Some(&expected_drive));
        assert_eq!(reverse.jobs[0].job.source, expected_drive.root);

        // 3. Direct Job::new on the mounted VIDEO_TS path also binds the physical drive.
        let direct = Job::new(video_ts.clone(), None);
        assert_eq!(direct.drive.as_ref(), Some(&expected_drive));
        assert_eq!(direct.source, expected_drive.root);

        // 4. Ordinary non-mounted folders deduplicate root vs VIDEO_TS without attaching a drive.
        let local_plan = prepare(
            &json!({
                "action": "start",
                "workers": 2,
                "drives": [
                    {"source": local_copy.display().to_string(), "title": "Local A", "feature": 1},
                    {"source": local_copy.join("VIDEO_TS").display().to_string(), "title": "Local B", "feature": 1}
                ]
            }),
            base,
        )
        .unwrap();
        assert_eq!(local_plan.jobs.len(), 1);
        assert_eq!(local_plan.failures.len(), 1);
        assert!(local_plan.failures[0].message.contains("more than once"));
        assert!(local_plan.jobs[0].job.drive.is_none());
    }

    #[test]
    fn mounted_video_ts_folder_job_honours_physical_drive_lock_and_media_change() {
        use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};

        let _lock = test_env_lock();
        let data = TestDataDir::new("parallel-disc-mounted-lock");
        let clip = data.path.join("tiny.m2v");
        fs::write(
            &clip,
            generate_mpeg2_clip(&Mpeg2ClipSpec {
                width: 64,
                height: 32,
                aspect: VideoAspect::Ratio4x3,
                frame_count: 3,
                telecined: false,
                letterboxed: false,
                luma_level: 100,
            }),
        )
        .unwrap();
        let mounted = data.path.join("mounted-dvd");
        let authored = crate::disc_mastering::operation(&json!({
            "action": "author_dvd",
            "source": clip.to_str().unwrap(),
            "output": mounted.to_str().unwrap(),
            "include_menu": false,
        }))
        .expect("author_dvd must succeed");
        assert_eq!(authored["verified"], json!(true));
        let video_ts = mounted.join("VIDEO_TS");
        let out = data.path.join("library");
        fs::create_dir_all(&out).unwrap();

        let mounts = MountRootsGuard::set(&[&mounted]);
        let drive = disc::drives()
            .into_iter()
            .find(|d| d.root == mounted)
            .expect("mounted DVD must be enumerated");

        // 1. Holding the physical drive lock blocks a mounted VIDEO_TS source job until released.
        let reader = queue::reader_lock(&drive);
        let guard = reader.lock().unwrap();

        let mut cfg = base_config(&out);
        cfg.queen = false;
        cfg.eject = false;
        let plan = prepare(
            &json!({
                "action": "start",
                "workers": 1,
                "drives": [{
                    "source": video_ts.display().to_string(),
                    "title": "Locked Folder Job",
                    "feature": 1,
                    "height": 1080,
                    "output_dir": out.display().to_string()
                }]
            }),
            cfg.clone(),
        )
        .unwrap();
        assert_eq!(plan.jobs.len(), 1);
        assert_eq!(plan.jobs[0].job.drive.as_ref(), Some(&drive));

        let scheduler = JobScheduler::new(1).unwrap();
        let (tx, rx) = mpsc::channel();
        plan.jobs
            .into_iter()
            .next()
            .unwrap()
            .job
            .spawn_with_scheduler(tx, cfg.clone(), true, Arc::clone(&scheduler))
            .unwrap();

        // While the physical drive lock is held, the job must not enter Reading or Saved.
        let blocked_until = std::time::Instant::now() + Duration::from_millis(250);
        while std::time::Instant::now() < blocked_until {
            if let Ok(update) = rx.recv_timeout(Duration::from_millis(25)) {
                assert!(
                    !matches!(update.phase.as_str(), "Reading" | "Converting" | "Saved"),
                    "mounted VIDEO_TS job bypassed physical drive lock: {} ({})",
                    update.phase,
                    update.note
                );
            }
        }

        // Release the physical drive lock; the job must now complete and save.
        drop(guard);
        let mut final_job = None;
        let deadline = std::time::Instant::now() + Duration::from_secs(30);
        while std::time::Instant::now() < deadline {
            match rx.recv_timeout(Duration::from_millis(100)) {
                Ok(update) => {
                    let done = !update.active();
                    final_job = Some(update);
                    if done {
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
        let saved = final_job.expect("locked VIDEO_TS job must finish after drive lock releases");
        assert_eq!(saved.phase, "Saved", "unexpected outcome: {}", saved.note);
        assert!(saved.saved.is_file());

        // 2. Removing the disc after planning must fail the mounted VIDEO_TS job with a media-change error.
        let plan_ejected = prepare(
            &json!({
                "action": "start",
                "workers": 1,
                "drives": [{
                    "source": video_ts.display().to_string(),
                    "title": "Ejected Folder Job",
                    "feature": 1,
                    "height": 1080,
                    "output_dir": out.display().to_string()
                }]
            }),
            cfg.clone(),
        )
        .unwrap();
        mounts.clear();
        let (tx2, rx2) = mpsc::channel();
        plan_ejected
            .jobs
            .into_iter()
            .next()
            .unwrap()
            .job
            .spawn_with_scheduler(tx2, cfg, true, scheduler)
            .unwrap();
        let mut ejected_outcome = None;
        let deadline2 = std::time::Instant::now() + Duration::from_secs(10);
        while std::time::Instant::now() < deadline2 {
            match rx2.recv_timeout(Duration::from_millis(100)) {
                Ok(update) => {
                    let done = !update.active();
                    ejected_outcome = Some(update);
                    if done {
                        break;
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
                Err(mpsc::RecvTimeoutError::Timeout) => {}
            }
        }
        let failed =
            ejected_outcome.expect("ejected VIDEO_TS job must report media-change failure");
        assert_eq!(
            failed.phase, "Attention",
            "expected Attention: {}",
            failed.note
        );
        assert!(
            failed.note.contains("Reinsert the original disc"),
            "mounted VIDEO_TS job must detect disc removal: {}",
            failed.note
        );
    }
}
