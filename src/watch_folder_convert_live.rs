//! The engine side of watch-folder auto-convert.
//!
//! This module drives the durable queue built in
//! [`crate::watch_folder_convert`] through the delivery engines: video files
//! through the unified pipeline, audio files through the file converter, and
//! disc images — a VIDEO_TS folder or an ISO image — by extracting the main
//! title and delivering it through the same pipeline. The resource mode in
//! force sets how many jobs run at once; the delivery profile fixes output
//! quality, so a faster mode never changes what a job delivers.

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, OnceLock, Weak},
    thread,
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use crate::delivery_profiles::PlaybackProfile;
use crate::disc::R;
use crate::disc_optical::ifo;
use crate::dvd_nav::Navigator;
use crate::dvd_reader::{self, ExtractOptions};
use crate::memory_budget::ResourceMode;
use crate::unified_pipeline::{Progress, Request};
use crate::watch_folder_convert::{
    now_ms, ConvertJob, ConvertKind, ConvertQueue, ConvertState, WatchScanReport, WatchScanner,
    WatchSettings,
};
mod staging;
use staging::{stage_iso, Scratch};

/// The durable checkpoint file under the data home.
pub const CHECKPOINT_FILE: &str = "watch-folder-convert-queue.json";

/// One sector of an ISO 9660 image, in bytes.
/// How many jobs run at once under each resource mode. The mode changes
/// throughput only — every job delivers at the quality its delivery profile
/// fixes, whichever mode carries it.
fn workers_for_mode(mode: ResourceMode) -> usize {
    match mode {
        ResourceMode::Standard => thread::available_parallelism().map_or(1, usize::from),
        ResourceMode::Performance => thread::available_parallelism().map_or(1, usize::from),
        ResourceMode::Yolo => 0,
    }
}

/// The resource mode in force, read from the live budget configuration.
fn resource_mode() -> ResourceMode {
    crate::memory_budget::shared_config().mode
}

struct SharedQueue {
    queue: ConvertQueue,
    active: HashSet<u64>,
    reserved: usize,
}

static QUEUES: OnceLock<Mutex<HashMap<PathBuf, Weak<Mutex<SharedQueue>>>>> = OnceLock::new();

fn lock_queue(queue: &Mutex<SharedQueue>) -> std::sync::MutexGuard<'_, SharedQueue> {
    queue
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The queue checkpoint path: the `queue` field when one is given, else the
/// durable file under the data home.
fn queue_path(input: &Value) -> PathBuf {
    input
        .get("queue")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| crate::queue::home().join(CHECKPOINT_FILE))
}

fn canonical_queue_path(path: &Path) -> R<PathBuf> {
    if path
        .components()
        .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err(format!("queue path traverses a parent: {}", path.display()));
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| e.to_string())?
            .join(path)
    };
    let mut cursor = PathBuf::new();
    for part in absolute.components() {
        cursor.push(part);
        if fs::symlink_metadata(&cursor).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return Err(format!(
                "queue path contains a symlink: {}",
                cursor.display()
            ));
        }
    }
    let mut ancestor = absolute.as_path();
    let mut tail = Vec::new();
    while !ancestor.exists() {
        let name = ancestor
            .file_name()
            .ok_or_else(|| format!("invalid queue path {}", path.display()))?;
        tail.push(name.to_os_string());
        ancestor = ancestor
            .parent()
            .ok_or_else(|| format!("invalid queue path {}", path.display()))?;
    }
    let mut canonical =
        fs::canonicalize(ancestor).map_err(|e| format!("{}: {e}", ancestor.display()))?;
    for name in tail.iter().rev() {
        canonical.push(name);
    }
    Ok(canonical)
}

/// The request with the saved `disc.watch_folder` folded in when the request
/// itself carries no watch folder.
fn merged_input(input: &Value) -> R<Value> {
    let has_folders = match input.get("folders") {
        Some(Value::Array(items)) => !items.is_empty(),
        Some(Value::String(text)) => !text.trim().is_empty(),
        _ => false,
    };
    if has_folders {
        return Ok(input.clone());
    }
    let saved = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|registry| registry.get_text("disc.watch_folder").ok())
        .unwrap_or_default();
    if saved.trim().is_empty() {
        return Err(
            "watch_folder_auto_convert needs \"folders\" or a saved disc.watch_folder".into(),
        );
    }
    let mut merged = input.clone();
    merged["folders"] = json!(saved);
    Ok(merged)
}

/// Everything one operation run works from: the resolved settings, the
/// durable queue and the resource mode in force.
struct Live {
    scanner: WatchScanner,
    queue: Arc<Mutex<SharedQueue>>,
    mode: ResourceMode,
}

fn live(input: &Value) -> R<Live> {
    let mut merged = merged_input(input)?;
    // A blank output_dir follows the data folder, the same home the durable
    // queue checkpoint uses; the setting's own label promises that.
    let has_output = merged
        .get("output_dir")
        .and_then(Value::as_str)
        .is_some_and(|text| !text.trim().is_empty());
    if !has_output {
        let home = crate::queue::home().join("watch-folder-convert");
        merged["output_dir"] = json!(home.display().to_string());
    }
    let settings = WatchSettings::resolve(&merged)?;
    // The delivery profile is validated against the built-in catalog here,
    // before any job is queued, so a bad id fails this call rather than the
    // first conversion.
    PlaybackProfile::from_id(settings.delivery_profile.trim())
        .ok_or_else(|| format!("Unknown delivery profile \"{}\"", settings.delivery_profile))?;
    let queue = shared_queue(&queue_path(input), settings.max_attempts)?;
    Ok(Live {
        scanner: WatchScanner::new(settings),
        queue,
        mode: resource_mode(),
    })
}

fn shared_queue(requested: &Path, max_attempts: u32) -> R<Arc<Mutex<SharedQueue>>> {
    let path = canonical_queue_path(requested)?;
    let registry = QUEUES.get_or_init(|| Mutex::new(HashMap::new()));
    let mut registry = registry.lock().unwrap_or_else(|e| e.into_inner());
    registry.retain(|_, queue| queue.strong_count() > 0);
    let queue = if let Some(queue) = registry.get(&path).and_then(Weak::upgrade) {
        queue
    } else {
        let queue = Arc::new(Mutex::new(SharedQueue {
            queue: ConvertQueue::open(path.clone(), max_attempts)?,
            active: HashSet::new(),
            reserved: 0,
        }));
        registry.insert(path, Arc::downgrade(&queue));
        queue
    };
    Ok(queue)
}

/// The operation entry: the CLI, the `--serve` RPC surface and the
/// operations panel all arrive here.
pub fn operation(input: &Value) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("status");
    match action {
        "status" => status(input),
        "list" => list(input),
        "scan" => scan(input),
        "run" => run(input),
        "watch" => watch(input),
        "cancel" => cancel(input),
        "retry" => retry(input),
        other => Err(format!(
            "Unknown watch-folder auto-convert action \"{other}\"; use status, list, scan, run, watch, cancel or retry"
        )),
    }
}

fn scan_report_json(report: &WatchScanReport) -> Value {
    let paths = |items: &Vec<PathBuf>| -> Vec<Value> {
        items
            .iter()
            .map(|path| json!(path.display().to_string()))
            .collect()
    };
    json!({
        "summary": report.summary(),
        "seen": report.seen,
        "finished": report.finished,
        "enqueued": report.enqueued,
        "duplicates": paths(&report.duplicates),
        "renamed": report.renamed.iter()
            .map(|(id, path)| json!({"id": id, "path": path.display().to_string()}))
            .collect::<Vec<_>>(),
        "partial": paths(&report.partial),
        "unsupported": paths(&report.unsupported),
        "settling": paths(&report.settling),
        "unreadable": report.unreadable.iter()
            .map(|(path, error)| json!({"path": path.display().to_string(), "error": error}))
            .collect::<Vec<_>>(),
    })
}

fn scan_into(live: &Live) -> R<WatchScanReport> {
    let mut guard = lock_queue(&live.queue);
    let report = live.scanner.scan(&mut guard.queue)?;
    guard.queue.checkpoint()?;
    Ok(report)
}

/// Scan the watched folders and queue what is finished.
fn scan(input: &Value) -> R<Value> {
    let live = live(input)?;
    let report = scan_into(&live)?;
    let guard = lock_queue(&live.queue);
    Ok(json!({
        "scan": scan_report_json(&report),
        "counts": guard.queue.counts(),
    }))
}

/// Report the durable queue's state.
fn status(input: &Value) -> R<Value> {
    let live = live(input)?;
    let guard = lock_queue(&live.queue);
    Ok(json!({
        "queue": guard.queue.path().display().to_string(),
        "counts": guard.queue.counts(),
        "max_attempts": live.scanner.settings().max_attempts,
        "max_depth": live.scanner.settings().max_depth,
        "resource_mode": live.mode.label(),
        "workers": if live.scanner.settings().workers == 0 { workers_for_mode(live.mode) } else { live.scanner.settings().workers },
        "delivery_profile": live.scanner.settings().delivery_profile,
        "folders": live.scanner.settings().folders.iter()
            .map(|folder| json!(folder.display().to_string()))
            .collect::<Vec<_>>(),
        "output_dir": live.scanner.settings().output_dir.display().to_string(),
    }))
}

/// List every job the queue holds.
fn list(input: &Value) -> R<Value> {
    let live = live(input)?;
    let guard = lock_queue(&live.queue);
    let jobs: Vec<Value> = guard
        .queue
        .jobs()
        .map(|job| {
            let mut value = serde_json::to_value(job).unwrap_or(Value::Null);
            if let Value::Object(map) = &mut value {
                map.insert("summary".into(), json!(job.summary()));
            }
            value
        })
        .collect();
    Ok(json!({
        "jobs": jobs,
        "counts": guard.queue.counts(),
    }))
}

/// Scan, then convert every job the queue can run, until none is left.
fn run(input: &Value) -> R<Value> {
    let live = live(input)?;
    let report = scan_into(&live)?;
    let jobs = drain(&live)?;
    let guard = lock_queue(&live.queue);
    Ok(json!({
        "scan": scan_report_json(&report),
        "jobs": jobs,
        "counts": guard.queue.counts(),
    }))
}

/// Watch the folders in a loop: scan, convert, settle, repeat. With
/// `duration_ms` the loop stops once that long has passed; without it the
/// watch runs until the process is interrupted.
fn watch(input: &Value) -> R<Value> {
    let live = live(input)?;
    let duration_ms = input.get("duration_ms").and_then(Value::as_u64);
    let poll_ms = live.scanner.settings().settle_ms.clamp(250, 30_000);
    let started = Instant::now();
    let mut scans: Vec<Value> = Vec::new();
    let mut jobs: Vec<Value> = Vec::new();
    loop {
        let report = scan_into(&live)?;
        scans.push(json!({
            "summary": report.summary(),
            "enqueued": report.enqueued.len(),
            "duplicates": report.duplicates.len(),
            "renamed": report.renamed.len(),
        }));
        jobs.extend(drain(&live)?);
        if duration_ms.is_some_and(|limit| started.elapsed().as_millis() as u64 >= limit) {
            break;
        }
        thread::sleep(Duration::from_millis(poll_ms));
    }
    let guard = lock_queue(&live.queue);
    Ok(json!({
        "scans": scans,
        "jobs": jobs,
        "counts": guard.queue.counts(),
    }))
}

/// Cancel one job by `id`, or every queued and running job when no id is
/// given.
fn cancel(input: &Value) -> R<Value> {
    let live = live(input)?;
    let id = input.get("id").and_then(Value::as_u64);
    let mut cancelled: Vec<u64> = Vec::new();
    {
        let mut guard = lock_queue(&live.queue);
        let targets: Vec<u64> = match id {
            Some(id) => vec![id],
            None => guard
                .queue
                .jobs()
                .filter(|job| {
                    job.state == ConvertState::Queued || job.state == ConvertState::Running
                })
                .map(|job| job.id)
                .collect(),
        };
        for target in targets {
            if guard.queue.cancel(target) {
                cancelled.push(target);
            }
        }
        guard.queue.checkpoint()?;
        let counts = guard.queue.counts();
        drop(guard);
        Ok(json!({ "cancelled": cancelled, "counts": counts }))
    }
}

/// Return one failed or cancelled job by `id`, or every failed and cancelled
/// job when no id is given, to the queue for a fresh attempt.
fn retry(input: &Value) -> R<Value> {
    let live = live(input)?;
    let id = input.get("id").and_then(Value::as_u64);
    let mut retried: Vec<u64> = Vec::new();
    {
        let mut guard = lock_queue(&live.queue);
        let targets: Vec<u64> = match id {
            Some(id) => vec![id],
            None => guard
                .queue
                .jobs()
                .filter(|job| {
                    job.state == ConvertState::Failed || job.state == ConvertState::Cancelled
                })
                .map(|job| job.id)
                .collect(),
        };
        for target in targets {
            if !guard.active.contains(&target) && guard.queue.retry(target) {
                retried.push(target);
            }
        }
        guard.queue.checkpoint()?;
        let counts = guard.queue.counts();
        drop(guard);
        Ok(json!({ "retried": retried, "counts": counts }))
    }
}

/// Convert every job the queue can run, with one worker per slot the
/// resource mode allows. Returns one row per job handled.
fn drain(live: &Live) -> R<Vec<Value>> {
    let limit = if live.scanner.settings().workers == 0 {
        workers_for_mode(live.mode)
    } else {
        live.scanner.settings().workers
    };
    let workers = {
        let mut guard = lock_queue(&live.queue);
        let due = guard
            .queue
            .jobs()
            .filter(|job| {
                job.state == ConvertState::Queued
                    && job.retry_after_ms.is_none_or(|ready| ready <= now_ms())
            })
            .count();
        let workers = if limit == 0 {
            due.saturating_sub(guard.reserved)
        } else {
            due.saturating_sub(guard.active.len() + guard.reserved)
                .min(limit.saturating_sub(guard.active.len() + guard.reserved))
        };
        guard.reserved += workers;
        workers
    };
    let results = Mutex::new(Vec::new());
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            handles.push(scope.spawn(|| -> R<()> {
                {
                    let mut guard = lock_queue(&live.queue);
                    guard.reserved -= 1;
                }
                loop {
                    let job = {
                        let mut guard = lock_queue(&live.queue);
                        if limit != 0 && guard.active.len() + guard.reserved >= limit {
                            return Ok(());
                        }
                        let Some(job) = guard.queue.dispatch(1, now_ms()).into_iter().next() else {
                            return Ok(());
                        };
                        guard.active.insert(job.id);
                        if let Err(error) = guard.queue.checkpoint() {
                            guard.active.remove(&job.id);
                            guard.queue.cancel(job.id);
                            guard.queue.retry(job.id);
                            return Err(error);
                        }
                        job
                    };
                    let outcome = convert_one(live, &job);
                    let mut guard = lock_queue(&live.queue);
                    // A cancel that landed while the engine worked wins over
                    // the completion or failure the engine reported.
                    let still_running = guard.queue.get(job.id).map(|current| {
                        current.state == ConvertState::Running && current.attempts == job.attempts
                    }) == Some(true);
                    let mut row = serde_json::Map::new();
                    row.insert("id".into(), json!(job.id));
                    row.insert("source".into(), json!(job.source.display().to_string()));
                    row.insert("kind".into(), json!(job.kind.label()));
                    match outcome {
                        Ok((mut detail, scratch)) => {
                            if still_running {
                                let publish =
                                    publish_output(live, &job, scratch.path(), &mut guard.queue);
                                match publish {
                                    Ok((published, moved, move_error)) => {
                                        guard.queue.complete(
                                            job.id,
                                            published.clone(),
                                            moved.clone(),
                                            now_ms(),
                                        );
                                        guard.queue.checkpoint()?;
                                        row.insert("state".into(), json!("completed"));
                                        if let Value::Object(ref mut fields) = detail {
                                            fields.insert(
                                                "output".into(),
                                                json!(published.display().to_string()),
                                            );
                                            fields.insert(
                                                "moved_original".into(),
                                                moved
                                                    .map(|p| json!(p.display().to_string()))
                                                    .unwrap_or(Value::Null),
                                            );
                                            if let Some(error) = move_error {
                                                fields.insert("move_error".into(), json!(error));
                                            }
                                        }
                                        if let Value::Object(fields) = detail {
                                            for (key, value) in fields {
                                                row.insert(key, value);
                                            }
                                        }
                                    }
                                    Err(error) => {
                                        let will_retry = guard.queue.fail_with_limit(
                                            job.id,
                                            error.clone(),
                                            now_ms(),
                                            live.scanner.settings().max_attempts,
                                        );
                                        guard.queue.checkpoint()?;
                                        row.insert(
                                            "state".into(),
                                            json!(if will_retry { "queued" } else { "failed" }),
                                        );
                                        row.insert("error".into(), json!(error));
                                    }
                                }
                            } else {
                                row.insert("state".into(), json!("cancelled"));
                            }
                        }
                        Err(error) => {
                            if still_running {
                                let will_retry = guard.queue.fail_with_limit(
                                    job.id,
                                    error.clone(),
                                    now_ms(),
                                    live.scanner.settings().max_attempts,
                                );
                                guard.queue.checkpoint()?;
                                row.insert(
                                    "state".into(),
                                    json!(if will_retry { "queued" } else { "failed" }),
                                );
                            } else {
                                row.insert("state".into(), json!("cancelled"));
                            }
                            row.insert("error".into(), json!(error));
                        }
                    }
                    guard.active.remove(&job.id);
                    let mut results = results
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    results.push(Value::Object(row));
                }
            }));
        }
        let mut first_error: Option<String> = None;
        for handle in handles {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    if first_error.is_none() {
                        first_error = Some(error);
                    }
                }
                Err(_) => {
                    if first_error.is_none() {
                        first_error = Some("a watch-folder convert worker panicked".into());
                    }
                }
            }
        }
        if let Some(error) = first_error {
            return Err(error);
        }
        let rows = results
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Ok(rows.iter().cloned().collect())
    })
}

/// Convert one job through the engine its kind names, then move the
/// original aside when the settings ask for it.
fn convert_one(live: &Live, job: &ConvertJob) -> R<(Value, Scratch)> {
    let output = job.output.clone();
    if fs::symlink_metadata(&job.source).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(format!("source is a symlink: {}", job.source.display()));
    }
    if output
        .components()
        .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err(format!(
            "output path traverses a parent: {}",
            output.display()
        ));
    }
    if let Some(parent) = output.parent().filter(|path| !path.as_os_str().is_empty()) {
        for ancestor in parent.ancestors() {
            if fs::symlink_metadata(ancestor).is_ok_and(|meta| meta.file_type().is_symlink()) {
                return Err(format!(
                    "output parent is a symlink: {}",
                    ancestor.display()
                ));
            }
        }
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
    }
    let scratch = Scratch::new(output.parent().ok_or("output has no parent")?)?;
    let staged = scratch
        .path()
        .join(output.file_name().ok_or("output has no filename")?);
    let detail = match job.kind {
        ConvertKind::Video => convert_video(job, &staged, live.mode)?,
        ConvertKind::Audio => convert_audio(job, &staged)?,
        ConvertKind::DiscImage => convert_disc_image(job, &staged, live.mode)?,
    };
    Ok((detail, scratch))
}

fn publish_output(
    live: &Live,
    job: &ConvertJob,
    scratch: &Path,
    queue: &mut ConvertQueue,
) -> R<(PathBuf, Option<PathBuf>, Option<String>)> {
    let staged = scratch.join(job.output.file_name().ok_or("output has no filename")?);
    let mut output = job.output.clone();
    // Reject traversal and existing symlinks in the output route. Hard linking
    // publishes atomically and refuses to replace an existing destination.
    if output
        .components()
        .any(|part| matches!(part, std::path::Component::ParentDir))
    {
        return Err(format!(
            "output path traverses a parent: {}",
            output.display()
        ));
    }
    let parent = output.parent().ok_or("output has no parent")?;
    let mut cursor = PathBuf::new();
    for part in parent.components() {
        cursor.push(part);
        if fs::symlink_metadata(&cursor).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return Err(format!("output parent is a symlink: {}", cursor.display()));
        }
    }
    for _ in 0..10000 {
        match fs::hard_link(&staged, &output) {
            Ok(()) => {
                let (moved, move_error) = if live.scanner.settings().move_originals {
                    match live.scanner.move_original(job) {
                        Ok(path) => (Some(path), None),
                        Err(error) => (None, Some(error)),
                    }
                } else {
                    (None, None)
                };
                return Ok((output, moved, move_error));
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                output = queue.claim_output_path(parent, &job.source, job.kind);
            }
            Err(error) => return Err(format!("publish {}: {error}", output.display())),
        }
    }
    Err("too many output name collisions".into())
}

fn delivery_profile(job: &ConvertJob) -> R<PlaybackProfile> {
    PlaybackProfile::from_id(&job.profile)
        .ok_or_else(|| format!("Unknown delivery profile \"{}\"", job.profile))
}

/// Convert a video file to the delivery profile's MP4 through the unified
/// pipeline.
fn convert_video(job: &ConvertJob, output: &Path, mode: ResourceMode) -> R<Value> {
    let profile = delivery_profile(job)?;
    let mut request = Request::new(&job.source, output, profile);
    request.resources = mode;
    let report = crate::unified_pipeline::run(&request, &mut |_progress: &Progress| {})?;
    Ok(json!({
        "output": output.display().to_string(),
        "pictures": report.pictures,
        "video_bytes": report.video_bytes,
        "audio_bytes": report.audio_bytes,
        "engine": report.engine,
        "encoder": report.encoder,
    }))
}

/// Convert a sound file to the delivery profile's AAC container through the
/// file converter.
fn convert_audio(job: &ConvertJob, output: &Path) -> R<Value> {
    let profile = delivery_profile(job)?;
    let delivered = crate::file_convert::convert_profile_audio(&job.source, output, profile)?;
    // The converter's own return is a one-line receipt, not the path; the
    // job's output path is the delivery the row must carry.
    Ok(json!({
        "output": output.display().to_string(),
        "delivery": delivered,
    }))
}

/// Play a disc image out to the delivery profile's MP4: the main title is
/// extracted to a program stream and delivered through the unified pipeline.
/// An ISO image is staged into a VIDEO_TS tree first; a VIDEO_TS folder is
/// played in place.
fn convert_disc_image(job: &ConvertJob, output: &Path, mode: ResourceMode) -> R<Value> {
    let profile = delivery_profile(job)?;
    let scratch = Scratch::new(output.parent().ok_or("output has no parent")?)?;
    let result = (|| -> R<Value> {
        let root = if job.source.is_file() {
            stage_iso(&job.source, &scratch.path().join("disc"))?
        } else {
            job.source.clone()
        };
        let (title_number, title_set, pgc_number) = select_main_title(&root)?;
        let video_ts = if root.join("VIDEO_TS").is_dir() {
            root.join("VIDEO_TS")
        } else {
            root.clone()
        };
        let ifo_path = video_ts.join(format!("VTS_{title_set:02}_0.IFO"));
        let ifo = fs::read(&ifo_path).map_err(|e| format!("read {}: {e}", ifo_path.display()))?;
        let pgc = dvd_reader::parse_vts_pgc(&ifo, title_set, pgc_number)?;
        let feature = scratch.path().join("feature.mpg");
        let stats = dvd_reader::extract_vts_title(
            &root,
            title_set,
            &pgc,
            &feature,
            &ExtractOptions::default(),
            &mut |_done: u64, _total: u64| -> R<()> { Ok(()) },
        )?;
        let mut request = Request::new(&feature, output, profile);
        request.resources = mode;
        let report = crate::unified_pipeline::run(&request, &mut |_progress: &Progress| {})?;
        Ok(json!({
            "output": output.display().to_string(),
            "title": title_number,
            "title_cells": stats.cells_read.len(),
            "title_bytes": stats.bytes_written,
            "pictures": report.pictures,
            "video_bytes": report.video_bytes,
            "audio_bytes": report.audio_bytes,
            "engine": report.engine,
            "encoder": report.encoder,
        }))
    })();
    result
}

/// The main title of a disc: the title whose cells run longest. Returns its
/// title number, its VTS number and the PGC number to extract.
fn select_main_title(root: &Path) -> R<(u8, u8, usize)> {
    let summary = ifo::read_dvd_structure(root)?;
    if summary.titles.is_empty() {
        return Err(format!("{} carries no title", root.display()));
    }
    let mut navigator = Navigator::open(root)?;
    let mut best: Option<(u64, u8, u8, usize)> = None;
    for item in &summary.titles {
        let Ok(title_number) = u8::try_from(item.title_number) else {
            continue;
        };
        if navigator.start_title(title_number).is_err() {
            continue;
        }
        let Some(title) = navigator.current_title() else {
            continue;
        };
        let duration: u64 = title.cells.iter().map(|cell| cell.duration_ms).sum();
        let longer = best.map_or(true, |(best_duration, _, _, _)| duration > best_duration);
        if longer {
            best = Some((
                duration,
                title_number,
                title.title_set,
                usize::from(item.vts_title_number),
            ));
        }
    }
    best.map(|(_, title_number, title_set, pgc)| (title_number, title_set, pgc))
        .ok_or_else(|| format!("{} carries no selectable title", root.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::{
        atomic::{AtomicU64, Ordering},
        Barrier,
    };

    static NEXT: AtomicU64 = AtomicU64::new(0);

    fn queue_file() -> PathBuf {
        std::env::temp_dir()
            .join(format!(
                "watch-queue-test-{}-{}",
                std::process::id(),
                NEXT.fetch_add(1, Ordering::Relaxed)
            ))
            .join("queue.json")
    }

    #[test]
    fn overlapping_requests_share_queue_and_cancelled_attempt_cannot_retry_early() {
        let path = queue_file();
        let parent = path.parent().unwrap();
        fs::create_dir_all(parent).unwrap();
        let gate = Arc::new(Barrier::new(3));
        thread::scope(|scope| {
            let handles: Vec<_> = (0..2)
                .map(|_| {
                    let gate = Arc::clone(&gate);
                    let path = path.clone();
                    scope.spawn(move || {
                        let shared = shared_queue(&path, 0).unwrap();
                        gate.wait();
                        let mut state = lock_queue(&shared);
                        let id = state.queue.add_job(
                            PathBuf::from("source"),
                            PathBuf::from("output"),
                            ConvertKind::Video,
                            "standard".into(),
                            "key".into(),
                            1,
                        );
                        state.queue.checkpoint().unwrap();
                        id
                    })
                })
                .collect();
            gate.wait();
            let ids: Vec<_> = handles.into_iter().map(|h| h.join().unwrap()).collect();
            assert_ne!(ids[0], ids[1]);
            let shared = shared_queue(&path, 0).unwrap();
            let mut state = lock_queue(&shared);
            let job = state.queue.dispatch(1, 2).remove(0);
            state.active.insert(job.id);
            assert!(state.queue.cancel(job.id));
            assert!(state.active.contains(&job.id));
            assert_eq!(
                state.queue.get(job.id).unwrap().state,
                ConvertState::Cancelled
            );
            assert_ne!(
                state.queue.get(job.id).unwrap().state,
                ConvertState::Running
            );
            state.active.remove(&job.id);
            assert!(state.queue.retry(job.id));
        });
    }

    #[test]
    fn queue_path_rejects_parent_and_symlink() {
        assert!(canonical_queue_path(Path::new("../queue.json")).is_err());
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let dir = queue_file();
            fs::create_dir_all(&dir).unwrap();
            let link = dir.join("link");
            symlink(&dir, &link).unwrap();
            assert!(canonical_queue_path(&link.join("queue.json")).is_err());
        }
    }
}
