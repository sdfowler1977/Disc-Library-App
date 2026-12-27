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
    fs,
    io::{Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::Mutex,
    thread,
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use crate::delivery_profiles::{select_audio, PlaybackProfile};
use crate::disc::R;
use crate::disc_optical::ifo;
use crate::dvd_nav::Navigator;
use crate::dvd_reader::{self, ExtractOptions};
use crate::memory_budget::ResourceMode;
use crate::unified_pipeline::{Progress, Request};
use crate::watch_folder_convert::{
    count_setting, now_ms, ConvertJob, ConvertKind, ConvertQueue, ConvertState, WatchScanReport,
    WatchScanner, WatchSettings, DEFAULT_MAX_ATTEMPTS,
};

/// The durable checkpoint file under the data home.
pub const CHECKPOINT_FILE: &str = "watch-folder-convert-queue.json";

/// One sector of an ISO 9660 image, in bytes.
const ISO_SECTOR_BYTES: u64 = 2048;

/// Each request opens a distinct handle to the same stable sidecar, never
/// the checkpoint inode that atomic replacement changes. The OS releases
/// these locks on exit, including after an interrupted conversion.
struct QueueStore {
    path: PathBuf,
    attempts: u32,
}

impl QueueStore {
    fn handle(&self, suffix: &str) -> R<fs::File> {
        if let Some(parent) = self.path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let path = self.path.with_added_extension(suffix);
        fs::OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(&path)
            .map_err(|e| format!("open {}: {e}", path.display()))
    }

    fn lock(&self, suffix: &str) -> R<fs::File> {
        let handle = self.handle(suffix)?;
        handle
            .lock()
            .map_err(|e| format!("lock {}: {e}", self.path.display()))?;
        Ok(handle)
    }

    /// Snapshot and mutation are serialized across threads AND processes.
    /// Only reclaim interrupted work if no pool is holding the runner lock.
    /// Never wait on that lock while owning the checkpoint lock.
    fn transaction(&self) -> R<(fs::File, ConvertQueue)> {
        let lock = self.lock("lock")?;
        let runner = self.handle("runner")?;
        let queue = match runner.try_lock() {
            Ok(()) => ConvertQueue::open(self.path.clone(), self.attempts)?,
            Err(fs::TryLockError::WouldBlock) => {
                ConvertQueue::load(self.path.clone(), self.attempts)?
            }
            Err(fs::TryLockError::Error(e)) => return Err(format!("check queue runner: {e}")),
        };
        Ok((lock, queue))
    }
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
    queue: QueueStore,
    workers: usize,
    poll_ms: u64,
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
    let attempts = count_setting(&merged, "max_attempts", DEFAULT_MAX_ATTEMPTS)?;
    if attempts == 0 {
        return Err("max_attempts must be positive".into());
    }
    let limits = crate::memory_budget::shared_system_policy().runtime_limits();
    let requested = count_setting(&merged, "workers", 0)? as usize;
    let workers = if requested == 0 {
        limits.parallel_encodes
    } else {
        requested
    };
    let poll_ms = u64::from(count_setting(&merged, "poll_ms", 0)?);
    let poll_ms = if poll_ms == 0 {
        if settings.settle_ms == 0 {
            250
        } else {
            settings.settle_ms
        }
    } else {
        poll_ms
    };
    Ok(Live {
        scanner: WatchScanner::new(settings),
        queue: QueueStore {
            path: queue_path(input),
            attempts,
        },
        workers: workers.clamp(1, limits.cpu_cores),
        poll_ms,
        mode: limits.mode,
    })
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
    let scan = live.scanner.prepare_scan()?;
    let (_lock, mut guard) = live.queue.transaction()?;
    let report = live.scanner.enqueue(&mut guard, scan);
    guard.checkpoint()?;
    Ok(report)
}

/// Scan the watched folders and queue what is finished.
fn scan(input: &Value) -> R<Value> {
    let live = live(input)?;
    let report = scan_into(&live)?;
    let (_lock, guard) = live.queue.transaction()?;
    Ok(json!({
        "scan": scan_report_json(&report),
        "counts": guard.counts(),
    }))
}

/// Report the durable queue's state.
fn status(input: &Value) -> R<Value> {
    let live = live(input)?;
    let (_lock, guard) = live.queue.transaction()?;
    Ok(json!({
        "queue": guard.path().display().to_string(),
        "counts": guard.counts(),
        "max_attempts": guard.max_attempts(),
        "resource_mode": live.mode.label(),
        "workers": live.workers,
        "scan_depth": live.scanner.settings().scan_depth,
        "poll_ms": live.poll_ms,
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
    let (_lock, guard) = live.queue.transaction()?;
    let jobs: Vec<Value> = guard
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
        "counts": guard.counts(),
    }))
}

/// Scan, then convert every job the queue can run, until none is left.
fn run(input: &Value) -> R<Value> {
    let live = live(input)?;
    let report = scan_into(&live)?;
    let jobs = drain(&live)?;
    let (_lock, guard) = live.queue.transaction()?;
    Ok(json!({
        "scan": scan_report_json(&report),
        "jobs": jobs,
        "counts": guard.counts(),
    }))
}

/// Watch the folders in a loop: scan, convert, settle, repeat. With
/// `duration_ms` the loop stops once that long has passed; without it the
/// watch runs until the process is interrupted.
fn watch(input: &Value) -> R<Value> {
    let live = live(input)?;
    let duration_ms = input.get("duration_ms").and_then(Value::as_u64);
    let poll_ms = live.poll_ms;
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
    let (_lock, guard) = live.queue.transaction()?;
    Ok(json!({
        "scans": scans,
        "jobs": jobs,
        "counts": guard.counts(),
    }))
}

/// Cancel one job by `id`, or every queued and running job when no id is
/// given.
fn cancel(input: &Value) -> R<Value> {
    let live = live(input)?;
    let id = input.get("id").and_then(Value::as_u64);
    let mut cancelled: Vec<u64> = Vec::new();
    {
        let (_lock, mut guard) = live.queue.transaction()?;
        let targets: Vec<u64> = match id {
            Some(id) => vec![id],
            None => guard
                .jobs()
                .filter(|job| {
                    job.state == ConvertState::Queued || job.state == ConvertState::Running
                })
                .map(|job| job.id)
                .collect(),
        };
        for target in targets {
            if guard.cancel(target) {
                cancelled.push(target);
            }
        }
        guard.checkpoint()?;
        let counts = guard.counts();
        drop(guard);
        Ok(json!({ "cancelled": cancelled, "counts": counts }))
    }
}

/// Return one failed or cancelled job by `id`, or every failed and cancelled
/// job when no id is given, to the queue for a fresh attempt.
fn retry(input: &Value) -> R<Value> {
    let live = live(input)?;
    let id = input.get("id").and_then(Value::as_u64);
    // Do not let a retry of a cancelled job race its previous worker.
    let _runner = live.queue.lock("runner")?;
    let mut retried: Vec<u64> = Vec::new();
    {
        let (_lock, mut guard) = live.queue.transaction()?;
        let targets: Vec<u64> = match id {
            Some(id) => vec![id],
            None => guard
                .jobs()
                .filter(|job| {
                    job.state == ConvertState::Failed || job.state == ConvertState::Cancelled
                })
                .map(|job| job.id)
                .collect(),
        };
        for target in targets {
            if guard.retry(target) {
                retried.push(target);
            }
        }
        guard.checkpoint()?;
        let counts = guard.counts();
        drop(guard);
        Ok(json!({ "retried": retried, "counts": counts }))
    }
}

/// Convert every job the queue can run, with one worker per slot the
/// resource mode allows. Returns one row per job handled.
fn drain(live: &Live) -> R<Vec<Value>> {
    // One pool owns dispatch for this queue. Other requests can still
    // inspect, enqueue and cancel while encoding is in progress.
    let _runner = live.queue.lock("runner")?;
    let workers = {
        let _lock = live.queue.lock("lock")?;
        let queue = ConvertQueue::open(live.queue.path.clone(), live.queue.attempts)?;
        let workers = live.workers.min(queue.counts()["queued"]);
        queue.checkpoint()?;
        workers
    };
    let results = Mutex::new(Vec::new());
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            handles.push(scope.spawn(|| -> R<()> {
                loop {
                    let job = {
                        let (_lock, mut guard) = live.queue.transaction()?;
                        let Some(job) = guard.dispatch(1, now_ms()).into_iter().next() else {
                            return Ok(());
                        };
                        guard.checkpoint()?;
                        job
                    };
                    let outcome = convert_one(live, &job);
                    let (_lock, mut guard) = live.queue.transaction()?;
                    // A cancel that landed while the engine worked wins over
                    // the completion or failure the engine reported.
                    let still_running = guard
                        .get(job.id)
                        .map(|job| job.state == ConvertState::Running)
                        == Some(true);
                    let mut row = json!({
                        "id": job.id, "source": job.source, "kind": job.kind.label()
                    });
                    if !still_running {
                        row["state"] = json!("cancelled");
                    } else {
                        // Publication and original relocation share the same
                        // critical section as the final cancellation check.
                        match outcome.and_then(|stage| stage.publish(live, &job)) {
                            Ok(detail) => {
                                let moved = detail["moved_original"].as_str().map(PathBuf::from);
                                guard.complete(job.id, job.output.clone(), moved, now_ms());
                                row["state"] = json!("completed");
                                if let Value::Object(fields) = detail {
                                    for (key, value) in fields {
                                        row[key] = value;
                                    }
                                }
                            }
                            Err(error) => {
                                let will_retry = guard.fail(job.id, error.clone(), now_ms());
                                row["state"] = json!(if will_retry { "queued" } else { "failed" });
                                row["error"] = json!(error);
                            }
                        }
                        guard.checkpoint()?;
                    }
                    drop(_lock);
                    let mut results = results
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    results.push(row);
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
        let mut rows = results
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        rows.sort_by_key(|row| row["id"].as_u64());
        Ok(std::mem::take(&mut *rows))
    })
}

/// A conversion never writes into a user's existing directory tree as
/// scratch. Even two processes with the same job number get distinct roots.
struct WorkDirectory {
    path: PathBuf,
    #[cfg(unix)]
    directory: fs::File,
}

impl WorkDirectory {
    fn create(parent: &Path) -> R<Self> {
        fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        let mut random = [0u8; 16];
        getrandom::fill(&mut random).map_err(|e| format!("watch scratch name: {e}"))?;
        let nonce = u128::from_ne_bytes(random);
        let path = parent.join(format!(".watch-scratch-{nonce:032x}"));
        let mut builder = fs::DirBuilder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::DirBuilderExt;
            builder.mode(0o700);
        }
        builder
            .create(&path)
            .map_err(|e| format!("create {}: {e}", path.display()))?;
        #[cfg(unix)]
        let directory = fs::File::open(&path).map_err(|e| e.to_string())?;
        Ok(Self {
            path,
            #[cfg(unix)]
            directory,
        })
    }
}

impl Drop for WorkDirectory {
    fn drop(&mut self) {
        let Ok(current) = fs::symlink_metadata(&self.path) else {
            return;
        };
        if !current.is_dir() {
            return;
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let Ok(owned) = self.directory.metadata() else {
                return;
            };
            if (owned.dev(), owned.ino()) != (current.dev(), current.ino()) {
                return;
            }
        }
        let _ = fs::remove_dir_all(&self.path);
    }
}

struct StagedDelivery {
    work: WorkDirectory,
    detail: Value,
}

fn convert_one(live: &Live, job: &ConvertJob) -> R<StagedDelivery> {
    if crate::watch_folder_convert::fingerprint_path(&job.source)? != job.content_key {
        return Err("Source changed since scan".into());
    }
    let parent = job.output.parent().ok_or("output has no parent")?;
    let work = WorkDirectory::create(parent)?;
    let output = work
        .path
        .join(job.output.file_name().ok_or("missing output filename")?);
    let detail = match job.kind {
        ConvertKind::Video => convert_video(job, &output, live.mode)?,
        ConvertKind::Audio => convert_audio(job, &output)?,
        ConvertKind::DiscImage => convert_disc_image(job, &output, live.mode)?,
    };
    Ok(StagedDelivery { work, detail })
}

impl StagedDelivery {
    fn publish(self, live: &Live, job: &ConvertJob) -> R<Value> {
        let mut detail = self.detail;
        let staged = self
            .work
            .path
            .join(job.output.file_name().ok_or("missing output filename")?);
        crate::queue::publish(&staged, &job.output)?;
        detail["output"] = json!(job.output);
        let (moved_original, move_error) = if live.scanner.settings().move_originals {
            match live.scanner.move_original(job) {
                Ok(path) => (Some(path), None),
                Err(error) => (None, Some(error)),
            }
        } else {
            (None, None)
        };
        let fields = detail
            .as_object_mut()
            .ok_or("the conversion engine returned no receipt")?;
        fields.insert(
            "moved_original".into(),
            moved_original
                .as_ref()
                .map(|path| json!(path.display().to_string()))
                .unwrap_or(Value::Null),
        );
        if let Some(error) = move_error {
            fields.insert("move_error".into(), json!(error));
        }
        Ok(detail)
    }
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
    let source_channels = crate::file_convert::source_audio_channels(&job.source, None)?;
    let layout = select_audio(profile, u32::from(source_channels));
    let mut request =
        crate::file_convert::ConvertRequest::new(job.source.clone(), output.to_path_buf());
    request.audio_bitrate_kbps = layout.bitrate_kbps;
    request.audio_channels = Some(layout.channels as u16);
    request.audio_sample_rate_hz = Some(layout.sample_rate_hz);
    let delivered =
        crate::file_convert::convert_file(&request, |_fraction: f32| -> R<()> { Ok(()) })?;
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
    let scratch = output
        .parent()
        .ok_or_else(|| format!("output {} has no private work directory", output.display()))?
        .join("scratch");
    fs::create_dir(&scratch).map_err(|e| format!("create {}: {e}", scratch.display()))?;
    let result = (|| -> R<Value> {
        let root = if job.source.is_file() {
            stage_iso(&job.source, &scratch.join("disc"))?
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
        let feature = scratch.join("feature.mpg");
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

/// Stage the VIDEO_TS tree of an ISO image into `stage`, reading every file
/// under VIDEO_TS/ at its ISO extent. Returns the staged root.
fn stage_iso(iso: &Path, stage: &Path) -> R<PathBuf> {
    let report = crate::disc_mastering::iso_udf::verify_iso_image(iso)?;
    let files = if report.joliet_files.is_empty() {
        &report.iso_files
    } else {
        &report.joliet_files
    };
    stage_iso_files(iso, stage, files)
}

fn stage_iso_files(
    iso: &Path,
    stage: &Path,
    files: &std::collections::BTreeMap<String, (u32, u64, String)>,
) -> R<PathBuf> {
    // Validate the entire map before creating anything. DVD names are ASCII,
    // and the uppercase spelling is the lookup spelling used by the reader.
    let mut selected = Vec::new();
    let mut targets = std::collections::BTreeSet::new();
    for (name, extent) in files {
        let mut parts = name.split('/');
        let Some(first) = parts.next() else { continue };
        if !first.eq_ignore_ascii_case("VIDEO_TS") {
            continue;
        }
        let segments: Vec<_> = parts.collect();
        if segments.is_empty() {
            continue;
        }
        for segment in &segments {
            if segment.is_empty()
                || *segment == "."
                || *segment == ".."
                || segment.ends_with('.')
                || !segment
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b'-'))
                || matches!(
                    segment
                        .split('.')
                        .next()
                        .unwrap_or("")
                        .to_ascii_uppercase()
                        .as_str(),
                    "CON"
                        | "PRN"
                        | "AUX"
                        | "NUL"
                        | "COM1"
                        | "COM2"
                        | "COM3"
                        | "COM4"
                        | "COM5"
                        | "COM6"
                        | "COM7"
                        | "COM8"
                        | "COM9"
                        | "LPT1"
                        | "LPT2"
                        | "LPT3"
                        | "LPT4"
                        | "LPT5"
                        | "LPT6"
                        | "LPT7"
                        | "LPT8"
                        | "LPT9"
                )
            {
                return Err(format!("Unsafe VIDEO_TS path {name:?}"));
            }
        }
        let relative = segments.join("/").to_ascii_uppercase();
        if !targets.insert(relative.clone()) {
            return Err(format!("Colliding VIDEO_TS path {name:?}"));
        }
        selected.push((relative, extent));
    }
    if selected.is_empty() {
        return Err(format!("{} carries no VIDEO_TS folder", iso.display()));
    }
    fs::create_dir(stage).map_err(|e| format!("create {}: {e}", stage.display()))?;
    let video_ts = stage.join("VIDEO_TS");
    fs::create_dir(&video_ts).map_err(|e| format!("create {}: {e}", video_ts.display()))?;
    let mut image = fs::File::open(iso).map_err(|e| format!("open {}: {e}", iso.display()))?;
    for (relative, (lba, len, _digest)) in selected {
        let target = video_ts.join(&relative);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let mut out = fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&target)
            .map_err(|e| format!("create {}: {e}", target.display()))?;
        let mut remaining = *len;
        let mut offset = u64::from(*lba) * ISO_SECTOR_BYTES;
        let mut buffer = vec![0u8; 1 << 20];
        while remaining > 0 {
            let want = remaining.min(buffer.len() as u64) as usize;
            image
                .seek(SeekFrom::Start(offset))
                .map_err(|e| format!("seek {}: {e}", iso.display()))?;
            let read = image
                .read(&mut buffer[..want])
                .map_err(|e| format!("read {}: {e}", iso.display()))?;
            if read == 0 {
                return Err(format!(
                    "{} ends inside {relative}: {} of {len} bytes were expected",
                    iso.display(),
                    offset / ISO_SECTOR_BYTES
                ));
            }
            out.write_all(&buffer[..read])
                .map_err(|e| format!("write {}: {e}", target.display()))?;
            offset += read as u64;
            remaining -= read as u64;
        }
    }
    Ok(stage.to_path_buf())
}

#[cfg(test)]
mod iso_staging_tests {
    use super::*;

    #[test]
    fn stage_rejects_unsafe_and_colliding_names_without_touching_existing_files() {
        let dir = std::env::temp_dir().join(format!("watch-iso-stage-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let image = dir.join("image.bin");
        fs::write(&image, b"disc-content").unwrap();
        let sentinel = dir.join("sentinel");
        fs::write(&sentinel, b"keep").unwrap();
        let stage = dir.join("stage");
        for name in [
            "VIDEO_TS/../sentinel",
            "VIDEO_TS/A\\B",
            "VIDEO_TS/C:FILE",
            "VIDEO_TS//FILE",
            "VIDEO_TS/CON",
            "VIDEO_TS/FILE.",
        ] {
            let files =
                std::collections::BTreeMap::from([(name.to_owned(), (0, 4, String::new()))]);
            assert!(stage_iso_files(&image, &stage, &files).is_err(), "{name}");
            assert!(!stage.exists(), "unsafe name created staging tree: {name}");
            assert_eq!(fs::read(&sentinel).unwrap(), b"keep");
        }
        let files = std::collections::BTreeMap::from([
            ("VIDEO_TS/VTS_01_0.IFO".to_owned(), (0, 4, String::new())),
            ("video_ts/vts_01_0.ifo".to_owned(), (0, 4, String::new())),
        ]);
        assert!(stage_iso_files(&image, &stage, &files).is_err());
        assert!(!stage.exists());
        let files = std::collections::BTreeMap::from([(
            "VIDEO_TS/VTS_01_0.IFO".to_owned(),
            (0, 4, String::new()),
        )]);
        stage_iso_files(&image, &stage, &files).unwrap();
        assert_eq!(
            fs::read(stage.join("VIDEO_TS/VTS_01_0.IFO")).unwrap(),
            b"disc"
        );
        assert!(stage_iso_files(&image, &stage, &files).is_err());
        assert_eq!(
            fs::read(stage.join("VIDEO_TS/VTS_01_0.IFO")).unwrap(),
            b"disc"
        );
        fs::remove_dir_all(dir).unwrap();
    }
}
