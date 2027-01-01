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
    collections::BTreeMap,
    fs,
    io::{BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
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
    count_setting, now_ms, ConvertJob, ConvertKind, ConvertQueue, ConvertState, RetryBackoff,
    WatchScanReport, WatchScanner, WatchSettings, DEFAULT_MAX_ATTEMPTS,
};

/// The durable checkpoint file under the data home.
pub const CHECKPOINT_FILE: &str = "watch-folder-convert-queue.json";

/// Monotonic per-process watch session counter so sequential or concurrent
/// sessions sharing one append-only event log remain cleanly distinguishable.
static NEXT_WATCH_SESSION: AtomicU64 = AtomicU64::new(1);

/// Append-only JSONL stream of watch-folder scan and job events alongside
/// the durable queue checkpoint.
pub fn watch_log_path(queue_path: &Path) -> PathBuf {
    queue_path.with_added_extension("events.jsonl")
}

/// Compact O(1) live watch snapshot persisted alongside the queue checkpoint
/// so concurrent CLI, RPC, and GUI `status` calls see live watch progress.
fn watch_state_path(queue_path: &Path) -> PathBuf {
    queue_path.with_added_extension("watch.json")
}

/// Durable fingerprint metadata cache alongside the queue checkpoint so
/// repeated scans and watch restarts skip rehashing unchanged settled media.
pub fn fingerprint_cache_path(queue_path: &Path) -> PathBuf {
    queue_path.with_added_extension("fingerprints.json")
}

/// Cross-process stop signal sidecar alongside the queue checkpoint.
fn watch_stop_path(queue_path: &Path) -> PathBuf {
    queue_path.with_added_extension("watch.stop")
}

fn canonical_queue_key(queue_path: &Path) -> PathBuf {
    if let (Some(parent), Some(name)) = (queue_path.parent(), queue_path.file_name()) {
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            return canon_parent.join(name);
        }
    }
    fs::canonicalize(queue_path).unwrap_or_else(|_| queue_path.to_path_buf())
}

fn active_watches() -> &'static Mutex<BTreeMap<PathBuf, Arc<AtomicBool>>> {
    static ACTIVE: OnceLock<Mutex<BTreeMap<PathBuf, Arc<AtomicBool>>>> = OnceLock::new();
    ACTIVE.get_or_init(|| Mutex::new(BTreeMap::new()))
}

struct InProcessReservation {
    key: PathBuf,
    stop: Arc<AtomicBool>,
    armed: bool,
}

impl Drop for InProcessReservation {
    fn drop(&mut self) {
        if !self.armed {
            return;
        }
        let mut guard = active_watches()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard
            .get(&self.key)
            .is_some_and(|flag| Arc::ptr_eq(flag, &self.stop))
        {
            guard.remove(&self.key);
        }
    }
}

/// Exclusive per-queue watch ownership across both threads and processes.
/// Holds the in-process slot and the OS file lock until the watcher has
/// finished writing its final state and removed any pending stop signal.
struct WatchOwnershipGuard {
    key: PathBuf,
    stop: Arc<AtomicBool>,
    stop_path: PathBuf,
    _lock_file: fs::File,
}

impl Drop for WatchOwnershipGuard {
    fn drop(&mut self) {
        // Remove the stop signal and clear the in-process owner while still
        // holding `_lock_file`, so the OS lock is released strictly last.
        let _ = fs::remove_file(&self.stop_path);
        let mut guard = active_watches()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard
            .get(&self.key)
            .is_some_and(|flag| Arc::ptr_eq(flag, &self.stop))
        {
            guard.remove(&self.key);
        }
    }
}

fn acquire_watch_ownership(queue: &QueueStore) -> R<(WatchOwnershipGuard, Arc<AtomicBool>)> {
    let key = canonical_queue_key(&queue.path);
    let stop = Arc::new(AtomicBool::new(false));
    {
        let mut guard = active_watches()
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if guard.contains_key(&key) {
            return Err(format!(
                "A watch is already active for queue {}",
                queue.path.display()
            ));
        }
        guard.insert(key.clone(), Arc::clone(&stop));
    }
    let mut reservation = InProcessReservation {
        key: key.clone(),
        stop: Arc::clone(&stop),
        armed: true,
    };

    let lock_file = queue.handle("watch")?;
    let mut acquired = false;
    for attempt in 0..3 {
        match lock_file.try_lock() {
            Ok(()) => {
                acquired = true;
                break;
            }
            Err(fs::TryLockError::WouldBlock) => {
                // Retry briefly to avoid colliding with a microsecond shared-lock
                // liveness probe from a concurrent `status` call.
                if attempt < 2 {
                    thread::sleep(Duration::from_millis(5));
                }
            }
            Err(fs::TryLockError::Error(e)) => {
                return Err(format!("lock watch {}: {e}", queue.path.display()));
            }
        }
    }
    if !acquired {
        return Err(format!(
            "A watch is already active for queue {}",
            queue.path.display()
        ));
    }

    let stop_path = watch_stop_path(&queue.path);
    // Only the verified exclusive owner clears any leftover stop marker from a
    // prior exited or crashed run.
    let _ = fs::remove_file(&stop_path);
    reservation.armed = false;

    Ok((
        WatchOwnershipGuard {
            key,
            stop: Arc::clone(&stop),
            stop_path,
            _lock_file: lock_file,
        },
        stop,
    ))
}

fn signal_in_process_watches(queue_path: &Path) -> bool {
    let key = canonical_queue_key(queue_path);
    let guard = active_watches()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let Some(flag) = guard.get(&key) else {
        return false;
    };
    flag.store(true, Ordering::Release);
    true
}

fn has_active_in_process_watch(queue_path: &Path) -> bool {
    let key = canonical_queue_key(queue_path);
    let guard = active_watches()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    guard.contains_key(&key)
}

fn watch_is_active_path(queue_path: &Path) -> bool {
    if has_active_in_process_watch(queue_path) {
        return true;
    }
    let lock_path = queue_path.with_added_extension("watch");
    if !lock_path.exists() {
        return false;
    }
    let Ok(handle) = fs::OpenOptions::new().read(true).write(true).open(&lock_path) else {
        return false;
    };
    matches!(handle.try_lock_shared(), Err(fs::TryLockError::WouldBlock))
}

fn watch_is_active(store: &QueueStore) -> bool {
    watch_is_active_path(&store.path)
}

fn read_watch_state(queue_path: &Path) -> Option<Value> {
    let text = fs::read_to_string(watch_state_path(queue_path)).ok()?;
    serde_json::from_str::<Value>(&text).ok().filter(Value::is_object)
}

fn write_watch_state(queue_path: &Path, state: &Value) -> R<()> {
    let path = watch_state_path(queue_path);
    let text = serde_json::to_string_pretty(state)
        .map_err(|e| format!("serialize watch state: {e}"))?;
    crate::render_queue::write_atomic(&path, &text)
}

/// Streaming append-only JSONL event sink for watch-folder runs.
/// Holds only a constant-size writer buffer in memory regardless of watch duration.
struct WatchEventLog {
    path: PathBuf,
    session_id: String,
    start_offset: u64,
    writer: Mutex<BufWriter<fs::File>>,
    stdout_stream: bool,
}

impl WatchEventLog {
    fn open(queue_path: &Path, stdout_stream: bool) -> R<Self> {
        let path = watch_log_path(queue_path);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create {}: {e}", parent.display()))?;
        }
        let file = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&path)
            .map_err(|e| format!("open {}: {e}", path.display()))?;
        let start_offset = file.metadata().map(|m| m.len()).unwrap_or(0);
        let seq = NEXT_WATCH_SESSION.fetch_add(1, Ordering::Relaxed);
        let session_id = format!("watch-{}-{}-{seq}", now_ms(), std::process::id());
        Ok(Self {
            path,
            session_id,
            start_offset,
            writer: Mutex::new(BufWriter::new(file)),
            stdout_stream,
        })
    }

    fn emit(&self, event: &Value) -> R<()> {
        let line = self.emit_log_only(event)?;
        if self.stdout_stream {
            let stdout = std::io::stdout();
            let mut out = stdout.lock();
            out.write_all(line.as_bytes())
                .and_then(|()| out.flush())
                .map_err(|e| format!("stream watch event to stdout: {e}"))?;
        }
        Ok(())
    }

    fn emit_log_only(&self, event: &Value) -> R<String> {
        let mut line =
            serde_json::to_string(event).map_err(|e| format!("serialize watch event: {e}"))?;
        line.push('\n');
        let mut writer = self
            .writer
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        writer
            .write_all(line.as_bytes())
            .and_then(|()| writer.flush())
            .map_err(|e| format!("write {}: {e}", self.path.display()))?;
        Ok(line)
    }

    /// Read back only this bounded session's persisted scan and job events
    /// from the append-only journal, starting at `start_offset`.
    fn read_session_events(&self) -> R<(Vec<Value>, Vec<Value>)> {
        let mut file = fs::File::open(&self.path)
            .map_err(|e| format!("open {}: {e}", self.path.display()))?;
        file.seek(SeekFrom::Start(self.start_offset))
            .map_err(|e| format!("seek {}: {e}", self.path.display()))?;
        let reader = BufReader::new(file);
        let mut scans = Vec::new();
        let mut jobs = Vec::new();
        for line in reader.lines() {
            let line = line.map_err(|e| format!("read {}: {e}", self.path.display()))?;
            if line.trim().is_empty() {
                continue;
            }
            let Ok(entry) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if entry.get("session").and_then(Value::as_str) != Some(self.session_id.as_str()) {
                continue;
            }
            match entry.get("event").and_then(Value::as_str) {
                Some("scan") => {
                    scans.push(json!({
                        "round": entry["round"],
                        "timestamp_ms": entry["timestamp_ms"],
                        "summary": entry["summary"],
                        "seen": entry["seen"],
                        "finished": entry["finished"],
                        "enqueued": entry["enqueued"],
                        "duplicates": entry["duplicates"],
                        "renamed": entry["renamed"],
                        "partial": entry["partial"],
                        "unsupported": entry["unsupported"],
                        "settling": entry["settling"],
                        "unreadable": entry["unreadable"],
                        "hashed": entry.get("hashed").cloned().unwrap_or_else(|| json!(0)),
                        "cached": entry.get("cached").cloned().unwrap_or_else(|| json!(0)),
                        "reconciled": entry.get("reconciled").cloned().unwrap_or_else(|| json!(0)),
                    }));
                }
                Some("job") => {
                    if let Some(job) = entry.get("job") {
                        jobs.push(job.clone());
                    }
                }
                _ => {}
            }
        }
        Ok((scans, jobs))
    }
}

/// Strictly O(1) running summary kept in memory during a watch loop.
#[derive(Default)]
struct WatchStats {
    rounds: u64,
    idle_rounds: u64,
    logged_scans: u64,
    enqueued: u64,
    renamed: u64,
    jobs: u64,
    completed: u64,
    failed: u64,
    cancelled: u64,
    requeued: u64,
    last_scan: Option<Value>,
    last_job: Option<Value>,
}

impl WatchStats {
    fn record_job(&mut self, row: &Value) {
        self.jobs += 1;
        match row.get("state").and_then(Value::as_str) {
            Some("completed") => self.completed += 1,
            Some("failed") => self.failed += 1,
            Some("cancelled") => self.cancelled += 1,
            Some("queued") => self.requeued += 1,
            _ => {}
        }
        self.last_job = Some(row.clone());
    }

    fn totals_json(&self) -> Value {
        json!({
            "logged_scans": self.logged_scans,
            "enqueued": self.enqueued,
            "renamed": self.renamed,
            "jobs": self.jobs,
            "completed": self.completed,
            "failed": self.failed,
            "cancelled": self.cancelled,
            "requeued": self.requeued,
        })
    }

    fn snapshot_json(&self, session_id: &str, watch_log: &Path, active: bool) -> Value {
        json!({
            "session": session_id,
            "active": active,
            "watch_log": watch_log.display().to_string(),
            "rounds": self.rounds,
            "idle_rounds": self.idle_rounds,
            "totals": self.totals_json(),
            "last_scan": self.last_scan,
            "last_job": self.last_job,
            "updated_ms": now_ms(),
        })
    }
}

/// One sector of an ISO 9660 image, in bytes.
const ISO_SECTOR_BYTES: u64 = 2048;

/// Each request opens a distinct handle to the same stable sidecar, never
/// the checkpoint inode that atomic replacement changes. The OS releases
/// these locks on exit, including after an interrupted conversion.
struct QueueStore {
    path: PathBuf,
    attempts: u32,
    backoff: RetryBackoff,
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
        let mut queue = match runner.try_lock() {
            Ok(()) => ConvertQueue::open(self.path.clone(), self.attempts)?,
            Err(fs::TryLockError::WouldBlock) => {
                ConvertQueue::load(self.path.clone(), self.attempts)?
            }
            Err(fs::TryLockError::Error(e)) => return Err(format!("check queue runner: {e}")),
        };
        queue.set_backoff(self.backoff);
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
    let backoff = settings.backoff;
    let qpath = queue_path(input);
    let cache_path = fingerprint_cache_path(&qpath);
    Ok(Live {
        scanner: WatchScanner::with_cache_path(settings, cache_path),
        queue: QueueStore {
            path: qpath,
            attempts,
            backoff,
        },
        workers: workers.clamp(1, limits.cpu_cores),
        poll_ms,
        mode: limits.mode,
    })
}

/// The operation entry: the CLI, the `--serve` RPC surface and the
/// operations panel all arrive here.
pub fn operation(input: &Value) -> R<Value> {
    operation_with_stop(input, None)
}

/// Cancellable operation entry used by served MCP/RPC callers so standard
/// cancellation notifications interrupt an in-flight watch promptly.
pub fn operation_with_stop(input: &Value, stop: Option<&AtomicBool>) -> R<Value> {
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
        "watch" => watch_with_options(input, false, stop, None),
        "stop" => stop_watch(input),
        "cancel" => cancel(input),
        "retry" => retry(input),
        other => Err(format!(
            "Unknown watch-folder auto-convert action \"{other}\"; use status, list, scan, run, watch, stop, cancel or retry"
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
        "hashed": report.hashed,
        "cached": report.cached,
        "reconciled": report.reconciled,
    })
}

fn scan_into(live: &Live) -> R<WatchScanReport> {
    scan_into_cancellable(live, &|| false)?
        .ok_or_else(|| "watch scan cancelled".into())
}

fn scan_into_cancellable(
    live: &Live,
    should_stop: &(dyn Fn() -> bool + Sync),
) -> R<Option<WatchScanReport>> {
    let Some(scan) = live.scanner.prepare_scan_cancellable(should_stop)? else {
        return Ok(None);
    };
    if should_stop() {
        return Ok(None);
    }
    let (_lock, mut guard) = live.queue.transaction()?;
    if should_stop() {
        return Ok(None);
    }
    let report = live.scanner.enqueue(&mut guard, scan);
    if !report.enqueued.is_empty()
        || !report.renamed.is_empty()
        || guard.counts()["queued"] > 0
        || !guard.path().exists()
    {
        guard.checkpoint()?;
    }
    Ok(Some(report))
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
    let log_path = watch_log_path(guard.path());
    let backoff = live.scanner.settings().backoff;
    let mut response = json!({
        "queue": guard.path().display().to_string(),
        "watch_log": log_path.display().to_string(),
        "counts": guard.counts(),
        "max_attempts": guard.max_attempts(),
        "backoff_floor_ms": backoff.floor_ms,
        "backoff_ceiling_ms": backoff.ceiling_ms,
        "backoff_growth": backoff.growth,
        "resource_mode": live.mode.label(),
        "workers": live.workers,
        "scan_depth": live.scanner.settings().scan_depth,
        "poll_ms": live.poll_ms,
        "reconcile_interval_ms": live.scanner.settings().reconcile_interval_ms,
        "delivery_profile": live.scanner.settings().delivery_profile,
        "folders": live.scanner.settings().folders.iter()
            .map(|folder| json!(folder.display().to_string()))
            .collect::<Vec<_>>(),
        "output_dir": live.scanner.settings().output_dir.display().to_string(),
    });
    if let Some(mut watch_state) = read_watch_state(guard.path()) {
        watch_state["active"] = json!(watch_is_active(&live.queue));
        response["watch"] = watch_state;
    }
    Ok(response)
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
    let counts;
    let mut response = {
        let (_lock, guard) = live.queue.transaction()?;
        counts = guard.counts();
        json!({
            "scan": scan_report_json(&report),
            "jobs": jobs,
            "counts": counts,
        })
    };
    // The completion actions are an explicit opt-in: with the default power
    // action `none` this adds nothing to the response. Any completion-hook
    // error stays scoped to `completion` so completed conversions are never
    // hidden behind bookkeeping failures.
    match crate::queue_completion_actions::after_queue(&counts, None) {
        Ok(Some(completion)) => {
            response["completion"] = completion;
        }
        Ok(None) => {}
        Err(error) => {
            response["completion"] = json!({
                "outcome": "error",
                "error": error,
            });
        }
    }
    Ok(response)
}

/// Indefinite CLI watch entry: streams every scan and job event as JSONL to
/// stdout as well as to the durable event log on disk, keeping memory O(1).
pub fn watch_cli_stream(input: &Value) -> R<Value> {
    watch_with_options(input, true, None, None)
}

/// GUI watch entry: observes `stop` for clean cancellation and pushes live O(1)
/// progress snapshots to `on_progress` while the watch runs.
pub fn watch_gui_stream(
    input: &Value,
    stop: &AtomicBool,
    on_progress: &mut (dyn FnMut(Value) + Send),
) -> R<Value> {
    watch_with_options(input, false, Some(stop), Some(on_progress))
}

/// Signal any active watch on the resolved queue (in this process or another
/// process sharing the same queue checkpoint) to stop cleanly.
fn stop_watch(input: &Value) -> R<Value> {
    let qpath = queue_path(input);
    let signalled_in_process = signal_in_process_watches(&qpath);
    let lock_active = watch_is_active_path(&qpath);
    let was_active = signalled_in_process || lock_active;
    let stop_path = watch_stop_path(&qpath);
    if was_active {
        if let Some(parent) = stop_path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        let _ = fs::write(&stop_path, format!("{}\n", now_ms()));
        let deadline = Instant::now() + Duration::from_secs(5);
        while watch_is_active_path(&qpath) && Instant::now() < deadline {
            if !stop_path.exists() {
                let _ = fs::write(&stop_path, format!("{}\n", now_ms()));
            }
            thread::sleep(Duration::from_millis(15));
        }
    }
    let still_active = watch_is_active_path(&qpath);
    if !still_active {
        let _ = fs::remove_file(&stop_path);
    }
    let counts = if qpath.exists() {
        let store = QueueStore {
            path: qpath.clone(),
            attempts: DEFAULT_MAX_ATTEMPTS,
            backoff: RetryBackoff::default(),
        };
        let (_lock, guard) = store.transaction()?;
        json!(guard.counts())
    } else {
        json!({
            "cancelled": 0,
            "completed": 0,
            "failed": 0,
            "queued": 0,
            "running": 0,
        })
    };
    let mut response = json!({
        "action": "stop",
        "queue": qpath.display().to_string(),
        "watch_log": watch_log_path(&qpath).display().to_string(),
        "was_active": was_active,
        "stop_requested": was_active,
        "stopped": was_active && !still_active,
        "active": still_active,
        "counts": counts,
    });
    if let Some(mut watch_state) = read_watch_state(&qpath) {
        watch_state["active"] = json!(still_active);
        response["watch"] = watch_state;
    }
    Ok(response)
}

fn watch_with_options(
    input: &Value,
    stdout_stream: bool,
    external_stop: Option<&AtomicBool>,
    on_progress: Option<&mut (dyn FnMut(Value) + Send)>,
) -> R<Value> {
    let live = live(input)?;
    let duration_ms = input.get("duration_ms").and_then(Value::as_u64);
    let stream_only =
        duration_ms.is_none() || input.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let poll_ms = live.poll_ms;
    let started = Instant::now();
    // Enforce exclusive per-queue watch ownership before opening logs or
    // touching live watch state so a duplicate watcher fails cleanly instead of
    // running untracked behind the owner.
    let (ownership_guard, local_stop) = acquire_watch_ownership(&live.queue)?;
    let event_log = WatchEventLog::open(&live.queue.path, stdout_stream)?;
    let stop_path = watch_stop_path(&live.queue.path);
    let progress_cb = on_progress.map(Mutex::new);

    let is_stopped = || -> bool {
        external_stop.is_some_and(|flag| flag.load(Ordering::Acquire))
            || local_stop.load(Ordering::Acquire)
            || stop_path.exists()
    };
    let publish_snapshot = |mut snapshot: Value| {
        if let Ok((_lock, guard)) = live.queue.transaction() {
            snapshot["counts"] = json!(guard.counts());
        }
        let _ = write_watch_state(&live.queue.path, &snapshot);
        if let Some(cb) = &progress_cb {
            if let Ok(mut cb) = cb.lock() {
                cb(snapshot);
            }
        }
    };

    let stats = Mutex::new(WatchStats::default());
    let mut last_signature: Option<(String, Vec<(PathBuf, String)>)> = None;
    let mut last_snapshot = Instant::now();
    let mut round = 0u64;

    if !is_stopped() {
        let initial = {
            let guard = stats
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.snapshot_json(&event_log.session_id, &event_log.path, true)
        };
        publish_snapshot(initial);
    }

    loop {
        if is_stopped() {
            break;
        }
        round += 1;
        let Some(report) = scan_into_cancellable(&live, &is_stopped)? else {
            break;
        };
        let ts = now_ms();
        let scan_row = json!({
            "round": round,
            "timestamp_ms": ts,
            "summary": report.summary(),
            "seen": report.seen,
            "finished": report.finished,
            "enqueued": report.enqueued.len(),
            "duplicates": report.duplicates.len(),
            "renamed": report.renamed.len(),
            "partial": report.partial.len(),
            "unsupported": report.unsupported.len(),
            "settling": report.settling.len(),
            "unreadable": report.unreadable.len(),
            "hashed": report.hashed,
            "cached": report.cached,
            "reconciled": report.reconciled,
        });
        let signature = (report.summary(), report.unreadable.clone());
        let has_action = !report.enqueued.is_empty() || !report.renamed.is_empty();
        let scan_changed =
            round == 1 || has_action || last_signature.as_ref() != Some(&signature);
        if scan_changed {
            let mut event = scan_row.clone();
            if let Value::Object(map) = &mut event {
                map.insert("event".into(), json!("scan"));
                map.insert("session".into(), json!(event_log.session_id));
            }
            event_log.emit(&event)?;
            last_signature = Some(signature);
        }

        let round_jobs = AtomicU64::new(0);
        if !is_stopped() {
            drain_with(&live, &is_stopped, &|row| {
                round_jobs.fetch_add(1, Ordering::Relaxed);
                let snapshot = {
                    let mut guard = stats
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    guard.rounds = round;
                    guard.record_job(&row);
                    guard.snapshot_json(&event_log.session_id, &event_log.path, true)
                };
                publish_snapshot(snapshot);
                let event = json!({
                    "event": "job",
                    "session": event_log.session_id,
                    "round": round,
                    "timestamp_ms": now_ms(),
                    "job": row,
                });
                event_log.emit(&event)?;
                Ok(())
            })?;
        }
        let ran_jobs = round_jobs.load(Ordering::Relaxed);

        let snapshot_to_write = {
            let mut guard = stats
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.rounds = round;
            if scan_changed {
                guard.logged_scans += 1;
            } else if ran_jobs == 0 {
                guard.idle_rounds += 1;
            }
            guard.enqueued += report.enqueued.len() as u64;
            guard.renamed += report.renamed.len() as u64;
            guard.last_scan = Some(scan_row);
            if scan_changed
                || ran_jobs > 0
                || last_snapshot.elapsed() >= Duration::from_secs(1)
            {
                last_snapshot = Instant::now();
                Some(guard.snapshot_json(&event_log.session_id, &event_log.path, true))
            } else {
                None
            }
        };
        if let Some(snapshot) = snapshot_to_write {
            publish_snapshot(snapshot);
        }

        if is_stopped()
            || duration_ms.is_some_and(|limit| started.elapsed().as_millis() as u64 >= limit)
        {
            break;
        }
        let mut sleep_until = Instant::now() + Duration::from_millis(poll_ms);
        if let Some(limit) = duration_ms {
            sleep_until = sleep_until.min(started + Duration::from_millis(limit));
        }
        while Instant::now() < sleep_until {
            if is_stopped() {
                break;
            }
            let remaining = sleep_until.saturating_duration_since(Instant::now());
            thread::sleep(remaining.min(Duration::from_millis(25)));
        }
        if is_stopped()
            || duration_ms.is_some_and(|limit| started.elapsed().as_millis() as u64 >= limit)
        {
            break;
        }
    }

    let stopped_by_signal = is_stopped();
    let cancelled_by_external = external_stop.is_some_and(|flag| flag.load(Ordering::Acquire));

    let (_lock, guard) = live.queue.transaction()?;
    let counts = guard.counts();
    drop(_lock);

    // The completion actions are an explicit opt-in: with the default power
    // action `none` this adds nothing to the summaries. A stop that ended the
    // watch does not cancel the countdown; a stop requested while the
    // countdown runs does. Any completion-hook error stays scoped so finished
    // watch conversions are never hidden behind bookkeeping failures.
    let countdown_stop = if cancelled_by_external {
        None
    } else {
        external_stop
    };
    let completion = match crate::queue_completion_actions::after_queue(&counts, countdown_stop) {
        Ok(completion) => completion,
        Err(error) => Some(json!({
            "outcome": "error",
            "error": error,
        })),
    };

    let stats = stats
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    let mut final_snapshot = stats.snapshot_json(&event_log.session_id, &event_log.path, false);
    final_snapshot["counts"] = json!(counts);
    let _ = write_watch_state(&live.queue.path, &final_snapshot);
    if let Some(cb) = &progress_cb {
        if let Ok(mut cb) = cb.lock() {
            cb(final_snapshot);
        }
    }
    drop(ownership_guard);

    if stream_only {
        let mut summary = json!({
            "event": "watch_stopped",
            "session": event_log.session_id,
            "streaming": true,
            "stopped": true,
            "cancelled": cancelled_by_external,
            "watch_log": event_log.path.display().to_string(),
            "rounds": stats.rounds,
            "idle_rounds": stats.idle_rounds,
            "totals": stats.totals_json(),
            "last_scan": stats.last_scan,
            "last_job": stats.last_job,
            "counts": counts,
        });
        if let Some(completion) = &completion {
            summary["completion"] = completion.clone();
        }
        let _ = event_log.emit_log_only(&summary);
        return Ok(summary);
    }

    let (scans, jobs) = event_log.read_session_events()?;
    let mut summary = json!({
        "scans": scans,
        "jobs": jobs,
        "stopped": stopped_by_signal,
        "cancelled": cancelled_by_external,
        "rounds": stats.rounds,
        "idle_rounds": stats.idle_rounds,
        "totals": stats.totals_json(),
        "last_scan": stats.last_scan,
        "last_job": stats.last_job,
        "watch_log": event_log.path.display().to_string(),
        "counts": counts,
    });
    if let Some(completion) = &completion {
        summary["completion"] = completion.clone();
    }
    Ok(summary)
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
    let results = Mutex::new(Vec::new());
    drain_with(live, &|| false, &|row| {
        let mut rows = results
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        rows.push(row);
        Ok(())
    })?;
    let mut rows = results
        .into_inner()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    rows.sort_by_key(|row| row["id"].as_u64());
    Ok(rows)
}

/// Convert every job the queue can run, streaming each finished job row to
/// `on_job` immediately so long-running watches never buffer batches in RAM.
fn drain_with(
    live: &Live,
    should_stop: &(dyn Fn() -> bool + Sync),
    on_job: &(dyn Fn(Value) -> R<()> + Sync),
) -> R<()> {
    // One pool owns dispatch for this queue. Other requests can still
    // inspect, enqueue and cancel while encoding is in progress.
    let _runner = live.queue.lock("runner")?;
    let workers = {
        let _lock = live.queue.lock("lock")?;
        let mut queue = ConvertQueue::open(live.queue.path.clone(), live.queue.attempts)?;
        queue.set_backoff(live.queue.backoff);
        let workers = live.workers.min(queue.counts()["queued"]);
        if workers == 0 || should_stop() {
            return Ok(());
        }
        queue.checkpoint()?;
        workers
    };
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for _ in 0..workers {
            handles.push(scope.spawn(|| -> R<()> {
                loop {
                    if should_stop() {
                        return Ok(());
                    }
                    let job = {
                        let (_lock, mut guard) = live.queue.transaction()?;
                        if should_stop() {
                            return Ok(());
                        }
                        let Some(job) = guard.dispatch(1, now_ms()).into_iter().next() else {
                            return Ok(());
                        };
                        guard.checkpoint()?;
                        job
                    };
                    let outcome = convert_one(live, &job, should_stop);
                    let (_lock, mut guard) = live.queue.transaction()?;
                    // A cancel that landed while the engine worked wins over
                    // the completion or failure the engine reported.
                    let still_running = guard
                        .get(job.id)
                        .map(|job| job.state == ConvertState::Running)
                        == Some(true);
                    if still_running && matches!(outcome, Ok(None)) {
                        guard.release_for_stop(job.id);
                        guard.checkpoint()?;
                        return Ok(());
                    }
                    let mut row = json!({
                        "id": job.id, "source": job.source, "kind": job.kind.label()
                    });
                    if !still_running {
                        row["state"] = json!("cancelled");
                    } else {
                        // Publication and original relocation share the same
                        // critical section as the final cancellation check.
                        let staged = outcome.and_then(|opt| {
                            opt.ok_or_else(|| "watch stopped before conversion".to_owned())
                        });
                        match staged.and_then(|stage| stage.publish(live, &job)) {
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
                                let failed_at = now_ms();
                                let will_retry = guard.fail(job.id, error.clone(), failed_at);
                                row["state"] = json!(if will_retry { "queued" } else { "failed" });
                                row["error"] = json!(error);
                                if will_retry {
                                    if let Some(updated) = guard.get(job.id) {
                                        if let Some(retry_after) = updated.retry_after_ms {
                                            row["retry_after_ms"] = json!(retry_after);
                                            row["retry_delay_ms"] =
                                                json!(retry_after.saturating_sub(failed_at));
                                        }
                                    }
                                }
                            }
                        }
                        guard.checkpoint()?;
                    }
                    drop(_lock);
                    use disc_library::job_notifications::{finished, Kind, Event};
                    if let Some(phase @ ("completed" | "failed")) = row["state"].as_str() {
                        let kind = match job.kind {
                            ConvertKind::DiscImage => Kind::Disc,
                            _ => Kind::Conversion,
                        };
                        let event = if phase == "completed" { Event::Success } else { Event::Failure };
                        finished(kind, event, &job.source.to_string_lossy(), Some(&job.id.to_string()), phase);
                    }
                    on_job(row)?;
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
        Ok(())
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

fn convert_one(
    live: &Live,
    job: &ConvertJob,
    should_stop: &(dyn Fn() -> bool + Sync),
) -> R<Option<StagedDelivery>> {
    let Some(actual) =
        crate::watch_folder_convert::fingerprint_path_cancellable(&job.source, should_stop)?
    else {
        return Ok(None);
    };
    if actual != job.content_key {
        return Err("Source changed since scan".into());
    }
    if should_stop() {
        return Ok(None);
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
    Ok(Some(StagedDelivery { work, detail }))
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
        crate::file_convert::convert_file_with_receipt(&request, |_fraction: f32| -> R<()> { Ok(()) })?.summary;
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

    #[test]
    fn indefinite_watch_streams_events_without_accumulating_in_memory() {
        let dir = std::env::temp_dir().join(format!(
            "watch-indefinite-stream-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let inbox = dir.join("inbox");
        let out = dir.join("out");
        let queue_file = dir.join("watch-folder-convert-queue.json");
        fs::create_dir_all(&inbox).unwrap();
        fs::create_dir_all(&out).unwrap();

        let input = json!({
            "action": "watch",
            "folders": [inbox.display().to_string()],
            "output_dir": out.display().to_string(),
            "delivery_profile": "archival-master",
            "settle_ms": 0,
            "poll_ms": 2,
            "queue": queue_file.display().to_string(),
        });
        let stop = AtomicBool::new(false);
        let summary = thread::scope(|scope| {
            let handle = scope.spawn(|| watch_with_options(&input, false, Some(&stop), None));
            let log_path = watch_log_path(&queue_file);
            let deadline = Instant::now() + Duration::from_secs(10);
            while !log_path.is_file() && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(5));
            }
            assert!(log_path.is_file(), "watch event log was not created while running");
            // Wait until the live watch snapshot confirms many idle polling rounds
            // have executed (immune to slow initial checkpoint fsyncs on busy disks).
            while read_watch_state(&queue_file)
                .and_then(|state| state["rounds"].as_u64())
                .unwrap_or(0)
                < 20
                && Instant::now() < deadline
            {
                thread::sleep(Duration::from_millis(15));
            }
            stop.store(true, Ordering::Relaxed);
            handle.join().unwrap().unwrap()
        });

        assert_eq!(summary["streaming"], json!(true), "{summary}");
        assert!(
            summary.get("scans").is_none(),
            "indefinite watch must not accumulate scans in memory: {summary}"
        );
        assert!(
            summary.get("jobs").is_none(),
            "indefinite watch must not accumulate jobs in memory: {summary}"
        );
        let rounds = summary["rounds"].as_u64().unwrap_or(0);
        let idle_rounds = summary["idle_rounds"].as_u64().unwrap_or(0);
        assert!(rounds >= 20, "expected many poll rounds, got {rounds}: {summary}");
        assert!(
            idle_rounds >= rounds.saturating_sub(2),
            "expected idle rounds tracked without logging spam: {summary}"
        );

        let log_text = fs::read_to_string(watch_log_path(&queue_file)).unwrap();
        let lines: Vec<Value> = log_text
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .collect();
        // Round 1 scan + watch_stopped summary only — no unbounded idle log growth.
        assert_eq!(lines.len(), 2, "idle rounds should not bloat event log: {lines:?}");
        assert_eq!(lines[0]["event"], json!("scan"));
        assert_eq!(lines[0]["round"], json!(1));
        assert_eq!(lines[1]["event"], json!("watch_stopped"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn public_stop_action_interrupts_indefinite_watch_with_long_poll_interval() {
        let dir = std::env::temp_dir().join(format!(
            "watch-public-stop-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let inbox = dir.join("inbox");
        let out = dir.join("out");
        let queue_file = dir.join("watch-folder-convert-queue.json");
        fs::create_dir_all(&inbox).unwrap();
        fs::create_dir_all(&out).unwrap();

        let watch_input = json!({
            "action": "watch",
            "folders": [inbox.display().to_string()],
            "output_dir": out.display().to_string(),
            "delivery_profile": "archival-master",
            "settle_ms": 0,
            "poll_ms": 30_000,
            "queue": queue_file.display().to_string(),
        });
        let stop_input = json!({
            "action": "stop",
            "queue": queue_file.display().to_string(),
        });

        let (stop_receipt, summary, stop_elapsed) = thread::scope(|scope| {
            let handle = scope.spawn(|| operation(&watch_input));
            let deadline = Instant::now() + Duration::from_secs(5);
            while (!watch_is_active_path(&queue_file) || read_watch_state(&queue_file).is_none())
                && Instant::now() < deadline
            {
                thread::sleep(Duration::from_millis(10));
            }
            assert!(watch_is_active_path(&queue_file), "watch did not become active");
            let started_stop = Instant::now();
            let stop_receipt = operation(&stop_input).expect("public stop action");
            let elapsed = started_stop.elapsed();
            let summary = handle.join().unwrap().expect("watch exited cleanly");
            (stop_receipt, summary, elapsed)
        });

        assert!(
            stop_elapsed < Duration::from_secs(3),
            "stop must interrupt 30s poll promptly, took {stop_elapsed:?}"
        );
        assert_eq!(stop_receipt["action"], json!("stop"), "{stop_receipt}");
        assert_eq!(stop_receipt["was_active"], json!(true), "{stop_receipt}");
        assert_eq!(stop_receipt["stopped"], json!(true), "{stop_receipt}");
        assert_eq!(stop_receipt["active"], json!(false), "{stop_receipt}");
        assert_eq!(summary["event"], json!("watch_stopped"), "{summary}");
        assert_eq!(summary["stopped"], json!(true), "{summary}");
        assert_eq!(summary["streaming"], json!(true), "{summary}");

        let idle_stop = operation(&stop_input).expect("idempotent stop");
        assert_eq!(idle_stop["was_active"], json!(false), "{idle_stop}");
        assert_eq!(idle_stop["stopped"], json!(false), "{idle_stop}");
        assert_eq!(idle_stop["active"], json!(false), "{idle_stop}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn exclusive_watch_ownership_rejects_second_watcher_and_releases_cleanly_on_stop() {
        let dir = std::env::temp_dir().join(format!(
            "watch-exclusive-owner-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let inbox = dir.join("inbox");
        let out = dir.join("out");
        let queue_file = dir.join("watch-folder-convert-queue.json");
        fs::create_dir_all(&inbox).unwrap();
        fs::create_dir_all(&out).unwrap();

        let watch_input = json!({
            "action": "watch",
            "folders": [inbox.display().to_string()],
            "output_dir": out.display().to_string(),
            "delivery_profile": "archival-master",
            "settle_ms": 0,
            "poll_ms": 30_000,
            "queue": queue_file.display().to_string(),
        });
        let stop_input = json!({
            "action": "stop",
            "queue": queue_file.display().to_string(),
        });

        thread::scope(|scope| {
            let first = scope.spawn(|| operation(&watch_input));
            let deadline = Instant::now() + Duration::from_secs(5);
            while !watch_is_active_path(&queue_file) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(10));
            }
            assert!(watch_is_active_path(&queue_file), "first watch did not become active");

            let duplicate_err = operation(&watch_input)
                .expect_err("second watcher on the same queue must be refused");
            assert!(
                duplicate_err.contains("already active"),
                "unexpected duplicate watch error: {duplicate_err}"
            );

            let stop_receipt = operation(&stop_input).expect("stop active watcher");
            assert_eq!(stop_receipt["was_active"], json!(true), "{stop_receipt}");
            assert_eq!(stop_receipt["stopped"], json!(true), "{stop_receipt}");
            assert_eq!(stop_receipt["active"], json!(false), "{stop_receipt}");

            let summary = first.join().unwrap().expect("first watcher exited cleanly");
            assert_eq!(summary["event"], json!("watch_stopped"), "{summary}");
            assert_eq!(summary["stopped"], json!(true), "{summary}");
        });

        assert!(
            !watch_is_active_path(&queue_file),
            "queue watch lock must be released after stop"
        );

        // Once stopped, a fresh watcher can acquire the queue again cleanly.
        let mut bounded = watch_input.clone();
        bounded["duration_ms"] = json!(25);
        bounded["poll_ms"] = json!(10);
        let restarted = operation(&bounded).expect("new watch after stop");
        assert!(restarted["rounds"].as_u64().unwrap_or(0) >= 1, "{restarted}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stopping_watch_cancels_in_flight_hashing_promptly() {
        let dir = std::env::temp_dir().join(format!(
            "watch-cancel-during-hash-{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let inbox = dir.join("inbox");
        let out = dir.join("out");
        let queue_file = dir.join("watch-folder-convert-queue.json");
        fs::create_dir_all(&inbox).unwrap();
        fs::create_dir_all(&out).unwrap();

        // Create several large files so scanning spends real time hashing.
        let payload = vec![0x33u8; 8 * 1024 * 1024];
        for idx in 0..8 {
            fs::write(inbox.join(format!("large-{idx}.mp4")), &payload).unwrap();
        }

        let watch_input = json!({
            "action": "watch",
            "folders": [inbox.display().to_string()],
            "output_dir": out.display().to_string(),
            "delivery_profile": "archival-master",
            "settle_ms": 0,
            "poll_ms": 30_000,
            "queue": queue_file.display().to_string(),
        });

        let stop = AtomicBool::new(false);
        let (summary, elapsed) = thread::scope(|scope| {
            let handle = scope.spawn(|| watch_with_options(&watch_input, false, Some(&stop), None));
            let deadline = Instant::now() + Duration::from_secs(5);
            while !watch_is_active_path(&queue_file) && Instant::now() < deadline {
                thread::sleep(Duration::from_millis(2));
            }
            let started_cancel = Instant::now();
            stop.store(true, Ordering::Release);
            let summary = handle.join().unwrap().expect("cancelled watch exits cleanly");
            (summary, started_cancel.elapsed())
        });

        assert!(
            elapsed < Duration::from_secs(3),
            "cancellation during scan/hash must return promptly, took {elapsed:?}"
        );
        assert_eq!(summary["event"], json!("watch_stopped"), "{summary}");
        assert_eq!(summary["stopped"], json!(true), "{summary}");
        assert_eq!(summary["cancelled"], json!(true), "{summary}");
        let _ = fs::remove_dir_all(&dir);
    }
}
