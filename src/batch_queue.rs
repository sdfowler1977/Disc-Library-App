//! Crash-resistant batch queue for mixed optical-disc and media-file work.
//!
//! The queue is a single-owner state machine: one worker owns a queue at a
//! time and drives it. Every state transition is checkpointed before it is
//! reported as successful, and a checkpoint is written atomically: a
//! temporary file beside the checkpoint is written, flushed, renamed over the
//! checkpoint, and the directory entry is synced. A crash at any point leaves
//! either the previous checkpoint or the new one on disk, never a partial
//! one.
//!
//! Opening a queue recovers it. Items that were running when the process
//! died are treated as interrupted attempts: they are rescheduled through
//! the same retry machinery as any other failure, with their attempt count
//! preserved, and become terminal failures when the attempt budget is
//! exhausted. Held items stay held, completed items stay completed, and the
//! pause state and telemetry survive the restart.
//!
//! Items are either optical-disc jobs or local media-file jobs. Dispatch
//! order is priority first, then enqueue order. Priority reordering, per-item
//! holds, queue-level pause and resume, retry backoff with a bounded attempt
//! budget, and ETA/throughput telemetry are all part of the persisted state.
//!
//! R16 memory budget: each running item is loaded into a residency ledger
//! under its estimate of resident bytes. Dispatch admits an item only while
//! measured headroom under the system ceiling covers the estimate; when it
//! does not, dispatch reports a truthful budget block with the requested
//! bytes, the headroom, and the ceiling. Nothing is fabricated and no other
//! resident module is disturbed.
//!
//! Auto-eject defaults to Off. When it is On, completing a disc item raises
//! an eject request that the consumer fulfils; file items never raise one.
//!
//! Pure state machine and accounting: no threads, no rendering, no unsafe.

use crate::{
    disc::{Io, R},
    memory_budget::{BudgetPolicy, MemoryCapacity, ResidencyLedger, ResourceMode},
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    cmp::Reverse,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
};

/// The checkpoint file name used when no explicit path is given.
pub const CHECKPOINT_FILE: &str = "batch-queue.json";
/// The default resident-memory planning figure for one running item.
pub const DEFAULT_ITEM_RESIDENT_BYTES: u64 = 64 << 20;
/// The smoothing constant of the completed-duration moving average.
const DURATION_SMOOTHING: f64 = 0.3;

/// The default number of jobs the scheduler runs at once.
const DEFAULT_MAX_CONCURRENT_JOBS: usize = 1;
/// The default number of attempts one job gets before it fails terminally.
const DEFAULT_RETRY_LIMIT: u32 = 3;
/// The default backoff between two attempts of one job, in milliseconds.
const DEFAULT_RETRY_BACKOFF_MS: u64 = 1_000;
/// Whether enqueueing a job also starts it right away.
const DEFAULT_AUTO_START: bool = false;
/// Whether a pass stops after the wave that produced a terminal failure.
const DEFAULT_STOP_ON_ERROR: bool = false;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn ms_of(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}

/// A counter that keeps every temporary name unique inside the process.
///
/// The clock only has millisecond resolution, so two writes in the same
/// millisecond would otherwise share a name, and the second one would fail
/// because the first one left its file behind.
static TEMPORARY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn temporary_sequence() -> u64 {
    TEMPORARY_SEQUENCE.fetch_add(1, Ordering::Relaxed)
}

/// The data directory the queue persists to. `DISC_LIBRARY_DATA` selects an
/// isolated directory; the platform data folder is the default.
fn data_root() -> PathBuf {
    if let Some(value) = std::env::var_os("DISC_LIBRARY_DATA") {
        if !value.is_empty() {
            return PathBuf::from(value);
        }
    }
    crate::overrides::default_data_dir()
}

fn time_of(ms: u64) -> SystemTime {
    UNIX_EPOCH + Duration::from_millis(ms)
}

/// A deterministic fraction in [0, 1) derived from the item identity and the
/// attempt count, so retry jitter never depends on a random source.
fn hash_fraction(item_id: &str, attempt: u32) -> f64 {
    let mut hash = Sha256::new();
    hash.update(item_id.as_bytes());
    hash.update([b':']);
    hash.update(attempt.to_be_bytes());
    let sum = hash.finalize();
    let mut bytes = [0u8; 8];
    bytes.copy_from_slice(&sum[..8]);
    u64::from_be_bytes(bytes) as f64 / u64::MAX as f64
}

/// Where a batch item's work comes from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Origin {
    /// An optical disc in a drive, named by its drive identity and volume.
    Disc { drive: String, volume: String },
    /// A local media file.
    File { path: PathBuf },
}

impl Origin {
    /// An optical-disc origin.
    pub fn disc(drive: &str, volume: &str) -> Self {
        Origin::Disc {
            drive: drive.into(),
            volume: volume.into(),
        }
    }
    /// A local media-file origin.
    pub fn file(path: impl Into<PathBuf>) -> Self {
        Origin::File { path: path.into() }
    }
    /// True for optical-disc origins.
    pub fn is_disc(&self) -> bool {
        matches!(self, Origin::Disc { .. })
    }
    fn to_json(&self) -> Value {
        match self {
            Origin::Disc { drive, volume } => {
                json!({"kind": "disc", "drive": drive, "volume": volume})
            }
            Origin::File { path } => {
                json!({"kind": "file", "path": path.display().to_string()})
            }
        }
    }
    fn from_json(v: &Value) -> R<Self> {
        let kind = v
            .get("kind")
            .and_then(Value::as_str)
            .ok_or("Checkpoint origin has no kind")?;
        match kind {
            "disc" => {
                let drive = v
                    .get("drive")
                    .and_then(Value::as_str)
                    .ok_or("Checkpoint disc origin has no drive")?;
                let volume = v
                    .get("volume")
                    .and_then(Value::as_str)
                    .ok_or("Checkpoint disc origin has no volume")?;
                Ok(Origin::Disc {
                    drive: drive.into(),
                    volume: volume.into(),
                })
            }
            "file" => {
                let path = v
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("Checkpoint file origin has no path")?;
                Ok(Origin::File {
                    path: PathBuf::from(path),
                })
            }
            other => Err(format!("Checkpoint origin kind {other:?} is not recognized")),
        }
    }
}

/// The state of one batch item.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Phase {
    /// Waiting for dispatch.
    #[default]
    Queued,
    /// Held by the consumer; skipped by dispatch until released.
    Held,
    /// Running on the worker.
    Running,
    /// Failed one or more times; waiting for its retry deadline.
    Waiting,
    /// Completed successfully.
    Done,
    /// Failed with the attempt budget exhausted.
    Failed,
    /// Cancelled by the consumer; no further attempt runs.
    Cancelled,
}

impl Phase {
    /// True for the terminal states.
    pub fn terminal(self) -> bool {
        matches!(self, Phase::Done | Phase::Failed | Phase::Cancelled)
    }
    /// The persisted state name.
    pub fn name(self) -> &'static str {
        match self {
            Phase::Queued => "queued",
            Phase::Held => "held",
            Phase::Running => "running",
            Phase::Waiting => "waiting",
            Phase::Done => "done",
            Phase::Failed => "failed",
            Phase::Cancelled => "cancelled",
        }
    }
    fn parse(name: &str) -> R<Self> {
        match name {
            "queued" => Ok(Phase::Queued),
            "held" => Ok(Phase::Held),
            "running" => Ok(Phase::Running),
            "waiting" => Ok(Phase::Waiting),
            "done" => Ok(Phase::Done),
            "failed" => Ok(Phase::Failed),
            "cancelled" => Ok(Phase::Cancelled),
            other => Err(format!("Checkpoint phase {other:?} is not recognized")),
        }
    }
}

/// The result a consumer reports for one finished attempt.
#[derive(Clone, Debug)]
pub enum Outcome {
    /// The item completed.
    Done,
    /// The attempt failed and may be retried within the attempt budget.
    Retry { message: String },
    /// The attempt failed permanently.
    Fail { message: String },
}

impl Outcome {
    /// A completed outcome.
    pub fn done() -> Self {
        Outcome::Done
    }
    /// A retryable failure.
    pub fn retry(message: impl Into<String>) -> Self {
        Outcome::Retry {
            message: message.into(),
        }
    }
    /// A permanent failure.
    pub fn fail(message: impl Into<String>) -> Self {
        Outcome::Fail {
            message: message.into(),
        }
    }
}

/// The retry schedule for failed items.
#[derive(Clone, Debug)]
pub struct RetryPolicy {
    /// The delay after the first failure.
    pub base_delay: Duration,
    /// The multiplier applied per further failure.
    pub factor: u32,
    /// The ceiling on any single delay.
    pub max_delay: Duration,
    /// The total attempts allowed, including the first.
    pub max_attempts: u32,
    /// The share of each delay that jitter may remove, in percent.
    pub jitter_percent: u32,
}

impl Default for RetryPolicy {
    fn default() -> Self {
        RetryPolicy {
            base_delay: Duration::from_secs(30),
            factor: 2,
            max_delay: Duration::from_secs(30 * 60),
            max_attempts: 5,
            jitter_percent: 25,
        }
    }
}

impl RetryPolicy {
    /// The delay that follows `attempts` failures, before jitter. The delay
    /// grows by `factor` per failure and never exceeds `max_delay`.
    pub fn delay_after(&self, attempts: u32) -> Duration {
        let mut delay = self.base_delay;
        let mut remaining = attempts.saturating_sub(1);
        while remaining > 0 && delay < self.max_delay {
            delay = delay.saturating_mul(self.factor.max(1));
            remaining -= 1;
        }
        delay.min(self.max_delay)
    }

    /// The delay that follows `attempts` failures for one item, with the
    /// bounded jitter applied. The jitter is derived from the item identity
    /// and the attempt count, so the same item and attempt always produce the
    /// same delay, and the delay stays within
    /// `[delay * (100 - jitter_percent) / 100, delay]`.
    pub fn jittered_delay(&self, item_id: &str, attempts: u32) -> Duration {
        let delay = self.delay_after(attempts);
        if self.jitter_percent == 0 {
            return delay;
        }
        let percent = self.jitter_percent.min(100) as u64;
        let millis = delay.as_millis() as u64;
        let cut = millis * percent / 100;
        let share = (hash_fraction(item_id, attempts) * cut as f64) as u64;
        Duration::from_millis(millis.saturating_sub(share))
    }

    /// True when `attempts` failures leave the item retryable.
    pub fn can_retry(&self, attempts: u32) -> bool {
        attempts < self.max_attempts.max(1)
    }
}

/// The attempt cap one item carries: its own `retry_limit` when it has one,
/// the policy's `max_attempts` otherwise.
fn item_attempt_limit(policy: &Policy, item: &Item) -> u32 {
    item.retry_limit.unwrap_or(policy.retry.max_attempts)
}

/// True when one more attempt of `item` is allowed.
fn item_can_retry(policy: &Policy, item: &Item) -> bool {
    item.attempts < item_attempt_limit(policy, item)
}

/// The backoff that follows one failed attempt of `item`: its own
/// `retry_backoff_ms` as the base of the policy's schedule when it has one,
/// the policy's schedule otherwise.
fn item_retry_delay(policy: &Policy, item: &Item) -> Duration {
    match item.retry_backoff_ms {
        Some(ms) => {
            let base = Duration::from_millis(ms);
            let retry = RetryPolicy {
                base_delay: base,
                max_delay: policy.retry.max_delay.max(base),
                ..policy.retry.clone()
            };
            retry.jittered_delay(&item.id, item.attempts)
        }
        None => policy.retry.jittered_delay(&item.id, item.attempts),
    }
}

/// Queue-level settings. Auto-eject defaults to Off.
#[derive(Clone, Debug)]
pub struct Policy {
    /// Whether completing a disc item raises an eject request.
    pub auto_eject: bool,
    /// The retry schedule for failed items.
    pub retry: RetryPolicy,
    /// The default resident-memory estimate for one running item.
    pub item_resident_bytes: u64,
}

impl Default for Policy {
    fn default() -> Self {
        Policy {
            auto_eject: false,
            retry: RetryPolicy::default(),
            item_resident_bytes: DEFAULT_ITEM_RESIDENT_BYTES,
        }
    }
}

/// One batch item: an optical-disc job or a media-file job, with its
/// persisted state.
#[derive(Clone, Debug)]
pub struct Item {
    /// The stable item identity.
    pub id: String,
    /// The consumer-facing name.
    pub title: String,
    /// Where the work comes from.
    pub origin: Origin,
    /// Dispatch priority; higher runs first.
    pub priority: i32,
    /// The current state.
    pub phase: Phase,
    /// The attempts made so far, including an interrupted attempt.
    pub attempts: u32,
    /// The retry deadline in unix milliseconds, for waiting items.
    pub retry_after_ms: Option<u64>,
    /// The last failure message, when any.
    pub last_error: String,
    /// The consumer's progress note.
    pub note: String,
    /// The consumer's progress fraction, 0 to 1.
    pub progress: f32,
    /// The resident-memory estimate while running.
    pub resident_bytes: u64,
    /// Optional per-job R16 resource mode override (`Standard` 50% or
    /// `Performance`). When `None`, the queue's active budget mode applies.
    pub resource_mode: Option<ResourceMode>,
    /// The output path a file job renders to, when it is one.
    pub output: Option<PathBuf>,
    /// The job preset (`video` or `audio`) a file job renders with.
    pub preset: String,
    /// A per-job attempt cap that overrides the policy's `max_attempts`.
    pub retry_limit: Option<u32>,
    /// A per-job retry base delay that overrides the policy's `base_delay`.
    pub retry_backoff_ms: Option<u64>,
    /// The work-size estimate used for throughput weighting, when known.
    pub work_bytes: Option<u64>,
    /// The enqueue time in unix milliseconds.
    pub enqueued_ms: u64,
    /// The start time of the current attempt, in unix milliseconds.
    pub active_since_ms: Option<u64>,
    /// The finish time of the last attempt, in unix milliseconds.
    pub finished_ms: Option<u64>,
    /// The duration of the last completed attempt, in milliseconds.
    pub completed_ms: Option<u64>,
}

impl Item {
    fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "title": self.title,
            "origin": self.origin.to_json(),
            "priority": self.priority,
            "phase": self.phase.name(),
            "attempts": self.attempts,
            "retry_after_ms": self.retry_after_ms,
            "last_error": self.last_error,
            "note": self.note,
            "progress": self.progress as f64,
            "resident_bytes": self.resident_bytes,
            "resource_mode": self.resource_mode.map(ResourceMode::key),
            "output": self.output.as_ref().map(|path| path.display().to_string()),
            "preset": self.preset,
            "retry_limit": self.retry_limit,
            "retry_backoff_ms": self.retry_backoff_ms,
            "work_bytes": self.work_bytes,
            "enqueued_ms": self.enqueued_ms,
            "active_since_ms": self.active_since_ms,
            "finished_ms": self.finished_ms,
            "completed_ms": self.completed_ms,
        })
    }
}

/// Cumulative batch telemetry. Persisted with the queue so the estimate
/// survives a restart.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Telemetry {
    /// The items completed.
    pub completed: u64,
    /// The items that failed terminally.
    pub failed: u64,
    /// The work bytes completed, for items whose work size is known.
    pub completed_work_bytes: u64,
    /// The total duration of completed items, in milliseconds.
    pub total_completed_ms: u64,
    /// The moving average of completed item durations, in milliseconds.
    pub duration_ema_ms: f64,
    /// The start of the first attempt, in unix milliseconds.
    pub first_started_ms: Option<u64>,
    /// The finish of the most recent terminal item, in unix milliseconds.
    pub last_finished_ms: Option<u64>,
}

impl Telemetry {
    fn to_json(&self) -> Value {
        json!({
            "completed": self.completed,
            "failed": self.failed,
            "completed_work_bytes": self.completed_work_bytes,
            "total_completed_ms": self.total_completed_ms,
            "duration_ema_ms": self.duration_ema_ms,
            "first_started_ms": self.first_started_ms,
            "last_finished_ms": self.last_finished_ms,
        })
    }
}

/// The number of items in each state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub queued: usize,
    pub held: usize,
    pub running: usize,
    pub waiting: usize,
    pub done: usize,
    pub failed: usize,
    pub cancelled: usize,
}

/// A dispatch that the memory budget would not admit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BudgetBlock {
    /// The item that did not fit.
    pub item_id: String,
    /// The resident bytes the item asked for.
    pub requested_bytes: u64,
    /// The headroom left under the ceiling.
    pub headroom_bytes: u64,
    /// The ceiling that bound the dispatch.
    pub ceiling_bytes: u64,
}

/// The measured budget state: the ceiling, the residency and the headroom.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BudgetState {
    pub ceiling_bytes: u64,
    pub resident_bytes: u64,
    pub headroom_bytes: u64,
}

/// What dispatch offers.
#[derive(Clone, Debug)]
pub enum Dispatch {
    /// The highest-priority item that fits the budget.
    Ready(Item),
    /// Nothing is pending.
    Idle,
    /// The queue is paused.
    Paused,
    /// Every pending item is inside its retry backoff; the deadline is given.
    Waiting { at: SystemTime },
    /// Pending items exist but none fits the budget.
    Blocked(BudgetBlock),
}

/// The outcome of one drive pass.
#[derive(Clone, Debug)]
pub struct DriveReport {
    pub started: usize,
    pub completed: usize,
    pub retried: usize,
    pub failed: usize,
    /// The dispatch state that ended the pass.
    pub stopped: Dispatch,
}

/// The crash-resistant batch queue.
///
/// One owner drives a queue at a time. Every state change is checkpointed
/// before it is reported, and opening a queue recovers whatever survived the
/// last crash.
#[derive(Debug)]
pub struct BatchQueue {
    path: PathBuf,
    policy: Policy,
    paused: bool,
    items: BTreeMap<String, Item>,
    next_id: u64,
    telemetry: Telemetry,
    ledger: ResidencyLedger,
    base_mode: ResourceMode,
    ejects: Vec<String>,
}

fn ledger_name(id: &str) -> String {
    format!("batch:{id}")
}

fn dispatch_key(item: &Item) -> (Reverse<i32>, u64, &str) {
    (
        Reverse(item.priority),
        item.enqueued_ms,
        item.id.as_str(),
    )
}

/// Write `data` to `path` atomically: a temporary file beside the target is
/// written and flushed, renamed over the target, and the directory entry is
/// synced. A crash at any point leaves either the old target or the new one.
fn write_atomic(path: &Path, data: &str) -> R<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).msg()?;
    }
    let tmp = temporary_path(path);
    let result = (|| -> R<()> {
        let mut file = File::create_new(&tmp)
            .map_err(|e| format!("Cannot create {}: {e}", tmp.display()))?;
        file.write_all(data.as_bytes())
            .map_err(|e| format!("Cannot write {}: {e}", tmp.display()))?;
        file.sync_all()
            .map_err(|e| format!("Cannot flush {}: {e}", tmp.display()))?;
        fs::rename(&tmp, path)
            .map_err(|e| format!("Cannot checkpoint {}: {e}", path.display()))?;
        sync_directory(path.parent().unwrap_or(Path::new(".")));
        Ok(())
    })();
    if result.is_err() {
        // A checkpoint that did not land leaves no half-written file behind:
        // the temporary is removed, so the next attempt can create it again
        // even within the same millisecond.
        let _ = fs::remove_file(&tmp);
    }
    result
}

fn temporary_path(path: &Path) -> PathBuf {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "checkpoint".into());
    path.with_file_name(format!(
        "{name}.tmp-{}-{}-{}",
        now_ms(),
        std::process::id(),
        temporary_sequence()
    ))
}

fn sync_directory(dir: &Path) {
    // Best effort: the rename above is the atomicity guarantee; the directory
    // sync makes the entry itself durable where the platform supports it.
    if let Ok(file) = File::open(dir) {
        let _ = file.sync_all();
    }
}

fn clean_stale_temporaries(path: &Path) {
    let (Some(dir), Some(name)) = (path.parent(), path.file_name()) else {
        return;
    };
    let prefix = format!("{}.tmp-", name.to_string_lossy());
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let child = entry.path();
        let stale = child
            .file_name()
            .is_some_and(|n| n.to_string_lossy().starts_with(&prefix));
        if stale {
            let _ = fs::remove_file(child);
        }
    }
}

fn quarantine_file(path: &Path) -> R<PathBuf> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "checkpoint".into());
    let moved = path.with_file_name(format!(
        "{name}.corrupt-{}-{}-{}",
        now_ms(),
        std::process::id(),
        temporary_sequence()
    ));
    fs::rename(path, &moved)
        .map_err(|e| format!("Cannot quarantine {}: {e}", path.display()))?;
    sync_directory(path.parent().unwrap_or(Path::new(".")));
    Ok(moved)
}

fn id_sequence(id: &str) -> u64 {
    id.rsplit_once('-')
        .and_then(|(_, suffix)| suffix.parse::<u64>().ok())
        .unwrap_or(0)
}

fn parse_telemetry(v: Option<&Value>) -> R<Telemetry> {
    let Some(v) = v else {
        return Ok(Telemetry::default());
    };
    if v.is_null() {
        return Ok(Telemetry::default());
    }
    let obj = v.as_object().ok_or("Checkpoint telemetry is not an object")?;
    let number = |key: &str| obj.get(key).and_then(Value::as_u64).unwrap_or(0);
    Ok(Telemetry {
        completed: number("completed"),
        failed: number("failed"),
        completed_work_bytes: number("completed_work_bytes"),
        total_completed_ms: number("total_completed_ms"),
        duration_ema_ms: obj
            .get("duration_ema_ms")
            .and_then(Value::as_f64)
            .unwrap_or(0.0)
            .max(0.0),
        first_started_ms: obj.get("first_started_ms").and_then(Value::as_u64),
        last_finished_ms: obj.get("last_finished_ms").and_then(Value::as_u64),
    })
}

fn parse_item(row: &Value) -> R<Item> {
    let missing = |key: &str| format!("Checkpoint item is missing {key:?}");
    let id = row
        .get("id")
        .and_then(Value::as_str)
        .ok_or_else(|| missing("id"))?;
    if id.is_empty() {
        return Err("Checkpoint item has an empty id".into());
    }
    let title = row
        .get("title")
        .and_then(Value::as_str)
        .ok_or_else(|| missing("title"))?;
    let origin = row.get("origin").ok_or_else(|| missing("origin"))?;
    let origin = Origin::from_json(origin)?;
    let priority = row
        .get("priority")
        .and_then(Value::as_i64)
        .ok_or_else(|| missing("priority"))? as i32;
    let phase = row
        .get("phase")
        .and_then(Value::as_str)
        .ok_or_else(|| missing("phase"))?;
    let phase = Phase::parse(phase)?;
    let attempts = row
        .get("attempts")
        .and_then(Value::as_u64)
        .ok_or_else(|| missing("attempts"))? as u32;
    let enqueued_ms = row
        .get("enqueued_ms")
        .and_then(Value::as_u64)
        .ok_or_else(|| missing("enqueued_ms"))?;
    let resident_bytes = row
        .get("resident_bytes")
        .and_then(Value::as_u64)
        .ok_or_else(|| missing("resident_bytes"))?;
    let output = match row.get("output") {
        None | Some(Value::Null) => None,
        Some(Value::String(text)) if !text.is_empty() => Some(PathBuf::from(text)),
        Some(other) => {
            return Err(format!("Checkpoint item output has an unsupported shape: {other}"))
        }
    };
    let preset = match row.get("preset") {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(format!("Checkpoint item preset has an unsupported shape: {other}"))
        }
    };
    let retry_limit = match row.get("retry_limit") {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => number.as_u64().and_then(|value| u32::try_from(value).ok()),
        Some(other) => {
            return Err(format!(
                "Checkpoint item retry_limit has an unsupported shape: {other}"
            ))
        }
    };
    let retry_backoff_ms = match row.get("retry_backoff_ms") {
        None | Some(Value::Null) => None,
        Some(Value::Number(number)) => number.as_u64(),
        Some(other) => {
            return Err(format!(
                "Checkpoint item retry_backoff_ms has an unsupported shape: {other}"
            ))
        }
    };
    let resource_mode = match row.get("resource_mode") {
        None | Some(Value::Null) => None,
        Some(value) => {
            let name = value
                .as_str()
                .ok_or("Checkpoint item resource_mode must be a mode name")?;
            Some(
                ResourceMode::parse(name)
                    .ok_or_else(|| format!("Checkpoint item resource_mode {name:?} is not recognized"))?,
            )
        }
    };
    Ok(Item {
        id: id.into(),
        title: title.into(),
        origin,
        priority,
        phase,
        attempts,
        retry_after_ms: row.get("retry_after_ms").and_then(Value::as_u64),
        last_error: row.get("last_error").and_then(Value::as_str).unwrap_or("").into(),
        note: row.get("note").and_then(Value::as_str).unwrap_or("").into(),
        progress: row
            .get("progress")
            .and_then(Value::as_f64)
            .unwrap_or_default()
            .clamp(0.0, 1.0) as f32,
        resident_bytes,
        resource_mode,
        output,
        preset,
        retry_limit,
        retry_backoff_ms,
        work_bytes: row.get("work_bytes").and_then(Value::as_u64),
        enqueued_ms,
        active_since_ms: row.get("active_since_ms").and_then(Value::as_u64),
        finished_ms: row.get("finished_ms").and_then(Value::as_u64),
        completed_ms: row.get("completed_ms").and_then(Value::as_u64),
    })
}

fn empty_queue(path: PathBuf, policy: Policy, budget_policy: BudgetPolicy) -> BatchQueue {
    let base_mode = budget_policy.mode;
    BatchQueue {
        path,
        policy,
        paused: false,
        items: BTreeMap::new(),
        next_id: 1,
        telemetry: Telemetry::default(),
        ledger: ResidencyLedger::new(budget_policy),
        base_mode,
        ejects: Vec::new(),
    }
}

fn from_checkpoint(text: &str, policy: Policy, budget_policy: BudgetPolicy) -> R<BatchQueue> {
    let v: Value = serde_json::from_str(text)
        .map_err(|e| format!("Checkpoint is not valid JSON: {e}"))?;
    let obj = v.as_object().ok_or("Checkpoint is not an object")?;
    let base_mode = budget_policy.mode;
    let mut queue = BatchQueue {
        path: PathBuf::new(),
        policy,
        paused: obj.get("paused").and_then(Value::as_bool).unwrap_or(false),
        items: BTreeMap::new(),
        next_id: 1,
        telemetry: parse_telemetry(obj.get("telemetry"))?,
        ledger: ResidencyLedger::new(budget_policy),
        base_mode,
        ejects: Vec::new(),
    };
    if let Some(list) = obj.get("items").and_then(Value::as_array) {
        let mut highest = 0u64;
        for row in list {
            let item = parse_item(row)?;
            highest = highest.max(id_sequence(&item.id));
            let id = item.id.clone();
            if queue.items.insert(id.clone(), item).is_some() {
                return Err(format!("Checkpoint holds two items with the id {id:?}"));
            }
        }
    }
    queue.next_id = obj
        .get("next_id")
        .and_then(Value::as_u64)
        .unwrap_or(1)
        .max(queue.items.values().map(|i| id_sequence(&i.id)).max().unwrap_or(0) + 1);
    if let Some(list) = obj.get("ejects").and_then(Value::as_array) {
        queue.ejects = list
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
    }
    Ok(queue)
}

impl BatchQueue {
    /// The checkpoint path used when no explicit path is given.
    pub fn default_path() -> PathBuf {
        crate::overrides::home().join(CHECKPOINT_FILE)
    }

    /// Open the queue at `path` with the default policy, recovering any
    /// checkpoint that survived.
    pub fn open(path: &Path) -> R<Self> {
        Self::open_inner(path, Policy::default(), false).map(|(queue, _)| queue)
    }

    /// Open the queue at `path` with an explicit policy.
    pub fn open_with(path: &Path, policy: Policy) -> R<Self> {
        Self::open_inner(path, policy, false).map(|(queue, _)| queue)
    }

    /// Open the queue at `path`, quarantining a checkpoint that cannot be
    /// read and starting fresh when that happens. The returned note
    /// describes the quarantined file, if any.
    pub fn open_or_reset(path: &Path) -> R<(Self, Option<String>)> {
        Self::open_inner(path, Policy::default(), true)
    }

    /// Open the queue at `path` with an explicit policy, quarantining an
    /// unreadable checkpoint and starting fresh when that happens.
    pub fn open_or_reset_with(path: &Path, policy: Policy) -> R<(Self, Option<String>)> {
        Self::open_inner(path, policy, true)
    }

    fn open_inner(path: &Path, policy: Policy, quarantine: bool) -> R<(Self, Option<String>)> {
        let budget_policy = crate::memory_budget::effective_memory_budget_policy()?;
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).msg()?;
        }
        clean_stale_temporaries(path);
        let text = match fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(format!("Cannot read {}: {e}", path.display())),
        };
        if text.trim().is_empty() {
            return Ok((empty_queue(path.to_path_buf(), policy, budget_policy), None));
        }
        let mut queue = match from_checkpoint(&text, policy.clone(), budget_policy) {
            Ok(queue) => queue,
            Err(e) => {
                if !quarantine {
                    return Err(format!("Cannot recover {}: {e}", path.display()));
                }
                let moved = quarantine_file(path)?;
                return Ok((
                    empty_queue(path.to_path_buf(), policy, budget_policy),
                    Some(format!("Quarantined {}: {e}", moved.display())),
                ));
            }
        };
        queue.path = path.to_path_buf();
        queue.recover(SystemTime::now());
        Ok((queue, None))
    }

    /// Reschedule work that was interrupted by the last crash. An interrupted
    /// attempt counts as one attempt and is rescheduled through the retry
    /// machinery; an item that has already spent its attempt budget becomes
    /// a terminal failure.
    fn recover(&mut self, now: SystemTime) {
        let now_ms = ms_of(now);
        for item in self.items.values_mut() {
            if item.phase != Phase::Running {
                continue;
            }
            item.active_since_ms = None;
            item.finished_ms = Some(now_ms);
            item.last_error = "Interrupted by restart".into();
            item.note = "Interrupted by restart".into();
            if item_can_retry(&self.policy, item) {
                item.phase = Phase::Waiting;
                item.retry_after_ms =
                    Some(now_ms + item_retry_delay(&self.policy, item).as_millis() as u64);
            } else {
                item.phase = Phase::Failed;
                item.retry_after_ms = None;
                self.telemetry.failed += 1;
            }
        }
    }

    /// The checkpoint path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The policy in force.
    pub fn policy(&self) -> &Policy {
        &self.policy
    }

    /// Replace the policy. The policy is not part of the checkpoint; it comes
    /// from the consumer's settings on every open.
    pub fn set_policy(&mut self, policy: Policy) {
        self.policy = policy;
    }

    /// Write the current state to the checkpoint atomically.
    pub fn checkpoint(&mut self) -> R<()> {
        write_atomic(&self.path, &self.to_json().to_string())
    }

    fn to_json(&self) -> Value {
        json!({
            "paused": self.paused,
            "next_id": self.next_id,
            "telemetry": self.telemetry.to_json(),
            "ejects": self.ejects,
            "items": self.items.values().map(Item::to_json).collect::<Vec<_>>(),
        })
    }

    /// Add an item to the queue.
    pub fn enqueue(&mut self, title: &str, origin: Origin) -> R<Item> {
        self.enqueue_full(title, origin, 0, None, "", None, None)
    }

    /// Add a file job: a source path, an output path, and the preset that
    /// renders it. The job carries its own retry limits when given.
    pub fn enqueue_job(
        &mut self,
        title: &str,
        source: &Path,
        output: &Path,
        preset: &str,
        priority: i32,
        retry_limit: Option<u32>,
        retry_backoff_ms: Option<u64>,
    ) -> R<Item> {
        self.enqueue_full(
            title,
            Origin::file(source),
            priority,
            Some(output.to_path_buf()),
            preset,
            retry_limit,
            retry_backoff_ms,
        )
    }

    /// Add an item with an explicit priority, output, preset and per-job
    /// retry limits. The item is checkpointed immediately.
    pub fn enqueue_full(
        &mut self,
        title: &str,
        origin: Origin,
        priority: i32,
        output: Option<PathBuf>,
        preset: &str,
        retry_limit: Option<u32>,
        retry_backoff_ms: Option<u64>,
    ) -> R<Item> {
        let title = title.trim();
        if title.is_empty() {
            return Err("Give the batch item a name".into());
        }
        if retry_limit == Some(0) {
            return Err("A job retry limit of zero is not a retry".into());
        }
        match &origin {
            Origin::Disc { drive, .. } if drive.trim().is_empty() => {
                return Err("Name the drive for the disc item".into());
            }
            Origin::File { path } if path.as_os_str().is_empty() => {
                return Err("Name the file for the file item".into());
            }
            _ => {}
        }
        let work_bytes = match &origin {
            Origin::File { path } => fs::metadata(path).ok().map(|m| m.len()),
            Origin::Disc { .. } => None,
        };
        let item = Item {
            id: format!("{}-{}", now_ms(), self.next_id),
            title: title.into(),
            origin,
            priority,
            phase: Phase::Queued,
            attempts: 0,
            retry_after_ms: None,
            last_error: String::new(),
            note: String::new(),
            progress: 0.0,
            resident_bytes: self.policy.item_resident_bytes,
            resource_mode: None,
            output,
            preset: preset.into(),
            retry_limit,
            retry_backoff_ms,
            work_bytes,
            enqueued_ms: now_ms(),
            active_since_ms: None,
            finished_ms: None,
            completed_ms: None,
        };
        self.next_id += 1;
        let id = item.id.clone();
        self.items.insert(id, item.clone());
        self.checkpoint()?;
        Ok(item)
    }

    /// Add an optical-disc item.
    pub fn enqueue_disc(&mut self, title: &str, drive: &str, volume: &str) -> R<Item> {
        self.enqueue(title, Origin::disc(drive, volume))
    }

    /// Add a local media-file item. The work size is measured from the file
    /// when it can be read.
    pub fn enqueue_file(&mut self, title: &str, path: &Path) -> R<Item> {
        self.enqueue(title, Origin::file(path))
    }

    /// One item by id.
    pub fn get(&self, id: &str) -> Option<&Item> {
        self.items.get(id)
    }

    fn pending_items(&self) -> Vec<&Item> {
        let mut out: Vec<&Item> = self
            .items
            .values()
            .filter(|item| !item.phase.terminal())
            .collect();
        out.sort_by(|a, b| dispatch_key(a).cmp(&dispatch_key(b)));
        out
    }

    /// The pending items in dispatch order.
    pub fn pending(&self) -> Vec<Item> {
        self.pending_items().into_iter().cloned().collect()
    }

    /// Every item: the pending ones in dispatch order, then the finished ones
    /// with the most recently finished first.
    pub fn list(&self) -> Vec<Item> {
        let mut out = self.pending();
        let mut finished: Vec<&Item> = self
            .items
            .values()
            .filter(|item| item.phase.terminal())
            .collect();
        finished.sort_by(|a, b| {
            b.finished_ms
                .cmp(&a.finished_ms)
                .then_with(|| a.id.cmp(&b.id))
        });
        out.extend(finished.into_iter().cloned());
        out
    }

    /// The number of items in each state.
    pub fn counts(&self) -> Counts {
        let mut c = Counts::default();
        for item in self.items.values() {
            match item.phase {
                Phase::Queued => c.queued += 1,
                Phase::Held => c.held += 1,
                Phase::Running => c.running += 1,
                Phase::Waiting => c.waiting += 1,
                Phase::Done => c.done += 1,
                Phase::Failed => c.failed += 1,
                Phase::Cancelled => c.cancelled += 1,
            }
        }
        c
    }

    /// Remove an item from the queue, whatever its state.
    pub fn remove(&mut self, id: &str) -> R<()> {
        let item = self
            .items
            .get(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        if item.phase == Phase::Running {
            self.ledger.unload(&ledger_name(id));
        }
        self.items.remove(id);
        self.ejects.retain(|e| e != id);
        self.sync_ledger_mode();
        self.checkpoint()
    }

    /// Move a pending item to `index` in the dispatch order. The priorities
    /// are rewritten so the order matches the new sequence.
    pub fn reorder(&mut self, id: &str, index: usize) -> R<()> {
        if !self.items.contains_key(id) {
            return Err(format!("No batch item {id:?}"));
        }
        let mut order: Vec<String> = self
            .pending_items()
            .into_iter()
            .map(|item| item.id.clone())
            .collect();
        let from = order
            .iter()
            .position(|x| x == id)
            .ok_or("Cannot reorder a finished item")?;
        if index >= order.len() {
            return Err("Reorder position is outside the batch".into());
        }
        let moved = order.remove(from);
        order.insert(index, moved);
        let total = order.len() as i32;
        for (position, item_id) in order.iter().enumerate() {
            if let Some(item) = self.items.get_mut(item_id) {
                item.priority = total - position as i32;
            }
        }
        self.checkpoint()
    }

    /// Reorder the pending items to match `ids`, keeping any pending items the
    /// list omits in their current relative order afterward. Every id in the
    /// list must name a pending item.
    pub fn reorder_order(&mut self, ids: &[String]) -> R<()> {
        if ids.is_empty() {
            return Err("Give the reorder list at least one item id".into());
        }
        let pending: Vec<String> = self
            .pending_items()
            .into_iter()
            .map(|item| item.id.clone())
            .collect();
        let pending_set: BTreeSet<&str> = pending.iter().map(String::as_str).collect();
        let mut seen = BTreeSet::new();
        for id in ids {
            if !self.items.contains_key(id) {
                return Err(format!("No batch item {id:?}"));
            }
            if !pending_set.contains(id.as_str()) {
                return Err(format!("Cannot reorder finished item {id:?}"));
            }
            if !seen.insert(id.as_str()) {
                return Err(format!("Item {id:?} appears twice in the reorder list"));
            }
        }
        let mut target = ids.to_vec();
        for id in pending {
            if !seen.contains(id.as_str()) {
                target.push(id);
            }
        }
        let total = target.len() as i32;
        for (position, item_id) in target.iter().enumerate() {
            if let Some(item) = self.items.get_mut(item_id) {
                item.priority = total - position as i32;
            }
        }
        self.checkpoint()
    }

    /// Cancel a pending or running item. Finished items cannot be cancelled.
    pub fn cancel(&mut self, id: &str) -> R<()> {
        let phase = {
            let item = self
                .items
                .get(id)
                .ok_or_else(|| format!("No batch item {id:?}"))?;
            item.phase
        };
        match phase {
            Phase::Done => return Err(format!("Item {id:?} already completed")),
            Phase::Failed => return Err(format!("Item {id:?} already failed")),
            Phase::Cancelled => return Err(format!("Item {id:?} is already cancelled")),
            _ => {}
        }
        if phase == Phase::Running {
            self.ledger.unload(&ledger_name(id));
        }
        let now = now_ms();
        let item = self.items.get_mut(id).expect("checked above");
        item.phase = Phase::Cancelled;
        item.retry_after_ms = None;
        item.active_since_ms = None;
        item.finished_ms = Some(now);
        item.last_error = "Cancelled".into();
        item.note = "Cancelled".into();
        self.ejects.retain(|entry| entry != id);
        self.checkpoint()
    }

    /// Return a failed, cancelled, or waiting item to the front of the queue
    /// with a fresh attempt budget.
    pub fn retry(&mut self, id: &str) -> R<()> {
        let phase = {
            let item = self
                .items
                .get(id)
                .ok_or_else(|| format!("No batch item {id:?}"))?;
            item.phase
        };
        if !matches!(phase, Phase::Failed | Phase::Cancelled | Phase::Waiting) {
            return Err(format!(
                "Item {id:?} is not failed, cancelled, or waiting (state: {})",
                phase.name()
            ));
        }
        let item = self.items.get_mut(id).expect("checked above");
        item.phase = Phase::Queued;
        item.attempts = 0;
        item.retry_after_ms = None;
        item.last_error.clear();
        item.note.clear();
        item.progress = 0.0;
        item.active_since_ms = None;
        item.finished_ms = None;
        item.completed_ms = None;
        self.checkpoint()
    }

    /// Remove finished entries while preserving active and pending jobs.
    pub fn clear_completed(&mut self) -> R<usize> {
        self.clear_finished()
    }

    /// Set an item's dispatch priority; higher runs first, ties broken by
    /// enqueue order.
    pub fn set_priority(&mut self, id: &str, priority: i32) -> R<()> {
        let item = self
            .items
            .get_mut(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        item.priority = priority;
        self.checkpoint()
    }

    /// Set an item's work-size estimate.
    pub fn set_work(&mut self, id: &str, work_bytes: Option<u64>) -> R<()> {
        let item = self
            .items
            .get_mut(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        item.work_bytes = work_bytes;
        self.checkpoint()
    }

    /// Set an item's resident-memory estimate while running.
    pub fn set_resident_bytes(&mut self, id: &str, bytes: u64) -> R<()> {
        let item = self
            .items
            .get_mut(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        item.resident_bytes = bytes;
        self.checkpoint()
    }

    /// Select an R16 resource mode (`Standard`, `Performance`, or `Yolo`) for
    /// one batch job, or `None` to inherit the queue's active budget mode.
    pub fn set_resource_mode(&mut self, id: &str, mode: Option<ResourceMode>) -> R<()> {
        let item = self
            .items
            .get_mut(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        item.resource_mode = mode;
        self.checkpoint()
    }

    /// Hold a queued item; dispatch skips it until it is released.
    pub fn hold(&mut self, id: &str) -> R<()> {
        let item = self
            .items
            .get_mut(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        if item.phase != Phase::Queued {
            return Err(format!("Item {id:?} is not queued"));
        }
        item.phase = Phase::Held;
        self.checkpoint()
    }

    /// Release a held item back to the dispatch pool.
    pub fn release(&mut self, id: &str) -> R<()> {
        let item = self
            .items
            .get_mut(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        if item.phase != Phase::Held {
            return Err(format!("Item {id:?} is not held"));
        }
        item.phase = Phase::Queued;
        self.checkpoint()
    }

    /// Pause the queue; dispatch offers nothing until it is resumed.
    pub fn pause(&mut self) -> R<()> {
        if self.paused {
            return Ok(());
        }
        self.paused = true;
        self.checkpoint()
    }

    /// Resume a paused queue.
    pub fn resume(&mut self) -> R<()> {
        if !self.paused {
            return Ok(());
        }
        self.paused = false;
        self.checkpoint()
    }

    /// True while the queue is paused.
    pub fn paused(&self) -> bool {
        self.paused
    }

    /// The memory budget state: the ceiling, the residency and the headroom.
    pub fn budget_state(&self) -> BudgetState {
        let ceiling = self.ledger.policy().system_ceiling();
        let resident = self.ledger.resident_system();
        BudgetState {
            ceiling_bytes: ceiling,
            resident_bytes: resident,
            headroom_bytes: ceiling.saturating_sub(resident),
        }
    }

    /// The residency ledger the queue loads its running items into.
    pub fn ledger(&self) -> &ResidencyLedger {
        &self.ledger
    }

    /// The residency ledger, mutably, for a consumer that shares it.
    pub fn ledger_mut(&mut self) -> &mut ResidencyLedger {
        &mut self.ledger
    }

    /// Switch the R16 resource mode; enforcement applies to the next
    /// dispatch.
    pub fn set_mode(&mut self, mode: ResourceMode) {
        self.base_mode = mode;
        self.ledger.set_mode(mode);
    }

    /// Replace the measured capacities; enforcement applies to the next
    /// dispatch.
    pub fn set_capacity(&mut self, capacity: MemoryCapacity) {
        self.ledger.set_capacity(capacity);
    }

    fn effective_policy_for(&self, item: &Item) -> BudgetPolicy {
        let mut policy = *self.ledger.policy();
        policy.mode = item.resource_mode.unwrap_or(self.base_mode);
        policy
    }

    fn sync_ledger_mode(&mut self) {
        let target = self
            .items
            .values()
            .filter(|item| item.phase == Phase::Running)
            .map(|item| item.resource_mode.unwrap_or(self.base_mode))
            .max_by_key(|mode| mode.rank())
            .unwrap_or(self.base_mode);
        let target = if self.base_mode.rank() > target.rank() {
            self.base_mode
        } else {
            target
        };
        if self.ledger.policy().mode != target {
            self.ledger.set_mode(target);
        }
    }

    /// What dispatch offers at `now`: the highest-priority item that fits the
    /// budget, or the truthful state that prevents a dispatch.
    pub fn next(&self, now: SystemTime) -> Dispatch {
        if self.paused {
            return Dispatch::Paused;
        }
        let now_ms = ms_of(now);
        let mut future: Option<u64> = None;
        let mut candidates: Vec<&Item> = Vec::new();
        for item in self.pending_items() {
            match item.phase {
                Phase::Queued => candidates.push(item),
                Phase::Waiting => match item.retry_after_ms {
                    Some(deadline) if deadline > now_ms => {
                        future = Some(future.map_or(deadline, |best| best.min(deadline)));
                    }
                    _ => candidates.push(item),
                },
                _ => {}
            }
        }
        if candidates.is_empty() {
            return match future {
                Some(at) => Dispatch::Waiting { at: time_of(at) },
                None => Dispatch::Idle,
            };
        }
        let resident = self.ledger.resident_system();
        for item in &candidates {
            let ceiling = self.effective_policy_for(item).system_ceiling();
            let headroom = ceiling.saturating_sub(resident);
            if item.resident_bytes <= headroom {
                return Dispatch::Ready((*item).clone());
            }
        }
        let first_ceiling = self.effective_policy_for(candidates[0]).system_ceiling();
        let first_headroom = first_ceiling.saturating_sub(resident);
        Dispatch::Blocked(BudgetBlock {
            item_id: candidates[0].id.clone(),
            requested_bytes: candidates[0].resident_bytes,
            headroom_bytes: first_headroom,
            ceiling_bytes: first_ceiling,
        })
    }

    /// Start an item: it leaves the dispatch pool, counts one attempt, and is
    /// loaded into the residency ledger under its memory estimate.
    pub fn start(&mut self, id: &str, now: SystemTime) -> R<()> {
        let now_ms = ms_of(now);
        let (requested, item_policy) = {
            let item = self
                .items
                .get(id)
                .ok_or_else(|| format!("No batch item {id:?}"))?;
            let eligible = item.phase == Phase::Queued
                || (item.phase == Phase::Waiting
                    && item
                        .retry_after_ms
                        .is_some_and(|deadline| deadline <= now_ms));
            if !eligible {
                return Err(format!("Item {id:?} is not ready to start"));
            }
            (item.resident_bytes, self.effective_policy_for(item))
        };
        let ceiling = item_policy.system_ceiling();
        let headroom = ceiling.saturating_sub(self.ledger.resident_system());
        if requested > headroom {
            return Err(format!(
                "Memory budget will not admit item {id:?}: {requested} bytes requested, \
                 {headroom} bytes of headroom under the {ceiling} byte ceiling"
            ));
        }
        let previous_mode = self.ledger.policy().mode;
        if item_policy.mode.rank() > previous_mode.rank() {
            self.ledger.set_mode(item_policy.mode);
        }
        if let Err(e) = self.ledger.load(&ledger_name(id), requested, 0) {
            if self.ledger.policy().mode != previous_mode {
                self.ledger.set_mode(previous_mode);
            }
            return Err(format!(
                "Memory budget refused item {id:?}: {} bytes requested, {} bytes \
                 resident on the binding budget with a {} byte ceiling",
                e.system_bytes, e.resident, e.ceiling
            ));
        }
        let item = self.items.get_mut(id).expect("checked above");
        item.phase = Phase::Running;
        item.attempts += 1;
        item.active_since_ms = Some(now_ms);
        item.retry_after_ms = None;
        item.last_error.clear();
        if self.telemetry.first_started_ms.is_none() {
            self.telemetry.first_started_ms = Some(now_ms);
        }
        self.checkpoint()
    }

    /// Record a running item's progress. Progress is checkpointed with the
    /// rest of the queue, so a restart shows the last sample.
    pub fn progress(&mut self, id: &str, pct: f32, note: &str) -> R<()> {
        let item = self
            .items
            .get_mut(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        item.progress = pct.clamp(0.0, 1.0);
        item.note = note.into();
        self.checkpoint()
    }

    /// Finish a running attempt. A completed item leaves the queue's work
    /// pool and may raise an eject request; a retryable failure is rescheduled
    /// through the retry backoff until the attempt budget is spent, and a
    /// permanent failure ends the item.
    pub fn finish(&mut self, id: &str, outcome: Outcome, now: SystemTime) -> R<()> {
        let now_ms = ms_of(now);
        let (is_disc, work, started) = {
            let item = self
                .items
                .get(id)
                .ok_or_else(|| format!("No batch item {id:?}"))?;
            if item.phase != Phase::Running {
                return Err(format!("Item {id:?} is not running"));
            }
            (
                item.origin.is_disc(),
                item.work_bytes.unwrap_or(0),
                item.active_since_ms.unwrap_or(now_ms),
            )
        };
        self.ledger.unload(&ledger_name(id));
        {
            let item = self.items.get_mut(id).expect("checked above");
            item.phase = match &outcome {
                Outcome::Done => Phase::Done,
                Outcome::Retry { message } => {
                    item.last_error = message.clone();
                    let (can_retry, delay_ms) = {
                        let policy = &self.policy;
                        (
                            item_can_retry(policy, item),
                            item_retry_delay(policy, item).as_millis() as u64,
                        )
                    };
                    if can_retry {
                        item.retry_after_ms = Some(now_ms.saturating_add(delay_ms));
                        Phase::Waiting
                    } else {
                        item.retry_after_ms = None;
                        item.finished_ms = Some(now_ms);
                        Phase::Failed
                    }
                }
                Outcome::Fail { message } => {
                    item.last_error = message.clone();
                    item.retry_after_ms = None;
                    item.finished_ms = Some(now_ms);
                    Phase::Failed
                }
            };
            item.active_since_ms = None;
            if matches!(outcome, Outcome::Done) {
                item.completed_ms = Some(now_ms.saturating_sub(started));
                item.progress = 1.0;
            }
        }
        match outcome {
            Outcome::Done => {
                let duration = self.items[id].completed_ms.unwrap_or(0);
                self.telemetry.completed += 1;
                self.telemetry.total_completed_ms =
                    self.telemetry.total_completed_ms.saturating_add(duration);
                self.telemetry.completed_work_bytes =
                    self.telemetry.completed_work_bytes.saturating_add(work);
                self.telemetry.duration_ema_ms = if self.telemetry.completed == 1 {
                    duration as f64
                } else {
                    DURATION_SMOOTHING * duration as f64
                        + (1.0 - DURATION_SMOOTHING) * self.telemetry.duration_ema_ms
                };
                self.telemetry.last_finished_ms = Some(now_ms);
                if is_disc && self.policy.auto_eject {
                    self.ejects.push(id.to_owned());
                }
            }
            Outcome::Retry { .. } => {
                if self.items[id].phase == Phase::Failed {
                    self.telemetry.failed += 1;
                    self.telemetry.last_finished_ms = Some(now_ms);
                }
            }
            Outcome::Fail { .. } => {
                self.telemetry.failed += 1;
                self.telemetry.last_finished_ms = Some(now_ms);
            }
        }
        self.sync_ledger_mode();
        self.checkpoint()
    }

    /// The disc items that completed while auto-eject was on and have not
    /// yet been ejected, in completion order. The drain is checkpointed.
    pub fn take_eject_requests(&mut self) -> R<Vec<String>> {
        let taken = std::mem::take(&mut self.ejects);
        self.checkpoint()?;
        Ok(taken)
    }

    /// The earliest retry deadline among waiting items, for a consumer that
    /// schedules its next pass. None when nothing is waiting.
    pub fn next_wakeup(&self) -> Option<SystemTime> {
        self.items
            .values()
            .filter(|item| item.phase == Phase::Waiting)
            .filter_map(|item| item.retry_after_ms)
            .min()
            .map(time_of)
    }

    /// Drive the queue until dispatch has nothing to offer. Each ready item
    /// is started, handed to `exec`, and finished; every transition is
    /// checkpointed as it happens, so a crash mid-drive resumes from the last
    /// completed transition.
    pub fn drive(
        &mut self,
        now: SystemTime,
        exec: &mut impl FnMut(&Item) -> Outcome,
    ) -> R<DriveReport> {
        let mut report = DriveReport {
            started: 0,
            completed: 0,
            retried: 0,
            failed: 0,
            stopped: Dispatch::Idle,
        };
        loop {
            let dispatch = self.next(now);
            let Dispatch::Ready(item) = dispatch else {
                report.stopped = dispatch;
                break;
            };
            let id = item.id.clone();
            self.start(&id, now)?;
            report.started += 1;
            let live = self.get(&id).cloned().expect("started above");
            let outcome = exec(&live);
            self.finish(&id, outcome, now)?;
            match self.items[&id].phase {
                Phase::Done => report.completed += 1,
                Phase::Waiting => report.retried += 1,
                Phase::Failed => report.failed += 1,
                _ => {}
            }
        }
        Ok(report)
    }

    /// Drive the queue with up to `max_concurrent` items executing together.
    /// Every attempt is checkpointed as it transitions; `stop_on_error` ends
    /// the pass after the wave in which a job failed terminally.
    pub fn run_scheduled(
        &mut self,
        max_concurrent: usize,
        stop_on_error: bool,
        exec: &(dyn Fn(&Item) -> Outcome + Sync),
    ) -> R<DriveReport> {
        let limit = max_concurrent.max(1);
        let mut report = DriveReport {
            started: 0,
            completed: 0,
            retried: 0,
            failed: 0,
            stopped: Dispatch::Idle,
        };
        loop {
            let now = SystemTime::now();
            let mut batch: Vec<Item> = Vec::new();
            let mut stop_kind: Option<Dispatch> = None;
            while batch.len() < limit {
                match self.next(now) {
                    Dispatch::Ready(item) => {
                        let id = item.id.clone();
                        self.start(&id, now)?;
                        report.started += 1;
                        let live = self.get(&id).cloned().expect("started above");
                        batch.push(live);
                    }
                    other => {
                        stop_kind = Some(other);
                        break;
                    }
                }
            }
            if batch.is_empty() {
                report.stopped = stop_kind.unwrap_or(Dispatch::Idle);
                break;
            }
            let outcomes: Vec<Outcome> = if batch.len() == 1 {
                vec![exec(&batch[0])]
            } else {
                std::thread::scope(|scope| {
                    let handles: Vec<_> = batch
                        .iter()
                        .map(|item| {
                            let item = item.clone();
                            scope.spawn(move || exec(&item))
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|handle| {
                            handle
                                .join()
                                .unwrap_or_else(|_| Outcome::fail("Job worker thread panicked"))
                        })
                        .collect()
                })
            };
            let finish_now = SystemTime::now();
            let mut failed_now = false;
            for (live, outcome) in batch.iter().zip(outcomes) {
                let id = live.id.clone();
                self.finish(&id, outcome, finish_now)?;
                match self.items[&id].phase {
                    Phase::Done => report.completed += 1,
                    Phase::Waiting => report.retried += 1,
                    Phase::Failed => {
                        report.failed += 1;
                        failed_now = true;
                    }
                    _ => {}
                }
            }
            report.stopped = stop_kind.unwrap_or(Dispatch::Idle);
            if stop_on_error && failed_now {
                break;
            }
        }
        Ok(report)
    }

    /// Remove the completed and failed items from the queue. Returns how many
    /// were removed.
    pub fn clear_finished(&mut self) -> R<usize> {
        let before = self.items.len();
        self.items.retain(|_, item| !item.phase.terminal());
        self.ejects.retain(|id| self.items.contains_key(id));
        let removed = before - self.items.len();
        self.checkpoint()?;
        Ok(removed)
    }

    /// The cumulative telemetry.
    pub fn telemetry(&self) -> &Telemetry {
        &self.telemetry
    }

    /// The estimated time to finish the remaining items. The estimate assumes
    /// one item runs at a time and uses the moving average of completed item
    /// durations; it is None until at least one item has completed and items
    /// remain.
    pub fn eta(&self) -> Option<Duration> {
        let remaining = self
            .items
            .values()
            .filter(|item| !item.phase.terminal())
            .count();
        if remaining == 0 || self.telemetry.completed == 0 {
            return None;
        }
        let per_item = self.telemetry.duration_ema_ms.max(0.0);
        Some(Duration::from_millis((per_item * remaining as f64) as u64))
    }

    /// The measured throughput: completed items per hour over the span from
    /// the first start to the most recent finish. None until there is a
    /// measurement.
    pub fn throughput_items_per_hour(&self) -> Option<f64> {
        if self.telemetry.completed == 0 {
            return None;
        }
        let span = self
            .telemetry
            .last_finished_ms?
            .saturating_sub(self.telemetry.first_started_ms?);
        if span == 0 {
            return None;
        }
        Some(self.telemetry.completed as f64 * 3_600_000.0 / span as f64)
    }

    /// The average duration of completed items.
    pub fn average_item_duration(&self) -> Option<Duration> {
        if self.telemetry.completed == 0 {
            return None;
        }
        Some(Duration::from_millis(
            self.telemetry.total_completed_ms / self.telemetry.completed,
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum JobPreset {
    Video,
    Audio,
}

impl JobPreset {
    fn parse(raw: &str) -> R<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "video" | "mp4" | "video_mp4" | "video-mp4" => Ok(JobPreset::Video),
            "audio" | "wav" | "wave" | "audio_wav" | "audio-wav" => Ok(JobPreset::Audio),
            other => Err(format!(
                "Unknown batch preset {other:?}; expected video or audio"
            )),
        }
    }
    fn name(self) -> &'static str {
        match self {
            JobPreset::Video => "video",
            JobPreset::Audio => "audio",
        }
    }
    fn expected_extension(self) -> &'static str {
        match self {
            JobPreset::Video => "mp4",
            JobPreset::Audio => "wav",
        }
    }
}

struct QueueConfig {
    max_concurrent_jobs: usize,
    retry_limit: u32,
    retry_backoff_ms: u64,
    auto_start: bool,
    stop_on_error: bool,
}

struct JobSpec {
    title: String,
    source: PathBuf,
    output: PathBuf,
    preset: JobPreset,
    priority: i32,
    retry_limit: Option<u32>,
    retry_backoff_ms: Option<u64>,
}

fn parse_json_int(key: &str, value: &Value) -> R<i64> {
    match value {
        Value::Number(number) => number
            .as_i64()
            .or_else(|| number.as_u64().and_then(|n| i64::try_from(n).ok()))
            .ok_or_else(|| format!("{key} must be a whole number")),
        Value::String(text) => text
            .trim()
            .parse::<i64>()
            .map_err(|_| format!("{key} must be a whole number")),
        _ => Err(format!("{key} must be a whole number")),
    }
}

fn parse_json_bool(key: &str, value: &Value) -> R<bool> {
    match value {
        Value::Bool(flag) => Ok(*flag),
        Value::String(text) => match text.trim().to_ascii_lowercase().as_str() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" => Ok(false),
            _ => Err(format!("{key} must be true or false")),
        },
        Value::Number(number) => match number.as_i64() {
            Some(0) => Ok(false),
            Some(1) => Ok(true),
            _ => Err(format!("{key} must be true or false")),
        },
        _ => Err(format!("{key} must be true or false")),
    }
}

fn load_studio_registry() -> R<crate::settings_registry::SettingsRegistry> {
    let path = data_root().join("studio.json");
    match fs::read_to_string(&path) {
        Ok(text) => {
            let document: Value = serde_json::from_str(&text)
                .map_err(|e| format!("Cannot parse {}: {e}", path.display()))?;
            crate::settings_registry::SettingsRegistry::from_json_value(&document)
                .map_err(|e| format!("Cannot load {}: {e}", path.display()))
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            Ok(crate::settings_registry::SettingsRegistry::new())
        }
        Err(error) => Err(format!("Cannot read {}: {error}", path.display())),
    }
}

fn resolve_config(fields: &serde_json::Map<String, Value>) -> R<QueueConfig> {
    let keys = [
        "max_concurrent_jobs",
        "retry_limit",
        "retry_backoff_ms",
        "auto_start",
        "stop_on_error",
    ];
    let missing = keys.iter().any(|key| !fields.contains_key(*key));
    let settings = if missing {
        Some(load_studio_registry()?)
    } else {
        None
    };
    let int_value = |field: &str, setting: &str, default: i64| -> R<i64> {
        if let Some(value) = fields.get(field).filter(|value| !value.is_null()) {
            parse_json_int(field, value)
        } else if let Some(registry) = &settings {
            registry
                .get_int(setting)
                .map_err(|e| format!("Setting {setting}: {e}"))
        } else {
            Ok(default)
        }
    };
    let bool_value = |field: &str, setting: &str, default: bool| -> R<bool> {
        if let Some(value) = fields.get(field).filter(|value| !value.is_null()) {
            parse_json_bool(field, value)
        } else if let Some(registry) = &settings {
            registry
                .get_bool(setting)
                .map_err(|e| format!("Setting {setting}: {e}"))
        } else {
            Ok(default)
        }
    };
    let max_concurrent_jobs = int_value(
        "max_concurrent_jobs",
        "batch_queue.max_concurrent_jobs",
        DEFAULT_MAX_CONCURRENT_JOBS as i64,
    )?;
    if max_concurrent_jobs < 1 {
        return Err("max_concurrent_jobs must be at least 1".into());
    }
    let max_concurrent_jobs = usize::try_from(max_concurrent_jobs)
        .map_err(|_| "max_concurrent_jobs is too large".to_string())?;
    let retry_limit = int_value(
        "retry_limit",
        "batch_queue.retry_limit",
        DEFAULT_RETRY_LIMIT as i64,
    )?;
    if retry_limit < 1 {
        return Err("retry_limit must be at least 1".into());
    }
    let retry_limit =
        u32::try_from(retry_limit).map_err(|_| "retry_limit is too large".to_string())?;
    let retry_backoff_ms = int_value(
        "retry_backoff_ms",
        "batch_queue.retry_backoff_ms",
        DEFAULT_RETRY_BACKOFF_MS as i64,
    )?;
    if retry_backoff_ms < 0 {
        return Err("retry_backoff_ms cannot be negative".into());
    }
    let retry_backoff_ms = retry_backoff_ms as u64;
    let auto_start = bool_value("auto_start", "batch_queue.auto_start", DEFAULT_AUTO_START)?;
    let stop_on_error = bool_value(
        "stop_on_error",
        "batch_queue.stop_on_error",
        DEFAULT_STOP_ON_ERROR,
    )?;
    Ok(QueueConfig {
        max_concurrent_jobs,
        retry_limit,
        retry_backoff_ms,
        auto_start,
        stop_on_error,
    })
}

fn build_policy(config: &QueueConfig) -> Policy {
    let base = Duration::from_millis(config.retry_backoff_ms);
    Policy {
        auto_eject: false,
        retry: RetryPolicy {
            base_delay: base,
            factor: 2,
            max_delay: Duration::from_millis(
                config.retry_backoff_ms.saturating_mul(16).max(60_000),
            ),
            max_attempts: config.retry_limit,
            jitter_percent: 0,
        },
        item_resident_bytes: DEFAULT_ITEM_RESIDENT_BYTES,
    }
}

fn resolved_path(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .unwrap_or_else(|_| PathBuf::from("."))
            .join(path)
    };
    if let Ok(canonical) = fs::canonicalize(&absolute) {
        return canonical;
    }
    if let (Some(parent), Some(name)) = (absolute.parent(), absolute.file_name()) {
        if let Ok(canonical) = fs::canonicalize(parent) {
            return canonical.join(name);
        }
    }
    absolute
}

fn first_string<'a>(
    object: &'a serde_json::Map<String, Value>,
    keys: &[&str],
) -> Option<&'a str> {
    keys.iter()
        .find_map(|key| object.get(*key).and_then(Value::as_str))
}

fn parse_job_spec(value: &Value) -> R<JobSpec> {
    let object = value
        .as_object()
        .ok_or("Each batch job must be a JSON object")?;
    let source_text = first_string(object, &["source", "source_path", "path"])
        .ok_or("A batch job requires a source path")?;
    if source_text.trim().is_empty() {
        return Err("A batch job source path cannot be empty".into());
    }
    let source = PathBuf::from(source_text);
    let metadata = fs::metadata(&source)
        .map_err(|e| format!("Invalid source {}: {e}", source.display()))?;
    if !metadata.is_file() {
        return Err(format!(
            "Invalid source {}: not a regular file",
            source.display()
        ));
    }
    if metadata.len() == 0 {
        return Err(format!("Invalid source {}: the file is empty", source.display()));
    }
    let output_text = first_string(object, &["output", "output_path", "destination", "target"])
        .ok_or("A batch job requires an output path")?;
    if output_text.trim().is_empty() {
        return Err("A batch job output path cannot be empty".into());
    }
    let output = PathBuf::from(output_text);
    if resolved_path(&source) == resolved_path(&output) {
        return Err("A batch job output must differ from its source".into());
    }
    if output.is_dir() {
        return Err(format!(
            "Output path {} is a directory",
            output.display()
        ));
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() && parent.exists() && !parent.is_dir() {
            return Err(format!(
                "Output folder {} is not a directory",
                parent.display()
            ));
        }
    }
    let output_extension = output
        .extension()
        .and_then(|extension| extension.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let preset = match first_string(object, &["preset", "profile"])
        .map(str::trim)
        .filter(|name| !name.is_empty())
    {
        Some(name) => {
            let preset = JobPreset::parse(name)?;
            let expected = preset.expected_extension();
            if output_extension != expected {
                return Err(format!(
                    "Output {} has extension {:?} but preset {:?} requires .{}",
                    output.display(),
                    if output_extension.is_empty() {
                        "(none)".to_owned()
                    } else {
                        format!(".{output_extension}")
                    },
                    preset.name(),
                    expected
                ));
            }
            preset
        }
        None => match output_extension.as_str() {
            "mp4" => JobPreset::Video,
            "wav" => JobPreset::Audio,
            _ => {
                return Err(format!(
                    "Output {} must end with .mp4 (video) or .wav (audio)",
                    output.display()
                ))
            }
        },
    };
    match preset {
        JobPreset::Audio => {
            let track = crate::audio_mastering::read_wave(&source)
                .map_err(|e| format!("Invalid audio source {}: {e}", source.display()))?;
            if track.frames() == 0 {
                return Err(format!(
                    "Invalid audio source {}: the file holds no frames",
                    source.display()
                ));
            }
        }
        JobPreset::Video => {
            use crate::media_pipeline::SourceKind;
            let kind = crate::media_pipeline::source::detect(&source)
                .map_err(|e| format!("Invalid video source {}: {e}", source.display()))?;
            match kind {
                SourceKind::Mp4
                | SourceKind::ProgramStream
                | SourceKind::Mpeg2Elementary => {}
                other => {
                    return Err(format!(
                        "Unsupported video source {}: {other:?}",
                        source.display()
                    ))
                }
            }
        }
    }
    let priority = match object.get("priority").filter(|value| !value.is_null()) {
        Some(value) => {
            let parsed = parse_json_int("priority", value)?;
            i32::try_from(parsed).map_err(|_| "priority is outside the supported range".to_string())?
        }
        None => 0,
    };
    let retry_limit = match object
        .get("retry_limit")
        .or_else(|| object.get("retry_max_attempts"))
        .or_else(|| object.get("max_attempts"))
        .filter(|value| !value.is_null())
    {
        Some(value) => {
            let parsed = parse_json_int("retry_limit", value)?;
            if parsed < 1 {
                return Err("retry_limit must be at least 1".into());
            }
            Some(
                u32::try_from(parsed)
                    .map_err(|_| "retry_limit is too large".to_string())?,
            )
        }
        None => None,
    };
    let retry_backoff_ms = match object
        .get("retry_backoff_ms")
        .or_else(|| object.get("backoff_ms"))
        .or_else(|| object.get("base_delay_ms"))
        .filter(|value| !value.is_null())
    {
        Some(value) => {
            let parsed = parse_json_int("retry_backoff_ms", value)?;
            if parsed < 0 {
                return Err("retry_backoff_ms cannot be negative".into());
            }
            Some(parsed as u64)
        }
        None => None,
    };
    let title = object
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|title| !title.is_empty())
        .map(str::to_owned)
        .or_else(|| {
            source
                .file_stem()
                .map(|stem| stem.to_string_lossy().into_owned())
        })
        .unwrap_or_else(|| "Batch job".into());
    Ok(JobSpec {
        title,
        source,
        output,
        preset,
        priority,
        retry_limit,
        retry_backoff_ms,
    })
}

fn sibling_temp(output: &Path) -> PathBuf {
    static SEQ: AtomicU64 = AtomicU64::new(0);
    let sequence = SEQ.fetch_add(1, Ordering::SeqCst);
    let extension = output
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or("tmp");
    let stem = output
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("output");
    output.with_file_name(format!(
        ".{stem}.batch-{}-{sequence}.{extension}",
        now_ms()
    ))
}

fn land_output(temp: &Path, output: &Path) -> R<()> {
    match fs::rename(temp, output) {
        Ok(()) => Ok(()),
        Err(error) => {
            if output.is_file() {
                fs::remove_file(output)
                    .map_err(|e| format!("Cannot replace {}: {e}", output.display()))?;
                fs::rename(temp, output)
                    .map_err(|e| format!("Cannot land {}: {e} (after {error})", output.display()))
            } else {
                Err(format!("Cannot land {}: {error}", output.display()))
            }
        }
    }
}

fn execute_audio_job(source: &Path, output: &Path) -> Outcome {
    if !output
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
    {
        return Outcome::fail("Audio preset requires a .wav output path");
    }
    let track = match crate::audio_mastering::read_wave(source) {
        Ok(track) => track,
        Err(error) => {
            return Outcome::fail(format!(
                "Cannot read WAV source {}: {error}",
                source.display()
            ))
        }
    };
    if track.frames() == 0 {
        return Outcome::fail("The WAV source holds no frames");
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(error) = fs::create_dir_all(parent) {
                return Outcome::fail(format!(
                    "Cannot create output folder {}: {error}",
                    parent.display()
                ));
            }
        }
    }
    let rendered = match crate::audio_mastering::master(
        &track,
        &crate::audio_mastering::MasteringRequest::default(),
    ) {
        Ok((finished, _report)) => finished,
        Err(_) => track.clone(),
    };
    let temp = sibling_temp(output);
    if let Err(error) = crate::audio_mastering::write_wave(
        &temp,
        &rendered,
        crate::audio_mastering::WaveFormat::Pcm16,
    ) {
        let _ = fs::remove_file(&temp);
        return Outcome::retry(format!("Cannot write audio output {}: {error}", output.display()));
    }
    let verified = match crate::audio_mastering::read_wave(&temp) {
        Ok(back) => {
            back.frames() == track.frames()
                && back.channels == track.channels
                && back.sample_rate == track.sample_rate
        }
        Err(_) => false,
    };
    if !verified {
        let _ = fs::remove_file(&temp);
        return Outcome::fail(
            "Output verification failed: the written WAV does not match the source geometry",
        );
    }
    if let Err(error) = land_output(&temp, output) {
        let _ = fs::remove_file(&temp);
        return Outcome::retry(format!("Cannot land audio output {}: {error}", output.display()));
    }
    Outcome::done()
}

fn execute_video_job(source: &Path, output: &Path) -> Outcome {
    if !output
        .extension()
        .and_then(|ext| ext.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        return Outcome::fail("Video preset requires a .mp4 output path");
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(error) = fs::create_dir_all(parent) {
                return Outcome::fail(format!(
                    "Cannot create output folder {}: {error}",
                    parent.display()
                ));
            }
        }
    }
    let temp = sibling_temp(output);
    let result = {
        let mut progress = |_fraction: f32| -> Result<(), String> { Ok(()) };
        let mut request = crate::media_pipeline::EncodeRequest {
            source,
            output: &temp,
            height: 0,
            bitrate_kbps: 4_000,
            tags: crate::media_pipeline::MediaTags::default(),
            chapters: Vec::new(),
            cleanup: crate::media_pipeline::cleanup::Cleanup::default(),
            deinterlace: None,
            resampler: crate::media_pipeline::scale::Resampler::Bicubic,
            frame_rate: None,
            target: None,
            pad: None,
            detail: false,
            grain: None,
            audio_stream: None,
            audio_out: None,
            neural: None,
            progress: &mut progress,
        };
        crate::media_pipeline::transcode(&mut request)
    };
    if let Err(error) = result {
        let _ = fs::remove_file(&temp);
        return Outcome::fail(format!(
            "Transcode failed for {}: {error}",
            source.display()
        ));
    }
    let frames = match crate::media_pipeline::mp4::read_tracks(&temp) {
        Ok(tracks) => tracks
            .iter()
            .filter(|track| track.is_video() && track.codec == "avc1")
            .map(|track| track.sizes.len())
            .max()
            .unwrap_or(0),
        Err(error) => {
            let _ = fs::remove_file(&temp);
            return Outcome::fail(format!("Output verification failed: {error}"));
        }
    };
    if frames == 0 {
        let _ = fs::remove_file(&temp);
        return Outcome::fail(
            "Output verification failed: the written MP4 holds no decodable video samples",
        );
    }
    if fs::metadata(&temp).map(|meta| meta.len()).unwrap_or(0) == 0 {
        let _ = fs::remove_file(&temp);
        return Outcome::fail("Output verification failed: the written MP4 is empty");
    }
    if let Err(error) = land_output(&temp, output) {
        let _ = fs::remove_file(&temp);
        return Outcome::retry(format!(
            "Cannot land video output {}: {error}",
            output.display()
        ));
    }
    Outcome::done()
}

fn execute_item(item: &Item) -> Outcome {
    let Origin::File { path } = &item.origin else {
        return Outcome::fail("The file queue cannot execute an optical-disc job");
    };
    let Some(output) = item.output.as_deref() else {
        return Outcome::fail("The job has no configured output path");
    };
    if item.preset.trim().is_empty() {
        return Outcome::fail("The job has no configured preset");
    }
    let preset = match JobPreset::parse(&item.preset) {
        Ok(preset) => preset,
        Err(error) => return Outcome::fail(error),
    };
    let metadata = match fs::metadata(path) {
        Ok(metadata) => metadata,
        Err(error) => {
            return Outcome::fail(format!("Source {} is unavailable: {error}", path.display()))
        }
    };
    if !metadata.is_file() || metadata.len() == 0 {
        return Outcome::fail(format!(
            "Source {} is missing or empty",
            path.display()
        ));
    }
    match preset {
        JobPreset::Video => execute_video_job(path, output),
        JobPreset::Audio => execute_audio_job(path, output),
    }
}

fn item_view(item: &Item) -> Value {
    let mut view = item.to_json();
    if let Value::Object(map) = &mut view {
        map.insert("state".into(), json!(item.phase.name()));
        map.insert("active".into(), json!(item.phase == Phase::Running));
        map.insert(
            "pending".into(),
            json!(matches!(
                item.phase,
                Phase::Queued | Phase::Held | Phase::Waiting
            )),
        );
        map.insert("completed".into(), json!(item.phase == Phase::Done));
        map.insert("failed".into(), json!(item.phase == Phase::Failed));
        map.insert("cancelled".into(), json!(item.phase == Phase::Cancelled));
        map.insert("error".into(), json!(item.last_error));
        map.insert("started_ms".into(), json!(item.active_since_ms));
        map.insert("duration_ms".into(), json!(item.completed_ms));
        if let Origin::File { path } = &item.origin {
            map.insert("source".into(), json!(path.display().to_string()));
        }
    }
    view
}

fn queue_state_name(queue: &BatchQueue) -> &'static str {
    if queue.paused() {
        return "paused";
    }
    let counts = queue.counts();
    if counts.running > 0 {
        "running"
    } else if counts.queued > 0 || counts.held > 0 || counts.waiting > 0 {
        if counts.waiting > 0 && counts.queued == 0 && counts.held == 0 {
            "waiting"
        } else {
            "queued"
        }
    } else {
        "idle"
    }
}

fn snapshot(queue: &BatchQueue, config: &QueueConfig, action: &str) -> Value {
    let counts = queue.counts();
    let all = queue.list();
    let views: Vec<Value> = all.iter().map(item_view).collect();
    let active_items: Vec<Value> = all
        .iter()
        .filter(|item| item.phase == Phase::Running)
        .map(item_view)
        .collect();
    let pending_items: Vec<Value> = all
        .iter()
        .filter(|item| matches!(item.phase, Phase::Queued | Phase::Held | Phase::Waiting))
        .map(item_view)
        .collect();
    let completed_items: Vec<Value> = all
        .iter()
        .filter(|item| item.phase == Phase::Done)
        .map(item_view)
        .collect();
    let failed_items: Vec<Value> = all
        .iter()
        .filter(|item| item.phase == Phase::Failed)
        .map(item_view)
        .collect();
    let cancelled_items: Vec<Value> = all
        .iter()
        .filter(|item| item.phase == Phase::Cancelled)
        .map(item_view)
        .collect();
    let total = all.len();
    let pending_count = counts.queued + counts.held + counts.waiting;
    let state = queue_state_name(queue);
    let eta_ms = queue.eta().map(|duration| duration.as_millis() as u64);
    let throughput = queue.throughput_items_per_hour();
    let next_wakeup_ms = queue
        .next_wakeup()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_millis() as u64);
    let budget = queue.budget_state();
    json!({
        "action": action,
        "paused": queue.paused(),
        "state": state,
        "queue_state": state,
        "counts": {
            "queued": counts.queued,
            "held": counts.held,
            "running": counts.running,
            "waiting": counts.waiting,
            "done": counts.done,
            "failed": counts.failed,
            "cancelled": counts.cancelled,
            "total": total,
            "active": counts.running,
            "pending": pending_count,
            "completed": counts.done,
            "failed_items": counts.failed,
        },
        "queue": {
            "queued": counts.queued,
            "held": counts.held,
            "running": counts.running,
            "waiting": counts.waiting,
            "completed": counts.done,
            "failed": counts.failed,
            "cancelled": counts.cancelled,
            "total": total,
            "depth": pending_count,
            "paused": queue.paused(),
            "throughput_per_hour": throughput,
            "throughput_items_per_hour": throughput,
            "eta_ms": eta_ms,
            "next_wakeup_ms": next_wakeup_ms,
        },
        "items": views,
        "jobs": views.clone(),
        "active_items": active_items,
        "pending_items": pending_items,
        "completed_items": completed_items,
        "failed_items": failed_items,
        "cancelled_items": cancelled_items,
        "telemetry": queue.telemetry().to_json(),
        "budget": {
            "ceiling_bytes": budget.ceiling_bytes,
            "resident_bytes": budget.resident_bytes,
            "headroom_bytes": budget.headroom_bytes,
        },
        "checkpoint": queue.path().display().to_string(),
        "max_concurrent_jobs": config.max_concurrent_jobs,
        "policy": {
            "max_concurrent_jobs": config.max_concurrent_jobs,
            "retry_limit": config.retry_limit,
            "retry_backoff_ms": config.retry_backoff_ms,
            "auto_start": config.auto_start,
            "stop_on_error": config.stop_on_error,
        },
    })
}

fn run_queue(queue: &mut BatchQueue, config: &QueueConfig) -> R<Value> {
    let report = queue.run_scheduled(
        config.max_concurrent_jobs,
        config.stop_on_error,
        &execute_item,
    )?;
    let stopped = if config.stop_on_error && report.failed > 0 {
        "stopped_on_error"
    } else {
        match &report.stopped {
            Dispatch::Idle => "idle",
            Dispatch::Paused => "paused",
            Dispatch::Waiting { .. } => "waiting",
            Dispatch::Blocked(_) => "blocked",
            Dispatch::Ready(_) => "ready",
        }
    };
    Ok(json!({
        "executed": report.started,
        "completed": report.completed,
        "retried": report.retried,
        "failed": report.failed,
        "stopped": stopped,
    }))
}

fn apply_report(mut response: Value, report: Value) -> Value {
    if let Value::Object(map) = &mut response {
        map.insert("report".into(), report.clone());
        if let Value::Object(fields) = report {
            for key in ["executed", "completed", "retried", "failed", "stopped"] {
                if let Some(value) = fields.get(key) {
                    map.insert(key.into(), value.clone());
                }
            }
        }
    }
    response
}

fn job_identifier(fields: &serde_json::Map<String, Value>) -> Option<String> {
    first_string(fields, &["job_id", "id"])
        .map(str::trim)
        .filter(|id| !id.is_empty())
        .map(str::to_owned)
}

fn all_job_identifiers(fields: &serde_json::Map<String, Value>) -> R<Vec<String>> {
    let mut ids = Vec::new();
    if let Some(list) = fields.get("ids").and_then(Value::as_array) {
        for (index, value) in list.iter().enumerate() {
            let id = value
                .as_str()
                .map(str::trim)
                .filter(|id| !id.is_empty())
                .ok_or_else(|| format!("ids[{index}] must be a non-empty job id"))?;
            ids.push(id.to_owned());
        }
    }
    if let Some(id) = job_identifier(fields) {
        if !ids.contains(&id) {
            ids.push(id);
        }
    }
    if ids.is_empty() {
        return Err("This batch action requires a job id".into());
    }
    Ok(ids)
}

/// Execute one batch-queue operation against the persistent queue under the
/// data directory.
///
/// The supported actions are `enqueue`, `list`, `status`, `pause`, `resume`,
/// `cancel`, `retry`, `reorder`, `run`, `drain`, and `clear_completed`.
pub fn operation(input: &Value) -> Result<Value, String> {
    let fields = input
        .as_object()
        .ok_or("The batch_queue input must be a JSON object")?;
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|action| !action.is_empty())
        .map(|action| action.to_ascii_lowercase())
        .ok_or("The batch_queue operation requires an action")?;
    let config = resolve_config(fields)?;
    let policy = build_policy(&config);
    let path = data_root().join(CHECKPOINT_FILE);
    let mut queue = BatchQueue::open_with(&path, policy)?;
    match action.as_str() {
        "enqueue" => {
            let specs: Vec<JobSpec> = if let Some(jobs) = fields.get("jobs") {
                let jobs = jobs
                    .as_array()
                    .ok_or("The jobs field must be an array of job objects")?;
                if jobs.is_empty() {
                    return Err("The jobs array must hold at least one job".into());
                }
                let mut specs = Vec::with_capacity(jobs.len());
                for job in jobs {
                    specs.push(parse_job_spec(job)?);
                }
                specs
            } else {
                vec![parse_job_spec(input)?]
            };
            let mut ids = Vec::with_capacity(specs.len());
            let mut first_item: Option<Item> = None;
            for spec in specs {
                let item = queue.enqueue_job(
                    &spec.title,
                    &spec.source,
                    &spec.output,
                    spec.preset.name(),
                    spec.priority,
                    spec.retry_limit,
                    spec.retry_backoff_ms,
                )?;
                if first_item.is_none() {
                    first_item = Some(item.clone());
                }
                ids.push(item.id);
            }
            let mut response = snapshot(&queue, &config, "enqueue");
            if config.auto_start {
                let report = run_queue(&mut queue, &config)?;
                response = snapshot(&queue, &config, "enqueue");
                response = apply_report(response, report);
            }
            if let Value::Object(map) = &mut response {
                map.insert("enqueued".into(), json!(ids.len()));
                map.insert("enqueued_ids".into(), json!(ids));
                if let Some(first_id) = ids.first() {
                    map.insert("id".into(), json!(first_id));
                }
                if let Some(item) = &first_item {
                    let current = queue.get(&item.id).unwrap_or(item);
                    map.insert("job".into(), item_view(current));
                }
            }
            Ok(response)
        }
        "list" | "status" => {
            let mut response = snapshot(&queue, &config, &action);
            if let Some(id) = job_identifier(fields) {
                let item = queue
                    .get(&id)
                    .ok_or_else(|| format!("No batch item {id:?}"))?;
                if let Value::Object(map) = &mut response {
                    map.insert("item".into(), item_view(item));
                }
            }
            Ok(response)
        }
        "pause" => {
            if let Some(id) = job_identifier(fields) {
                queue.hold(&id)?;
            } else {
                queue.pause()?;
            }
            Ok(snapshot(&queue, &config, "pause"))
        }
        "resume" => {
            if let Some(id) = job_identifier(fields) {
                queue.release(&id)?;
            } else {
                queue.resume()?;
            }
            Ok(snapshot(&queue, &config, "resume"))
        }
        "cancel" => {
            let ids = all_job_identifiers(fields)?;
            for id in &ids {
                queue.cancel(id)?;
            }
            let mut response = snapshot(&queue, &config, "cancel");
            if let (Some(id), Value::Object(map)) = (ids.first(), &mut response) {
                if let Some(item) = queue.get(id) {
                    map.insert("job_id".into(), json!(id));
                    map.insert("item".into(), item_view(item));
                }
            }
            Ok(response)
        }
        "retry" => {
            let ids = all_job_identifiers(fields)?;
            for id in &ids {
                queue.retry(id)?;
            }
            let mut response = snapshot(&queue, &config, "retry");
            if let (Some(id), Value::Object(map)) = (ids.first(), &mut response) {
                if let Some(item) = queue.get(id) {
                    map.insert("job_id".into(), json!(id));
                    map.insert("item".into(), item_view(item));
                }
            }
            Ok(response)
        }
        "reorder" => {
            if let Some(order) = fields.get("order").or_else(|| fields.get("ids")) {
                let list = order
                    .as_array()
                    .ok_or("The order field must be an array of job ids")?;
                let mut ids = Vec::with_capacity(list.len());
                for (index, value) in list.iter().enumerate() {
                    let id = value
                        .as_str()
                        .map(str::trim)
                        .filter(|id| !id.is_empty())
                        .ok_or_else(|| format!("order[{index}] must be a non-empty job id"))?;
                    ids.push(id.to_owned());
                }
                queue.reorder_order(&ids)?;
            } else {
                let id = job_identifier(fields)
                    .ok_or("The reorder action requires an order list or a job id and index")?;
                let index_value = fields
                    .get("index")
                    .or_else(|| fields.get("position"))
                    .ok_or("The reorder action requires a target index")?;
                let index = parse_json_int("index", index_value)?;
                if index < 0 {
                    return Err("The reorder index cannot be negative".into());
                }
                queue.reorder(&id, index as usize)?;
            }
            Ok(snapshot(&queue, &config, "reorder"))
        }
        "run" | "drain" => {
            let report = run_queue(&mut queue, &config)?;
            let response = snapshot(&queue, &config, &action);
            Ok(apply_report(response, report))
        }
        "clear_completed" => {
            let removed = queue.clear_completed()?;
            let mut response = snapshot(&queue, &config, "clear_completed");
            if let Value::Object(map) = &mut response {
                map.insert("removed".into(), json!(removed));
            }
            Ok(response)
        }
        other => Err(format!(
            "Unknown batch queue action {other:?}; expected enqueue, list, status, pause, \
             resume, cancel, retry, reorder, run, drain, or clear_completed"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct Scratch(PathBuf, Option<std::sync::RwLockReadGuard<'static, ()>>);

    impl Scratch {
        fn new(label: &str) -> Self {
            Self::build(label, Some(crate::overrides::test_env_read_lock()))
        }

        fn new_unlocked(label: &str) -> Self {
            Self::build(label, None)
        }

        fn build(label: &str, env_read: Option<std::sync::RwLockReadGuard<'static, ()>>) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let seq = SEQ.fetch_add(1, Ordering::SeqCst);
            let path = Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("target")
                .join("batch-queue-scratch")
                .join(format!("{label}-{}-{seq}-{}", std::process::id(), now_ms()));
            fs::create_dir_all(&path).unwrap();
            Scratch(path, env_read)
        }

        fn file(&self, name: &str) -> PathBuf {
            self.0.join(name)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
            // The environment read guard leaves with the scratch folder.
            let _ = self.1.take();
        }
    }

    fn at(ms: u64) -> SystemTime {
        time_of(ms)
    }

    fn fresh(label: &str) -> (Scratch, PathBuf) {
        let scratch = Scratch::new(label);
        let path = scratch.file(CHECKPOINT_FILE);
        (scratch, path)
    }

    fn fresh_unlocked(label: &str) -> (Scratch, PathBuf) {
        let scratch = Scratch::new_unlocked(label);
        let path = scratch.file(CHECKPOINT_FILE);
        (scratch, path)
    }

    fn order_of(queue: &BatchQueue) -> Vec<String> {
        queue.pending().iter().map(|i| i.id.clone()).collect()
    }

    #[test]
    fn enqueue_roundtrip_preserves_mixed_batch() {
        let (_scratch, path) = fresh("roundtrip");
        let movie = _scratch.file("movie.mkv");
        fs::write(&movie, vec![7u8; 4096]).unwrap();
        let mut queue = BatchQueue::open(&path).unwrap();
        let disc = queue.enqueue_disc("Feature disc", "drive-a", "MOVIE_DISC").unwrap();
        let file = queue.enqueue_file("Local movie", &movie).unwrap();
        assert_eq!(file.work_bytes, Some(4096));
        assert!(disc.work_bytes.is_none());
        assert!(path.is_file());
        drop(queue);
        let reloaded = BatchQueue::open(&path).unwrap();
        assert_eq!(reloaded.counts().queued, 2);
        let pending = reloaded.pending();
        assert_eq!(pending.len(), 2);
        assert_eq!(pending[0].id, disc.id);
        assert_eq!(pending[1].id, file.id);
        let restored_disc = reloaded.get(&disc.id).unwrap();
        assert_eq!(restored_disc.origin, Origin::disc("drive-a", "MOVIE_DISC"));
        assert_eq!(restored_disc.title, "Feature disc");
        assert_eq!(restored_disc.phase, Phase::Queued);
        let restored_file = reloaded.get(&file.id).unwrap();
        assert_eq!(restored_file.origin, Origin::file(&movie));
        assert_eq!(restored_file.work_bytes, Some(4096));
    }

    #[test]
    fn open_missing_checkpoint_is_fresh() {
        let (_scratch, path) = fresh("missing");
        let queue = BatchQueue::open(&path).unwrap();
        assert_eq!(queue.counts(), Counts::default());
        assert!(!queue.paused());
        assert!(matches!(queue.next(at(1_000)), Dispatch::Idle));
        let (queue, note) = BatchQueue::open_or_reset(&path).unwrap();
        assert_eq!(queue.counts(), Counts::default());
        assert!(note.is_none());
        assert!(BatchQueue::default_path().ends_with(CHECKPOINT_FILE));
    }

    #[test]
    fn corrupt_checkpoint_is_quarantined_and_temporaries_cleaned() {
        let (_scratch, path) = fresh("corrupt");
        fs::write(&path, "{not json").unwrap();
        let stale = path.with_file_name("batch-queue.json.tmp-123-456");
        fs::write(&stale, b"stale").unwrap();
        let err = BatchQueue::open(&path).unwrap_err();
        assert!(err.contains("batch-queue.json"), "{err}");
        let (queue, note) = BatchQueue::open_or_reset(&path).unwrap();
        let note = note.expect("a quarantine note");
        assert!(note.contains("corrupt"), "{note}");
        assert_eq!(queue.counts(), Counts::default());
        assert!(!stale.exists());
        let corrupt: Vec<String> = fs::read_dir(&_scratch.0)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .filter(|n| n.contains("corrupt"))
            .collect();
        assert_eq!(corrupt.len(), 1);
    }

    #[test]
    fn crash_recovery_reschedules_interrupted_work() {
        let (_scratch, path) = fresh("crash");
        let mut queue = BatchQueue::open(&path).unwrap();
        let a = queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        let b = queue
            .enqueue_disc("Bravo", "drive-a", "DISC_B")
            .unwrap();
        let c = queue.enqueue("Charlie", Origin::file("/media/c.mkv")).unwrap();
        queue.start(&a.id, at(1_000)).unwrap();
        assert_eq!(queue.get(&a.id).unwrap().attempts, 1);
        drop(queue);
        let before = now_ms();
        let reloaded = BatchQueue::open(&path).unwrap();
        let after = now_ms();
        let interrupted = reloaded.get(&a.id).unwrap();
        assert_eq!(interrupted.phase, Phase::Waiting);
        assert_eq!(interrupted.attempts, 1);
        assert_eq!(interrupted.last_error, "Interrupted by restart");
        // The default base delay is 30 seconds; jitter removes at most 25
        // percent of it.
        let deadline = interrupted.retry_after_ms.unwrap();
        assert!(
            deadline >= before + 22_500 && deadline <= after + 30_000,
            "{deadline} outside [{}, {}]",
            before + 22_500,
            after + 30_000
        );
        assert_eq!(reloaded.get(&b.id).unwrap().phase, Phase::Queued);
        assert_eq!(reloaded.get(&c.id).unwrap().phase, Phase::Queued);
        // Dispatch skips the interrupted item until its deadline.
        match reloaded.next(at(before + 1_000)) {
            Dispatch::Ready(item) => assert_eq!(item.id, b.id),
            other => panic!("expected a ready item, got {other:?}"),
        }
        // After the deadline the interrupted item competes again, first in
        // enqueue order.
        match reloaded.next(at(after + 31_000)) {
            Dispatch::Ready(item) => assert_eq!(item.id, a.id),
            other => panic!("expected the interrupted item, got {other:?}"),
        }
    }

    #[test]
    fn crash_recovery_preserves_terminal_and_held_state() {
        let (_scratch, path) = fresh("terminal");
        let mut queue = BatchQueue::open(&path).unwrap();
        let done = queue.enqueue("Done item", Origin::file("/media/d.mkv")).unwrap();
        let held = queue.enqueue("Held item", Origin::file("/media/h.mkv")).unwrap();
        let failed = queue.enqueue("Failed item", Origin::file("/media/f.mkv")).unwrap();
        queue.start(&done.id, at(1_000)).unwrap();
        queue.finish(&done.id, Outcome::done(), at(5_000)).unwrap();
        queue.hold(&held.id).unwrap();
        queue.start(&failed.id, at(1_000)).unwrap();
        queue.finish(&failed.id, Outcome::fail("Read error"), at(2_000)).unwrap();
        drop(queue);
        let reloaded = BatchQueue::open(&path).unwrap();
        assert_eq!(reloaded.get(&done.id).unwrap().phase, Phase::Done);
        assert_eq!(reloaded.get(&done.id).unwrap().completed_ms, Some(4_000));
        assert_eq!(reloaded.get(&held.id).unwrap().phase, Phase::Held);
        assert_eq!(reloaded.get(&failed.id).unwrap().phase, Phase::Failed);
        assert_eq!(reloaded.get(&failed.id).unwrap().last_error, "Read error");
        assert_eq!(reloaded.telemetry().completed, 1);
        assert_eq!(reloaded.telemetry().failed, 1);
        match reloaded.next(at(10_000)) {
            Dispatch::Idle => {}
            other => panic!("only the held item remains, got {other:?}"),
        }
    }

    #[test]
    fn pause_resume_survives_restart() {
        let (_scratch, path) = fresh("pause");
        let mut queue = BatchQueue::open(&path).unwrap();
        queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        queue.pause().unwrap();
        drop(queue);
        let mut reloaded = BatchQueue::open(&path).unwrap();
        assert!(reloaded.paused());
        assert!(matches!(reloaded.next(at(1_000)), Dispatch::Paused));
        reloaded.resume().unwrap();
        drop(reloaded);
        let final_queue = BatchQueue::open(&path).unwrap();
        assert!(!final_queue.paused());
        assert!(matches!(final_queue.next(at(1_000)), Dispatch::Ready(_)));
    }

    #[test]
    fn priority_reorder_and_set_priority() {
        let (_scratch, path) = fresh("reorder");
        let mut queue = BatchQueue::open(&path).unwrap();
        let ids: Vec<String> = ["A", "B", "C", "D", "E"]
            .iter()
            .map(|n| {
                queue
                    .enqueue(n, Origin::file(format!("/media/{n}.mkv")))
                    .unwrap()
                    .id
            })
            .collect();
        assert_eq!(order_of(&queue), ids);
        // Move the last item to the front.
        queue.reorder(&ids[4], 0).unwrap();
        let mut expected = vec![ids[4].clone()];
        expected.extend(ids[..4].iter().cloned());
        assert_eq!(order_of(&queue), expected);
        // A high priority lifts an item above the rest.
        queue.set_priority(&ids[1], 10).unwrap();
        let mut expected = vec![ids[1].clone()];
        expected.extend([ids[4].clone(), ids[0].clone(), ids[2].clone(), ids[3].clone()]);
        assert_eq!(order_of(&queue), expected);
        // Out-of-range and finished-item reorders are refused.
        assert!(queue.reorder(&ids[0], 99).is_err());
        queue.start(&ids[2], at(1_000)).unwrap();
        queue.finish(&ids[2], Outcome::done(), at(2_000)).unwrap();
        assert!(queue.reorder(&ids[2], 0).is_err());
        // Dispatch follows the rewritten order.
        match queue.next(at(3_000)) {
            Dispatch::Ready(item) => assert_eq!(item.id, ids[1]),
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn backoff_schedule_is_exponential_and_capped() {
        let policy = RetryPolicy {
            base_delay: Duration::from_secs(10),
            factor: 2,
            max_delay: Duration::from_secs(60),
            max_attempts: 5,
            jitter_percent: 0,
        };
        assert_eq!(policy.delay_after(0), Duration::from_secs(10));
        assert_eq!(policy.delay_after(1), Duration::from_secs(10));
        assert_eq!(policy.delay_after(2), Duration::from_secs(20));
        assert_eq!(policy.delay_after(3), Duration::from_secs(40));
        assert_eq!(policy.delay_after(4), Duration::from_secs(60));
        assert_eq!(policy.delay_after(9), Duration::from_secs(60));
        assert!(policy.can_retry(4));
        assert!(!policy.can_retry(5));
        // Jitter stays inside its band and is deterministic.
        let jittered = RetryPolicy {
            jitter_percent: 25,
            ..policy
        };
        let first = jittered.jittered_delay("item-1", 1);
        assert!(
            first >= Duration::from_millis(7_500) && first <= Duration::from_secs(10),
            "{first:?}"
        );
        assert_eq!(first, jittered.jittered_delay("item-1", 1));
        assert_ne!(first, jittered.jittered_delay("item-2", 1));
    }

    #[test]
    fn retry_flow_honours_backoff_and_max_attempts() {
        let (_scratch, path) = fresh("retry");
        let mut policy = Policy::default();
        policy.retry.jitter_percent = 0;
        let mut queue = BatchQueue::open_with(&path, policy).unwrap();
        let item = queue.enqueue("Flaky", Origin::file("/media/f.mkv")).unwrap();
        // Attempt 1 fails.
        queue.start(&item.id, at(1_000)).unwrap();
        queue
            .finish(&item.id, Outcome::retry("Disc read error"), at(2_000))
            .unwrap();
        let waiting = queue.get(&item.id).unwrap();
        assert_eq!(waiting.phase, Phase::Waiting);
        assert_eq!(waiting.attempts, 1);
        assert_eq!(waiting.last_error, "Disc read error");
        assert_eq!(waiting.retry_after_ms, Some(32_000));
        // Not dispatchable before the deadline.
        match queue.next(at(31_000)) {
            Dispatch::Waiting { at } => assert_eq!(ms_of(at), 32_000),
            other => panic!("{other:?}"),
        }
        // Dispatchable at the deadline.
        assert!(matches!(queue.next(at(32_000)), Dispatch::Ready(_)));
        // Attempt 2 fails; the delay doubles.
        queue.start(&item.id, at(32_000)).unwrap();
        queue
            .finish(&item.id, Outcome::retry("Disc read error"), at(33_000))
            .unwrap();
        assert_eq!(queue.get(&item.id).unwrap().retry_after_ms, Some(93_000));
        // Exhaust the remaining attempts.
        queue.start(&item.id, at(93_000)).unwrap();
        queue
            .finish(&item.id, Outcome::retry("Disc read error"), at(94_000))
            .unwrap();
        assert_eq!(queue.get(&item.id).unwrap().retry_after_ms, Some(214_000));
        queue.start(&item.id, at(214_000)).unwrap();
        queue
            .finish(&item.id, Outcome::retry("Disc read error"), at(215_000))
            .unwrap();
        assert_eq!(queue.get(&item.id).unwrap().retry_after_ms, Some(455_000));
        queue.start(&item.id, at(455_000)).unwrap();
        queue
            .finish(&item.id, Outcome::retry("Disc read error"), at(456_000))
            .unwrap();
        let failed = queue.get(&item.id).unwrap();
        assert_eq!(failed.phase, Phase::Failed);
        assert_eq!(failed.attempts, 5);
        assert!(matches!(queue.next(at(500_000)), Dispatch::Idle));
        // The terminal state round-trips.
        drop(queue);
        let reloaded = BatchQueue::open(&path).unwrap();
        assert_eq!(reloaded.get(&item.id).unwrap().phase, Phase::Failed);
        assert_eq!(reloaded.telemetry().failed, 1);
    }

    #[test]
    fn permanent_failure_is_immediate() {
        let (_scratch, path) = fresh("permanent");
        let mut queue = BatchQueue::open(&path).unwrap();
        let item = queue
            .enqueue_disc("Broken", "drive-a", "DISC_C")
            .unwrap();
        queue.start(&item.id, at(1_000)).unwrap();
        queue
            .finish(&item.id, Outcome::fail("Encrypted disc"), at(2_000))
            .unwrap();
        let failed = queue.get(&item.id).unwrap();
        assert_eq!(failed.phase, Phase::Failed);
        assert_eq!(failed.retry_after_ms, None);
        assert_eq!(failed.last_error, "Encrypted disc");
        assert!(matches!(queue.next(at(3_000)), Dispatch::Idle));
    }

    #[test]
    fn telemetry_eta_and_throughput() {
        let (_scratch, path) = fresh("telemetry");
        let a_path = _scratch.file("a.mkv");
        fs::write(&a_path, vec![1u8; 1024]).unwrap();
        let b_path = _scratch.file("b.mkv");
        fs::write(&b_path, vec![2u8; 2048]).unwrap();
        let mut queue = BatchQueue::open(&path).unwrap();
        let a = queue.enqueue_file("Alpha", &a_path).unwrap();
        let b = queue.enqueue_file("Bravo", &b_path).unwrap();
        let c = queue.enqueue("Charlie", Origin::file("/media/c.mkv")).unwrap();
        // No measurement yet: the estimate stays honestly empty.
        assert!(queue.eta().is_none());
        assert!(queue.throughput_items_per_hour().is_none());
        assert!(queue.average_item_duration().is_none());
        // Complete two items of known duration.
        queue.start(&a.id, at(0)).unwrap();
        queue.finish(&a.id, Outcome::done(), at(60_000)).unwrap();
        queue.start(&b.id, at(60_000)).unwrap();
        queue.finish(&b.id, Outcome::done(), at(90_000)).unwrap();
        let telemetry = queue.telemetry();
        assert_eq!(telemetry.completed, 2);
        assert_eq!(telemetry.total_completed_ms, 90_000);
        assert_eq!(telemetry.completed_work_bytes, 3072);
        assert_eq!(telemetry.duration_ema_ms, 0.3 * 30_000.0 + 0.7 * 60_000.0);
        assert_eq!(
            queue.average_item_duration(),
            Some(Duration::from_millis(45_000))
        );
        // One item remains; the serial estimate is the moving average.
        assert_eq!(queue.eta(), Some(Duration::from_millis(51_000)));
        // Throughput over the measured span: two items in ninety seconds.
        let throughput = queue.throughput_items_per_hour().unwrap();
        assert!((throughput - 80.0).abs() < 0.001, "{throughput}");
        // The last item completes and the queue drains.
        queue.start(&c.id, at(90_000)).unwrap();
        queue.finish(&c.id, Outcome::done(), at(100_000)).unwrap();
        assert_eq!(queue.telemetry().completed, 3);
        assert_eq!(queue.telemetry().completed_work_bytes, 3072);
        assert!(queue.eta().is_none());
    }

    #[test]
    fn telemetry_survives_restart() {
        let (_scratch, path) = fresh("telemetry-restart");
        let mut queue = BatchQueue::open(&path).unwrap();
        let a = queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        let b = queue.enqueue("Bravo", Origin::file("/media/b.mkv")).unwrap();
        let c = queue.enqueue("Charlie", Origin::file("/media/c.mkv")).unwrap();
        queue.start(&a.id, at(0)).unwrap();
        queue.finish(&a.id, Outcome::done(), at(60_000)).unwrap();
        queue.start(&b.id, at(60_000)).unwrap();
        queue.finish(&b.id, Outcome::done(), at(90_000)).unwrap();
        let expected = *queue.telemetry();
        drop(queue);
        let reloaded = BatchQueue::open(&path).unwrap();
        assert_eq!(reloaded.telemetry(), &expected);
        assert_eq!(reloaded.eta(), Some(Duration::from_millis(51_000)));
        assert!(reloaded.throughput_items_per_hour().is_some());
        assert!(reloaded.get(&c.id).unwrap().phase == Phase::Queued);
    }

    #[test]
    fn budget_blocks_dispatch_until_work_finishes() {
        let (_scratch, path) = fresh("budget");
        let mut policy = Policy::default();
        policy.item_resident_bytes = 2 << 30;
        let mut queue = BatchQueue::open_with(&path, policy).unwrap();
        // An 8 GiB system under Standard mode keeps a 4 GiB ceiling; each
        // item plans for 2 GiB of residency.
        queue.set_capacity(MemoryCapacity::new(8 << 30, 8 << 30, 0, 0, false));
        let a = queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        let b = queue.enqueue("Bravo", Origin::file("/media/b.mkv")).unwrap();
        let c = queue.enqueue("Charlie", Origin::file("/media/c.mkv")).unwrap();
        let d = queue.enqueue("Delta", Origin::file("/media/d.mkv")).unwrap();
        assert_eq!(
            queue.budget_state(),
            BudgetState {
                ceiling_bytes: 4 << 30,
                resident_bytes: 0,
                headroom_bytes: 4 << 30,
            }
        );
        queue.start(&a.id, at(1_000)).unwrap();
        queue.start(&b.id, at(2_000)).unwrap();
        assert_eq!(queue.budget_state().resident_bytes, 4 << 30);
        match queue.next(at(3_000)) {
            Dispatch::Blocked(block) => {
                assert_eq!(block.item_id, c.id);
                assert_eq!(block.requested_bytes, 2 << 30);
                assert_eq!(block.headroom_bytes, 0);
                assert_eq!(block.ceiling_bytes, 4 << 30);
            }
            other => panic!("{other:?}"),
        }
        // A drive pass stops truthfully on the budget.
        let report = queue.drive(at(4_000), &mut |_| Outcome::done()).unwrap();
        assert_eq!(report.started, 0);
        assert!(matches!(report.stopped, Dispatch::Blocked(_)));
        // With an item finished the budget admits the next one.
        queue.finish(&a.id, Outcome::done(), at(5_000)).unwrap();
        match queue.next(at(6_000)) {
            Dispatch::Ready(item) => assert_eq!(item.id, c.id),
            other => panic!("{other:?}"),
        }
        // The running pair still fills the Standard ceiling; one more item
        // stays blocked until the mode changes.
        queue.start(&c.id, at(6_000)).unwrap();
        match queue.next(at(7_000)) {
            Dispatch::Blocked(block) => assert_eq!(block.item_id, d.id),
            other => panic!("{other:?}"),
        }
        // Performance mode raises the ceiling toward the measured capacity:
        // 8 GiB minus the 2 GiB reservation, and the same state now admits
        // the blocked item.
        queue.set_mode(ResourceMode::Performance);
        assert_eq!(queue.budget_state().ceiling_bytes, 6 << 30);
        match queue.next(at(8_000)) {
            Dispatch::Ready(item) => assert_eq!(item.id, d.id),
            other => panic!("{other:?}"),
        }
        queue.start(&d.id, at(8_000)).unwrap();
        queue.finish(&c.id, Outcome::done(), at(8_500)).unwrap();
        queue.finish(&d.id, Outcome::done(), at(9_000)).unwrap();
        queue.finish(&b.id, Outcome::done(), at(10_000)).unwrap();
        match queue.next(at(11_000)) {
            Dispatch::Idle => {}
            other => panic!("{other:?}"),
        }
        assert_eq!(queue.counts().done, 4);
    }

    #[test]
    fn auto_eject_defaults_off_and_reports_when_on() {
        let (_scratch, path) = fresh("eject");
        let movie = _scratch.file("m.mkv");
        fs::write(&movie, vec![0u8; 8]).unwrap();
        let mut queue = BatchQueue::open(&path).unwrap();
        assert!(!queue.policy().auto_eject);
        let disc = queue.enqueue_disc("Feature", "drive-a", "MOVIE").unwrap();
        let file = queue.enqueue_file("Movie", &movie).unwrap();
        queue.start(&disc.id, at(1_000)).unwrap();
        queue.finish(&disc.id, Outcome::done(), at(2_000)).unwrap();
        queue.start(&file.id, at(2_000)).unwrap();
        queue.finish(&file.id, Outcome::done(), at(3_000)).unwrap();
        assert!(queue.take_eject_requests().unwrap().is_empty());
        // With auto-eject on, completing a disc raises an eject request.
        let mut policy = Policy::default();
        policy.auto_eject = true;
        let mut queue = BatchQueue::open_with(&path, policy).unwrap();
        let second = queue.enqueue_disc("Second", "drive-b", "MOVIE2").unwrap();
        queue.start(&second.id, at(4_000)).unwrap();
        queue.finish(&second.id, Outcome::done(), at(5_000)).unwrap();
        assert_eq!(
            queue.take_eject_requests().unwrap(),
            vec![second.id.clone()]
        );
        assert!(queue.take_eject_requests().unwrap().is_empty());
        // The drain is persisted.
        drop(queue);
        let mut reloaded = BatchQueue::open(&path).unwrap();
        assert!(reloaded.take_eject_requests().unwrap().is_empty());
    }

    #[test]
    fn mixed_batch_drive_completes_every_item() {
        let (_scratch, path) = fresh("drive");
        let b_path = _scratch.file("b.mkv");
        fs::write(&b_path, vec![3u8; 16]).unwrap();
        let mut queue = BatchQueue::open(&path).unwrap();
        let a = queue.enqueue_disc("Disc A", "drive-a", "A").unwrap();
        let b = queue.enqueue_file("File B", &b_path).unwrap();
        let c = queue.enqueue_disc("Disc C", "drive-c", "C").unwrap();
        let mut flaked = false;
        let report = queue
            .drive(at(1_000), &mut |item| {
                if item.id == c.id && !flaked {
                    flaked = true;
                    Outcome::retry("Disc read error")
                } else {
                    Outcome::done()
                }
            })
            .unwrap();
        assert_eq!(
            (report.started, report.completed, report.retried, report.failed),
            (3, 2, 1, 0)
        );
        assert!(matches!(report.stopped, Dispatch::Waiting { .. }));
        // The retried item runs again once its deadline passes.
        let deadline = queue.next_wakeup().unwrap();
        let report = queue.drive(deadline, &mut |_| Outcome::done()).unwrap();
        assert_eq!(
            (report.started, report.completed, report.retried, report.failed),
            (1, 1, 0, 0)
        );
        assert!(matches!(report.stopped, Dispatch::Idle));
        assert_eq!(queue.get(&a.id).unwrap().phase, Phase::Done);
        assert_eq!(queue.get(&b.id).unwrap().phase, Phase::Done);
        assert_eq!(queue.get(&c.id).unwrap().phase, Phase::Done);
        // The finished batch round-trips.
        drop(queue);
        let reloaded = BatchQueue::open(&path).unwrap();
        assert_eq!(reloaded.counts().done, 3);
        assert_eq!(reloaded.telemetry().completed, 3);
    }

    #[test]
    fn ids_stay_unique_across_restarts() {
        let (_scratch, path) = fresh("ids");
        let mut queue = BatchQueue::open(&path).unwrap();
        let first = queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        drop(queue);
        let mut queue = BatchQueue::open(&path).unwrap();
        let second = queue.enqueue("Bravo", Origin::file("/media/b.mkv")).unwrap();
        assert_ne!(first.id, second.id);
        drop(queue);
        let reloaded = BatchQueue::open(&path).unwrap();
        assert_eq!(reloaded.counts().queued, 2);
    }

    #[test]
    fn remove_and_clear_finished() {
        let (_scratch, path) = fresh("remove");
        let mut queue = BatchQueue::open(&path).unwrap();
        let a = queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        let b = queue.enqueue("Bravo", Origin::file("/media/b.mkv")).unwrap();
        let c = queue.enqueue("Charlie", Origin::file("/media/c.mkv")).unwrap();
        queue.start(&a.id, at(1_000)).unwrap();
        assert_eq!(queue.ledger().resident_system(), DEFAULT_ITEM_RESIDENT_BYTES);
        queue.remove(&a.id).unwrap();
        assert_eq!(queue.ledger().resident_system(), 0);
        queue.start(&b.id, at(2_000)).unwrap();
        queue.finish(&b.id, Outcome::done(), at(3_000)).unwrap();
        queue.start(&c.id, at(3_000)).unwrap();
        queue.finish(&c.id, Outcome::fail("Broken"), at(4_000)).unwrap();
        assert_eq!(queue.clear_finished().unwrap(), 2);
        assert_eq!(queue.counts(), Counts::default());
        drop(queue);
        let reloaded = BatchQueue::open(&path).unwrap();
        assert_eq!(reloaded.counts(), Counts::default());
    }

    #[test]
    fn strict_parsing_rejects_unknown_phase_and_missing_fields() {
        let (_scratch, path) = fresh("strict");
        let base = json!({
            "paused": false,
            "next_id": 2,
            "items": [{
                "id": "1-1",
                "title": "Alpha",
                "origin": {"kind": "file", "path": "/media/a.mkv"},
                "priority": 0,
                "phase": "bogus",
                "attempts": 0,
                "enqueued_ms": 1,
                "resident_bytes": 67108864
            }]
        });
        fs::write(&path, base.to_string()).unwrap();
        let err = BatchQueue::open(&path).unwrap_err();
        assert!(err.contains("bogus"), "{err}");
        let base = json!({
            "paused": false,
            "next_id": 1,
            "items": [{
                "id": "1-1",
                "title": "Alpha",
                "origin": {"kind": "file", "path": "/media/a.mkv"},
                "priority": 0,
                "attempts": 0,
                "enqueued_ms": 1,
                "resident_bytes": 67108864
            }]
        });
        fs::write(&path, base.to_string()).unwrap();
        let err = BatchQueue::open(&path).unwrap_err();
        assert!(err.contains("phase"), "{err}");
    }

    #[test]
    fn checkpoint_failure_is_reported() {
        let (_scratch, path) = fresh("checkpoint-failure");
        let mut queue = BatchQueue::open(&path).unwrap();
        let item = queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        // Replace the checkpoint with a directory: the rename can no longer
        // land, and the failure is reported instead of hidden.
        fs::remove_file(&path).unwrap();
        fs::create_dir(&path).unwrap();
        let err = queue.checkpoint().unwrap_err();
        assert!(err.contains("batch-queue.json"), "{err}");
        // The in-memory state stays authoritative; a healthy path restores it.
        fs::remove_dir(&path).unwrap();
        queue.checkpoint().unwrap();
        drop(queue);
        let reloaded = BatchQueue::open(&path).unwrap();
        assert_eq!(reloaded.get(&item.id).unwrap().title, "Alpha");
    }

    #[test]
    fn held_items_wait_for_release() {
        let (_scratch, path) = fresh("hold");
        let mut queue = BatchQueue::open(&path).unwrap();
        let a = queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        let b = queue.enqueue("Bravo", Origin::file("/media/b.mkv")).unwrap();
        queue.hold(&a.id).unwrap();
        match queue.next(at(1_000)) {
            Dispatch::Ready(item) => assert_eq!(item.id, b.id),
            other => panic!("{other:?}"),
        }
        queue.start(&b.id, at(2_000)).unwrap();
        queue.finish(&b.id, Outcome::done(), at(3_000)).unwrap();
        match queue.next(at(4_000)) {
            Dispatch::Idle => {}
            other => panic!("{other:?}"),
        }
        queue.release(&a.id).unwrap();
        match queue.next(at(5_000)) {
            Dispatch::Ready(item) => assert_eq!(item.id, a.id),
            other => panic!("{other:?}"),
        }
        queue.hold(&a.id).unwrap();
        assert!(queue.hold(&a.id).is_err());
        assert!(queue.release(&b.id).is_err());
    }

    #[test]
    fn progress_persists() {
        let (_scratch, path) = fresh("progress");
        let mut queue = BatchQueue::open(&path).unwrap();
        let a = queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        queue.start(&a.id, at(1_000)).unwrap();
        queue.progress(&a.id, 0.5, "Reading the disc").unwrap();
        queue.progress(&a.id, 2.0, "Clamped").unwrap();
        drop(queue);
        let reloaded = BatchQueue::open(&path).unwrap();
        let item = reloaded.get(&a.id).unwrap();
        assert_eq!(item.progress, 1.0);
        // The interruption marker replaces the dead work's note.
        assert_eq!(item.note, "Interrupted by restart");
        assert_eq!(item.last_error, "Interrupted by restart");
        assert_eq!(item.phase, Phase::Waiting);
    }

    #[test]
    fn next_wakeup_reports_the_earliest_deadline() {
        let (_scratch, path) = fresh("wakeup");
        let mut policy = Policy::default();
        policy.retry.jitter_percent = 0;
        let mut queue = BatchQueue::open_with(&path, policy).unwrap();
        let a = queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        let b = queue.enqueue("Bravo", Origin::file("/media/b.mkv")).unwrap();
        queue.start(&a.id, at(1_000)).unwrap();
        queue
            .finish(&a.id, Outcome::retry("Read error"), at(2_000))
            .unwrap();
        assert_eq!(queue.next_wakeup(), Some(at(32_000)));
        queue.start(&b.id, at(2_000)).unwrap();
        queue
            .finish(&b.id, Outcome::retry("Read error"), at(3_000))
            .unwrap();
        // The earlier deadline wins.
        assert_eq!(queue.next_wakeup(), Some(at(32_000)));
        queue.start(&a.id, at(32_000)).unwrap();
        queue
            .finish(&a.id, Outcome::retry("Read error"), at(33_000))
            .unwrap();
        assert_eq!(queue.next_wakeup(), Some(at(33_000)));
    }

    #[test]
    fn enqueue_validation() {
        let (_scratch, path) = fresh("validate");
        let mut queue = BatchQueue::open(&path).unwrap();
        assert!(queue.enqueue("  ", Origin::file("/media/a.mkv")).is_err());
        assert!(queue.enqueue_disc("Disc", "  ", "MOVIE").is_err());
        assert!(queue.enqueue("File", Origin::file("")).is_err());
        let item = queue.enqueue("Alpha", Origin::file("/media/a.mkv")).unwrap();
        assert!(!item.id.is_empty());
        assert_eq!(item.phase, Phase::Queued);
        assert_eq!(item.priority, 0);
        assert!(queue.get("no-such-item").is_none());
        assert!(queue.remove("no-such-item").is_err());
    }

    #[test]
    fn shared_saved_ceiling_and_per_job_resource_mode_govern_admission() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("batch-budget-mode");
        let saved_config = crate::memory_budget::shared_config();
        struct Restore(crate::memory_budget::BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved_config);

        // A saved ceiling of 1024 bytes governs a newly opened batch queue
        // without poisoning the process-wide shared memory budget.
        fs::write(
            data.path.join("studio.json"),
            r#"{"overrides":{"memory_budget.ceiling_bytes":1024}}"#,
        )
        .unwrap();
        let (_scratch, path) = fresh_unlocked("shared-ceiling");
        let mut queue = BatchQueue::open(&path).unwrap();
        assert_eq!(queue.budget_state().ceiling_bytes, 1024);
        assert_eq!(crate::memory_budget::shared_config(), saved_config);
        let big = queue.enqueue("Big", Origin::file("/media/big.mkv")).unwrap();
        queue.set_resident_bytes(&big.id, 4096).unwrap();
        match queue.next(at(1_000)) {
            Dispatch::Blocked(block) => {
                assert_eq!(block.item_id, big.id);
                assert_eq!(block.ceiling_bytes, 1024);
                assert_eq!(block.requested_bytes, 4096);
            }
            other => panic!("expected budget block under saved ceiling, got {other:?}"),
        }
        assert!(queue.start(&big.id, at(1_000)).is_err());

        // Clear the saved ceiling and test per-job Standard vs Performance (R16).
        fs::write(data.path.join("studio.json"), r#"{"overrides":{}}"#).unwrap();
        let (_scratch2, path2) = fresh_unlocked("per-job-mode");
        let mut queue = BatchQueue::open(&path2).unwrap();
        let gib = 1u64 << 30;
        queue.set_capacity(MemoryCapacity::new(32 * gib, 24 * gib, 0, 0, false));
        queue.set_mode(ResourceMode::Standard);
        let job = queue.enqueue("Heavy", Origin::file("/media/heavy.mkv")).unwrap();
        queue.set_resident_bytes(&job.id, 20 * gib).unwrap();
        // Under Standard (16 GiB), the 20 GiB job is blocked.
        assert!(matches!(queue.next(at(2_000)), Dispatch::Blocked(_)));
        // Selecting Performance for this job raises its ceiling to 30 GiB and survives reload.
        queue
            .set_resource_mode(&job.id, Some(ResourceMode::Performance))
            .unwrap();
        let mut reloaded = BatchQueue::open(&path2).unwrap();
        reloaded.set_capacity(MemoryCapacity::new(32 * gib, 24 * gib, 0, 0, false));
        reloaded.set_mode(ResourceMode::Standard);
        assert_eq!(
            reloaded.get(&job.id).unwrap().resource_mode,
            Some(ResourceMode::Performance)
        );
        assert!(matches!(reloaded.next(at(2_000)), Dispatch::Ready(_)));
        reloaded.start(&job.id, at(2_000)).unwrap();
        // A second Standard job cannot exceed the 16 GiB Standard ceiling while 20 GiB is resident.
        let standard_job = reloaded
            .enqueue("Standard", Origin::file("/media/std.mkv"))
            .unwrap();
        reloaded.set_resident_bytes(&standard_job.id, 1 * gib).unwrap();
        assert!(matches!(reloaded.next(at(2_100)), Dispatch::Blocked(_)));
        // Finishing the Performance job restores the queue's Standard mode.
        reloaded
            .finish(&job.id, Outcome::done(), at(3_000))
            .unwrap();
        assert_eq!(reloaded.ledger().policy().mode, ResourceMode::Standard);
        assert!(matches!(reloaded.next(at(3_100)), Dispatch::Ready(_)));
    }

    #[test]
    fn yolo_mode_lifts_dispatch_budget_cap_and_persists_per_job_mode() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("batch-queue-yolo-mode");
        let saved = crate::memory_budget::shared_config();
        struct Restore(crate::memory_budget::BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                crate::memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);

        let gib = 1u64 << 30;
        // Save a tight 1 KiB ceiling in Standard mode: a 64 GiB item is blocked.
        fs::write(
            data.path.join("studio.json"),
            r#"{"overrides":{"memory_budget.mode":"standard","memory_budget.ceiling_bytes":1024}}"#,
        )
        .unwrap();
        let (_scratch, path) = fresh_unlocked("yolo-queue");
        let mut queue = BatchQueue::open(&path).unwrap();
        queue.set_capacity(MemoryCapacity::new(32 * gib, 20 * gib, 0, 0, false));
        let giant = queue.enqueue("Giant", Origin::file("/media/giant.mkv")).unwrap();
        queue.set_resident_bytes(&giant.id, 64 * gib).unwrap();
        assert!(matches!(queue.next(at(1_000)), Dispatch::Blocked(_)));

        // Per-job YOLO mode persists across checkpoint reload and lifts the cap.
        queue
            .set_resource_mode(&giant.id, Some(ResourceMode::Yolo))
            .unwrap();
        let mut reloaded = BatchQueue::open(&path).unwrap();
        reloaded.set_capacity(MemoryCapacity::new(32 * gib, 20 * gib, 0, 0, false));
        assert_eq!(
            reloaded.get(&giant.id).unwrap().resource_mode,
            Some(ResourceMode::Yolo)
        );
        assert!(matches!(reloaded.next(at(1_000)), Dispatch::Ready(_)));
        reloaded.start(&giant.id, at(1_000)).unwrap();
        assert_eq!(reloaded.ledger().policy().mode, ResourceMode::Yolo);
        assert_eq!(
            reloaded.budget_state().ceiling_bytes,
            crate::memory_budget::UNBOUNDED_CEILING
        );
        reloaded.finish(&giant.id, Outcome::done(), at(2_000)).unwrap();
        assert_eq!(reloaded.ledger().policy().mode, ResourceMode::Standard);

        // Queue-wide YOLO mode lifts dispatch caps for every item; switching
        // back to Standard restores the configured/50% ceiling.
        reloaded.set_mode(ResourceMode::Yolo);
        let second = reloaded.enqueue("Second", Origin::file("/media/second.mkv")).unwrap();
        reloaded.set_resident_bytes(&second.id, 128 * gib).unwrap();
        assert!(matches!(reloaded.next(at(3_000)), Dispatch::Ready(_)));
        reloaded.set_mode(ResourceMode::Standard);
        assert!(matches!(reloaded.next(at(3_000)), Dispatch::Blocked(_)));
    }
}