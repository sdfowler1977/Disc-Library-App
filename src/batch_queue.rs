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
    collections::BTreeMap,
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

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}

fn ms_of(t: SystemTime) -> u64 {
    t.duration_since(UNIX_EPOCH).unwrap_or_default().as_millis() as u64
}

/// Make `path` absolute against the current directory when it is relative,
/// so a relinked origin survives a change of working directory.
fn absolute_path(path: &Path) -> R<PathBuf> {
    if path.is_absolute() {
        return Ok(path.to_path_buf());
    }
    let cwd = std::env::current_dir().map_err(|e| format!("Cannot read current directory: {e}"))?;
    Ok(cwd.join(path))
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
}

impl Phase {
    /// True for the two terminal states.
    pub fn terminal(self) -> bool {
        matches!(self, Phase::Done | Phase::Failed)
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
        crate::queue::home().join(CHECKPOINT_FILE)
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
        let budget_policy = crate::engine_cli::effective_memory_budget_policy()?;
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
            if self.policy.retry.can_retry(item.attempts) {
                item.phase = Phase::Waiting;
                item.retry_after_ms = Some(
                    now_ms
                        + self
                            .policy
                            .retry
                            .jittered_delay(&item.id, item.attempts)
                            .as_millis() as u64,
                );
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
        let title = title.trim();
        if title.is_empty() {
            return Err("Give the batch item a name".into());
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
            priority: 0,
            phase: Phase::Queued,
            attempts: 0,
            retry_after_ms: None,
            last_error: String::new(),
            note: String::new(),
            progress: 0.0,
            resident_bytes: self.policy.item_resident_bytes,
            resource_mode: None,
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

    /// Point a file-backed item at a replacement file. The item keeps its
    /// queue position, its priority, and every other setting: only the
    /// origin path changes. A disc-backed item has no file to relink.
    pub fn relink(&mut self, id: &str, replacement: &Path) -> R<()> {
        let absolute = absolute_path(replacement)?;
        if !absolute.is_file() {
            return Err(format!("Replacement {} is not a file", absolute.display()));
        }
        let item = self
            .items
            .get_mut(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        match &mut item.origin {
            Origin::File { path } => *path = absolute,
            Origin::Disc { .. } => {
                return Err(format!("Item {id:?} does not read from a file"));
            }
        }
        self.checkpoint()
    }

    /// Return an item to the dispatch pool: a held or waiting item is
    /// released, and a failed item receives a fresh attempt budget. A queued
    /// item is already in the pool; a running or completed item cannot be
    /// rearmed.
    pub fn rearm(&mut self, id: &str) -> R<()> {
        let item = self
            .items
            .get_mut(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        match item.phase {
            Phase::Queued => {}
            Phase::Held | Phase::Waiting => {
                item.phase = Phase::Queued;
                item.retry_after_ms = None;
            }
            Phase::Failed => {
                item.phase = Phase::Queued;
                item.attempts = 0;
                item.retry_after_ms = None;
                item.last_error = String::new();
            }
            Phase::Running | Phase::Done => {
                return Err(format!("Item {id:?} cannot be rearmed while {:?}", item.phase));
            }
        }
        self.checkpoint()
    }

    /// Park an item out of the dispatch pool until it is released or
    /// rearmed. A running or completed item cannot be skipped.
    pub fn skip(&mut self, id: &str) -> R<()> {
        let item = self
            .items
            .get_mut(id)
            .ok_or_else(|| format!("No batch item {id:?}"))?;
        match item.phase {
            Phase::Queued | Phase::Waiting | Phase::Failed => {
                item.phase = Phase::Held;
                item.retry_after_ms = None;
            }
            Phase::Held => {}
            Phase::Running | Phase::Done => {
                return Err(format!("Item {id:?} cannot be skipped while {:?}", item.phase));
            }
        }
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
                    if self.policy.retry.can_retry(item.attempts) {
                        item.retry_after_ms = Some(
                            now_ms
                                + self
                                    .policy
                                    .retry
                                    .jittered_delay(id, item.attempts)
                                    .as_millis() as u64,
                        );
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
        self.checkpoint()?;
        let item = &self.items[id];
        if item.phase.terminal() {
            use disc_library::job_notifications::{finished, Event, Kind};
            let kind = if is_disc { Kind::Disc } else { Kind::Conversion };
            let event = if item.phase == Phase::Done { Event::Success } else { Event::Failure };
            finished(kind, event, &item.title, Some(id), item.phase.name());
        }
        Ok(())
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

