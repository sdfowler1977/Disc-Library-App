//! The batch render queue: the persistent queue of render jobs, the watch
//! folder that feeds it, the presets one source fans out to, the retry
//! schedule for failed work, and the telemetry the product reports while the
//! queue runs.
//!
//! Six parts, each usable on its own:
//!
//! 1. *The queue* — a single-owner state machine holding render jobs. Each
//!    job names one source file and one output preset and carries a dispatch
//!    priority. Dispatch admits jobs while free slots remain, highest
//!    priority first and, within one priority, in submission order. Nothing
//!    caps the number of jobs and nothing caps the number of slots: both are
//!    configuration the consumer supplies.
//!
//! 2. *Retry* — a failed job is rescheduled through a geometric backoff
//!    until its attempt budget is spent, and a job that spends its budget
//!    becomes a dead-lettered job. An attempt budget of zero means unlimited:
//!    the delay keeps growing and the job is never dead-lettered.
//!
//! 3. *The watch folder* — a settle detector that ignores files a writer is
//!    still producing until their size and modification time stop changing
//!    for the settle window, and that ignores files whose name ends with one
//!    of the in-progress suffixes the consumer configures. Sources that settle
//!    fan out to the configured presets.
//!
//! 4. *The checkpoint* — the queue state is written as JSON carrying a
//!    readable format marker, atomically: a uniquely named temporary file
//!    beside the checkpoint is written and flushed, renamed over the
//!    checkpoint, and the directory entry is synced. A crash at any point
//!    leaves either the previous checkpoint or the new one on disk, never a
//!    partial one. Opening a queue recovers whatever survived the last crash;
//!    work that was running is treated as an interrupted attempt and
//!    rescheduled through the retry machinery, with its attempt count
//!    preserved.
//!
//! 5. *The telemetry* — the completed and dead-lettered counts, the moving
//!    average of completed durations, and the ETA and throughput the product
//!    reports. The telemetry survives the restart with the queue.
//!
//! 6. *The pool* — the worker pool that runs the jobs of a queue on several
//!    threads. The pool admits work through the queue's own dispatch, runs
//!    the registered handler of each job, writes the real output files and
//!    the manifests that go with them, and tracks the live progress, the
//!    retries and the cancellations while the work runs.
//!
//! # Identity
//!
//! The checkpoint carries no record of the machine or of the person using it:
//! no user, host, or creator field and no provenance of any kind. The source
//! paths are work data, not identity. The manifest a handler writes carries
//! the same: the job, the preset, the paths, the sizes and the digest of the
//! output, and nothing that names the machine or the person who ran it.
//!
//! # Policy
//!
//! The policy is not part of the checkpoint; it comes from the consumer's
//! settings on every open. Every field is configurable: the concurrency, the
//! attempt budget, the backoff base and growth, and the delay ceiling, which
//! is unbounded unless the consumer sets one. The watch policy is likewise
//! wholly configurable: the settle window and the in-progress suffixes.
//!
//! The queue itself is a pure state machine and accounting: no threads and
//! no unsafe. The pool beside it runs the jobs on threads and writes real
//! files, and it keeps the queue single-owner by holding it behind a lock.

use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{
    cmp::Reverse,
    collections::{BTreeMap, VecDeque},
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, AtomicU64, Ordering},
    sync::{Arc, Condvar, Mutex, MutexGuard},
    thread::{self, JoinHandle},
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

/// The readable format marker every render queue checkpoint carries.
pub const FORMAT_MARKER: &str = "render-queue.checkpoint";
/// The checkpoint file name used when no explicit path is given.
pub const CHECKPOINT_FILE: &str = "render-queue.json";
/// The smoothing constant of the completed-duration moving average.
const DURATION_SMOOTHING: f64 = 0.3;
/// The number of milliseconds in one hour.
const MILLIS_PER_HOUR: f64 = 3_600_000.0;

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

/// A render preset: one named output profile a source is rendered to.
///
/// The name is the handle the renderer resolves the profile by; the suffix is
/// appended to the source file stem to name the output; the settings carry
/// the profile's parameters as strings, which the queue never interprets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RenderPreset {
    /// The profile name the renderer resolves.
    pub name: String,
    /// The suffix appended to the source stem to name the output file.
    pub output_suffix: String,
    /// The profile parameters, carried opaquely by the queue.
    pub settings: BTreeMap<String, String>,
}

impl RenderPreset {
    /// A preset with the given name, output suffix, and no settings.
    pub fn new(name: impl Into<String>, output_suffix: impl Into<String>) -> Self {
        RenderPreset {
            name: name.into(),
            output_suffix: output_suffix.into(),
            settings: BTreeMap::new(),
        }
    }
}

/// The state one render job is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    /// Waiting for a dispatch slot.
    Queued,
    /// Admitted to a slot; the render is in flight.
    Running,
    /// Failed one or more times; waiting for its retry deadline.
    Waiting,
    /// Finished successfully.
    Completed,
    /// Spent its attempt budget; terminal.
    DeadLettered,
    /// Called off by the consumer; terminal.
    Cancelled,
}

impl JobState {
    /// True for the states no further work follows.
    pub fn terminal(&self) -> bool {
        matches!(
            self,
            JobState::Completed | JobState::DeadLettered | JobState::Cancelled
        )
    }

    /// The readable name the checkpoint carries.
    pub fn label(&self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Waiting => "waiting",
            JobState::Completed => "completed",
            JobState::DeadLettered => "dead-lettered",
            JobState::Cancelled => "cancelled",
        }
    }

    fn parse(label: &str) -> Result<JobState, String> {
        match label {
            "queued" => Ok(JobState::Queued),
            "running" => Ok(JobState::Running),
            "waiting" => Ok(JobState::Waiting),
            "completed" => Ok(JobState::Completed),
            "dead-lettered" => Ok(JobState::DeadLettered),
            "cancelled" => Ok(JobState::Cancelled),
            other => Err(format!(
                "a job in the render queue file carries the unrecognized state {other:?}"
            )),
        }
    }
}

/// The concurrency and retry policy of the queue.
///
/// Every field is configurable and nothing is capped: the concurrency is the
/// number of jobs the queue renders at once, the attempt budget counts every
/// attempt including the first and zero means unlimited, and the delay
/// ceiling is unbounded unless the consumer sets one.
#[derive(Clone, Debug)]
pub struct RenderPolicy {
    /// The number of jobs the queue renders at once.
    pub concurrency: usize,
    /// The total attempts allowed per job, including the first; zero means
    /// unlimited.
    pub max_attempts: u32,
    /// The delay after the first failure.
    pub base_delay: Duration,
    /// The factor the delay grows by per further failure.
    pub factor: u32,
    /// The ceiling on any single delay; None leaves the delay unbounded.
    pub max_delay: Option<Duration>,
}

impl Default for RenderPolicy {
    fn default() -> Self {
        RenderPolicy {
            concurrency: std::thread::available_parallelism().map_or(1, usize::from),
            max_attempts: 3,
            base_delay: Duration::from_secs(30),
            factor: 2,
            max_delay: None,
        }
    }
}

impl RenderPolicy {
    /// Refuse a policy the queue cannot run: a concurrency of zero would
    /// dispatch nothing forever.
    pub fn validate(&self) -> Result<(), String> {
        if self.concurrency == 0 {
            return Err("the render policy carries a concurrency of zero".into());
        }
        Ok(())
    }

    /// The delay that follows `attempts` failures. The delay grows by
    /// `factor` per failure and never exceeds `max_delay` when one is set.
    pub fn delay_after(&self, attempts: u32) -> Duration {
        let growths = attempts.saturating_sub(1);
        if growths > 0 && self.factor == 0 {
            return Duration::from_millis(0);
        }
        let mut delay = self.base_delay.as_millis() as u128;
        let mut remaining = growths;
        while remaining > 0 && self.factor > 1 && delay < u128::MAX {
            delay = delay.saturating_mul(self.factor as u128);
            remaining -= 1;
        }
        if let Some(max) = self.max_delay {
            delay = delay.min(max.as_millis() as u128);
        }
        Duration::from_millis(delay.min(u64::MAX as u128) as u64)
    }

    /// True when `attempts` failures leave the job retryable. An attempt
    /// budget of zero is unlimited.
    pub fn can_retry(&self, attempts: u32) -> bool {
        self.max_attempts == 0 || attempts < self.max_attempts
    }
}

/// The watch-folder policy: how long a file must stand still before it is
/// settled, and which in-progress file names are ignored outright.
#[derive(Clone, Debug)]
pub struct WatchPolicy {
    /// How long the size and modification time must stand still before a
    /// file counts as settled.
    pub settle_window: Duration,
    /// File-name suffixes whose files are ignored while a writer produces
    /// them, such as a partial-download suffix.
    pub ignore_suffixes: Vec<String>,
}

impl Default for WatchPolicy {
    fn default() -> Self {
        WatchPolicy {
            settle_window: Duration::from_secs(2),
            ignore_suffixes: vec![".part".into(), ".tmp".into()],
        }
    }
}

/// One file's settle observation: the size and modification time the last
/// scan measured, when the current pair first appeared, and whether this
/// settle episode was already reported.
#[derive(Clone, Copy, Debug)]
struct Observation {
    size: u64,
    modified_ms: u64,
    stable_since_ms: u64,
    reported: bool,
}

/// The outcome of one watch scan.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ScanReport {
    /// Files that just settled: unchanged for the whole settle window. Each
    /// is reported once per settle episode; a file that grows again settles
    /// again after it stands still again.
    pub settled: Vec<PathBuf>,
    /// Files observed but not settled in this episode: first seen, or changed
    /// since the last scan. A file that has already settled and been reported
    /// is in neither list until it changes again.
    pub growing: Vec<PathBuf>,
    /// Files whose name ends with one of the ignored suffixes.
    pub ignored: Vec<PathBuf>,
}

/// The watch-folder settle detector.
///
/// One scan measures the size and modification time of every file in the
/// folder. A file settles when its size and modification time stand still
/// for the whole settle window; a file a writer is still growing never
/// settles, because every scan that catches a change restarts the window.
/// Files the writer produces under an ignored suffix are reported as ignored
/// and never settle. The detector holds no state beyond its observations, so
/// the scan cadence belongs to the consumer.
#[derive(Debug)]
pub struct SettleDetector {
    policy: WatchPolicy,
    observed: BTreeMap<PathBuf, Observation>,
}

impl SettleDetector {
    /// A detector for one watch policy.
    pub fn new(policy: WatchPolicy) -> Self {
        SettleDetector {
            policy,
            observed: BTreeMap::new(),
        }
    }

    /// The policy in force.
    pub fn policy(&self) -> &WatchPolicy {
        &self.policy
    }

    /// One scan of the folder. Files that vanished between scans leave their
    /// observations behind, and a file that reappears is observed again from
    /// scratch.
    pub fn scan(&mut self, directory: &Path, now: SystemTime) -> Result<ScanReport, String> {
        let now_ms = ms_of(now);
        let entries = fs::read_dir(directory)
            .map_err(|e| format!("read the watch folder {}: {e}", directory.display()))?;
        let mut report = ScanReport::default();
        let mut seen: BTreeMap<PathBuf, Observation> = BTreeMap::new();
        for entry in entries {
            let Ok(entry) = entry else {
                continue;
            };
            let path = entry.path();
            let Ok(metadata) = entry.metadata() else {
                continue;
            };
            if !metadata.is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if self
                .policy
                .ignore_suffixes
                .iter()
                .any(|suffix| name.ends_with(suffix.as_str()))
            {
                report.ignored.push(path);
                continue;
            }
            let size = metadata.len();
            let modified_ms = metadata.modified().ok().map(ms_of).unwrap_or_default();
            let observation = match self.observed.get(&path) {
                Some(previous) if previous.size == size && previous.modified_ms == modified_ms => {
                    *previous
                }
                _ => Observation {
                    size,
                    modified_ms,
                    stable_since_ms: now_ms,
                    reported: false,
                },
            };
            let settled = !observation.reported
                && now_ms.saturating_sub(observation.stable_since_ms)
                    >= self.policy.settle_window.as_millis() as u64;
            if settled {
                report.settled.push(path.clone());
            } else if !observation.reported {
                // A file that has already settled and been reported is in
                // neither list until it changes again.
                report.growing.push(path.clone());
            }
            seen.insert(
                path,
                Observation {
                    reported: observation.reported || settled,
                    ..observation
                },
            );
        }
        self.observed = seen;
        Ok(report)
    }
}

/// The cumulative queue telemetry. Persisted with the queue so the estimate
/// survives a restart.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Telemetry {
    /// The jobs completed.
    pub completed: u64,
    /// The jobs that spent their attempt budget.
    pub dead_lettered: u64,
    /// The total duration of completed jobs, in milliseconds.
    pub total_duration_ms: u64,
    /// The moving average of completed job durations, in milliseconds.
    pub duration_ema_ms: f64,
    /// The start of the first dispatch, in unix milliseconds.
    pub first_started_ms: Option<u64>,
    /// The finish of the most recent terminal job, in unix milliseconds.
    pub last_finished_ms: Option<u64>,
}

impl Telemetry {
    fn to_json(&self) -> Value {
        json!({
            "completed": self.completed,
            "dead_lettered": self.dead_lettered,
            "total_duration_ms": self.total_duration_ms,
            "duration_ema_ms": self.duration_ema_ms,
            "first_started_ms": self.first_started_ms,
            "last_finished_ms": self.last_finished_ms,
        })
    }
}

/// The number of jobs in each state.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counts {
    pub queued: usize,
    pub running: usize,
    pub waiting: usize,
    pub completed: usize,
    pub dead_lettered: usize,
    pub cancelled: usize,
}

/// One render job: one source file rendered to one output preset, with its
/// persisted state.
#[derive(Clone, Debug)]
pub struct RenderJob {
    /// The stable job identity.
    pub id: u64,
    /// The source file the render reads.
    pub source: PathBuf,
    /// The output profile the render writes.
    pub preset: RenderPreset,
    /// The dispatch priority; higher runs first.
    pub priority: i32,
    /// The current state.
    pub state: JobState,
    /// The attempts made so far, including an interrupted attempt.
    pub attempts: u32,
    /// The retry deadline in unix milliseconds, for waiting jobs.
    pub retry_after_ms: Option<u64>,
    /// The submission time in unix milliseconds.
    pub submitted_ms: u64,
    /// The start of the current run, in unix milliseconds.
    pub started_ms: Option<u64>,
    /// The finish of the job, in unix milliseconds.
    pub finished_ms: Option<u64>,
    /// The message of the most recent failure, or the reason the job was
    /// called off.
    pub last_error: Option<String>,
    /// Last measured completion fraction, persisted for status readers.
    pub progress: f64,
    /// Verified media frames in the completed output.
    pub frames: Option<u64>,
}

impl RenderJob {
    /// The output path this job writes: the source file stem with the
    /// preset's suffix appended.
    pub fn output_path(&self) -> PathBuf {
        if let Some(path) = self.preset.settings.get("output") {
            return PathBuf::from(path);
        }
        let stem = self
            .source
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_default();
        self.source
            .with_file_name(format!("{stem}{}", self.preset.output_suffix))
    }

    fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "source": self.source.to_string_lossy(),
            "preset": {
                "name": self.preset.name,
                "output_suffix": self.preset.output_suffix,
                "settings": self.preset.settings,
            },
            "priority": self.priority,
            "state": self.state.label(),
            "attempts": self.attempts,
            "retry_after_ms": self.retry_after_ms,
            "submitted_ms": self.submitted_ms,
            "started_ms": self.started_ms,
            "finished_ms": self.finished_ms,
            "last_error": self.last_error,
            "progress": self.progress,
            "frames": self.frames,
        })
    }
}

/// Write `data` to `path` atomically: a temporary file beside the target is
/// written and flushed, renamed over the target, and the directory entry is
/// synced. A crash at any point leaves either the old target or the new one.
pub fn write_atomic(path: &Path, data: &str) -> Result<(), String> {
    write_atomic_bytes(path, data.as_bytes())
}

/// Write `data` to `path` atomically: the bytes go into a temporary file
/// beside the target, which is flushed, renamed over the target, and the
/// directory entry is synced. A crash at any point leaves either the old
/// target or the new one, never a half-written one.
fn write_atomic_bytes(path: &Path, data: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create the directory {}: {e}", parent.display()))?;
    }
    let tmp = temporary_path(path);
    let result = (|| -> Result<(), String> {
        let mut file =
            File::create_new(&tmp).map_err(|e| format!("create {}: {e}", tmp.display()))?;
        file.write_all(data)
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        file.sync_all()
            .map_err(|e| format!("flush {}: {e}", tmp.display()))?;
        fs::rename(&tmp, path).map_err(|e| format!("checkpoint {}: {e}", path.display()))?;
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

fn u64_field(value: &Value, name: &str) -> Result<u64, String> {
    value
        .get(name)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("the render queue file field {name:?} is missing or not a number"))
}

fn i64_field(value: &Value, name: &str) -> Result<i64, String> {
    value
        .get(name)
        .and_then(Value::as_i64)
        .ok_or_else(|| format!("the render queue file field {name:?} is missing or not a number"))
}

fn f64_field(value: &Value, name: &str) -> Result<f64, String> {
    value
        .get(name)
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("the render queue file field {name:?} is missing or not a number"))
}

fn optional_u64_field(value: &Value, name: &str) -> Result<Option<u64>, String> {
    match value.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(field) => field
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("the render queue file field {name:?} is not a number")),
    }
}

fn optional_string_field(value: &Value, name: &str) -> Result<Option<String>, String> {
    match value.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(field) => field
            .as_str()
            .map(str::to_owned)
            .map(Some)
            .ok_or_else(|| format!("the render queue file field {name:?} is not a string")),
    }
}

/// The batch render queue.
///
/// One owner drives a queue at a time. Every state change is checkpointed
/// before it is reported as successful, and opening a queue recovers whatever
/// survived the last crash. The policy comes from the consumer on every open
/// and is not part of the checkpoint.
#[derive(Debug)]
pub struct RenderQueue {
    path: PathBuf,
    policy: RenderPolicy,
    jobs: BTreeMap<u64, RenderJob>,
    next_id: u64,
    telemetry: Telemetry,
}

impl RenderQueue {
    /// Open the queue at `path`. A file that is already there is parsed, its
    /// interrupted work is recovered, and the recovery is checkpointed; a
    /// file that is not there is created with the empty queue. A file that
    /// carries no recognizable format marker is refused rather than guessed
    /// at, and the refused file is left untouched.
    pub fn open(path: impl Into<PathBuf>, policy: RenderPolicy) -> Result<RenderQueue, String> {
        let path = path.into();
        policy.validate()?;
        clean_stale_temporaries(&path);
        if path.exists() {
            let mut queue = load(&path, policy)?;
            if queue.recover_interrupted(SystemTime::now()) > 0 {
                queue.checkpoint()?;
            }
            Ok(queue)
        } else {
            let mut queue = RenderQueue {
                path,
                policy,
                jobs: BTreeMap::new(),
                next_id: 1,
                telemetry: Telemetry::default(),
            };
            queue.checkpoint()?;
            Ok(queue)
        }
    }

    /// The checkpoint path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The policy in force.
    pub fn policy(&self) -> &RenderPolicy {
        &self.policy
    }

    /// Replace the policy. The policy is not part of the checkpoint; it comes
    /// from the consumer's settings on every open.
    pub fn set_policy(&mut self, policy: RenderPolicy) -> Result<(), String> {
        policy.validate()?;
        self.policy = policy;
        Ok(())
    }

    /// Write the current state to the checkpoint atomically.
    pub fn checkpoint(&mut self) -> Result<(), String> {
        write_atomic(&self.path, &self.to_json().to_string())
    }

    fn to_json(&self) -> Value {
        json!({
            "format": FORMAT_MARKER,
            "next_id": self.next_id,
            "telemetry": self.telemetry.to_json(),
            "jobs": self.jobs.values().map(RenderJob::to_json).collect::<Vec<_>>(),
        })
    }

    /// Add one render job to the queue and return its identity.
    pub fn enqueue(
        &mut self,
        source: &Path,
        preset: RenderPreset,
        priority: i32,
    ) -> Result<u64, String> {
        if source.as_os_str().is_empty() {
            return Err("a render job carries an empty source path".into());
        }
        let id = self.next_id;
        self.next_id += 1;
        let job = RenderJob {
            id,
            source: source.to_path_buf(),
            preset,
            priority,
            state: JobState::Queued,
            attempts: 0,
            retry_after_ms: None,
            submitted_ms: now_ms(),
            started_ms: None,
            finished_ms: None,
            last_error: None,
            progress: 0.0,
            frames: None,
        };
        self.jobs.insert(id, job);
        self.checkpoint()?;
        Ok(id)
    }

    /// Fan one source out to every preset and return the job identities, one
    /// per preset. Every job carries the same source and the same priority;
    /// each writes to the output its own preset names.
    pub fn enqueue_fanout(
        &mut self,
        source: &Path,
        presets: &[RenderPreset],
        priority: i32,
    ) -> Result<Vec<u64>, String> {
        let mut destinations = BTreeMap::new();
        for preset in presets {
            let destination = RenderJob {
                id: 0,
                source: source.to_path_buf(),
                preset: preset.clone(),
                priority,
                state: JobState::Queued,
                attempts: 0,
                retry_after_ms: None,
                submitted_ms: 0,
                started_ms: None,
                finished_ms: None,
                last_error: None,
                progress: 0.0,
                frames: None,
            }
            .output_path();
            if destinations.insert(destination.clone(), ()).is_some() {
                return Err(format!(
                    "render presets share output {}",
                    destination.display()
                ));
            }
            if self
                .jobs
                .values()
                .any(|job| !job.state.terminal() && job.output_path() == destination)
            {
                return Err(format!(
                    "unfinished render already owns output {}",
                    destination.display()
                ));
            }
        }
        let mut ids = Vec::with_capacity(presets.len());
        for preset in presets {
            ids.push(self.enqueue(source, preset.clone(), priority)?);
        }
        Ok(ids)
    }

    /// Ingest each settled source into the profiles whose output is neither
    /// present nor owned by unfinished work. A newly added profile can run
    /// even when another profile of the same source has already completed.
    pub fn ingest_settled(
        &mut self,
        sources: &[PathBuf],
        presets: &[RenderPreset],
        priority: i32,
    ) -> Result<Vec<u64>, String> {
        let mut added = Vec::new();
        for source in sources {
            let eligible: Vec<RenderPreset> = presets
                .iter()
                .filter(|preset| {
                    let destination = RenderJob {
                        id: 0,
                        source: source.clone(),
                        preset: (*preset).clone(),
                        priority,
                        state: JobState::Queued,
                        attempts: 0,
                        retry_after_ms: None,
                        submitted_ms: 0,
                        started_ms: None,
                        finished_ms: None,
                        last_error: None,
                        progress: 0.0,
                        frames: None,
                    }
                    .output_path();
                    !destination.exists()
                        && !self
                            .jobs
                            .values()
                            .any(|job| !job.state.terminal() && job.output_path() == destination)
                })
                .cloned()
                .collect();
            if !eligible.is_empty() {
                added.extend(self.enqueue_fanout(source, &eligible, priority)?);
            }
        }
        Ok(added)
    }

    /// Admit work into free dispatch slots, highest priority first and,
    /// within one priority, in submission order. A waiting job joins the
    /// candidates once its retry deadline has passed. The admitted identities
    /// are returned; nothing is admitted while every slot is busy or no
    /// candidate is due.
    ///
    /// This is the admission of the queue, not the work itself: it chooses
    /// the jobs and books the slots. The pool runs what it admits, on its
    /// workers, and reports the result back here.
    pub fn dispatch(&mut self, now: SystemTime) -> Result<Vec<u64>, String> {
        self.dispatch_matching(now, None)
    }

    fn dispatch_matching(
        &mut self,
        now: SystemTime,
        allowed: Option<&[u64]>,
    ) -> Result<Vec<u64>, String> {
        let now_ms = ms_of(now);
        let running = self
            .jobs
            .values()
            .filter(|job| job.state == JobState::Running)
            .count();
        let free = self.policy.concurrency.saturating_sub(running);
        if free == 0 {
            return Ok(Vec::new());
        }
        let mut candidates: Vec<&RenderJob> = self
            .jobs
            .values()
            .filter(|job| allowed.is_none_or(|ids| ids.contains(&job.id)))
            .filter(|job| match job.state {
                JobState::Queued => true,
                JobState::Waiting => job
                    .retry_after_ms
                    .is_some_and(|deadline| deadline <= now_ms),
                _ => false,
            })
            .collect();
        if candidates.is_empty() {
            return Ok(Vec::new());
        }
        candidates.sort_by_key(|job| (Reverse(job.priority), job.submitted_ms, job.id));
        let admitted: Vec<u64> = candidates
            .into_iter()
            .take(free)
            .map(|job| job.id)
            .collect();
        for id in &admitted {
            let job = self
                .jobs
                .get_mut(id)
                .ok_or_else(|| format!("the queue carries no job {id}"))?;
            job.state = JobState::Running;
            job.started_ms = Some(now_ms);
            job.retry_after_ms = None;
        }
        if self.telemetry.first_started_ms.is_none() {
            self.telemetry.first_started_ms = Some(now_ms);
        }
        self.checkpoint()?;
        Ok(admitted)
    }

    /// Report one running job as finished successfully, with the duration the
    /// render took. The telemetry absorbs the duration.
    pub fn complete(&mut self, id: u64, now: SystemTime, duration: Duration) -> Result<(), String> {
        let now_ms = ms_of(now);
        let job = self
            .jobs
            .get_mut(&id)
            .ok_or_else(|| format!("the queue carries no job {id}"))?;
        if job.state != JobState::Running {
            return Err(format!(
                "job {id} is {} and cannot complete",
                job.state.label()
            ));
        }
        job.state = JobState::Completed;
        job.retry_after_ms = None;
        job.finished_ms = Some(now_ms);
        let millis = duration.as_millis() as u64;
        self.telemetry.completed += 1;
        self.telemetry.total_duration_ms = self.telemetry.total_duration_ms.saturating_add(millis);
        self.telemetry.duration_ema_ms = if self.telemetry.completed == 1 {
            millis as f64
        } else {
            DURATION_SMOOTHING * millis as f64
                + (1.0 - DURATION_SMOOTHING) * self.telemetry.duration_ema_ms
        };
        self.telemetry.last_finished_ms = Some(now_ms);
        self.checkpoint()
    }

    /// Report one running job as failed. The attempt count grows by one and
    /// the job is rescheduled through the retry backoff; a job that has spent
    /// its attempt budget becomes a dead-lettered job.
    pub fn fail(
        &mut self,
        id: u64,
        now: SystemTime,
        message: impl Into<String>,
    ) -> Result<(), String> {
        let now_ms = ms_of(now);
        let message = message.into();
        let job = self
            .jobs
            .get_mut(&id)
            .ok_or_else(|| format!("the queue carries no job {id}"))?;
        if job.state != JobState::Running {
            return Err(format!("job {id} is {} and cannot fail", job.state.label()));
        }
        job.attempts += 1;
        job.last_error = Some(message);
        job.started_ms = None;
        if self.policy.can_retry(job.attempts) {
            job.state = JobState::Waiting;
            job.retry_after_ms = Some(
                now_ms.saturating_add(self.policy.delay_after(job.attempts).as_millis() as u64),
            );
        } else {
            job.state = JobState::DeadLettered;
            job.finished_ms = Some(now_ms);
            self.telemetry.dead_lettered += 1;
            self.telemetry.last_finished_ms = Some(now_ms);
        }
        self.checkpoint()
    }

    /// Call one job off. A job that has not started and a job that runs now
    /// both become cancelled jobs; a job that has already finished cannot be
    /// called off. The reason is kept with the job so that the consumer can
    /// show why the work stopped.
    pub fn cancel(
        &mut self,
        id: u64,
        now: SystemTime,
        reason: impl Into<String>,
    ) -> Result<(), String> {
        let now_ms = ms_of(now);
        let reason = reason.into();
        let job = self
            .jobs
            .get_mut(&id)
            .ok_or_else(|| format!("the queue carries no job {id}"))?;
        if job.state.terminal() {
            return Err(format!(
                "job {id} is {} and cannot be cancelled",
                job.state.label()
            ));
        }
        job.state = JobState::Cancelled;
        job.retry_after_ms = None;
        job.started_ms = None;
        job.finished_ms = Some(now_ms);
        job.last_error = Some(reason);
        self.checkpoint()
    }

    /// Put one admitted job back on the queue. A job that was admitted but
    /// did not run goes back to waiting for a slot, so that stopping a pool
    /// does not leave the job looking as though it were rendering.
    pub fn release(&mut self, id: u64) -> Result<(), String> {
        let job = self
            .jobs
            .get_mut(&id)
            .ok_or_else(|| format!("the queue carries no job {id}"))?;
        if job.state != JobState::Running {
            return Err(format!(
                "job {id} is {} and cannot be released",
                job.state.label()
            ));
        }
        job.state = JobState::Queued;
        job.started_ms = None;
        self.checkpoint()
    }

    /// The job with one identity, or None.
    pub fn get(&self, id: u64) -> Option<&RenderJob> {
        self.jobs.get(&id)
    }

    /// Every job that is not terminal, in dispatch order.
    pub fn pending(&self) -> Vec<&RenderJob> {
        let mut pending: Vec<&RenderJob> = self
            .jobs
            .values()
            .filter(|job| !job.state.terminal())
            .collect();
        pending.sort_by_key(|job| (Reverse(job.priority), job.submitted_ms, job.id));
        pending
    }

    /// The number of jobs in each state.
    pub fn counts(&self) -> Counts {
        let mut counts = Counts::default();
        for job in self.jobs.values() {
            match job.state {
                JobState::Queued => counts.queued += 1,
                JobState::Running => counts.running += 1,
                JobState::Waiting => counts.waiting += 1,
                JobState::Completed => counts.completed += 1,
                JobState::DeadLettered => counts.dead_lettered += 1,
                JobState::Cancelled => counts.cancelled += 1,
            }
        }
        counts
    }

    /// The cumulative telemetry.
    pub fn telemetry(&self) -> &Telemetry {
        &self.telemetry
    }

    /// The average duration of completed jobs. None until one has completed.
    pub fn average_duration(&self) -> Option<Duration> {
        if self.telemetry.completed == 0 {
            return None;
        }
        Some(Duration::from_millis(
            self.telemetry.total_duration_ms / self.telemetry.completed,
        ))
    }

    /// The estimated time to finish the remaining jobs. The estimate runs the
    /// remaining work through the configured concurrency in waves of the
    /// moving-average duration, and it never lands before the latest retry
    /// deadline among waiting jobs plus one average duration. It is None
    /// until at least one job has completed and work remains.
    pub fn eta(&self, now: SystemTime) -> Option<Duration> {
        let now_ms = ms_of(now);
        let remaining = self
            .jobs
            .values()
            .filter(|job| !job.state.terminal())
            .count();
        if remaining == 0 || self.telemetry.completed == 0 {
            return None;
        }
        let average = self.telemetry.duration_ema_ms.max(0.0);
        let average_ms = average as u128;
        let slots = self.policy.concurrency;
        let waves = (remaining + slots - 1) / slots;
        let scheduled_ms = waves as u128 * average_ms;
        let bound_ms = self
            .jobs
            .values()
            .filter(|job| job.state == JobState::Waiting)
            .filter_map(|job| job.retry_after_ms)
            .map(|deadline| {
                deadline
                    .saturating_sub(now_ms)
                    .saturating_add(average_ms as u64)
            })
            .max()
            .unwrap_or(0) as u128;
        let total_ms = scheduled_ms.max(bound_ms);
        Some(Duration::from_millis(total_ms.min(u64::MAX as u128) as u64))
    }

    /// The measured throughput: completed jobs per hour over the span from
    /// the first dispatch to the most recent finish. None until there is a
    /// measurement.
    pub fn throughput_per_hour(&self) -> Option<f64> {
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
        Some(self.telemetry.completed as f64 * MILLIS_PER_HOUR / span as f64)
    }

    /// Reschedule work that was interrupted by the last crash. An interrupted
    /// attempt counts as one attempt and is rescheduled through the retry
    /// machinery; a job that has already spent its attempt budget becomes a
    /// dead-lettered job. Returns the number of jobs recovered.
    fn recover_interrupted(&mut self, now: SystemTime) -> usize {
        let now_ms = ms_of(now);
        let mut recovered = 0;
        for job in self.jobs.values_mut() {
            if job.state != JobState::Running {
                continue;
            }
            recovered += 1;
            job.attempts += 1;
            job.started_ms = None;
            job.last_error = Some("Interrupted by restart".into());
            if self.policy.can_retry(job.attempts) {
                job.state = JobState::Waiting;
                job.retry_after_ms = Some(
                    now_ms.saturating_add(self.policy.delay_after(job.attempts).as_millis() as u64),
                );
            } else {
                job.state = JobState::DeadLettered;
                job.finished_ms = Some(now_ms);
                self.telemetry.dead_lettered += 1;
                self.telemetry.last_finished_ms = Some(now_ms);
            }
        }
        recovered
    }
}

/// Parse a persisted queue file: the format marker is checked, unknown extra
/// fields are ignored so a newer file still loads, and every field the queue
/// needs is required with a readable error.
fn load(path: &Path, policy: RenderPolicy) -> Result<RenderQueue, String> {
    let text = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    let document: Value = serde_json::from_str(&text)
        .map_err(|e| format!("parse the render queue file {}: {e}", path.display()))?;
    let format = document
        .get("format")
        .and_then(Value::as_str)
        .ok_or("the render queue file carries no format marker")?;
    if format != FORMAT_MARKER {
        return Err(format!(
            "the render queue file carries the unrecognized format marker {format:?}"
        ));
    }
    let telemetry = parse_telemetry(
        document
            .get("telemetry")
            .ok_or("the render queue file carries no telemetry object")?,
    )?;
    let rows = document
        .get("jobs")
        .and_then(Value::as_array)
        .ok_or("the render queue file carries no jobs array")?;
    let mut jobs: BTreeMap<u64, RenderJob> = BTreeMap::new();
    for (index, value) in rows.iter().enumerate() {
        let job = parse_job(value, index)?;
        let id = job.id;
        if jobs.insert(id, job).is_some() {
            return Err(format!(
                "the render queue file carries the duplicate job id {id}"
            ));
        }
    }
    let next_id = u64_field(&document, "next_id")?;
    let highest = jobs.keys().max().copied().map(|id| id + 1).unwrap_or(1);
    let queue = RenderQueue {
        path: path.to_path_buf(),
        policy,
        jobs,
        next_id: next_id.max(highest),
        telemetry,
    };
    Ok(queue)
}

fn parse_telemetry(value: &Value) -> Result<Telemetry, String> {
    Ok(Telemetry {
        completed: u64_field(value, "completed")?,
        dead_lettered: u64_field(value, "dead_lettered")?,
        total_duration_ms: u64_field(value, "total_duration_ms")?,
        duration_ema_ms: f64_field(value, "duration_ema_ms")?,
        first_started_ms: optional_u64_field(value, "first_started_ms")?,
        last_finished_ms: optional_u64_field(value, "last_finished_ms")?,
    })
}

fn parse_job(value: &Value, index: usize) -> Result<RenderJob, String> {
    // Name the row by its job identity when the row carries one, so a refusal
    // points at the job and not at its position in the file.
    let label = value
        .get("id")
        .and_then(Value::as_u64)
        .map(|id| id.to_string())
        .unwrap_or_else(|| index.to_string());
    let field = |name: &str| {
        value.get(name).ok_or_else(|| {
            format!("job {label} in the render queue file carries no {name:?} field")
        })
    };
    let preset = value
        .get("preset")
        .and_then(Value::as_object)
        .ok_or_else(|| format!("job {label} in the render queue file carries no preset object"))?;
    let name = preset
        .get("name")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("job {label} carries no preset name"))?;
    let output_suffix = preset
        .get("output_suffix")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("job {label} carries no preset output suffix"))?;
    let mut settings = BTreeMap::new();
    if let Some(rows) = preset.get("settings").and_then(Value::as_object) {
        for (key, entry) in rows {
            let entry = entry.as_str().ok_or_else(|| {
                format!("job {label} carries a non-string setting {key:?} in its preset")
            })?;
            settings.insert(key.clone(), entry.to_owned());
        }
    }
    let source = field("source")?
        .as_str()
        .ok_or_else(|| format!("job {label} in the render queue file carries no source string"))?;
    let state = field("state")?
        .as_str()
        .ok_or_else(|| format!("job {label} in the render queue file carries no state string"))?;
    Ok(RenderJob {
        id: u64_field(value, "id")?,
        source: PathBuf::from(source),
        preset: RenderPreset {
            name: name.to_owned(),
            output_suffix: output_suffix.to_owned(),
            settings,
        },
        priority: i64_field(value, "priority")? as i32,
        state: JobState::parse(state)?,
        attempts: u64_field(value, "attempts")? as u32,
        retry_after_ms: optional_u64_field(value, "retry_after_ms")?,
        submitted_ms: u64_field(value, "submitted_ms")?,
        started_ms: optional_u64_field(value, "started_ms")?,
        finished_ms: optional_u64_field(value, "finished_ms")?,
        last_error: optional_string_field(value, "last_error")?,
        progress: value.get("progress").and_then(Value::as_f64).unwrap_or(0.0),
        frames: value.get("frames").and_then(Value::as_u64),
    })
}
// ---------------------------------------------------------------------------
// The pool
// ---------------------------------------------------------------------------

/// The time a worker waits when there is nothing to do and no job is due.
const IDLE_WAIT_MS: u64 = 25;

/// What one job does when the pool runs it.
///
/// A handler is the render itself: it reads the source, writes the output
/// and says how far it has come. The pool hands the handler the job and a
/// context that carries the output path, the progress and the
/// cancellation, and takes back what the handler produced.
pub trait JobHandler: Send + Sync {
    /// Run the job and write what it produces.
    fn run(&self, job: &RenderJob, context: &JobContext) -> Result<JobOutcome, String>;
    /// Called once after the queue commits the final outcome, outside its mutex.
    fn terminal(&self, _job: &RenderJob, _state: JobState) {}
}

/// What a handler is told while it runs.
pub struct JobContext {
    output_path: PathBuf,
    cancel_path: PathBuf,
    published: AtomicBool,
    progress: Arc<AtomicU64>,
    cancelled: Arc<AtomicBool>,
    queue: Arc<Mutex<RenderQueue>>,
    id: u64,
}

impl JobContext {
    /// The path the job writes its result to.
    pub fn output_path(&self) -> &Path {
        &self.output_path
    }

    /// The manifest path that belongs to the output.
    pub fn manifest_path(&self) -> PathBuf {
        manifest_path(&self.output_path)
    }

    /// How far the job has come, from nothing to all of it.
    pub fn progress(&self) -> f64 {
        self.progress.load(Ordering::Relaxed) as f64 / 1000.0
    }

    /// Say how far the job has come.
    pub fn report_progress(&self, fraction: f64) {
        let fraction = fraction.clamp(0.0, 1.0);
        self.progress
            .store((fraction * 1000.0).round() as u64, Ordering::Relaxed);
        let mut queue = lock(&self.queue);
        if let Some(job) = queue.jobs.get_mut(&self.id) {
            job.progress = fraction;
            let _ = queue.checkpoint();
        }
    }

    /// Persist the frame count checked directly against the produced media.
    pub fn report_frames(&self, frames: usize) {
        let mut queue = lock(&self.queue);
        if let Some(job) = queue.jobs.get_mut(&self.id) {
            job.frames = Some(frames as u64);
            let _ = queue.checkpoint();
        }
    }

    /// A handler that publishes atomically calls this after the final name
    /// is bound. Later cancellation cannot retract the user's output.
    pub fn record_publication(&self) {
        self.published.store(true, Ordering::Relaxed);
    }

    /// Whether the job has been called off.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed) || self.cancel_path.exists()
    }

    /// Stop with a refusal when the job has been called off.
    pub fn check_cancelled(&self) -> Result<(), String> {
        if self.is_cancelled() {
            return Err("the job was cancelled".into());
        }
        Ok(())
    }
}

/// What a handler produced.
#[derive(Clone, Debug)]
pub struct JobOutcome {
    /// The file the job wrote.
    pub output: PathBuf,
    /// The manifest the job wrote beside it.
    pub manifest: PathBuf,
    /// The number of bytes the job wrote.
    pub bytes: u64,
}

/// The handlers the pool runs, one for each preset name.
#[derive(Clone, Default)]
pub struct HandlerRegistry {
    handlers: BTreeMap<String, Arc<dyn JobHandler>>,
}

impl HandlerRegistry {
    /// A registry that carries no handler.
    pub fn new() -> Self {
        Self {
            handlers: BTreeMap::new(),
        }
    }

    /// The handler for one preset, replacing the handler that was there.
    pub fn register(&mut self, preset: &str, handler: Arc<dyn JobHandler>) {
        self.handlers.insert(preset.to_owned(), handler);
    }

    /// The handler for one preset.
    pub fn get(&self, preset: &str) -> Option<Arc<dyn JobHandler>> {
        self.handlers.get(preset).cloned()
    }

    /// The names of the presets the registry carries a handler for.
    pub fn names(&self) -> Vec<String> {
        self.handlers.keys().cloned().collect()
    }
}

/// What the pool knows about a job that runs right now.
struct Work {
    /// How far the job has come, in thousandths.
    progress: Arc<AtomicU64>,
    /// Whether the job has been called off.
    cancelled: Arc<AtomicBool>,
}

impl Work {
    /// The handles of a job that starts now.
    fn new() -> Work {
        Work {
            progress: Arc::new(AtomicU64::new(0)),
            cancelled: Arc::new(AtomicBool::new(false)),
        }
    }
}

/// The state the pool shares between its threads.
struct PoolState {
    /// The jobs the queue admitted and that wait for a worker.
    pending: VecDeque<u64>,
    /// The jobs that run right now, with the handles that steer them.
    running: BTreeMap<u64, Work>,
    /// What the finished jobs produced.
    results: BTreeMap<u64, JobOutcome>,
    /// Whether the pool has been told to stop.
    stopping: bool,
}

/// The pool the workers share.
struct Pool {
    state: Mutex<PoolState>,
    ready: Condvar,
}

/// The pool that runs the jobs of a queue on several threads.
///
/// The pool owns the queue it runs. The queue stays the single-owner state
/// machine it has always been: the pool holds it behind a lock, so the
/// threads that run the jobs and the consumer that watches them take turns
/// at it, and every change the pool makes is checkpointed by the queue
/// itself.
///
/// The number of workers is the concurrency of the policy. Nothing caps it
/// and the consumer sets it: the pool starts one worker for every slot and
/// hands the work to whichever worker is free. The admission is the queue's
/// own, so the pool admits nothing the queue would not admit and the jobs go
/// in the order the queue chooses.
pub struct RenderExecutor {
    queue: Arc<Mutex<RenderQueue>>,
    handlers: Arc<Mutex<HandlerRegistry>>,
    shared: Arc<Pool>,
    workers: Vec<JoinHandle<()>>,
    allowed: Option<Arc<Vec<u64>>>,
}

impl RenderExecutor {
    /// Open the pool over the queue at `path`. The queue is opened the way
    /// it is always opened: an existing file is parsed and the work that was
    /// interrupted by the last crash is recovered.
    pub fn open(
        path: impl Into<PathBuf>,
        policy: RenderPolicy,
        handlers: HandlerRegistry,
    ) -> Result<Self, String> {
        let queue = RenderQueue::open(path, policy)?;
        Ok(Self {
            queue: Arc::new(Mutex::new(queue)),
            handlers: Arc::new(Mutex::new(handlers)),
            shared: Arc::new(Pool {
                state: Mutex::new(PoolState {
                    pending: VecDeque::new(),
                    running: BTreeMap::new(),
                    results: BTreeMap::new(),
                    stopping: false,
                }),
                ready: Condvar::new(),
            }),
            workers: Vec::new(),
            allowed: None,
        })
    }

    pub fn restrict_to(&mut self, ids: Vec<u64>) {
        self.allowed = Some(Arc::new(ids));
    }

    /// The handler for one preset.
    pub fn handler(&self, preset: &str) -> Option<Arc<dyn JobHandler>> {
        lock(&self.handlers).get(preset)
    }

    /// Set the handler for one preset, replacing the handler that was there.
    pub fn register(&self, preset: &str, handler: Arc<dyn JobHandler>) {
        lock(&self.handlers).register(preset, handler);
    }

    /// The number of workers the pool runs.
    pub fn workers(&self) -> usize {
        self.workers.len()
    }

    /// Start the workers: one for every slot the policy allows.
    pub fn start(&mut self) -> Result<(), String> {
        if !self.workers.is_empty() {
            return Ok(());
        }
        let count = {
            let queue = lock(&self.queue);
            queue.policy().concurrency
        };
        for index in 0..count {
            let shared = Arc::clone(&self.shared);
            let queue = Arc::clone(&self.queue);
            let handlers = Arc::clone(&self.handlers);
            let allowed = self.allowed.clone();
            let handle = thread::Builder::new()
                .name(format!("render-worker-{index}"))
                .spawn(move || worker(shared, queue, handlers, allowed))
                .map_err(|error| format!("start the render worker {index}: {error}"))?;
            self.workers.push(handle);
        }
        Ok(())
    }

    /// Add one render job to the queue the pool runs.
    pub fn enqueue(
        &self,
        source: &Path,
        preset: RenderPreset,
        priority: i32,
    ) -> Result<u64, String> {
        lock(&self.queue).enqueue(source, preset, priority)
    }

    /// Add every selected output profile for each newly settled source.
    pub fn ingest_settled(
        &self,
        sources: &[PathBuf],
        presets: &[RenderPreset],
        priority: i32,
    ) -> Result<Vec<u64>, String> {
        lock(&self.queue).ingest_settled(sources, presets, priority)
    }

    /// Current depth and measurements from the same state as dispatch.
    pub fn telemetry(&self) -> Value {
        let queue = lock(&self.queue);
        let counts = queue.counts();
        json!({
            "queued": counts.queued,
            "running": counts.running,
            "waiting": counts.waiting,
            "completed": counts.completed,
            "dead_lettered": counts.dead_lettered,
            "cancelled": counts.cancelled,
            "depth": counts.queued + counts.running + counts.waiting,
            "throughput_per_hour": queue.throughput_per_hour(),
            "eta_ms": queue.eta(SystemTime::now()).map(|duration| duration.as_millis() as u64),
        })
    }

    /// Admit the work that is due and hand it to the workers. The identities
    /// of the jobs that were admitted are returned.
    pub fn dispatch(&self) -> Result<Vec<u64>, String> {
        let admitted = lock(&self.queue).dispatch_matching(
            SystemTime::now(),
            self.allowed.as_deref().map(Vec::as_slice),
        )?;
        hand_over(&self.shared, &admitted);
        Ok(admitted)
    }

    /// The job with one identity, or None.
    pub fn get(&self, id: u64) -> Option<RenderJob> {
        lock(&self.queue).get(id).cloned()
    }

    /// The number of jobs in each state.
    pub fn counts(&self) -> Counts {
        lock(&self.queue).counts()
    }

    /// Every job that has not finished, in dispatch order.
    pub fn pending(&self) -> Vec<RenderJob> {
        let queue = lock(&self.queue);
        let pending = queue.pending();
        pending.into_iter().cloned().collect()
    }

    /// All recorded jobs, including outputs already completed.
    pub fn jobs(&self) -> Vec<RenderJob> {
        lock(&self.queue).jobs.values().cloned().collect()
    }

    /// How far a job has come, from nothing to all of it. None when the job
    /// is not running.
    pub fn progress(&self, id: u64) -> Option<f64> {
        let state = lock(&self.shared.state);
        state
            .running
            .get(&id)
            .map(|work| work.progress.load(Ordering::Relaxed) as f64 / 1000.0)
    }

    /// What the job produced, when it has finished. None while the job runs
    /// and after a job that failed.
    pub fn outcome(&self, id: u64) -> Option<JobOutcome> {
        let state = lock(&self.shared.state);
        state.results.get(&id).cloned()
    }

    /// Call one job off. A job that has not started stops at once, and a job
    /// that runs now is told to stop and settles as a cancelled job. True
    /// when the job was called off.
    pub fn cancel(&self, id: u64) -> bool {
        let flag = {
            let state = lock(&self.shared.state);
            state
                .running
                .get(&id)
                .map(|work| Arc::clone(&work.cancelled))
        };
        if let Some(flag) = flag {
            flag.store(true, Ordering::Relaxed);
            // Staged grades resolve the race at their final no-replace bind.
            // Keep the job running until it confirms cancellation or delivery.
            if lock(&self.queue).get(id).is_some_and(|job| {
                job.state == JobState::Running && job.preset.settings.contains_key("color_scopes")
            }) {
                return true;
            }
        }
        lock(&self.queue)
            .cancel(id, SystemTime::now(), "Cancelled by the consumer")
            .is_ok()
    }

    /// Call every job off that has not finished. The number of jobs called
    /// off is returned.
    pub fn cancel_all(&self) -> usize {
        let ids: Vec<u64> = {
            let queue = lock(&self.queue);
            let pending = queue.pending();
            pending.iter().map(|job| job.id).collect()
        };
        let mut called = 0;
        for id in ids {
            if self.cancel(id) {
                called += 1;
            }
        }
        called
    }

    /// Wait until no job is pending and none runs. False when the time is
    /// up with work still outstanding.
    pub fn wait_idle(&self, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            let busy = {
                let state = lock(&self.shared.state);
                !state.pending.is_empty() || !state.running.is_empty()
            };
            let waiting = {
                let queue = lock(&self.queue);
                let pending = queue.pending();
                pending.iter().any(|job| {
                    self.allowed
                        .as_ref()
                        .is_none_or(|ids| ids.contains(&job.id))
                })
            };
            if !busy && !waiting {
                return true;
            }
            let now = Instant::now();
            if now >= deadline {
                return false;
            }
            let wait = (deadline - now).min(Duration::from_millis(IDLE_WAIT_MS));
            let state = lock(&self.shared.state);
            let _ = self.shared.ready.wait_timeout(state, wait);
        }
    }

    /// Stop the workers and wait for them to finish. A job that was admitted
    /// but did not run goes back on the queue, so that stopping the pool
    /// does not leave a job looking as though it were rendering.
    pub fn shutdown(&mut self) {
        {
            let mut state = lock(&self.shared.state);
            state.stopping = true;
        }
        self.shared.ready.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
        let pending: Vec<u64> = {
            let mut state = lock(&self.shared.state);
            let pending: Vec<u64> = state.pending.drain(..).collect();
            for id in &pending {
                state.running.remove(id);
            }
            pending
        };
        let mut queue = lock(&self.queue);
        for id in pending {
            let _ = queue.release(id);
        }
    }
}

impl Drop for RenderExecutor {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// The loop of one worker: take the job the queue admitted, run it, and
/// report what happened back to the queue.
fn worker(
    shared: Arc<Pool>,
    queue: Arc<Mutex<RenderQueue>>,
    handlers: Arc<Mutex<HandlerRegistry>>,
    allowed: Option<Arc<Vec<u64>>>,
) {
    loop {
        let id = match take_job(&shared, &queue, allowed.as_deref().map(Vec::as_slice)) {
            Some(id) => id,
            None => {
                if !wait_for_work(&shared, &queue) {
                    return;
                }
                continue;
            }
        };
        run_job(id, &shared, &queue, &handlers);
    }
}

/// Take the next job to run: the one the pool was handed, or, when none
/// waits, the one the queue says is due.
fn take_job(
    shared: &Arc<Pool>,
    queue: &Arc<Mutex<RenderQueue>>,
    allowed: Option<&[u64]>,
) -> Option<u64> {
    {
        let mut state = lock(&shared.state);
        if state.stopping {
            return None;
        }
        if let Some(id) = state.pending.pop_front() {
            return Some(id);
        }
    }
    // The pool admits nothing the queue would not admit: the queue's own
    // dispatch chooses the jobs and the order they go in.
    let admitted = match lock(queue).dispatch_matching(SystemTime::now(), allowed) {
        Ok(admitted) => admitted,
        Err(_) => Vec::new(),
    };
    if admitted.is_empty() {
        return None;
    }
    hand_over(shared, &admitted);
    let mut state = lock(&shared.state);
    state.pending.pop_front()
}

/// Hand the admitted jobs to the workers.
fn hand_over(shared: &Arc<Pool>, ids: &[u64]) {
    {
        let mut state = lock(&shared.state);
        for id in ids {
            state.pending.push_back(*id);
            state.running.entry(*id).or_insert_with(Work::new);
        }
    }
    shared.ready.notify_all();
}

/// Run one job and report what happened back to the queue.
fn run_job(
    id: u64,
    shared: &Arc<Pool>,
    queue: &Arc<Mutex<RenderQueue>>,
    handlers: &Arc<Mutex<HandlerRegistry>>,
) {
    let job = {
        let queue = lock(queue);
        match queue.get(id) {
            Some(job) => job.clone(),
            None => {
                forget(shared, id);
                return;
            }
        }
    };
    let handles = {
        let state = lock(&shared.state);
        state
            .running
            .get(&id)
            .map(|work| (Arc::clone(&work.progress), Arc::clone(&work.cancelled)))
    };
    let (progress, cancelled) = match handles {
        Some(handles) => handles,
        None => {
            forget(shared, id);
            return;
        }
    };
    let context = JobContext {
        output_path: job.output_path(),
        cancel_path: cancel_path(lock(queue).path(), id),
        published: AtomicBool::new(false),
        progress,
        cancelled,
        queue: Arc::clone(queue),
        id,
    };
    let handler = lock(handlers).get(&job.preset.name);
    let started = Instant::now();
    let outcome = match handler.as_ref() {
        Some(handler) => handler.run(&job, &context),
        None => Err(format!(
            "the pool carries no handler for the preset {:?}",
            job.preset.name
        )),
    };
    let duration = started.elapsed();
    let terminal = {
        let mut queue = lock(queue);
        let running = queue
            .get(id)
            .map(|job| job.state == JobState::Running)
            .unwrap_or(false);
        if running {
            match outcome {
                Ok(outcome) => {
                    if context.is_cancelled() && !context.published.load(Ordering::Relaxed) {
                        let _ = queue.cancel(id, SystemTime::now(), "Cancelled by the consumer");
                    } else {
                        let _ = queue.complete(id, SystemTime::now(), duration);
                        remember(shared, id, outcome);
                    }
                }
                Err(message) => {
                    if context.is_cancelled() {
                        let _ = queue.cancel(id, SystemTime::now(), message);
                    } else {
                        let _ = queue.fail(id, SystemTime::now(), message);
                    }
                }
            }
        }
        queue.get(id).filter(|_| running).map(|j| j.state)
    };
    if let (Some(handler), Some(state @ (JobState::Completed | JobState::DeadLettered))) = (handler, terminal) {
        handler.terminal(&job, state);
    }
    forget(shared, id);
    shared.ready.notify_all();
}

/// The job finished and produced this: the pool keeps what it produced, so
/// that the consumer can see what the run left behind.
fn remember(shared: &Arc<Pool>, id: u64, outcome: JobOutcome) {
    let mut state = lock(&shared.state);
    state.results.insert(id, outcome);
}

/// The job has finished: the pool stops tracking it.
fn forget(shared: &Arc<Pool>, id: u64) {
    let mut state = lock(&shared.state);
    state.running.remove(&id);
}

/// Wait for work to arrive. The wait ends when the pool is told to stop or
/// when the next job is due, whichever comes first.
fn wait_for_work(shared: &Arc<Pool>, queue: &Arc<Mutex<RenderQueue>>) -> bool {
    let wait = match next_due_ms(queue) {
        Some(deadline) => Duration::from_millis(deadline.saturating_sub(now_ms())),
        None => Duration::from_millis(IDLE_WAIT_MS),
    };
    let state = lock(&shared.state);
    if state.stopping {
        return false;
    }
    let (state, _) = shared
        .ready
        .wait_timeout(state, wait)
        .unwrap_or_else(|error| error.into_inner());
    !state.stopping
}

/// The time the next job is due, when one is.
fn next_due_ms(queue: &Arc<Mutex<RenderQueue>>) -> Option<u64> {
    let queue = lock(queue);
    let pending = queue.pending();
    pending.iter().filter_map(|job| job.retry_after_ms).min()
}

/// The guard of a lock the pool shares. A thread that panicked while it
/// held the lock does not stop the pool: the guard is taken back and the
/// pool carries on.
fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

/// The manifest path that belongs to an output file.
pub fn manifest_path(output: &Path) -> PathBuf {
    let name = output
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "output".into());
    output.with_file_name(format!("{name}.manifest.json"))
}

pub fn cancel_path(checkpoint: &Path, id: u64) -> PathBuf {
    checkpoint.with_file_name(format!("render-cancel-{id}"))
}

/// The manifest records media types and output measurements without source
/// or destination file names.
pub fn manifest_text(job: &RenderJob, output_path: &Path, output: &[u8], frames: usize) -> String {
    manifest_measurements(
        job,
        output_path,
        frames,
        output.len() as u64,
        digest_hex(output),
    )
}

/// Hash a completed stream without retaining a second copy of the movie.
pub fn file_manifest(
    job: &RenderJob,
    output_path: &Path,
    frames: usize,
) -> std::io::Result<String> {
    use std::io::Read;
    let mut file = std::fs::File::open(output_path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0; 16384];
    let mut bytes = 0u64;
    loop {
        let n = file.read(&mut buffer)?;
        if n == 0 {
            break;
        }
        digest.update(&buffer[..n]);
        bytes += n as u64;
    }
    Ok(manifest_measurements(
        job,
        output_path,
        frames,
        bytes,
        format!("{:x}", digest.finalize()),
    ))
}

fn manifest_measurements(
    job: &RenderJob,
    output_path: &Path,
    frames: usize,
    bytes: u64,
    hash: String,
) -> String {
    json!({
        "job": job.id,
        "preset": job.preset.name,
        "source": job.source.extension().and_then(|part| part.to_str()).unwrap_or("unknown"),
        "output": output_path.extension().and_then(|part| part.to_str()).unwrap_or("unknown"),
        (if job.preset.name == "audio" { "audio_frames" } else { "video_frames" }): frames,
        "output_bytes": bytes,
        "output_sha256": hash,
    })
    .to_string()
}

/// The digest of the bytes, in the written form.
fn digest_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(digest.len() * 2);
    for byte in digest {
        out.push_str(&format!("{byte:02x}"));
    }
    out
}
