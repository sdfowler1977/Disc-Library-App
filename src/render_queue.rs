//! The batch render queue: the persistent queue of render jobs, the watch
//! folder that feeds it, the presets one source fans out to, the retry
//! schedule for failed work, and the telemetry the product reports while the
//! queue runs.
//!
//! Five parts, each usable on its own:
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
//! # Identity
//!
//! The checkpoint carries no record of the machine or of the person using it:
//! no user, host, or creator field and no provenance of any kind. The source
//! paths are work data, not identity.
//!
//! # Policy
//!
//! The policy is not part of the checkpoint; it comes from the consumer's
//! settings on every open. Every field is configurable: the concurrency, the
//! attempt budget, the backoff base and growth, and the delay ceiling, which
//! is unbounded unless the consumer sets one. The watch policy is likewise
//! wholly configurable: the settle window and the in-progress suffixes.
//!
//! Pure state machine and accounting: no threads, no rendering, no unsafe.

use serde_json::{json, Value};
use std::{
    cmp::Reverse,
    collections::BTreeMap,
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, SystemTime, UNIX_EPOCH},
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
}

impl JobState {
    /// True for the states no further work follows.
    pub fn terminal(&self) -> bool {
        matches!(self, JobState::Completed | JobState::DeadLettered)
    }

    /// The readable name the checkpoint carries.
    pub fn label(&self) -> &'static str {
        match self {
            JobState::Queued => "queued",
            JobState::Running => "running",
            JobState::Waiting => "waiting",
            JobState::Completed => "completed",
            JobState::DeadLettered => "dead-lettered",
        }
    }

    fn parse(label: &str) -> Result<JobState, String> {
        match label {
            "queued" => Ok(JobState::Queued),
            "running" => Ok(JobState::Running),
            "waiting" => Ok(JobState::Waiting),
            "completed" => Ok(JobState::Completed),
            "dead-lettered" => Ok(JobState::DeadLettered),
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
            concurrency: 2,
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
            let modified_ms = metadata
                .modified()
                .ok()
                .map(ms_of)
                .unwrap_or_default();
            let observation = match self.observed.get(&path) {
                Some(previous)
                    if previous.size == size && previous.modified_ms == modified_ms =>
                {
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
    /// The message of the most recent failure.
    pub last_error: Option<String>,
}

impl RenderJob {
    /// The output path this job writes: the source file stem with the
    /// preset's suffix appended.
    pub fn output_path(&self) -> PathBuf {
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
        })
    }
}

/// Write `data` to `path` atomically: a temporary file beside the target is
/// written and flushed, renamed over the target, and the directory entry is
/// synced. A crash at any point leaves either the old target or the new one.
fn write_atomic(path: &Path, data: &str) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|e| format!("create the directory {}: {e}", parent.display()))?;
    }
    let tmp = temporary_path(path);
    let result = (|| -> Result<(), String> {
        let mut file = File::create_new(&tmp)
            .map_err(|e| format!("create {}: {e}", tmp.display()))?;
        file.write_all(data.as_bytes())
            .map_err(|e| format!("write {}: {e}", tmp.display()))?;
        file.sync_all()
            .map_err(|e| format!("flush {}: {e}", tmp.display()))?;
        fs::rename(&tmp, path)
            .map_err(|e| format!("checkpoint {}: {e}", path.display()))?;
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
    pub fn open(
        path: impl Into<PathBuf>,
        policy: RenderPolicy,
    ) -> Result<RenderQueue, String> {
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
        let mut ids = Vec::with_capacity(presets.len());
        for preset in presets {
            ids.push(self.enqueue(source, preset.clone(), priority)?);
        }
        Ok(ids)
    }

    /// Ingest the sources a watch scan just settled: every source with no
    /// non-terminal work of its own is fanned out to the presets, and a
    /// source that already has work of its own is skipped, so ingesting the
    /// same settled source twice adds nothing while its work is pending. A
    /// source whose work has all finished is ingested again, because a
    /// settled file can be replaced by a new version.
    pub fn ingest_settled(
        &mut self,
        sources: &[PathBuf],
        presets: &[RenderPreset],
        priority: i32,
    ) -> Result<Vec<u64>, String> {
        let mut added = Vec::new();
        for source in sources {
            let pending = self
                .jobs
                .values()
                .any(|job| job.source == *source && !job.state.terminal());
            if pending {
                continue;
            }
            added.extend(self.enqueue_fanout(source, presets, priority)?);
        }
        Ok(added)
    }

    /// Admit work into free dispatch slots, highest priority first and,
    /// within one priority, in submission order. A waiting job joins the
    /// candidates once its retry deadline has passed. The admitted identities
    /// are returned; nothing is admitted while every slot is busy or no
    /// candidate is due.
    pub fn dispatch(&mut self, now: SystemTime) -> Result<Vec<u64>, String> {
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
    pub fn complete(
        &mut self,
        id: u64,
        now: SystemTime,
        duration: Duration,
    ) -> Result<(), String> {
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
            return Err(format!(
                "job {id} is {} and cannot fail",
                job.state.label()
            ));
        }
        job.attempts += 1;
        job.last_error = Some(message);
        job.started_ms = None;
        if self.policy.can_retry(job.attempts) {
            job.state = JobState::Waiting;
            job.retry_after_ms = Some(now_ms.saturating_add(
                self.policy.delay_after(job.attempts).as_millis() as u64,
            ));
        } else {
            job.state = JobState::DeadLettered;
            job.finished_ms = Some(now_ms);
            self.telemetry.dead_lettered += 1;
            self.telemetry.last_finished_ms = Some(now_ms);
        }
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
            .map(|deadline| deadline.saturating_sub(now_ms).saturating_add(average_ms as u64))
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
                job.retry_after_ms = Some(now_ms.saturating_add(
                    self.policy.delay_after(job.attempts).as_millis() as u64,
                ));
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
    let text =
        fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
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
            return Err(format!("the render queue file carries the duplicate job id {id}"));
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
    let preset = value.get("preset").and_then(Value::as_object).ok_or_else(|| {
        format!("job {label} in the render queue file carries no preset object")
    })?;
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
    let source = field("source")?.as_str().ok_or_else(|| {
        format!("job {label} in the render queue file carries no source string")
    })?;
    let state = field("state")?.as_str().ok_or_else(|| {
        format!("job {label} in the render queue file carries no state string")
    })?;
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
    })
}