//! Headless optical drive auto-watch.
//!
//! The watcher follows the machine's optical drives with a deterministic
//! disc insert/remove state machine, applies a safe tray policy that
//! always honours auto-eject Off, suppresses a disc that was already
//! ingested through the identity its structure states, and schedules
//! confirmed insertions onto the headless ingest queue that delivers them
//! to the movie folder destination.
//!
//! The state machine is pure: it reads no files, starts no threads and
//! holds no clock of its own. A scan of the drives is handed to
//! `observe`; a tray change is confirmed only when the required number of
//! consecutive scans agrees on it, so a flapping tray or a drive that
//! briefly leaves the enumeration never produces a false event. The
//! durable part of the state - the duplicate ledger, the ingest queue and
//! the sequence - is checkpointed atomically beside the product's other
//! state, and tray observations are re-derived from the next scan.
//!
//! The tray policy holds the tray in every case but one: auto-eject saved
//! On, the drive still holding the disc, and no disc job running against
//! it. Auto-eject Off holds the tray whatever else is true.

use crate::disc::{clean, Io, R};
use serde_json::{json, Value as Record};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::Write,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{SystemTime, UNIX_EPOCH},
};

/// The checkpoint file name in the product's data folder.
pub const CHECKPOINT_FILE: &str = "drive-watcher.json";
/// The attempt budget a watcher uses when the caller states none.
pub const DEFAULT_MAX_ATTEMPTS: u32 = 3;

/// The poll interval the watcher uses when the caller names none, in
/// milliseconds. The interval is the caller's to choose: the watcher polls
/// as often as it is told to.
pub const DEFAULT_POLL_INTERVAL_MS: u64 = 2000;

/// The observation rule: how many consecutive scans must agree before a
/// tray change is confirmed. A flapping tray or a drive that briefly
/// leaves the enumeration produces no event until the required agreement
/// is reached.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WatchPolicy {
    /// The number of consecutive agreeing observations that confirm a
    /// tray change. A value below one is read as one.
    pub confirmations: u32,
}

impl Default for WatchPolicy {
    fn default() -> Self {
        Self { confirmations: 2 }
    }
}

/// The tray rule the product applies after a disc job ends. Auto-eject
/// defaults to Off: the tray never opens on its own until the user saves
/// the setting On.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TrayPolicy {
    /// Whether the tray may open after a disc job ends.
    pub auto_eject: bool,
}

/// Why a tray decision holds the tray.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HoldReason {
    /// Auto-eject is Off; the tray stays closed whatever else is true.
    AutoEjectOff,
    /// The drive no longer holds a disc.
    DiscGone,
    /// A disc job is still running against the drive.
    JobRunning,
}

/// What the tray does after a disc job ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrayDecision {
    /// The tray opens and the disc leaves the drive.
    Eject,
    /// The tray stays closed for the stated reason.
    Hold(HoldReason),
}

/// The tray decision for one drive: the tray opens only when auto-eject
/// is On, the drive still holds the disc, and no disc job is running
/// against it. Auto-eject Off holds the tray whatever else is true.
pub fn tray_decision(policy: &TrayPolicy, disc_present: bool, job_running: bool) -> TrayDecision {
    if !disc_present {
        return TrayDecision::Hold(HoldReason::DiscGone);
    }
    if job_running {
        return TrayDecision::Hold(HoldReason::JobRunning);
    }
    if !policy.auto_eject {
        return TrayDecision::Hold(HoldReason::AutoEjectOff);
    }
    TrayDecision::Eject
}

/// The auto-ingest rule: whether confirmed insertions are scheduled for
/// ingest, where the discs go, and how many attempts one job gets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IngestPolicy {
    /// Whether confirmed insertions are scheduled for ingest.
    pub auto_ingest: bool,
    /// The destination root the discs are ingested to.
    pub destination: PathBuf,
    /// The attempt budget of one ingest job.
    pub max_attempts: u32,
}

impl IngestPolicy {
    /// Builds the policy. The destination must be an absolute path, and
    /// the attempt budget must hold at least one attempt.
    pub fn new(destination: impl Into<PathBuf>, auto_ingest: bool, max_attempts: u32) -> R<Self> {
        let destination = destination.into();
        if destination.as_os_str().is_empty() {
            return Err("Choose a destination folder for auto-ingest".into());
        }
        if !destination.is_absolute() {
            return Err("The auto-ingest destination must be an absolute path".into());
        }
        if max_attempts < 1 {
            return Err("The ingest attempt budget must hold at least one attempt".into());
        }
        Ok(Self {
            auto_ingest,
            destination,
            max_attempts,
        })
    }
}

/// Classifies the ingest destination against the live mount table: the
/// destination reports as network storage when its mount states a network
/// file system, and as a local folder otherwise.
pub fn classify_destination(destination: &Path) -> crate::network_delivery::DestinationKind {
    classify_destination_with(destination, &crate::network_delivery::mount_table())
}

/// Classifies the ingest destination against a mount table the caller
/// supplies, so the rule is testable without a network mount present.
pub fn classify_destination_with(
    destination: &Path,
    mounts: &str,
) -> crate::network_delivery::DestinationKind {
    crate::network_delivery::classify_with_mounts(destination, mounts)
}

/// The facts a disc states: where it is readable, what its volume names
/// it, what structure the mount reports, and the identity its structure
/// states when one can be read.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscFacts {
    /// The mount root the disc is readable at.
    pub root: PathBuf,
    /// The volume label the disc states, empty when none is readable.
    pub label: String,
    /// The structure kind the mount states, empty when unreadable.
    pub kind: String,
    /// The deterministic identity the disc structure states, when one
    /// can be read.
    pub identity: Option<String>,
}

/// One drive as a single scan reports it: the drive's stable identity
/// and the disc the drive holds, when it holds one.
#[derive(Clone, Debug)]
pub struct ObservedDrive {
    /// The stable drive identity the platform states for this drive.
    pub drive: String,
    /// The facts of the disc the drive holds, None when the tray holds
    /// no readable disc.
    pub disc: Option<DiscFacts>,
}

/// The presence a tray is confirmed to be in.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TrayPresence {
    /// The tray holds no disc.
    #[default]
    Empty,
    /// The tray holds a disc.
    Loaded,
}

/// The facts of a change the observations are converging on.
#[derive(Clone, Debug)]
struct PendingChange {
    /// The state the observations are converging on.
    target: TrayPresence,
    /// The disc facts when the target is loaded.
    disc: Option<DiscFacts>,
    /// The number of consecutive observations that agree with the target.
    agreement: u32,
}

/// The confirmed state of one tray.
#[derive(Clone, Debug, Default)]
struct TrayState {
    /// The presence the tray is confirmed to be in.
    presence: TrayPresence,
    /// The disc the tray is confirmed to hold, when loaded.
    disc: Option<DiscFacts>,
    /// The change the observations are converging on, when one is.
    pending: Option<PendingChange>,
}

/// What a scan confirmed.
#[derive(Clone, Debug, PartialEq)]
pub enum WatcherEvent {
    /// A disc was confirmed in a tray and was not seen before.
    DiscInserted {
        /// The drive that holds the disc.
        drive: String,
        /// The facts the disc states.
        facts: DiscFacts,
        /// The ingest job this insertion scheduled, when auto-ingest is
        /// on.
        job: Option<u64>,
    },
    /// A disc was confirmed removed from a tray.
    DiscRemoved {
        /// The drive the disc left.
        drive: String,
    },
    /// A disc was confirmed in a tray but it was already seen, so no new
    /// ingest job was scheduled.
    DiscSuppressed {
        /// The drive that holds the disc.
        drive: String,
        /// The suppression key the disc stated.
        key: String,
        /// The sequence at which this disc was first seen.
        first_seen: u64,
    },
}

impl WatcherEvent {
    /// The one line the product reports for this event.
    pub fn summary(&self) -> String {
        match self {
            Self::DiscInserted { drive, facts, job } => {
                let mut line = format!("Disc inserted in {drive}");
                if !facts.label.is_empty() {
                    line.push_str(&format!(" · {}", facts.label));
                }
                if let Some(id) = job {
                    line.push_str(&format!(" · ingest job {id} scheduled"));
                }
                line
            }
            Self::DiscRemoved { drive } => format!("Disc removed from {drive}"),
            Self::DiscSuppressed {
                drive, first_seen, ..
            } => format!("Disc in {drive} already seen at {first_seen} · no new ingest job"),
        }
    }
}

/// The duplicate ledger: the discs this watcher has already seen, keyed
/// by the suppression key the disc states. The ledger is durable: a disc
/// is suppressed for as long as its key is recorded, across tray cycles
/// and across restarts.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DuplicateLedger {
    seen: BTreeMap<String, u64>,
}

impl DuplicateLedger {
    /// True when the key is already recorded.
    pub fn contains(&self, key: &str) -> bool {
        self.seen.contains_key(key)
    }

    /// The sequence at which the key was first recorded.
    pub fn first_seen(&self, key: &str) -> Option<u64> {
        self.seen.get(key).copied()
    }

    /// Records the key at the given sequence when it is not recorded yet.
    pub fn record(&mut self, key: &str, sequence: u64) {
        self.seen.entry(key.to_owned()).or_insert(sequence);
    }

    /// The recorded keys and their first sequences, in key order.
    pub fn entries(&self) -> &BTreeMap<String, u64> {
        &self.seen
    }

    /// The number of recorded keys.
    pub fn len(&self) -> usize {
        self.seen.len()
    }

    /// True when nothing is recorded.
    pub fn is_empty(&self) -> bool {
        self.seen.is_empty()
    }
}

/// The suppression key a disc states: the identity hash when the disc
/// structure states one, otherwise the cleaned volume label. A disc that
/// states neither states no key and is never suppressed.
pub fn suppression_key(facts: &DiscFacts) -> Option<String> {
    if let Some(identity) = &facts.identity {
        return Some(identity.clone());
    }
    let label = clean(&facts.label);
    if label.is_empty() {
        None
    } else {
        Some(format!("label#{label}"))
    }
}

/// The state one ingest job is in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IngestState {
    /// The job waits for its turn.
    Queued,
    /// The job is being executed by the consumer.
    Running,
    /// The job delivered the disc to the destination.
    Delivered,
    /// The job spent its attempt budget.
    Failed,
}

impl IngestState {
    /// The persisted name of the state.
    pub fn name(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Delivered => "delivered",
            Self::Failed => "failed",
        }
    }

    fn from_name(name: &str) -> R<Self> {
        match name {
            "queued" => Ok(Self::Queued),
            "running" => Ok(Self::Running),
            "delivered" => Ok(Self::Delivered),
            "failed" => Ok(Self::Failed),
            other => Err(format!("Unknown ingest state {other}")),
        }
    }
}

/// One scheduled ingest job: the disc, its drive and the destination it
/// is ingested to.
#[derive(Clone, Debug)]
pub struct IngestJob {
    /// The job number, the sequence of the insertion that scheduled it.
    pub id: u64,
    /// The drive that holds the disc.
    pub drive: String,
    /// The mount root the disc is readable at.
    pub root: PathBuf,
    /// The volume label the disc states.
    pub label: String,
    /// The structure kind the mount states.
    pub kind: String,
    /// The identity the disc states, when one is readable.
    pub identity: Option<String>,
    /// The destination root the disc is ingested to.
    pub destination: PathBuf,
    /// The attempts made so far.
    pub attempts: u32,
    /// The current state.
    pub state: IngestState,
    /// The last failure message, when any.
    pub last_error: String,
}

impl IngestJob {
    /// Builds a queued job for one confirmed insertion.
    pub fn new(id: u64, drive: &str, facts: &DiscFacts, destination: &Path) -> Self {
        Self {
            id,
            drive: drive.to_owned(),
            root: facts.root.clone(),
            label: facts.label.clone(),
            kind: facts.kind.clone(),
            identity: facts.identity.clone(),
            destination: destination.to_path_buf(),
            attempts: 0,
            state: IngestState::Queued,
            last_error: String::new(),
        }
    }

    fn to_record(&self) -> Record {
        json!({
            "id": self.id,
            "drive": self.drive,
            "root": self.root.display().to_string(),
            "label": self.label,
            "kind": self.kind,
            "identity": self.identity,
            "destination": self.destination.display().to_string(),
            "attempts": self.attempts,
            "state": self.state.name(),
            "last_error": self.last_error,
        })
    }

    fn from_record(record: &Record) -> R<Self> {
        let text = |key: &str| -> R<String> {
            record
                .get(key)
                .and_then(Record::as_str)
                .map(str::to_owned)
                .ok_or_else(|| format!("The ingest job is missing {key}"))
        };
        Ok(Self {
            id: record
                .get("id")
                .and_then(Record::as_u64)
                .ok_or("The ingest job is missing its id")?,
            drive: text("drive")?,
            root: PathBuf::from(text("root")?),
            label: text("label")?,
            kind: text("kind")?,
            identity: record
                .get("identity")
                .and_then(Record::as_str)
                .map(str::to_owned),
            destination: PathBuf::from(text("destination")?),
            attempts: record
                .get("attempts")
                .and_then(Record::as_u64)
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("The ingest job is missing its attempt count")?,
            state: IngestState::from_name(&text("state")?)?,
            last_error: record
                .get("last_error")
                .and_then(Record::as_str)
                .unwrap_or("")
                .to_owned(),
        })
    }
}

/// The headless ingest queue: the jobs confirmed insertions scheduled,
/// held in the order they run. The queue is pure state: it starts no
/// thread and reads no files, so the scheduling rule is testable on its
/// own and the consumer supplies the timing.
#[derive(Clone, Debug, Default)]
pub struct IngestQueue {
    jobs: BTreeMap<u64, IngestJob>,
    paused: bool,
}

impl IngestQueue {
    /// The next job that runs: the lowest-numbered queued job, when the
    /// queue is not paused.
    pub fn next(&self) -> Option<&IngestJob> {
        if self.paused {
            return None;
        }
        self.jobs
            .values()
            .find(|job| job.state == IngestState::Queued)
    }

    /// The number of the next job, or None when nothing is queued.
    pub fn next_id(&self) -> Option<u64> {
        self.next().map(|job| job.id)
    }

    /// The job with the given number.
    pub fn get(&self, id: u64) -> Option<&IngestJob> {
        self.jobs.get(&id)
    }

    /// Every job, in run order.
    pub fn jobs(&self) -> impl Iterator<Item = &IngestJob> {
        self.jobs.values()
    }

    /// The number of jobs held.
    pub fn len(&self) -> usize {
        self.jobs.len()
    }

    /// True when no job is held.
    pub fn is_empty(&self) -> bool {
        self.jobs.is_empty()
    }

    /// True when the queue is paused.
    pub fn paused(&self) -> bool {
        self.paused
    }

    /// Holds the queue: no job is handed out while it is paused.
    pub fn pause(&mut self) {
        self.paused = true;
    }

    /// Releases a paused queue.
    pub fn resume(&mut self) {
        self.paused = false;
    }

    /// Appends a job. The watcher calls this for every confirmed,
    /// unsuppressed insertion when auto-ingest is on.
    pub fn push(&mut self, job: IngestJob) {
        self.jobs.insert(job.id, job);
    }

    /// Marks the queued job as running.
    pub fn start(&mut self, id: u64) -> R<()> {
        let job = self
            .jobs
            .get_mut(&id)
            .ok_or_else(|| format!("No ingest job {id}"))?;
        if job.state != IngestState::Queued {
            return Err(format!("Ingest job {id} is not queued").into());
        }
        job.state = IngestState::Running;
        Ok(())
    }

    /// Marks the running job delivered.
    pub fn deliver(&mut self, id: u64) -> R<()> {
        let job = self
            .jobs
            .get_mut(&id)
            .ok_or_else(|| format!("No ingest job {id}"))?;
        if job.state != IngestState::Running {
            return Err(format!("Ingest job {id} is not running").into());
        }
        job.attempts += 1;
        job.state = IngestState::Delivered;
        Ok(())
    }

    /// Records one failed attempt of the running job. The job is requeued
    /// while the attempt budget holds and is terminal once the budget is
    /// spent.
    pub fn fail(&mut self, id: u64, max_attempts: u32, reason: &str) -> R<()> {
        let job = self
            .jobs
            .get_mut(&id)
            .ok_or_else(|| format!("No ingest job {id}"))?;
        if job.state != IngestState::Running {
            return Err(format!("Ingest job {id} is not running").into());
        }
        job.attempts += 1;
        job.last_error = reason.to_owned();
        job.state = if job.attempts < max_attempts.max(1) {
            IngestState::Queued
        } else {
            IngestState::Failed
        };
        Ok(())
    }

    /// Removes a queued or running job. A delivered or failed job is
    /// terminal and cannot be cancelled.
    pub fn cancel(&mut self, id: u64) -> R<()> {
        let job = self
            .jobs
            .get(&id)
            .ok_or_else(|| format!("No ingest job {id}"))?;
        match job.state {
            IngestState::Queued | IngestState::Running => {
                self.jobs.remove(&id);
                Ok(())
            }
            _ => Err(format!("Ingest job {id} is terminal").into()),
        }
    }
}

/// The durable watcher state a checkpoint carries: the duplicate ledger,
/// the ingest queue and the sequence. Tray observations are re-derived
/// from the next scan, so they are not checkpointed.
#[derive(Clone, Debug, Default)]
pub struct WatchState {
    /// The discs already seen.
    pub ledger: DuplicateLedger,
    /// The scheduled ingest jobs.
    pub queue: IngestQueue,
    /// The next sequence number.
    pub sequence: u64,
}

impl WatchState {
    fn to_record(&self) -> Record {
        let seen: Record = self
            .ledger
            .entries()
            .iter()
            .map(|(key, sequence)| (key.clone(), json!(sequence)))
            .collect();
        json!({
            "sequence": self.sequence,
            "paused": self.queue.paused(),
            "seen": seen,
            "jobs": self.queue.jobs().map(IngestJob::to_record).collect::<Vec<_>>(),
        })
    }

    fn from_record(record: &Record) -> R<Self> {
        let mut ledger = DuplicateLedger::default();
        if let Some(seen) = record.get("seen").and_then(Record::as_object) {
            for (key, value) in seen {
                let sequence = value
                    .as_u64()
                    .ok_or_else(|| format!("The ledger entry {key} holds no sequence"))?;
                ledger.record(key, sequence);
            }
        }
        let mut queue = IngestQueue::default();
        if let Some(jobs) = record.get("jobs").and_then(Record::as_array) {
            for job in jobs {
                queue.push(IngestJob::from_record(job)?);
            }
        }
        let sequence = record.get("sequence").and_then(Record::as_u64).unwrap_or(0);
        if record
            .get("paused")
            .and_then(Record::as_bool)
            .unwrap_or(false)
        {
            queue.pause();
        }
        Ok(Self {
            ledger,
            queue,
            sequence,
        })
    }
}

/// The drive watcher: the deterministic disc insert/remove state machine,
/// the duplicate ledger and the headless ingest queue, with the
/// observation, tray and ingest rules it applies.
///
/// The watcher is pure state: it reads no files, starts no threads and
/// holds no clock of its own. A scan is handed to `observe`, the
/// confirmed changes are reported as events, and the checkpoint carries
/// the durable part of the state across restarts.
#[derive(Debug)]
pub struct DriveWatcher {
    watch: WatchPolicy,
    tray: TrayPolicy,
    ingest: IngestPolicy,
    trays: BTreeMap<String, TrayState>,
    ledger: DuplicateLedger,
    queue: IngestQueue,
    sequence: u64,
}

/// The result of one bounded polling watch run.
#[derive(Clone, Debug)]
pub struct WatchRun {
    /// The drives seen on the final observation of the run.
    pub last_scan: Vec<ObservedDrive>,
    /// Every confirmed event emitted across the run's observations.
    pub events: Vec<WatcherEvent>,
    /// How many observations the run completed.
    pub polls: u64,
    /// Measured wall-clock duration of the run, in milliseconds.
    pub elapsed_ms: u64,
    /// True when the run ended early because cancellation was signalled.
    pub cancelled: bool,
}

impl DriveWatcher {
    /// Builds a watcher with the given observation, tray and ingest
    /// rules.
    pub fn new(watch: WatchPolicy, tray: TrayPolicy, ingest: IngestPolicy) -> Self {
        Self {
            watch,
            tray,
            ingest,
            trays: BTreeMap::new(),
            ledger: DuplicateLedger::default(),
            queue: IngestQueue::default(),
            sequence: 0,
        }
    }

    /// The observation rule the watcher applies.
    pub fn watch_policy(&self) -> &WatchPolicy {
        &self.watch
    }

    /// The tray rule the watcher applies.
    pub fn tray_policy(&self) -> &TrayPolicy {
        &self.tray
    }

    /// The ingest rule the watcher applies.
    pub fn ingest_policy(&self) -> &IngestPolicy {
        &self.ingest
    }

    /// The ingest queue the watcher holds.
    pub fn queue(&self) -> &IngestQueue {
        &self.queue
    }

    /// The ingest queue, mutable for the consumer that runs the jobs.
    pub fn queue_mut(&mut self) -> &mut IngestQueue {
        &mut self.queue
    }

    /// The duplicate ledger the watcher holds.
    pub fn ledger(&self) -> &DuplicateLedger {
        &self.ledger
    }

    /// The number of the next confirmed event.
    pub fn sequence(&self) -> u64 {
        self.sequence
    }

    /// The durable state a checkpoint carries.
    pub fn state(&self) -> WatchState {
        WatchState {
            ledger: self.ledger.clone(),
            queue: self.queue.clone(),
            sequence: self.sequence,
        }
    }

    /// Hands one scan of the machine's drives to the watcher. Every tray
    /// change the observations agree on is confirmed and reported; a
    /// drive the scan no longer reports is treated as absent, because a
    /// platform drops an empty tray from its enumeration entirely.
    /// Confirmed, unsuppressed insertions are scheduled for ingest when
    /// auto-ingest is on.
    pub fn observe(&mut self, scan: &[ObservedDrive]) -> Vec<WatcherEvent> {
        let mut events = vec![];
        let mut reported: BTreeSet<&str> = BTreeSet::new();
        for observed in scan {
            reported.insert(observed.drive.as_str());
            events.extend(self.apply(&observed.drive, observed.disc.as_ref()));
        }
        let absent: Vec<String> = self
            .trays
            .keys()
            .filter(|drive| !reported.contains(drive.as_str()))
            .cloned()
            .collect();
        for drive in absent {
            events.extend(self.apply(&drive, None));
        }
        events
    }

    /// Runs a bounded polling loop that repeatedly observes the drives at
    /// `poll_interval`, honouring `confirmations`, optional poll/duration
    /// bounds, durable checkpointing on confirmed events, and prompt
    /// cancellation via `cancel`.
    ///
    /// When neither `max_polls` nor `max_duration` is given, the run performs
    /// `confirmations` observations so a steady tray change can be confirmed
    /// within a single watch call.
    pub fn watch_bounded<F>(
        &mut self,
        mut scan: F,
        poll_interval: std::time::Duration,
        max_polls: Option<u64>,
        max_duration: Option<std::time::Duration>,
        checkpoint: Option<&Path>,
        cancel: &std::sync::atomic::AtomicBool,
    ) -> R<WatchRun>
    where
        F: FnMut() -> Vec<ObservedDrive>,
    {
        let started = std::time::Instant::now();
        let mut last_scan = Vec::new();
        let mut all_events = Vec::new();
        let mut polls = 0u64;
        let poll_limit = match (max_polls, max_duration) {
            (Some(n), _) => Some(n.max(1)),
            (None, Some(_)) => None,
            (None, None) => Some(u64::from(self.watch.confirmations.max(1))),
        };

        loop {
            if cancel.load(Ordering::Relaxed) {
                return Ok(WatchRun {
                    last_scan,
                    events: all_events,
                    polls,
                    elapsed_ms: started.elapsed().as_millis() as u64,
                    cancelled: true,
                });
            }
            let observed = scan();
            let events = self.observe(&observed);
            polls += 1;
            last_scan = observed;
            if !events.is_empty() {
                if let Some(path) = checkpoint {
                    self.checkpoint(path)?;
                }
                all_events.extend(events);
            }
            if let Some(limit) = poll_limit {
                if polls >= limit {
                    break;
                }
            }
            if let Some(dur) = max_duration {
                if started.elapsed() >= dur {
                    break;
                }
            }
            let mut sleep_for = poll_interval;
            if let Some(dur) = max_duration {
                let remaining = dur.saturating_sub(started.elapsed());
                if remaining.is_zero() {
                    break;
                }
                sleep_for = sleep_for.min(remaining);
            }
            let wake_at = std::time::Instant::now() + sleep_for;
            while std::time::Instant::now() < wake_at {
                if cancel.load(Ordering::Relaxed) {
                    return Ok(WatchRun {
                        last_scan,
                        events: all_events,
                        polls,
                        elapsed_ms: started.elapsed().as_millis() as u64,
                        cancelled: true,
                    });
                }
                let left = wake_at.saturating_duration_since(std::time::Instant::now());
                std::thread::sleep(left.min(std::time::Duration::from_millis(25)));
            }
        }

        Ok(WatchRun {
            last_scan,
            events: all_events,
            polls,
            elapsed_ms: started.elapsed().as_millis() as u64,
            cancelled: false,
        })
    }

    /// The tray decision for one drive after its disc job ends: the
    /// drive holds the disc while its tray is confirmed loaded, and the
    /// decision follows the tray policy.
    pub fn tray_decision(&self, drive: &str, job_running: bool) -> TrayDecision {
        let disc_present = self
            .trays
            .get(drive)
            .is_some_and(|tray| tray.presence == TrayPresence::Loaded);
        crate::drive_watcher::tray_decision(&self.tray, disc_present, job_running)
    }

    /// Writes the durable state to the checkpoint path atomically: a
    /// temporary file beside the target is written and flushed, renamed
    /// over the target, and the directory entry is synced. A crash at any
    /// point leaves either the old target or the new one.
    pub fn checkpoint(&self, path: &Path) -> R<()> {
        let data = serde_json::to_string_pretty(&self.state().to_record())
            .map_err(|e| format!("Cannot build the checkpoint: {e}"))?;
        write_atomic(path, &format!("{data}\n"))
    }

    /// Restores a watcher from its checkpoint with the caller's rules. A
    /// missing checkpoint restores a fresh watcher. A corrupt checkpoint
    /// is moved aside and reported, so one bad write never blocks the
    /// watch.
    pub fn restore(
        path: &Path,
        watch: WatchPolicy,
        tray: TrayPolicy,
        ingest: IngestPolicy,
    ) -> R<Self> {
        let data = match fs::read_to_string(path) {
            Ok(data) => data,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Ok(Self::new(watch, tray, ingest));
            }
            Err(e) => return Err(format!("Cannot read {}: {e}", path.display()).into()),
        };
        let record: Record = match serde_json::from_str(&data) {
            Ok(record) => record,
            Err(e) => {
                let moved = quarantine_file(path)?;
                return Err(format!(
                    "The checkpoint at {} is not valid state ({e}) and was moved to {}",
                    path.display(),
                    moved.display()
                )
                .into());
            }
        };
        let state = WatchState::from_record(&record)?;
        Ok(Self {
            watch,
            tray,
            ingest,
            trays: BTreeMap::new(),
            ledger: state.ledger,
            queue: state.queue,
            sequence: state.sequence,
        })
    }

    /// Applies one drive's observation and confirms the change once the
    /// required agreement is reached.
    fn apply(&mut self, drive: &str, observed: Option<&DiscFacts>) -> Vec<WatcherEvent> {
        let confirmations = self.watch.confirmations.max(1);
        let tray = self.trays.entry(drive.to_owned()).or_default();
        let target = if observed.is_some() {
            TrayPresence::Loaded
        } else {
            TrayPresence::Empty
        };
        let pending = match tray.pending.take() {
            None => {
                let matches = match observed {
                    None => tray.presence == TrayPresence::Empty,
                    Some(facts) => {
                        tray.presence == TrayPresence::Loaded && tray.disc.as_ref() == Some(facts)
                    }
                };
                if matches {
                    return vec![];
                }
                PendingChange {
                    target,
                    disc: observed.cloned(),
                    agreement: 1,
                }
            }
            Some(mut pending) => {
                if pending.target == target && pending.disc.as_ref() == observed {
                    pending.agreement += 1;
                } else {
                    pending.target = target;
                    pending.disc = observed.cloned();
                    pending.agreement = 1;
                }
                pending
            }
        };
        if pending.agreement < confirmations {
            tray.pending = Some(pending);
            return vec![];
        }
        let was_loaded = tray.presence == TrayPresence::Loaded;
        let previous = tray.disc.clone();
        let confirmed = pending.disc;
        tray.presence = pending.target;
        tray.disc = confirmed.clone();
        tray.pending = None;
        self.confirm(drive, was_loaded, previous, confirmed.as_ref())
    }

    /// Reports one confirmed tray change. A disc swapped without the tray
    /// ever confirming empty reports the old disc leaving before the new
    /// one arrives. A confirmed insertion is suppressed when the ledger
    /// already holds the disc, and scheduled for ingest when auto-ingest
    /// is on.
    fn confirm(
        &mut self,
        drive: &str,
        was_loaded: bool,
        previous: Option<DiscFacts>,
        confirmed: Option<&DiscFacts>,
    ) -> Vec<WatcherEvent> {
        let Some(facts) = confirmed else {
            return if was_loaded {
                vec![WatcherEvent::DiscRemoved {
                    drive: drive.to_owned(),
                }]
            } else {
                vec![]
            };
        };
        let mut events = vec![];
        if was_loaded && previous.as_ref() != Some(facts) {
            events.push(WatcherEvent::DiscRemoved {
                drive: drive.to_owned(),
            });
        }
        self.sequence += 1;
        match suppression_key(facts) {
            Some(key) if self.ledger.contains(&key) => {
                let first_seen = self.ledger.first_seen(&key).unwrap_or(self.sequence);
                events.push(WatcherEvent::DiscSuppressed {
                    drive: drive.to_owned(),
                    key,
                    first_seen,
                });
            }
            key => {
                if let Some(key) = key {
                    self.ledger.record(&key, self.sequence);
                }
                events.push(WatcherEvent::DiscInserted {
                    drive: drive.to_owned(),
                    facts: facts.clone(),
                    job: self.schedule(drive, facts),
                });
            }
        }
        events
    }

    /// Schedules the confirmed insertion onto the ingest queue.
    fn schedule(&mut self, drive: &str, facts: &DiscFacts) -> Option<u64> {
        if !self.ingest.auto_ingest {
            return None;
        }
        let id = self.sequence;
        self.queue
            .push(IngestJob::new(id, drive, facts, &self.ingest.destination));
        Some(id)
    }
}

/// Builds one scan of the machine's optical drives: every drive the
/// platform enumerates, with the disc facts its mount states and the
/// identity its disc structure states when it can be read. A drive whose
/// tray holds no readable disc reports no disc.
pub fn scan_drives() -> Vec<ObservedDrive> {
    crate::disc::drives()
        .into_iter()
        .map(|drive| {
            let disc = disc_facts(&drive);
            ObservedDrive {
                drive: if drive.key.is_empty() {
                    drive.root.display().to_string()
                } else {
                    drive.key
                },
                disc,
            }
        })
        .collect()
}

/// Reads the disc facts one enumerated drive states. A drive whose tray
/// holds no readable disc structure reports no disc.
fn disc_facts(drive: &crate::disc::Drive) -> Option<DiscFacts> {
    let holds_media = drive.root.join("VIDEO_TS").is_dir()
        || drive.root.join("BDMV").is_dir()
        || drive.root.join("crypt").exists();
    if !holds_media {
        return None;
    }
    let identity = crate::disc_identity::read_disc_identity(&drive.root, &drive.label)
        .ok()
        .map(|identity| identity.identity);
    Some(DiscFacts {
        root: drive.root.clone(),
        label: drive.label.clone(),
        kind: drive.kind.clone(),
        identity,
    })
}

static TEMPORARY_SEQUENCE: AtomicU64 = AtomicU64::new(0);

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Write `data` to `path` atomically: a temporary file beside the target
/// is written and flushed, renamed over the target, and the directory
/// entry is synced. A crash at any point leaves either the old target or
/// the new one.
fn write_atomic(path: &Path, data: &str) -> R<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).msg()?;
    }
    let tmp = temporary_path(path);
    let result = (|| -> R<()> {
        let mut file =
            File::create_new(&tmp).map_err(|e| format!("Cannot create {}: {e}", tmp.display()))?;
        file.write_all(data.as_bytes())
            .map_err(|e| format!("Cannot write {}: {e}", tmp.display()))?;
        file.sync_all()
            .map_err(|e| format!("Cannot flush {}: {e}", tmp.display()))?;
        fs::rename(&tmp, path).map_err(|e| format!("Cannot checkpoint {}: {e}", path.display()))?;
        sync_directory(path.parent().unwrap_or(Path::new(".")));
        Ok(())
    })();
    if result.is_err() {
        // A checkpoint that did not land leaves no half-written file
        // behind: the temporary is removed, so the next attempt can
        // create it again even within the same millisecond.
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
        TEMPORARY_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ))
}

fn sync_directory(dir: &Path) {
    // Best effort: the rename above is the atomicity guarantee; the
    // directory sync makes the entry itself durable where the platform
    // supports it.
    if let Ok(file) = File::open(dir) {
        let _ = file.sync_all();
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
        TEMPORARY_SEQUENCE.fetch_add(1, Ordering::Relaxed)
    ));
    fs::rename(path, &moved).map_err(|e| format!("Cannot quarantine {}: {e}", path.display()))?;
    sync_directory(path.parent().unwrap_or(Path::new(".")));
    Ok(moved)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::network_delivery::DestinationKind;

    fn facts(root: &str, label: &str, identity: Option<&str>) -> DiscFacts {
        DiscFacts {
            root: PathBuf::from(root),
            label: label.to_owned(),
            kind: "DVD".to_owned(),
            identity: identity.map(str::to_owned),
        }
    }

    fn observed(drive: &str, disc: Option<DiscFacts>) -> ObservedDrive {
        ObservedDrive {
            drive: drive.to_owned(),
            disc,
        }
    }

    fn watcher(confirmations: u32, auto_eject: bool, auto_ingest: bool) -> DriveWatcher {
        let ingest = IngestPolicy::new("/ingest", auto_ingest, DEFAULT_MAX_ATTEMPTS).unwrap();
        DriveWatcher::new(
            WatchPolicy { confirmations },
            TrayPolicy { auto_eject },
            ingest,
        )
    }

    static SCRATCH_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "drive-watcher-{name}-{}-{}",
            std::process::id(),
            SCRATCH_SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn disc(drive: &str, root: &str, label: &str, identity: Option<&str>) -> ObservedDrive {
        observed(drive, Some(facts(root, label, identity)))
    }

    // ------------------------------------------------------------------
    // The insert/remove state machine.
    // ------------------------------------------------------------------

    #[test]
    fn a_disc_is_confirmed_only_after_the_required_agreement() {
        let mut w = watcher(2, false, true);
        let scan = [disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))];
        assert!(w.observe(&scan).is_empty());
        let events = w.observe(&scan);
        assert_eq!(events.len(), 1);
        match &events[0] {
            WatcherEvent::DiscInserted { drive, job, .. } => {
                assert_eq!(drive, "drive-a");
                assert_eq!(*job, Some(1));
            }
            other => panic!("unexpected event {other:?}"),
        }
    }

    #[test]
    fn one_observation_confirms_when_a_single_scan_is_required() {
        let mut w = watcher(1, false, true);
        let scan = [disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))];
        assert_eq!(w.observe(&scan).len(), 1);
    }

    #[test]
    fn a_zero_confirmation_count_reads_as_one() {
        let mut w = watcher(0, false, true);
        let scan = [disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))];
        assert_eq!(w.observe(&scan).len(), 1);
    }

    #[test]
    fn a_confirmed_disc_observed_again_produces_no_event() {
        let mut w = watcher(1, false, true);
        let scan = [disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))];
        w.observe(&scan);
        assert!(w.observe(&scan).is_empty());
    }

    #[test]
    fn a_removal_is_confirmed_after_the_required_agreement() {
        let mut w = watcher(2, false, true);
        let scan = [disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))];
        w.observe(&scan);
        w.observe(&scan);
        let empty = [observed("drive-a", None)];
        assert!(w.observe(&empty).is_empty());
        let events = w.observe(&empty);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], WatcherEvent::DiscRemoved { .. }));
    }

    #[test]
    fn a_drive_that_leaves_the_scan_is_reported_removed() {
        let mut w = watcher(1, false, true);
        w.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        let events = w.observe(&[]);
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], WatcherEvent::DiscRemoved { drive } if drive == "drive-a"));
    }

    #[test]
    fn an_empty_scan_reports_every_known_drive_removed() {
        let mut w = watcher(1, false, true);
        w.observe(&[
            disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one")),
            disc("drive-b", "/mnt/two", "DISC_TWO", Some("id-two")),
        ]);
        let events = w.observe(&[]);
        assert_eq!(events.len(), 2);
        assert!(events
            .iter()
            .all(|e| matches!(e, WatcherEvent::DiscRemoved { .. })));
    }

    #[test]
    fn flapping_below_the_threshold_produces_no_event() {
        let mut w = watcher(3, false, true);
        let present = [disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))];
        let absent = [observed("drive-a", None)];
        // Each alternating observation resets the agreement counter.
        for scan in [&present, &absent, &present, &absent, &present] {
            assert!(w.observe(scan).is_empty());
        }
        assert_eq!(
            w.tray_decision("drive-a", false),
            TrayDecision::Hold(HoldReason::DiscGone)
        );
        // Two more agreeing observations confirm the insertion.
        assert!(w.observe(&present).is_empty());
        let events = w.observe(&present);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], WatcherEvent::DiscInserted { .. }));
    }

    #[test]
    fn watch_bounded_polls_on_interval_confirms_and_honours_cancellation() {
        let dir = scratch("bounded-poll");
        let checkpoint = dir.join(CHECKPOINT_FILE);
        let mut w = watcher(2, false, true);
        let cancel = std::sync::atomic::AtomicBool::new(false);
        let mut calls = 0u32;
        let run = w
            .watch_bounded(
                || {
                    calls += 1;
                    vec![disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]
                },
                std::time::Duration::from_millis(40),
                Some(3),
                None,
                Some(&checkpoint),
                &cancel,
            )
            .expect("bounded watch runs");
        assert_eq!(calls, 3);
        assert_eq!(run.polls, 3);
        assert!(!run.cancelled);
        assert!(
            run.elapsed_ms >= 70,
            "expected >= 2 intervals of 40ms, got {}ms",
            run.elapsed_ms
        );
        assert_eq!(run.events.len(), 1);
        assert!(matches!(run.events[0], WatcherEvent::DiscInserted { .. }));
        assert!(checkpoint.is_file());

        // Pre-set cancellation returns immediately without polling.
        cancel.store(true, Ordering::Relaxed);
        let mut extra = 0u32;
        let stopped = w
            .watch_bounded(
                || {
                    extra += 1;
                    vec![]
                },
                std::time::Duration::from_millis(500),
                Some(5),
                None,
                None,
                &cancel,
            )
            .expect("cancelled watch returns cleanly");
        assert!(stopped.cancelled);
        assert_eq!(extra, 0);
        assert_eq!(stopped.polls, 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_disc_swap_without_an_empty_tray_reports_removal_then_insertion() {
        let mut w = watcher(1, false, false);
        w.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        let events = w.observe(&[disc("drive-a", "/mnt/two", "DISC_TWO", Some("id-two"))]);
        assert_eq!(events.len(), 2);
        assert!(matches!(events[0], WatcherEvent::DiscRemoved { .. }));
        match &events[1] {
            WatcherEvent::DiscInserted { facts, .. } => {
                assert_eq!(facts.label, "DISC_TWO");
                assert_eq!(facts.root, Path::new("/mnt/two"));
            }
            other => panic!("unexpected event {other:?}"),
        }
    }

    #[test]
    fn two_drives_are_tracked_independently() {
        let mut w = watcher(1, false, true);
        let events = w.observe(&[
            disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one")),
            disc("drive-b", "/mnt/two", "DISC_TWO", Some("id-two")),
        ]);
        assert_eq!(events.len(), 2);
        assert!(
            matches!(&events[0], WatcherEvent::DiscInserted { drive, .. } if drive == "drive-a")
        );
        assert!(
            matches!(&events[1], WatcherEvent::DiscInserted { drive, .. } if drive == "drive-b")
        );
        // Both drives observed again with the same discs: no event.
        let events = w.observe(&[
            disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one")),
            disc("drive-b", "/mnt/two", "DISC_TWO", Some("id-two")),
        ]);
        assert!(events.is_empty());
        // drive-b leaves the scan alone: only it is reported removed.
        let events = w.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        assert_eq!(events.len(), 1);
        assert!(matches!(&events[0], WatcherEvent::DiscRemoved { drive } if drive == "drive-b"));
    }

    #[test]
    fn the_watch_is_deterministic() {
        let scans: Vec<Vec<ObservedDrive>> = vec![
            vec![disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))],
            vec![disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))],
            vec![],
            vec![observed("drive-a", None)],
            vec![disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))],
        ];
        let mut first = watcher(2, true, true);
        let mut second = watcher(2, true, true);
        let mut a = vec![];
        let mut b = vec![];
        for scan in &scans {
            a.extend(first.observe(scan));
            b.extend(second.observe(scan));
        }
        assert_eq!(a, b);
        assert!(!a.is_empty());
    }

    // ------------------------------------------------------------------
    // Duplicate suppression through the disc identity.
    // ------------------------------------------------------------------

    #[test]
    fn the_same_identity_is_suppressed_on_a_later_insertion() {
        let mut w = watcher(1, false, true);
        w.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        w.observe(&[observed("drive-a", None)]);
        // The same disc, reinserted at a different mount root.
        let events = w.observe(&[disc("drive-a", "/mnt/two", "DISC_ONE", Some("id-one"))]);
        assert_eq!(events.len(), 1);
        match &events[0] {
            WatcherEvent::DiscSuppressed {
                drive,
                key,
                first_seen,
            } => {
                assert_eq!(drive, "drive-a");
                assert_eq!(key, "id-one");
                assert_eq!(*first_seen, 1);
            }
            other => panic!("unexpected event {other:?}"),
        }
        assert_eq!(w.queue().len(), 1);
    }

    #[test]
    fn different_identities_are_not_suppressed() {
        let mut w = watcher(1, false, true);
        w.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        w.observe(&[observed("drive-a", None)]);
        let events = w.observe(&[disc("drive-a", "/mnt/two", "DISC_TWO", Some("id-two"))]);
        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0],
            WatcherEvent::DiscInserted { job: Some(_), .. }
        ));
        assert_eq!(w.queue().len(), 2);
    }

    #[test]
    fn an_unreadable_identity_falls_back_to_the_label() {
        let mut w = watcher(1, false, true);
        w.observe(&[disc("drive-a", "/mnt/one", "SAME_LABEL", None)]);
        w.observe(&[observed("drive-a", None)]);
        let events = w.observe(&[disc("drive-a", "/mnt/two", "SAME_LABEL", None)]);
        assert_eq!(events.len(), 1);
        match &events[0] {
            // The product's label cleaning turns the underscore into a
            // space, and the fallback key follows it.
            WatcherEvent::DiscSuppressed { key, .. } => assert_eq!(key, "label#SAME LABEL"),
            other => panic!("unexpected event {other:?}"),
        }
    }

    #[test]
    fn a_disc_that_states_neither_identity_nor_label_is_never_suppressed() {
        let mut w = watcher(1, false, true);
        w.observe(&[disc("drive-a", "/mnt/one", "", None)]);
        w.observe(&[observed("drive-a", None)]);
        let events = w.observe(&[disc("drive-a", "/mnt/two", "", None)]);
        assert_eq!(events.len(), 1);
        assert!(matches!(
            events[0],
            WatcherEvent::DiscInserted { job: Some(_), .. }
        ));
    }

    #[test]
    fn the_suppression_key_follows_the_disc_facts() {
        assert_eq!(
            suppression_key(&facts("/mnt/one", "DISC", Some("id-one"))).as_deref(),
            Some("id-one")
        );
        assert_eq!(
            suppression_key(&facts("/mnt/one", "DISC ONE", None)).as_deref(),
            Some("label#DISC ONE")
        );
        assert_eq!(suppression_key(&facts("/mnt/one", "", None)), None);
        assert_eq!(suppression_key(&facts("/mnt/one", "   ", None)), None);
    }

    #[test]
    fn the_ledger_records_a_key_once() {
        let mut ledger = DuplicateLedger::default();
        ledger.record("id-one", 4);
        ledger.record("id-one", 9);
        assert_eq!(ledger.first_seen("id-one"), Some(4));
        assert_eq!(ledger.len(), 1);
        assert!(ledger.contains("id-one"));
        assert!(!ledger.contains("id-two"));
    }

    // ------------------------------------------------------------------
    // The safe tray policy.
    // ------------------------------------------------------------------

    #[test]
    fn auto_eject_defaults_to_off() {
        assert!(!TrayPolicy::default().auto_eject);
    }

    #[test]
    fn two_scans_must_agree_by_default() {
        assert_eq!(WatchPolicy::default().confirmations, 2);
    }

    #[test]
    fn the_tray_never_opens_while_auto_eject_is_off() {
        for disc_present in [false, true] {
            for job_running in [false, true] {
                let decision =
                    tray_decision(&TrayPolicy { auto_eject: false }, disc_present, job_running);
                assert_ne!(decision, TrayDecision::Eject);
            }
        }
        assert_eq!(
            tray_decision(&TrayPolicy { auto_eject: false }, true, false),
            TrayDecision::Hold(HoldReason::AutoEjectOff)
        );
    }

    #[test]
    fn the_tray_holds_while_a_job_is_running() {
        assert_eq!(
            tray_decision(&TrayPolicy { auto_eject: true }, true, true),
            TrayDecision::Hold(HoldReason::JobRunning)
        );
    }

    #[test]
    fn the_tray_holds_when_the_disc_is_gone() {
        assert_eq!(
            tray_decision(&TrayPolicy { auto_eject: true }, false, false),
            TrayDecision::Hold(HoldReason::DiscGone)
        );
    }

    #[test]
    fn the_tray_opens_when_auto_eject_is_on_and_the_disc_is_present_and_idle() {
        assert_eq!(
            tray_decision(&TrayPolicy { auto_eject: true }, true, false),
            TrayDecision::Eject
        );
    }

    #[test]
    fn the_watcher_decision_follows_the_tray_policy() {
        let mut w = watcher(1, false, true);
        assert_eq!(
            w.tray_decision("drive-x", false),
            TrayDecision::Hold(HoldReason::DiscGone)
        );
        w.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        assert_eq!(
            w.tray_decision("drive-a", false),
            TrayDecision::Hold(HoldReason::AutoEjectOff)
        );
        assert_eq!(
            w.tray_decision("drive-a", true),
            TrayDecision::Hold(HoldReason::JobRunning)
        );
        let mut on = watcher(1, true, true);
        on.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        assert_eq!(
            on.tray_decision("drive-a", true),
            TrayDecision::Hold(HoldReason::JobRunning)
        );
        assert_eq!(on.tray_decision("drive-a", false), TrayDecision::Eject);
        on.observe(&[observed("drive-a", None)]);
        assert_eq!(
            on.tray_decision("drive-a", false),
            TrayDecision::Hold(HoldReason::DiscGone)
        );
    }

    // ------------------------------------------------------------------
    // The headless ingest queue scheduler.
    // ------------------------------------------------------------------

    fn job(id: u64) -> IngestJob {
        IngestJob::new(
            id,
            "drive-a",
            &facts("/mnt/one", "DISC_ONE", Some("id-one")),
            Path::new("/ingest"),
        )
    }

    #[test]
    fn jobs_run_in_insertion_order() {
        let mut queue = IngestQueue::default();
        queue.push(job(3));
        queue.push(job(1));
        queue.push(job(2));
        assert_eq!(queue.next_id(), Some(1));
        queue.start(1).unwrap();
        assert_eq!(queue.next_id(), Some(2));
        queue.start(2).unwrap();
        assert_eq!(queue.next_id(), Some(3));
    }

    #[test]
    fn a_job_moves_from_queued_to_running_to_delivered() {
        let mut queue = IngestQueue::default();
        queue.push(job(1));
        assert_eq!(queue.get(1).unwrap().state, IngestState::Queued);
        queue.start(1).unwrap();
        assert_eq!(queue.get(1).unwrap().state, IngestState::Running);
        queue.deliver(1).unwrap();
        assert_eq!(queue.get(1).unwrap().state, IngestState::Delivered);
        assert_eq!(queue.get(1).unwrap().attempts, 1);
        assert_eq!(queue.next_id(), None);
    }

    #[test]
    fn a_failure_requeues_until_the_budget_is_spent() {
        let mut queue = IngestQueue::default();
        queue.push(job(1));
        queue.start(1).unwrap();
        queue.fail(1, 3, "first failure").unwrap();
        assert_eq!(queue.get(1).unwrap().state, IngestState::Queued);
        assert_eq!(queue.get(1).unwrap().attempts, 1);
        assert_eq!(queue.get(1).unwrap().last_error, "first failure");
        queue.start(1).unwrap();
        queue.fail(1, 3, "second failure").unwrap();
        assert_eq!(queue.get(1).unwrap().state, IngestState::Queued);
        queue.start(1).unwrap();
        queue.fail(1, 3, "third failure").unwrap();
        assert_eq!(queue.get(1).unwrap().state, IngestState::Failed);
        assert_eq!(queue.get(1).unwrap().attempts, 3);
        assert_eq!(queue.next_id(), None);
    }

    #[test]
    fn wrong_state_transitions_are_rejected() {
        let mut queue = IngestQueue::default();
        queue.push(job(1));
        assert!(queue.start(2).is_err());
        assert!(queue.deliver(1).is_err());
        assert!(queue.fail(1, 3, "x").is_err());
        queue.start(1).unwrap();
        assert!(queue.start(1).is_err());
        queue.deliver(1).unwrap();
        assert!(queue.deliver(1).is_err());
    }

    #[test]
    fn a_queued_job_can_be_cancelled_but_a_terminal_one_cannot() {
        let mut queue = IngestQueue::default();
        queue.push(job(1));
        queue.cancel(1).unwrap();
        assert!(queue.get(1).is_none());
        queue.push(job(2));
        queue.start(2).unwrap();
        queue.cancel(2).unwrap();
        assert!(queue.get(2).is_none());
        queue.push(job(3));
        queue.start(3).unwrap();
        queue.deliver(3).unwrap();
        assert!(queue.cancel(3).is_err());
    }

    #[test]
    fn pause_hides_the_queue_and_resume_restores_it() {
        let mut queue = IngestQueue::default();
        queue.push(job(1));
        queue.pause();
        assert!(queue.paused());
        assert_eq!(queue.next_id(), None);
        assert_eq!(queue.len(), 1);
        queue.resume();
        assert!(!queue.paused());
        assert_eq!(queue.next_id(), Some(1));
    }

    #[test]
    fn an_insertion_schedules_a_job_at_the_destination() {
        let mut w = watcher(1, false, true);
        let events = w.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        match &events[0] {
            WatcherEvent::DiscInserted { job: Some(id), .. } => {
                let job = w.queue().get(*id).expect("the event scheduled it");
                assert_eq!(job.drive, "drive-a");
                assert_eq!(job.root, Path::new("/mnt/one"));
                assert_eq!(job.label, "DISC_ONE");
                assert_eq!(job.identity.as_deref(), Some("id-one"));
                assert_eq!(job.destination, Path::new("/ingest"));
                assert_eq!(job.state, IngestState::Queued);
            }
            other => panic!("unexpected event {other:?}"),
        }
    }

    #[test]
    fn an_insertion_without_auto_ingest_schedules_no_job() {
        let mut w = watcher(1, false, false);
        let events = w.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        match &events[0] {
            WatcherEvent::DiscInserted { job, .. } => assert_eq!(*job, None),
            other => panic!("unexpected event {other:?}"),
        }
        assert!(w.queue().is_empty());
    }

    #[test]
    fn a_suppressed_insertion_schedules_no_job() {
        let mut w = watcher(1, false, true);
        w.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        w.observe(&[observed("drive-a", None)]);
        let events = w.observe(&[disc("drive-a", "/mnt/two", "DISC_ONE", Some("id-one"))]);
        assert!(matches!(events[0], WatcherEvent::DiscSuppressed { .. }));
        assert_eq!(w.queue().len(), 1);
    }

    #[test]
    fn the_destination_must_be_absolute_and_present() {
        assert!(IngestPolicy::new("", true, 3).is_err());
        assert!(IngestPolicy::new("relative/dest", true, 3).is_err());
        assert!(IngestPolicy::new("/ingest", true, 0).is_err());
        assert!(IngestPolicy::new("/ingest", false, 1).is_ok());
    }

    #[test]
    fn the_destination_is_classified_against_a_mount_table() {
        // The mount table states source, mount point and filesystem type.
        let mounts = "//nas/movies /mnt/nas cifs 0 0\n/dev/sda /media/shawn/movies vfat 0 0\n";
        assert_eq!(
            classify_destination_with(Path::new("/mnt/nas/films"), mounts),
            DestinationKind::Network
        );
        assert_eq!(
            classify_destination_with(Path::new("/media/shawn/movies"), mounts),
            DestinationKind::Local
        );
        assert_eq!(
            classify_destination_with(Path::new("/srv/movies"), mounts),
            DestinationKind::Local
        );
    }

    // ------------------------------------------------------------------
    // The durable checkpoint.
    // ------------------------------------------------------------------

    #[test]
    fn a_checkpoint_round_trips_the_ledger_and_the_queue() {
        let dir = scratch("round-trip");
        let path = dir.join(CHECKPOINT_FILE);
        let mut w = watcher(1, false, true);
        w.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        w.queue_mut().start(1).unwrap();
        w.checkpoint(&path).unwrap();
        let restored = DriveWatcher::restore(
            &path,
            WatchPolicy { confirmations: 1 },
            TrayPolicy { auto_eject: true },
            IngestPolicy::new("/other", true, 5).unwrap(),
        )
        .unwrap();
        assert_eq!(restored.sequence(), 1);
        assert_eq!(restored.ledger().len(), 1);
        assert!(restored.ledger().contains("id-one"));
        assert_eq!(restored.queue().len(), 1);
        assert_eq!(restored.queue().get(1).unwrap().state, IngestState::Running);
        assert_eq!(restored.queue().get(1).unwrap().attempts, 0);
        // The caller's rules, not the file's, govern the restored watcher.
        assert_eq!(restored.tray_policy(), &TrayPolicy { auto_eject: true });
        assert_eq!(
            restored.ingest_policy().destination,
            PathBuf::from("/other")
        );
        // The restored ledger suppresses the disc again.
        let mut reloaded = restored;
        let events = reloaded.observe(&[disc("drive-a", "/mnt/one", "DISC_ONE", Some("id-one"))]);
        assert_eq!(events.len(), 1);
        assert!(matches!(events[0], WatcherEvent::DiscSuppressed { .. }));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_missing_checkpoint_restores_a_fresh_watcher() {
        let dir = scratch("missing");
        let path = dir.join(CHECKPOINT_FILE);
        let w = DriveWatcher::restore(
            &path,
            WatchPolicy::default(),
            TrayPolicy::default(),
            IngestPolicy::new("/ingest", true, 3).unwrap(),
        )
        .unwrap();
        assert_eq!(w.sequence(), 0);
        assert!(w.ledger().is_empty());
        assert!(w.queue().is_empty());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_corrupt_checkpoint_is_moved_aside_and_the_watch_starts_fresh() {
        let dir = scratch("corrupt");
        let path = dir.join(CHECKPOINT_FILE);
        fs::write(&path, "not json").unwrap();
        let err = DriveWatcher::restore(
            &path,
            WatchPolicy::default(),
            TrayPolicy::default(),
            IngestPolicy::new("/ingest", true, 3).unwrap(),
        )
        .unwrap_err();
        assert!(err.contains("not valid state"), "unexpected error: {err}");
        assert!(!path.exists());
        let moved: Vec<String> = fs::read_dir(&dir)
            .unwrap()
            .flatten()
            .map(|e| e.file_name().to_string_lossy().into_owned())
            .collect();
        assert_eq!(moved.len(), 1);
        assert!(moved[0].starts_with("drive-watcher.json.corrupt"));
        let w = DriveWatcher::restore(
            &path,
            WatchPolicy::default(),
            TrayPolicy::default(),
            IngestPolicy::new("/ingest", true, 3).unwrap(),
        )
        .unwrap();
        assert_eq!(w.sequence(), 0);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn an_event_summary_names_the_drive_and_the_job() {
        let event = WatcherEvent::DiscInserted {
            drive: "drive-a".into(),
            facts: facts("/mnt/one", "DISC_ONE", Some("id-one")),
            job: Some(7),
        };
        let line = event.summary();
        assert!(line.contains("drive-a"));
        assert!(line.contains("DISC_ONE"));
        assert!(line.contains("7"));
        let removed = WatcherEvent::DiscRemoved {
            drive: "drive-a".into(),
        };
        assert!(removed.summary().contains("drive-a"));
        let suppressed = WatcherEvent::DiscSuppressed {
            drive: "drive-a".into(),
            key: "id-one".into(),
            first_seen: 3,
        };
        assert!(suppressed.summary().contains("drive-a"));
    }
}
