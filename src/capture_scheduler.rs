//! Scheduled stream capture, and the recording that starts by itself.
//!
//! A capture the operator has to be there for is a capture that does not
//! happen. This module puts a clock in front of the unified capture engine:
//! a schedule says when a recording starts, how long it runs, where it is
//! written and whether it is cut into tracks, episodes or chapters, and the
//! engine does the rest.
//!
//! Three kinds of schedule are held:
//!
//! - **At** — one recording, at a minute of the day.
//! - **Every** — one recording that comes back, every so many minutes, from
//!   a minute of the day.
//! - **On start** — one recording that begins when the thing being recorded
//!   begins: when the capture engine sees content, when a window with a
//!   given title comes forward, or when a program with a given name comes
//!   forward. This is the "record when it starts" of the product.
//!
//! The schedules are kept in the application data folder, so they survive a
//! restart of the program, and the recorder is one resource: two schedules
//! that would want it at the same time are refused when the second one is
//! added, and a schedule that comes due while a recording is already
//! running is skipped and reported rather than fought over.
//!
//! The recording a schedule starts is cut into tracks, episodes or chapters
//! while it runs, by the rules `capture_splitter` works to. The boundaries are
//! measured from the picture and the audio the capture engine already
//! measures: a run of quiet, a change in the picture, or a new title for
//! the programme. The files the cut produces are named after the template
//! the operator chose and carry the title of the part they are.

use crate::disc::R;
use crate::screen_capture::analysis::{analyze_frame, VisualKind};
use crate::screen_capture::engine::{CaptureSummary, EngineMode};
use crate::screen_capture::frame::Frame;
use crate::screen_capture::studio::recorder::{
    DisplaySource, LiveCaptureControl, SplitMetricsQueueLimit,
};
use crate::screen_capture::studio::sources::FrameSource;
use disc_library::capture_splitter::{
    self, LiveSplitter, SplitRules, SplitTick, SplitUnit,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::fs::OpenOptions;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

/// The name of the operation the schedules are managed through.
pub const OPERATION: &str = disc_library::settings_registry::CAPTURE_SCHEDULER_OPERATION;

/// The actions the operation takes.
pub const ACTIONS: [&str; 13] = [
    "list",
    "add",
    "update",
    "remove",
    "enable",
    "disable",
    "arm",
    "disarm",
    "status",
    "start",
    "stop",
    "rules",
    "due",
];

/// The file the schedules are kept in, inside the application data folder.
pub const STORE_FILE: &str = "capture-schedules.json";

/// The file durable scheduler armed/runner state and last results are kept in,
/// inside the application data folder.
pub const STATE_FILE: &str = "capture-scheduler-state.json";

/// The minutes in a day.
const MINUTES_PER_DAY: u32 = 24 * 60;

/// The minutes in a 7-day week (used for cross-midnight and weekly wraparound
/// overlap checks).
const MINUTES_PER_WEEK: u32 = 7 * MINUTES_PER_DAY;

/// Bitmask covering all seven days of the week (`0..7`).
const ALL_WEEKDAYS_MASK: u8 = 0b0111_1111;

/// Runtime-configurable scheduler timing and lease parameters loaded from the
/// settings registry with no artificial upper caps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SchedulerTiming {
    /// How often the armed scheduler looks at the clock, in milliseconds.
    pub tick_interval_ms: u64,
    /// How often the automatic split drains the capture metrics queue, in milliseconds.
    pub split_poll_interval_ms: u64,
    /// How many split poll cycles between re-checking runtime settings.
    pub settings_refresh_polls: u32,
    /// How long a signal schedule waits before it can fire again, in seconds.
    pub signal_cooldown_seconds: u64,
    /// Bounded expiring lease TTL for schedule writes and active runner ownership, in milliseconds.
    pub lease_ttl_ms: u64,
    /// Optional maximum scheduled recording duration in minutes (`0` = uncapped; lifted in YOLO mode).
    pub max_duration_minutes: u64,
}

impl Default for SchedulerTiming {
    fn default() -> Self {
        Self {
            tick_interval_ms: disc_library::settings_registry::DEFAULT_TICK_INTERVAL_MS,
            split_poll_interval_ms: disc_library::settings_registry::DEFAULT_SPLIT_POLL_INTERVAL_MS,
            settings_refresh_polls: disc_library::settings_registry::DEFAULT_SETTINGS_REFRESH_POLLS,
            signal_cooldown_seconds:
                disc_library::settings_registry::DEFAULT_SIGNAL_COOLDOWN_SECONDS,
            lease_ttl_ms: disc_library::settings_registry::DEFAULT_LEASE_TTL_MS,
            max_duration_minutes: disc_library::settings_registry::DEFAULT_MAX_DURATION_MINUTES,
        }
    }
}

impl SchedulerTiming {
    /// Read scheduler timing parameters from the settings registry.
    pub fn from_registry(registry: &disc_library::settings_registry::SettingsRegistry) -> Self {
        let mut timing = Self::default();
        if let Ok(value) = registry.get_int(disc_library::settings_registry::TICK_INTERVAL_MS_KEY) {
            if let Ok(ms) = u64::try_from(value) {
                if ms >= 1 {
                    timing.tick_interval_ms = ms;
                }
            }
        }
        if let Ok(value) =
            registry.get_int(disc_library::settings_registry::SPLIT_POLL_INTERVAL_MS_KEY)
        {
            if let Ok(ms) = u64::try_from(value) {
                if ms >= 1 {
                    timing.split_poll_interval_ms = ms;
                }
            }
        }
        if let Ok(value) =
            registry.get_int(disc_library::settings_registry::SETTINGS_REFRESH_POLLS_KEY)
        {
            if let Ok(polls) = u32::try_from(value) {
                if polls >= 1 {
                    timing.settings_refresh_polls = polls;
                }
            }
        }
        if let Ok(value) =
            registry.get_int(disc_library::settings_registry::SIGNAL_COOLDOWN_SECONDS_KEY)
        {
            if let Ok(secs) = u64::try_from(value) {
                timing.signal_cooldown_seconds = secs;
            }
        }
        if let Ok(value) = registry.get_int(disc_library::settings_registry::LEASE_TTL_MS_KEY) {
            if let Ok(ms) = u64::try_from(value) {
                if ms >= 1 {
                    timing.lease_ttl_ms = ms;
                }
            }
        }
        if let Ok(value) =
            registry.get_int(disc_library::settings_registry::MAX_DURATION_MINUTES_KEY)
        {
            if let Ok(minutes) = u64::try_from(value) {
                timing.max_duration_minutes = minutes;
            }
        }
        timing
    }

    /// Read the active timing parameters from the current runtime settings.
    pub fn current() -> Self {
        crate::engine_cli::runtime_settings()
            .map(|registry| Self::from_registry(&registry))
            .unwrap_or_default()
    }

    /// Serialize timing parameters for reports.
    pub fn to_value(self) -> Value {
        json!({
            "tick_interval_ms": self.tick_interval_ms,
            "split_poll_interval_ms": self.split_poll_interval_ms,
            "settings_refresh_polls": self.settings_refresh_polls,
            "signal_cooldown_seconds": self.signal_cooldown_seconds,
            "lease_ttl_ms": self.lease_ttl_ms,
            "max_duration_minutes": self.max_duration_minutes,
        })
    }
}

/// What the product says when a schedule asks for a cut the recording
/// cannot deliver: the plain recording carries no sound and is not measured
/// while it runs, so there is nothing to cut it on.
const SPLIT_NEEDS_A_MEASURED_RECORDING: &str = "The automatic recording carries no sound and is not measured while it runs, so it cannot be cut into parts; use the studio recording or turn the split off";

/// The settings the scheduler and automatic split read.
const SPLIT_SETTINGS: [&str; 19] = [
    disc_library::settings_registry::AUTO_SPLIT_KEY,
    disc_library::settings_registry::SPLIT_UNIT_KEY,
    disc_library::settings_registry::SILENCE_DB_KEY,
    disc_library::settings_registry::MIN_SILENCE_MS_KEY,
    disc_library::settings_registry::SCENE_RATIO_KEY,
    disc_library::settings_registry::MIN_SEGMENT_MS_KEY,
    disc_library::settings_registry::PRE_ROLL_MS_KEY,
    disc_library::settings_registry::POST_ROLL_MS_KEY,
    disc_library::settings_registry::NAMING_TEMPLATE_KEY,
    disc_library::settings_registry::EPISODE_TITLE_KEY,
    disc_library::settings_registry::SPLIT_METRICS_QUEUE_CAPACITY_KEY,
    disc_library::settings_registry::SCENE_CONFIRM_FRAMES_KEY,
    disc_library::settings_registry::MOTION_AVERAGE_WEIGHT_KEY,
    disc_library::settings_registry::TICK_INTERVAL_MS_KEY,
    disc_library::settings_registry::SPLIT_POLL_INTERVAL_MS_KEY,
    disc_library::settings_registry::SETTINGS_REFRESH_POLLS_KEY,
    disc_library::settings_registry::SIGNAL_COOLDOWN_SECONDS_KEY,
    disc_library::settings_registry::LEASE_TTL_MS_KEY,
    disc_library::settings_registry::MAX_DURATION_MINUTES_KEY,
];

/// What makes a recording start by itself.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StartSignal {
    /// The recording starts when the capture engine sees content.
    Content,
    /// The recording starts when a window with this title comes forward.
    WindowTitle { contains: String },
    /// The recording starts when a program with this name comes forward.
    Process { contains: String },
}

impl StartSignal {
    /// Read a signal from a request.
    pub fn from_value(value: &Value) -> R<Self> {
        let kind = value
            .get("kind")
            .and_then(Value::as_str)
            .ok_or_else(|| "The start signal needs a kind".to_owned())?;
        match kind {
            "content" => Ok(StartSignal::Content),
            "window_title" => Ok(StartSignal::WindowTitle {
                contains: needle(value, "window title")?,
            }),
            "process" => Ok(StartSignal::Process {
                contains: needle(value, "program name")?,
            }),
            other => Err(format!("Unknown start signal {other}")),
        }
    }
}

/// Read the text a signal watches for.
fn needle(value: &Value, what: &str) -> R<String> {
    let text = value
        .get("contains")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("The start signal needs the {what} it watches for"))?
        .trim()
        .to_owned();
    if text.is_empty() {
        return Err(format!("The start signal needs the {what} it watches for"));
    }
    Ok(text)
}

/// When a scheduled recording starts.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ScheduleTrigger {
    /// Once, at a minute of the day.
    At { minute: u32 },
    /// Again and again, every so many minutes, from a minute of the day.
    Every {
        every_minutes: u32,
        from_minute: u32,
    },
    /// When the thing being recorded begins.
    OnStart { signal: StartSignal },
}

impl ScheduleTrigger {
    /// The minutes of the day the trigger fires at.
    pub fn fire_minutes(&self) -> Vec<u32> {
        match self {
            ScheduleTrigger::At { minute } => vec![*minute],
            ScheduleTrigger::Every {
                every_minutes,
                from_minute,
            } => {
                let step = (*every_minutes).max(1);
                let mut minutes = Vec::new();
                let mut minute = *from_minute;
                while minute < MINUTES_PER_DAY {
                    minutes.push(minute);
                    minute += step;
                }
                minutes
            }
            // A signal schedule fires when the signal comes, not at a minute.
            ScheduleTrigger::OnStart { .. } => Vec::new(),
        }
    }

    /// Read a trigger from a request.
    pub fn from_value(value: &Value) -> R<Self> {
        let kind = value
            .get("kind")
            .and_then(Value::as_str)
            .ok_or_else(|| "The schedule needs a trigger kind".to_owned())?;
        match kind {
            "at" => {
                let minute = minute_of_day(value, "minute")?;
                Ok(ScheduleTrigger::At { minute })
            }
            "every" => {
                let every_minutes = value
                    .get("every_minutes")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "The repeating schedule needs every_minutes".to_owned())?;
                if every_minutes == 0 || every_minutes > MINUTES_PER_DAY as u64 {
                    return Err(format!(
                        "The repeating schedule needs every_minutes between 1 and {MINUTES_PER_DAY}"
                    ));
                }
                let from_minute = minute_of_day(value, "from_minute")?;
                Ok(ScheduleTrigger::Every {
                    every_minutes: every_minutes as u32,
                    from_minute,
                })
            }
            "on_start" => {
                let signal = value
                    .get("signal")
                    .ok_or_else(|| "The schedule that starts by itself needs a signal".to_owned())?;
                Ok(ScheduleTrigger::OnStart {
                    signal: StartSignal::from_value(signal)?,
                })
            }
            other => Err(format!("Unknown schedule trigger {other}")),
        }
    }
}

/// Read a minute of the day from a request.
fn minute_of_day(value: &Value, field: &str) -> R<u32> {
    let minute = value
        .get(field)
        .and_then(Value::as_u64)
        .ok_or_else(|| format!("The schedule needs {field}"))?;
    if minute >= MINUTES_PER_DAY as u64 {
        return Err(format!(
            "The schedule needs {field} between 0 and {}",
            MINUTES_PER_DAY - 1
        ));
    }
    Ok(minute as u32)
}

/// One scheduled recording.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct CaptureSchedule {
    /// The name the schedule is known by.
    pub id: String,
    /// The name the operator gave it.
    pub name: String,
    /// Whether the schedule takes part.
    pub enabled: bool,
    /// When the recording starts.
    pub trigger: ScheduleTrigger,
    /// How long the recording runs, in minutes. A signal schedule may leave
    /// this out, and then runs until the engine stops it.
    #[serde(default)]
    pub duration_minutes: Option<u32>,
    /// Where the recording is written.
    #[serde(default)]
    pub folder: PathBuf,
    /// The capture engine mode the recording runs in.
    #[serde(default = "default_mode")]
    pub mode: String,
    /// Whether the recording is cut into tracks, episodes or chapters.
    #[serde(default)]
    pub split: bool,
    /// Optional programme or episode title carried by this schedule for
    /// episode-mode boundary detection and part naming.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub episode_title: Option<String>,
    /// Optional per-schedule live split metrics queue capacity (`Some(0)` =
    /// uncapped, `None` = inherit `capture_scheduler.split_metrics_queue_capacity`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_metrics_queue_capacity: Option<usize>,
    /// Lift live split metrics queue caps for this schedule per R16 YOLO mode.
    #[serde(default)]
    pub yolo: bool,
}

/// The capture engine mode a schedule runs in when the operator names none.
fn default_mode() -> String {
    "studio".to_owned()
}

impl CaptureSchedule {
    /// The capture engine mode the named mode runs in.
    pub fn engine_mode_for(mode: &str) -> EngineMode {
        match mode {
            "automatic" | "basic" | "standard" => EngineMode::Standard,
            _ => EngineMode::Studio,
        }
    }

    /// The capture engine mode the schedule runs in.
    pub fn engine_mode(&self) -> EngineMode {
        Self::engine_mode_for(&self.mode)
    }

    /// Whether the recording is measured while it runs, which is what the
    /// automatic split needs to find the cuts.
    pub fn can_split(&self) -> bool {
        self.engine_mode() == EngineMode::Studio
    }

    /// The schedule as the reports show it.
    pub fn to_value(&self) -> Value {
        json!({
            "id": self.id,
            "name": self.name,
            "enabled": self.enabled,
            "trigger": serde_json::to_value(&self.trigger).unwrap_or(Value::Null),
            "duration_minutes": self.duration_minutes,
            "folder": self.folder.to_string_lossy(),
            "mode": self.mode,
            "split": self.split,
            "episode_title": self.episode_title,
            "split_metrics_queue_capacity": self.split_metrics_queue_capacity,
            "yolo": self.yolo,
        })
    }
}

/// Current wall-clock time in milliseconds since `UNIX_EPOCH`.
fn now_epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Monotonic lease token counter so concurrent threads inside the same process
/// never collide on lease ownership tokens or temp filenames.
static NEXT_LEASE_TOKEN: AtomicU64 = AtomicU64::new(1);

/// On-disk record for a bounded, expiring writer lease.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
struct WriterLeaseRecord {
    pid: u32,
    token: u64,
    acquired_epoch_ms: u64,
    expires_epoch_ms: u64,
}

/// Bounded, expiring file-based writer lease preventing overlapping concurrent
/// read-modify-write clobbering across CLI, `--serve`, and GUI processes.
#[derive(Debug)]
struct StoreWriterLease {
    path: PathBuf,
    token: u64,
}

impl StoreWriterLease {
    fn lease_path_for(target: &Path) -> PathBuf {
        let stem = target
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("capture-schedules");
        let parent = target.parent().unwrap_or_else(|| Path::new("."));
        parent.join(format!("{stem}.lease.json"))
    }

    fn reject_symlink(path: &Path) -> R<()> {
        if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
            return Err(format!("{} must not be a symbolic link", path.display()));
        }
        Ok(())
    }

    fn acquire(target: &Path, ttl_ms: u64) -> R<Self> {
        Self::reject_symlink(target)?;
        if let Some(folder) = target.parent() {
            if !folder.as_os_str().is_empty() {
                std::fs::create_dir_all(folder)
                    .map_err(|e| format!("Could not create {}: {e}", folder.display()))?;
            }
        }
        let lease_path = Self::lease_path_for(target);
        Self::reject_symlink(&lease_path)?;
        let ttl_ms = ttl_ms.max(1);
        let wait_budget_ms = ttl_ms.min(2_000);
        let deadline = std::time::Instant::now() + Duration::from_millis(wait_budget_ms);
        let token = NEXT_LEASE_TOKEN.fetch_add(1, Ordering::Relaxed);
        let pid = std::process::id();

        loop {
            let now_ms = now_epoch_ms();
            let record = WriterLeaseRecord {
                pid,
                token,
                acquired_epoch_ms: now_ms,
                expires_epoch_ms: now_ms.saturating_add(ttl_ms),
            };
            match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lease_path)
            {
                Ok(mut file) => {
                    let body = serde_json::to_vec(&record)
                        .map_err(|e| format!("Could not serialize writer lease: {e}"))?;
                    if let Err(err) = file.write_all(&body).and_then(|()| file.sync_all()) {
                        let _ = std::fs::remove_file(&lease_path);
                        return Err(format!(
                            "Could not write writer lease {}: {err}",
                            lease_path.display()
                        ));
                    }
                    return Ok(Self {
                        path: lease_path,
                        token,
                    });
                }
                Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                    Self::reject_symlink(&lease_path)?;
                    let existing = std::fs::read_to_string(&lease_path)
                        .ok()
                        .and_then(|text| serde_json::from_str::<WriterLeaseRecord>(&text).ok());
                    let now_check = now_epoch_ms();
                    let expired_or_invalid = match &existing {
                        None => true,
                        Some(rec) => now_check >= rec.expires_epoch_ms,
                    };
                    if expired_or_invalid {
                        let _ = std::fs::remove_file(&lease_path);
                        continue;
                    }
                    if std::time::Instant::now() >= deadline {
                        let holder = existing.expect("checked Some above");
                        return Err(format!(
                            "The writer lease for {} is currently held by process {} until {} ms",
                            target.display(),
                            holder.pid,
                            holder.expires_epoch_ms
                        ));
                    }
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(err) => {
                    return Err(format!(
                        "Could not acquire writer lease {}: {err}",
                        lease_path.display()
                    ));
                }
            }
        }
    }
}

impl Drop for StoreWriterLease {
    fn drop(&mut self) {
        let owned = std::fs::read_to_string(&self.path)
            .ok()
            .and_then(|text| serde_json::from_str::<WriterLeaseRecord>(&text).ok())
            .is_some_and(|rec| rec.pid == std::process::id() && rec.token == self.token);
        if owned {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Atomically write JSON text to `path` via a unique sibling temp file so
/// concurrent writers never collide on temp paths and a crash mid-write leaves
/// the previous file intact.
fn write_json_atomic(path: &Path, text: &str) -> R<()> {
    StoreWriterLease::reject_symlink(path)?;
    if let Some(folder) = path.parent() {
        if !folder.as_os_str().is_empty() {
            std::fs::create_dir_all(folder)
                .map_err(|e| format!("Could not create {}: {e}", folder.display()))?;
        }
    }
    let stem = path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("capture-schedules");
    let unique = NEXT_LEASE_TOKEN.fetch_add(1, Ordering::Relaxed);
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    let temporary = parent.join(format!(
        ".{stem}.{}.{unique}.json.tmp",
        std::process::id()
    ));
    StoreWriterLease::reject_symlink(&temporary)?;
    let write_res = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .and_then(|mut file| {
            file.write_all(text.as_bytes())?;
            file.sync_all()
        });
    if let Err(err) = write_res {
        let _ = std::fs::remove_file(&temporary);
        return Err(format!("Could not write {}: {err}", temporary.display()));
    }
    if let Err(err) = std::fs::rename(&temporary, path) {
        let _ = std::fs::remove_file(&temporary);
        return Err(format!("Could not write {}: {err}", path.display()));
    }
    Ok(())
}

/// The schedules that are held.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct ScheduleStore {
    /// The schedules.
    #[serde(default)]
    pub schedules: Vec<CaptureSchedule>,
}

impl ScheduleStore {
    /// Where the schedules are kept.
    pub fn default_path() -> PathBuf {
        crate::queue::home().join(STORE_FILE)
    }

    /// Read the schedules held in the given file, returning an explicit error
    /// if an existing file cannot be read or contains malformed JSON instead
    /// of silently succeeding with an empty list.
    pub fn try_load_from(path: &Path) -> R<Self> {
        StoreWriterLease::reject_symlink(path)?;
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| {
                format!(
                    "Could not parse schedule store {}: {e}",
                    path.display()
                )
            }),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(format!(
                "Could not read schedule store {}: {err}",
                path.display()
            )),
        }
    }

    /// Read the schedules the program holds, surfacing malformed-store errors.
    pub fn try_load() -> R<Self> {
        Self::try_load_from(&Self::default_path())
    }

    /// Write the schedules to the given file without acquiring a lease
    /// (callers must hold [`StoreWriterLease`] on `path`).
    fn save_to_unlocked(&self, path: &Path) -> R<()> {
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Could not write the schedules: {e}"))?;
        write_json_atomic(path, &text)
    }

    /// Write the schedules to the given file under a bounded, expiring writer
    /// lease and atomic sibling temp file so concurrent writers never race and
    /// a crash mid-write leaves the old file whole.
    #[allow(dead_code)]
    pub fn save_to(&self, path: &Path) -> R<()> {
        let ttl_ms = SchedulerTiming::current().lease_ttl_ms;
        let _lease = StoreWriterLease::acquire(path, ttl_ms)?;
        self.save_to_unlocked(path)
    }

    /// Write the schedules the program holds.
    #[allow(dead_code)]
    pub fn save(&self) -> R<()> {
        self.save_to(&Self::default_path())
    }

    /// Execute a read-modify-write mutation on `path` while holding its
    /// bounded, expiring writer lease for the entire cycle.
    pub fn mutate_with_lease<T, F>(path: &Path, lease_ttl_ms: u64, mutator: F) -> R<T>
    where
        F: FnOnce(&mut Self) -> R<T>,
    {
        let _lease = StoreWriterLease::acquire(path, lease_ttl_ms)?;
        let mut store = Self::try_load_from(path)?;
        let result = mutator(&mut store)?;
        store.save_to_unlocked(path)?;
        Ok(result)
    }

    /// The schedule with the given name.
    pub fn find(&self, id: &str) -> Option<&CaptureSchedule> {
        self.schedules.iter().find(|s| s.id == id)
    }

    /// The schedules that fire at the given minute of the day.
    pub fn due_at(&self, minute: u32) -> Vec<&CaptureSchedule> {
        self.schedules
            .iter()
            .filter(|s| s.enabled && s.trigger.fire_minutes().contains(&minute))
            .collect()
    }

    /// The name a new schedule is given, one that is not taken yet.
    pub fn fresh_id(&self, name: &str) -> String {
        let stem: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() {
                    c.to_ascii_lowercase()
                } else {
                    '-'
                }
            })
            .collect();
        let stem = stem.trim_matches('-').to_owned();
        let stem = if stem.is_empty() {
            "schedule".to_owned()
        } else {
            stem
        };
        let mut candidate = stem.clone();
        let mut count = 2;
        while self.find(&candidate).is_some() {
            candidate = format!("{stem}-{count}");
            count += 1;
        }
        candidate
    }
}

/// A schedule that would want the recorder at the same time as another one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Conflict {
    /// The name of the schedule that clashes.
    pub id: String,
    /// The name the operator gave it.
    pub name: String,
    /// Why the two clash.
    pub reason: String,
}

/// The schedules that would fight over the recorder.
///
/// Two timed schedules clash when the windows they record in overlap. A
/// schedule that starts by itself clashes with another one that watches the
/// same thing, because both would reach for the recorder at the same moment.
/// A timed schedule and a schedule that starts by itself are left alone: the
/// first records a known window and the second only records while the thing
/// it watches is there.
pub fn find_conflict(store: &ScheduleStore, candidate: &CaptureSchedule) -> Option<Conflict> {
    store
        .schedules
        .iter()
        .filter(|s| s.enabled && s.id != candidate.id)
        .find_map(|other| {
            clash(&other.trigger, &candidate.trigger, other, candidate).map(|reason| Conflict {
                id: other.id.clone(),
                name: other.name.clone(),
                reason,
            })
        })
}

/// Whether two triggers want the recorder at the same time.
fn clash(
    first: &ScheduleTrigger,
    second: &ScheduleTrigger,
    first_schedule: &CaptureSchedule,
    second_schedule: &CaptureSchedule,
) -> Option<String> {
    clash_with_days(
        first,
        second,
        first_schedule,
        ALL_WEEKDAYS_MASK,
        second_schedule,
        ALL_WEEKDAYS_MASK,
    )
}

/// Whether two triggers want the recorder at the same time across a 7-day
/// weekly cycle, accounting for cross-midnight spillovers and Saturday-to-Sunday
/// weekly wraparound without clamping interval ends to minute 1440.
fn clash_with_days(
    first: &ScheduleTrigger,
    second: &ScheduleTrigger,
    first_schedule: &CaptureSchedule,
    first_days: u8,
    second_schedule: &CaptureSchedule,
    second_days: u8,
) -> Option<String> {
    match (first, second) {
        (
            ScheduleTrigger::OnStart { signal: a },
            ScheduleTrigger::OnStart { signal: b },
        ) => {
            if a == b {
                return Some(format!(
                    "Both start when {} comes, so they want the recorder at the same time",
                    signal_text(a)
                ));
            }
            None
        }
        (
            ScheduleTrigger::At { .. } | ScheduleTrigger::Every { .. },
            ScheduleTrigger::At { .. } | ScheduleTrigger::Every { .. },
        ) => {
            let a = weekly_windows(first_schedule, first_days);
            let b = weekly_windows(second_schedule, second_days);
            let (ov_start, ov_end) = first_interval_overlap(a, b)?;
            let start_mod = ov_start % MINUTES_PER_DAY;
            let span = ov_end.saturating_sub(ov_start);
            if start_mod + span <= MINUTES_PER_DAY {
                Some(format!(
                    "Both record between minute {} and minute {}",
                    start_mod,
                    start_mod + span
                ))
            } else {
                Some(format!(
                    "Both record across midnight from minute {} to minute {}",
                    start_mod,
                    (start_mod + span) % MINUTES_PER_DAY
                ))
            }
        }
        _ => None,
    }
}

/// Expand `[start, start + length)` on a circular cycle `[0, cycle)` into one
/// or two half-open non-wrapping intervals.
fn expand_cyclic_interval(start: u32, length: u32, cycle: u32) -> Vec<(u32, u32)> {
    if cycle == 0 || length == 0 {
        return Vec::new();
    }
    if length >= cycle {
        return vec![(0, cycle)];
    }
    let start = start % cycle;
    let end = start.saturating_add(length);
    if end <= cycle {
        vec![(start, end)]
    } else {
        vec![(start, cycle), (0, end - cycle)]
    }
}

/// The windows of the 7-day weekly cycle a timed schedule occupies.
///
/// Recordings that cross midnight spill cleanly into the following day, and
/// recordings starting late on day 6 wrap into day 0 of the next week.
fn weekly_windows(schedule: &CaptureSchedule, days_mask: u8) -> Vec<(u32, u32)> {
    let length = schedule.duration_minutes.unwrap_or(60).max(1);
    let fire_minutes = schedule.trigger.fire_minutes();
    let mut windows = Vec::new();
    for day in 0..7u32 {
        if (days_mask & (1u8 << day)) == 0 {
            continue;
        }
        let day_offset = day * MINUTES_PER_DAY;
        for &minute in &fire_minutes {
            let start = day_offset + (minute % MINUTES_PER_DAY);
            windows.extend(expand_cyclic_interval(start, length, MINUTES_PER_WEEK));
        }
    }
    windows
}

/// Merge overlapping or adjacent half-open intervals into sorted disjoint runs.
fn merge_intervals(mut intervals: Vec<(u32, u32)>) -> Vec<(u32, u32)> {
    intervals.retain(|(start, end)| start < end);
    intervals.sort_unstable();
    let mut merged: Vec<(u32, u32)> = Vec::with_capacity(intervals.len());
    for (start, end) in intervals {
        if let Some(last) = merged.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        merged.push((start, end));
    }
    merged
}

/// Find the earliest overlap between two interval sets using a sorted two-pointer sweep.
fn first_interval_overlap(a: Vec<(u32, u32)>, b: Vec<(u32, u32)>) -> Option<(u32, u32)> {
    let a = merge_intervals(a);
    let b = merge_intervals(b);
    let (mut i, mut j) = (0usize, 0usize);
    while i < a.len() && j < b.len() {
        let (a_start, a_end) = a[i];
        let (b_start, b_end) = b[j];
        if a_start < b_end && b_start < a_end {
            return Some((a_start.max(b_start), a_end.min(b_end)));
        }
        if a_end <= b_end {
            i += 1;
        } else {
            j += 1;
        }
    }
    None
}

/// The text a signal is described by.
fn signal_text(signal: &StartSignal) -> String {
    match signal {
        StartSignal::Content => "content appears".to_owned(),
        StartSignal::WindowTitle { contains } => {
            format!("a window titled {contains} comes forward")
        }
        StartSignal::Process { contains } => format!("{contains} comes forward"),
    }
}

/// Monotonically increasing capture instance identifier so concurrent
/// stop/tick/disarm paths never confuse two captures for the same schedule.
static NEXT_CAPTURE_INSTANCE_ID: AtomicU64 = AtomicU64::new(1);

/// Shared join synchronization for a capture worker thread.
///
/// Multiple threads (for example `run_scheduler` on duration expiry and a
/// concurrent `disarm` or `stop` request) may wait on the same worker safely:
/// the first caller takes and joins the `JoinHandle`, and any other caller
/// waits on the condvar until the worker has fully exited and finalized its
/// state, parts, and boundaries.
struct WorkerSlot {
    handle: Mutex<Option<JoinHandle<()>>>,
    done: Mutex<bool>,
    wake: Condvar,
}

impl WorkerSlot {
    #[cfg(test)]
    fn empty() -> Self {
        Self {
            handle: Mutex::new(None),
            done: Mutex::new(true),
            wake: Condvar::new(),
        }
    }

    fn from_handle(handle: JoinHandle<()>) -> Self {
        Self {
            handle: Mutex::new(Some(handle)),
            done: Mutex::new(false),
            wake: Condvar::new(),
        }
    }

    fn join(&self, state: &Arc<Mutex<CaptureState>>) {
        let handle = self.handle.lock().ok().and_then(|mut held| held.take());
        if let Some(handle) = handle {
            if handle.join().is_err() {
                if let Ok(mut held) = state.lock() {
                    if !matches!(*held, CaptureState::Finished | CaptureState::Failed(_)) {
                        *held = CaptureState::Failed(
                            "The capture worker exited unexpectedly".to_owned(),
                        );
                    }
                }
            }
            if let Ok(mut done) = self.done.lock() {
                *done = true;
                self.wake.notify_all();
            }
        } else if let Ok(mut done) = self.done.lock() {
            while !*done {
                done = match self.wake.wait(done) {
                    Ok(guard) => guard,
                    Err(poisoned) => poisoned.into_inner(),
                };
            }
        }
    }
}

/// Durable resumable state of the stream capture scheduler persisted inside
/// the application data folder so armed intent, cadence, expiring runner
/// ownership, per-minute deduplication, and finalized capture results survive
/// process restarts and are truthfully reported across CLI and served runs.
#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq)]
pub struct PersistedSchedulerState {
    /// Whether the operator armed the scheduler to run continuously.
    #[serde(default)]
    pub armed: bool,
    /// Configured or active clock cadence in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tick_interval_ms: Option<u64>,
    /// PID of the process currently holding the active clock runner lease.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_pid: Option<u32>,
    /// Epoch timestamp (milliseconds) when the active clock runner lease expires.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease_expires_epoch_ms: Option<u64>,
    /// Per-schedule last fired minute (`epoch_secs / 60`) for restart-safe dedup.
    #[serde(default)]
    pub fired: BTreeMap<String, u64>,
    /// Output files written by the most recent finished capture.
    #[serde(default)]
    pub last_parts: Vec<PathBuf>,
    /// Split boundaries observed during the most recent finished capture.
    #[serde(default)]
    pub last_boundaries: Vec<capture_splitter::Boundary>,
    /// Scoped failure from the most recent finished capture or scheduled start.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub last_error: Option<String>,
}

impl PersistedSchedulerState {
    /// Where durable scheduler state is kept.
    pub fn default_path() -> PathBuf {
        crate::queue::home().join(STATE_FILE)
    }

    /// Read durable scheduler state from `path`, failing truthfully on
    /// malformed JSON rather than silently discarding corruption.
    pub fn try_load_from(path: &Path) -> R<Self> {
        StoreWriterLease::reject_symlink(path)?;
        match std::fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| {
                format!(
                    "Could not parse scheduler state {}: {e}",
                    path.display()
                )
            }),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(err) => Err(format!(
                "Could not read scheduler state {}: {err}",
                path.display()
            )),
        }
    }

    /// Read durable scheduler state from the default application data folder.
    pub fn try_load() -> R<Self> {
        Self::try_load_from(&Self::default_path())
    }

    /// Persist durable scheduler state under a bounded expiring writer lease.
    pub fn save_to(&self, path: &Path, lease_ttl_ms: u64) -> R<()> {
        let _lease = StoreWriterLease::acquire(path, lease_ttl_ms)?;
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Could not write scheduler state: {e}"))?;
        write_json_atomic(path, &text)
    }

    /// Whether a live runner lease is currently unexpired at `now_ms`.
    pub fn has_active_runner_lease(&self, now_ms: u64) -> bool {
        self.owner_pid.is_some()
            && self
                .lease_expires_epoch_ms
                .is_some_and(|expires| expires > now_ms)
    }
}

/// Summary of finalized captures collected after their worker threads exited.
#[derive(Clone, Debug, Default)]
struct FinalizedCaptures {
    stopped: usize,
    parts: Vec<PathBuf>,
    boundaries: Vec<capture_splitter::Boundary>,
    errors: Vec<String>,
}

/// Collect finalized parts, boundaries, and errors from captures whose worker
/// threads have already been joined.
fn collect_capture_results(captures: &[RunningCapture]) -> FinalizedCaptures {
    let mut summary = FinalizedCaptures {
        stopped: captures.len(),
        ..FinalizedCaptures::default()
    };
    for capture in captures {
        match capture.state() {
            CaptureState::Failed(reason) => {
                summary.errors.push(reason);
                summary.parts.extend(capture.parts());
                summary.boundaries.extend(capture.boundaries());
            }
            CaptureState::Finished => {
                summary.parts.extend(capture.parts());
                summary.boundaries.extend(capture.boundaries());
            }
            other => {
                summary.errors.push(format!(
                    "Recording {} ended in unexpected state {:?}",
                    capture.name, other
                ));
            }
        }
    }
    summary
}

/// A recording the scheduler is running.
#[derive(Clone)]
pub struct RunningCapture {
    /// Unique identifier for this launched capture instance.
    instance_id: u64,
    /// The schedule the recording belongs to.
    pub schedule_id: String,
    /// The name the operator gave the schedule.
    pub name: String,
    /// Where the recording is written.
    pub folder: PathBuf,
    /// When the recording started, in seconds since the epoch.
    pub started_epoch_secs: u64,
    /// How long the recording runs, in minutes, when it has a length.
    pub duration_minutes: Option<u32>,
    /// The flag that stops the recording.
    pub stop: Arc<AtomicBool>,
    /// How the recording is doing.
    pub state: Arc<Mutex<CaptureState>>,
    /// Shared live capture control holding the recorder's metrics timeline,
    /// split metrics queue policy, and timeline-associated episode title.
    pub control: Arc<Mutex<LiveCaptureControl>>,
    /// Live episode title shared between schedule updates and the capture
    /// worker loop.
    pub episode_title: Arc<Mutex<Option<String>>>,
    /// Live per-schedule split metrics queue override (`(capacity, yolo)`),
    /// shared between schedule updates and the capture worker loop.
    pub split_queue_override: Arc<Mutex<(Option<usize>, bool)>>,
    /// Split boundaries observed on the metrics timeline during this capture.
    pub boundaries: Arc<Mutex<Vec<capture_splitter::Boundary>>>,
    /// Output part paths written once the capture finishes.
    pub parts: Arc<Mutex<Vec<PathBuf>>>,
    /// Worker join synchronization so every stop path waits for finalization.
    worker: Arc<WorkerSlot>,
}

impl std::fmt::Debug for RunningCapture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RunningCapture")
            .field("schedule_id", &self.schedule_id)
            .field("name", &self.name)
            .field("folder", &self.folder)
            .field("started_epoch_secs", &self.started_epoch_secs)
            .field("duration_minutes", &self.duration_minutes)
            .field("state", &self.state())
            .finish()
    }
}

impl RunningCapture {
    /// How the recording is doing, read without holding the lock.
    pub fn state(&self) -> CaptureState {
        self.state
            .lock()
            .map(|held| held.clone())
            .unwrap_or(CaptureState::Failed("The recording lost its state".to_owned()))
    }

    /// Output part files materialized by this recording, if finished.
    pub fn parts(&self) -> Vec<PathBuf> {
        self.parts
            .lock()
            .map(|held| held.clone())
            .unwrap_or_default()
    }

    /// Split boundaries observed on the metrics timeline for this recording.
    pub fn boundaries(&self) -> Vec<capture_splitter::Boundary> {
        self.boundaries
            .lock()
            .map(|held| held.clone())
            .unwrap_or_default()
    }

    /// Wait for the capture worker thread to finish (outside the scheduler mutex).
    fn join_worker(&self) {
        self.worker.join(&self.state);
    }
}

/// How a running recording is doing.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureState {
    /// The recorder is being opened.
    Starting,
    /// The recorder is running.
    Recording,
    /// The recording finished.
    Finished,
    /// The recording failed.
    Failed(String),
}

impl CaptureState {
    /// The state as the reports show it.
    pub fn to_value(&self) -> Value {
        match self {
            CaptureState::Starting => json!("starting"),
            CaptureState::Recording => json!("recording"),
            CaptureState::Finished => json!("finished"),
            CaptureState::Failed(reason) => json!({ "failed": reason }),
        }
    }
}

/// Wakeable stop signal shared between [`Scheduler`] and its clock thread.
///
/// Lock ordering: the inner `Mutex<bool>` is strictly a leaf lock — it is
/// never held while acquiring `scheduler()`, and `run_scheduler` never holds
/// `scheduler()` while waiting on `wake`.
struct StopSignal {
    stopped: AtomicBool,
    lock: Mutex<bool>,
    wake: Condvar,
}

impl StopSignal {
    fn new() -> Self {
        Self {
            stopped: AtomicBool::new(false),
            lock: Mutex::new(false),
            wake: Condvar::new(),
        }
    }

    fn is_stopped(&self) -> bool {
        self.stopped.load(Ordering::Acquire)
    }

    fn signal(&self) {
        self.stopped.store(true, Ordering::Release);
        if let Ok(mut flag) = self.lock.lock() {
            *flag = true;
            self.wake.notify_all();
        }
    }

    fn wait_timeout(&self, duration: Duration) {
        if self.is_stopped() {
            return;
        }
        if let Ok(flag) = self.lock.lock() {
            let _ = self
                .wake
                .wait_timeout_while(flag, duration, |stopped| !*stopped);
        }
    }
}

/// The scheduler that runs in this process.
pub struct Scheduler {
    armed: bool,
    /// Whether this scheduler session persists durable armed/runner state and
    /// results to `capture-scheduler-state.json`.
    persist_state: bool,
    /// Whether in-process runtime results (`last_parts`, `last_boundaries`,
    /// `last_error`) have been recorded in this process.
    has_runtime_results: bool,
    /// Active runtime-configurable timing and lease parameters.
    timing: SchedulerTiming,
    /// Optional explicit tick interval override supplied to `arm`.
    tick_interval_override_ms: Option<u64>,
    stop: Arc<StopSignal>,
    worker: Option<JoinHandle<()>>,
    running: Vec<RunningCapture>,
    /// The absolute minute since `UNIX_EPOCH` (`epoch_secs / 60`) each
    /// schedule last fired in, so a schedule fires once per due occurrence
    /// minute without suppressing subsequent days or weeks.
    fired: BTreeMap<String, u64>,
    /// The second of the epoch each signal schedule last fired in.
    fired_signal: BTreeMap<String, u64>,
    /// Scoped failure from the most recent finished capture or scheduled start, if any.
    last_error: Option<String>,
    /// Output files written by the most recent finished capture.
    last_parts: Vec<PathBuf>,
    /// Split boundaries observed during the most recent finished capture.
    last_boundaries: Vec<capture_splitter::Boundary>,
}

impl Default for Scheduler {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Scheduler {
    fn drop(&mut self) {
        // Signal the worker without blocking on join inside Drop so dropping
        // a Scheduler while a lock is held can never deadlock.
        self.stop.signal();
        for capture in self.running.drain(..) {
            capture.stop.store(true, Ordering::Release);
        }
    }
}

impl Scheduler {
    /// A scheduler that is not armed.
    pub fn new() -> Self {
        Self {
            armed: false,
            persist_state: false,
            has_runtime_results: false,
            timing: SchedulerTiming::default(),
            tick_interval_override_ms: None,
            stop: Arc::new(StopSignal::new()),
            worker: None,
            running: Vec::new(),
            fired: BTreeMap::new(),
            fired_signal: BTreeMap::new(),
            last_error: None,
            last_parts: Vec::new(),
            last_boundaries: Vec::new(),
        }
    }

    /// Whether the scheduler is armed.
    pub fn armed(&self) -> bool {
        self.armed
    }

    /// The recordings the scheduler is running.
    pub fn running(&self) -> &[RunningCapture] {
        &self.running
    }

    /// Effective clock tick interval in milliseconds.
    pub fn effective_tick_interval_ms(&self) -> u64 {
        self.tick_interval_override_ms
            .unwrap_or(self.timing.tick_interval_ms)
            .max(1)
    }

    /// Build a durable state snapshot reflecting current in-process state.
    fn snapshot_state(&self, durable_armed: bool, active_runner: bool) -> PersistedSchedulerState {
        let now_ms = now_epoch_ms();
        let ttl_ms = self.timing.lease_ttl_ms.max(1);
        PersistedSchedulerState {
            armed: durable_armed,
            tick_interval_ms: Some(self.effective_tick_interval_ms()),
            owner_pid: if active_runner {
                Some(std::process::id())
            } else {
                None
            },
            lease_expires_epoch_ms: if active_runner {
                Some(now_ms.saturating_add(ttl_ms))
            } else {
                None
            },
            fired: self.fired.clone(),
            last_parts: self.last_parts.clone(),
            last_boundaries: self.last_boundaries.clone(),
            last_error: self.last_error.clone(),
        }
    }

    /// Arm the scheduler, so it looks at the clock using the current runtime
    /// `capture_scheduler.tick_interval_ms` setting.
    #[allow(dead_code)]
    pub fn arm(&mut self) {
        self.timing = SchedulerTiming::current();
        let interval = Duration::from_millis(self.effective_tick_interval_ms());
        self.arm_with_interval(interval);
    }

    fn arm_with_interval(&mut self, interval: Duration) {
        let ms = (interval.as_millis() as u64).max(1);
        self.tick_interval_override_ms = Some(ms);
        if self.armed {
            return;
        }
        self.armed = true;
        let stop = Arc::new(StopSignal::new());
        self.stop = stop.clone();
        self.worker = Some(std::thread::spawn(move || run_scheduler(stop, interval)));
    }

    fn arm_durable(&mut self, tick_override_ms: Option<u64>) {
        self.timing = SchedulerTiming::current();
        self.tick_interval_override_ms = tick_override_ms;
        self.persist_state = true;
        let interval = Duration::from_millis(self.effective_tick_interval_ms());
        if self.armed {
            return;
        }
        self.armed = true;
        let stop = Arc::new(StopSignal::new());
        self.stop = stop.clone();
        self.worker = Some(std::thread::spawn(move || run_scheduler(stop, interval)));
    }

    /// Transition the scheduler to disarmed, signal its clock thread and
    /// running captures to stop, and return the clock worker plus running
    /// captures so the caller can join them AFTER releasing any mutex guarding
    /// `self` and then record their finalized results via `complete_captures`.
    fn begin_disarm(&mut self) -> (Option<JoinHandle<()>>, Vec<RunningCapture>) {
        self.armed = false;
        self.stop.signal();
        let captures = self.running.clone();
        for capture in &captures {
            capture.stop.store(true, Ordering::Release);
        }
        (self.worker.take(), captures)
    }

    /// Disarm the scheduler, so it stops looking at the clock, joins any
    /// active capture workers, and preserves their final parts, boundaries,
    /// and errors.
    ///
    /// Callers holding the process-global `scheduler()` mutex must use
    /// `begin_disarm()`, join the returned handles after releasing the lock,
    /// and call `complete_captures()` after re-acquiring the lock.
    #[allow(dead_code)]
    pub fn disarm(&mut self) {
        let (worker, captures) = self.begin_disarm();
        if let Some(worker) = worker {
            let _ = worker.join();
        }
        for capture in &captures {
            capture.join_worker();
        }
        if !captures.is_empty() {
            self.complete_captures(&captures);
        }
    }

    /// Start a recording now using the given launcher while preserving the
    /// prior finished capture's `last_parts`, `last_boundaries`, and
    /// `last_error` until this new capture finishes (unless launching itself
    /// fails immediately, in which case `last_error` records the launch error
    /// while still preserving prior `last_parts` and `last_boundaries`).
    fn start_with_launcher<F>(
        &mut self,
        schedule: &CaptureSchedule,
        launcher: F,
    ) -> R<RunningCapture>
    where
        F: FnOnce(&CaptureSchedule) -> R<RunningCapture>,
    {
        if !self.running.is_empty() {
            return Err("The recorder is already recording".to_owned());
        }
        match launcher(schedule) {
            Ok(capture) => {
                self.running.push(capture.clone());
                Ok(capture)
            }
            Err(reason) => {
                self.has_runtime_results = true;
                self.last_error = Some(reason.clone());
                Err(reason)
            }
        }
    }

    /// Start a recording now.
    pub fn start(&mut self, schedule: &CaptureSchedule) -> R<RunningCapture> {
        self.start_with_launcher(schedule, launch)
    }

    /// Signal every running capture to stop and return cloned capture handles
    /// so the caller can join their worker threads AFTER releasing the
    /// scheduler mutex and then atomically remove and publish their results
    /// via `complete_captures`.
    fn begin_stop_all(&mut self) -> Vec<RunningCapture> {
        let captures = self.running.clone();
        for capture in &captures {
            capture.stop.store(true, Ordering::Release);
        }
        captures
    }

    /// Atomically remove finalized captures from `self.running` and publish
    /// their `last_parts`, `last_boundaries`, and `last_error`.
    ///
    /// Captures already removed and published by a concurrent tick/disarm/stop
    /// call are skipped so an earlier published result is never overwritten
    /// with an empty summary.
    fn complete_captures(&mut self, captures: &[RunningCapture]) -> FinalizedCaptures {
        let mut newly_completed = Vec::new();
        for capture in captures {
            if let Some(pos) = self
                .running
                .iter()
                .position(|active| active.instance_id == capture.instance_id)
            {
                newly_completed.push(self.running.remove(pos));
            }
        }
        let summary = collect_capture_results(&newly_completed);
        if !newly_completed.is_empty() {
            self.has_runtime_results = true;
            if summary.errors.is_empty() {
                self.last_error = None;
            } else {
                self.last_error = Some(summary.errors.join("; "));
            }
            self.last_parts = summary.parts.clone();
            self.last_boundaries = summary.boundaries.clone();
        }
        summary
    }

    /// Stop every recording the scheduler is running, join its workers, and
    /// record final parts, boundaries, and errors.
    #[allow(dead_code)]
    pub fn stop_all(&mut self) -> usize {
        let captures = self.begin_stop_all();
        for capture in &captures {
            capture.join_worker();
        }
        if !captures.is_empty() {
            self.complete_captures(&captures);
        }
        captures.len()
    }

    /// Update the live episode title of a currently running schedule, if any,
    /// tying the change directly onto that capture's shared metrics timeline.
    fn set_live_episode_title(&self, schedule_id: &str, title: Option<String>) {
        if let Some(capture) = self
            .running
            .iter()
            .find(|capture| capture.schedule_id == schedule_id)
        {
            if let Ok(mut held) = capture.episode_title.lock() {
                *held = title.clone();
            }
            if let Ok(mut ctrl) = capture.control.lock() {
                ctrl.set_split_schedule_episode_title(title);
            }
        }
    }

    /// Update the live split metrics queue policy of a currently running schedule, if any.
    fn set_live_split_queue_override(
        &self,
        schedule_id: &str,
        capacity: Option<usize>,
        yolo: bool,
    ) {
        if let Some(capture) = self
            .running
            .iter()
            .find(|capture| capture.schedule_id == schedule_id)
        {
            if let Ok(mut held) = capture.split_queue_override.lock() {
                *held = (capacity, yolo);
            }
            let registry = crate::engine_cli::runtime_settings().ok();
            let rules = registry
                .as_ref()
                .map(capture_splitter::SplitRules::from_registry)
                .unwrap_or_default();
            let (limit, effective_yolo) =
                resolve_split_metrics_queue_policy(capacity, yolo, &rules, registry.as_ref());
            if let Ok(mut ctrl) = capture.control.lock() {
                ctrl.split_metrics_queue_limit = limit;
                ctrl.split_metrics_yolo = effective_yolo;
            }
        }
    }

    /// Apply updated runtime settings (such as `capture_scheduler.episode_title`,
    /// scheduler timing parameters, and split metrics queue policy) immediately
    /// onto the scheduler and every running capture's shared metrics timeline.
    fn sync_runtime_settings(
        &mut self,
        registry: &disc_library::settings_registry::SettingsRegistry,
    ) {
        self.timing = SchedulerTiming::from_registry(registry);
        if self.running.is_empty() {
            return;
        }
        let settings_title = capture_splitter::episode_title(registry);
        let rules = capture_splitter::SplitRules::from_registry(registry);
        for capture in &self.running {
            let (sched_cap, sched_yolo) = capture
                .split_queue_override
                .lock()
                .map(|held| *held)
                .unwrap_or((None, false));
            let (limit, yolo) =
                resolve_split_metrics_queue_policy(sched_cap, sched_yolo, &rules, Some(registry));
            if let Ok(mut ctrl) = capture.control.lock() {
                ctrl.set_split_settings_episode_title(settings_title.clone());
                ctrl.split_metrics_queue_limit = limit;
                ctrl.split_metrics_yolo = yolo;
            }
        }
    }

    /// Look at the picture and report whether something is playing.
    ///
    /// The probe stays thread-local so platform display capture sessions
    /// (such as Windows WGC COM handles) remain on the thread that created
    /// them, and opens the display only when a content schedule asks.
    fn content_stands(&mut self) -> bool {
        thread_local! {
            static CONTENT_PROBE: std::cell::RefCell<Option<ContentProbe>> =
                const { std::cell::RefCell::new(None) };
        }
        CONTENT_PROBE.with(|slot| {
            let mut held = slot.borrow_mut();
            if held.is_none() {
                let settings = resolve_capture_settings();
                *held = ContentProbe::for_display(&settings).ok();
            }
            held.as_mut().is_some_and(ContentProbe::content_stands)
        })
    }

    /// Decide which schedules in `store` are newly due to fire at `now`,
    /// advancing and pruning per-occurrence deduplication state so a schedule
    /// fires once within its due minute and fires again on every subsequent
    /// interval, day, or week.
    fn collect_due(&mut self, store: &ScheduleStore, now: SystemTime) -> Vec<CaptureSchedule> {
        let epoch_secs = now
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let epoch_minute = epoch_secs / 60;
        let minute = (epoch_minute % MINUTES_PER_DAY as u64) as u32;
        let signal_cooldown = self.timing.signal_cooldown_seconds;
        // Prune previous-minute markers so recurring schedules fire again on
        // subsequent days/weeks and memory stays bounded.
        self.fired.retain(|_, fired_at| *fired_at == epoch_minute);
        self.fired_signal.retain(|_, fired_at| {
            epoch_secs >= *fired_at && epoch_secs.saturating_sub(*fired_at) < signal_cooldown
        });
        let mut fired = Vec::new();
        for schedule in store.due_at(minute) {
            if self.fired.get(&schedule.id).copied() == Some(epoch_minute) {
                continue;
            }
            self.fired.insert(schedule.id.clone(), epoch_minute);
            fired.push(schedule.clone());
        }
        for schedule in store.schedules.iter().filter(|s| s.enabled) {
            let ScheduleTrigger::OnStart { signal } = &schedule.trigger else {
                continue;
            };
            let stands = match signal {
                // The content signal is measured from the picture itself, so
                // the scheduler reads the display and asks whether anything
                // is playing.
                StartSignal::Content => self.content_stands(),
                other => signal_stands(other),
            };
            if !stands {
                continue;
            }
            if signal_cooldown > 0
                && self.fired_signal.get(&schedule.id).is_some_and(|at| {
                    epoch_secs >= *at && epoch_secs.saturating_sub(*at) < signal_cooldown
                })
            {
                continue;
            }
            self.fired_signal.insert(schedule.id.clone(), epoch_secs);
            fired.push(schedule.clone());
        }
        fired
    }

    /// Phase 1 of a scheduler tick: prune fired markers and identify running
    /// captures that have reached their scheduled duration or already ended.
    ///
    /// Captures remain in `self.running` while their workers finalize outside
    /// the scheduler mutex so `status()` never reports empty results mid-flush
    /// and a second recording cannot contend for the display recorder early.
    fn begin_tick_finish(&mut self, now: SystemTime) -> Vec<RunningCapture> {
        if !self.armed {
            return Vec::new();
        }
        let epoch_secs = now
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let epoch_minute = epoch_secs / 60;
        let signal_cooldown = self.timing.signal_cooldown_seconds;
        // Always prune stale fired markers as time advances, even while a
        // recording is running.
        self.fired.retain(|_, fired_at| *fired_at == epoch_minute);
        self.fired_signal.retain(|_, fired_at| {
            epoch_secs >= *fired_at && epoch_secs.saturating_sub(*fired_at) < signal_cooldown
        });
        let finishing: Vec<RunningCapture> = self
            .running
            .iter()
            .filter(|capture| {
                let ran_its_length = match capture.duration_minutes {
                    Some(minutes) => {
                        epoch_secs.saturating_sub(capture.started_epoch_secs)
                            >= u64::from(minutes).saturating_mul(60)
                    }
                    None => false,
                };
                ran_its_length
                    || matches!(
                        capture.state(),
                        CaptureState::Finished | CaptureState::Failed(_)
                    )
            })
            .cloned()
            .collect();
        for capture in &finishing {
            capture.stop.store(true, Ordering::Release);
        }
        finishing
    }

    /// Phase 2 of a scheduler tick: start any schedule due at `now` when the
    /// recorder is free, preserving prior capture results across starts.
    fn tick_start_due_with_launcher<F>(&mut self, now: SystemTime, mut launcher: F)
    where
        F: FnMut(&CaptureSchedule) -> R<RunningCapture>,
    {
        if !self.armed || !self.running.is_empty() {
            // The recorder is one resource: nothing else starts until this
            // recording is done.
            return;
        }
        let store = match ScheduleStore::try_load() {
            Ok(store) => store,
            Err(err) => {
                // Scoped failure: surface malformed or unreadable store error
                // without disarming the scheduler or clobbering the file.
                self.has_runtime_results = true;
                self.last_error = Some(err);
                return;
            }
        };
        let fired = self.collect_due(&store, now);
        let mut start_errors = Vec::new();
        for schedule in fired {
            if !self.running.is_empty() {
                // The recorder is one resource: a second schedule due on the
                // same tick yields to the recording that just started.
                break;
            }
            if let Err(reason) = self.start_with_launcher(&schedule, |s| launcher(s)) {
                start_errors.push(format!(
                    "Scheduled start failed for {} ({}): {reason}",
                    schedule.name, schedule.id
                ));
            }
        }
        if !start_errors.is_empty() {
            self.has_runtime_results = true;
            self.last_error = Some(start_errors.join("; "));
        }
    }

    fn tick_start_due(&mut self, now: SystemTime) {
        self.tick_start_due_with_launcher(now, launch);
    }

    /// Look at the clock, finalize expired or ended recordings with their
    /// worker results preserved, and start what is due using `launcher`.
    #[allow(dead_code)]
    fn tick_with_launcher<F>(&mut self, now: SystemTime, launcher: F)
    where
        F: FnMut(&CaptureSchedule) -> R<RunningCapture>,
    {
        if !self.armed {
            return;
        }
        let finishing = self.begin_tick_finish(now);
        for capture in &finishing {
            capture.join_worker();
        }
        if !finishing.is_empty() {
            self.complete_captures(&finishing);
        }
        self.tick_start_due_with_launcher(now, launcher);
    }

    /// Look at the clock, finalize expired or ended recordings with their
    /// worker results preserved, and start what is due.
    #[allow(dead_code)]
    pub fn tick(&mut self, now: SystemTime) {
        self.tick_with_launcher(now, launch);
    }
}

/// The scheduler that runs in this process.
fn scheduler() -> &'static Mutex<Scheduler> {
    static SCHEDULER: OnceLock<Mutex<Scheduler>> = OnceLock::new();
    SCHEDULER.get_or_init(|| Mutex::new(Scheduler::new()))
}

/// Persist a durable scheduler state snapshot outside the scheduler mutex.
fn persist_snapshot_best_effort(snapshot: PersistedSchedulerState, lease_ttl_ms: u64) {
    let _ = snapshot.save_to(&PersistedSchedulerState::default_path(), lease_ttl_ms);
}

/// Resume the scheduler automatically on startup of a long-lived host process
/// (such as `--serve`) when durable state records `armed: true` and no other
/// live process currently holds an unexpired runner lease.
pub fn resume_if_armed() {
    let persisted = match PersistedSchedulerState::try_load() {
        Ok(state) => state,
        Err(_) => return,
    };
    if !persisted.armed {
        return;
    }
    let now_ms = now_epoch_ms();
    if persisted.has_active_runner_lease(now_ms)
        && persisted.owner_pid != Some(std::process::id())
    {
        return;
    }
    let timing = SchedulerTiming::current();
    let snapshot = {
        let Ok(mut held) = scheduler().lock() else {
            return;
        };
        if held.armed() {
            return;
        }
        held.timing = timing;
        if held.fired.is_empty() {
            held.fired = persisted.fired;
        }
        if !held.has_runtime_results {
            held.last_parts = persisted.last_parts;
            held.last_boundaries = persisted.last_boundaries;
            held.last_error = persisted.last_error;
            held.has_runtime_results = !held.last_parts.is_empty()
                || !held.last_boundaries.is_empty()
                || held.last_error.is_some();
        }
        held.arm_durable(persisted.tick_interval_ms);
        held.snapshot_state(true, true)
    };
    persist_snapshot_best_effort(snapshot, timing.lease_ttl_ms);
}

/// Stop the in-process scheduler clock thread and any running captures on
/// graceful process shutdown, releasing the active runner lease while
/// preserving durable `armed` intent so the next served run can resume.
pub fn shutdown() {
    let (was_armed, was_persistent, timing, worker, captures) = {
        let Ok(mut held) = scheduler().lock() else {
            return;
        };
        let was_armed = held.armed();
        let was_persistent = held.persist_state;
        let timing = held.timing;
        let (worker, captures) = held.begin_disarm();
        (was_armed, was_persistent, timing, worker, captures)
    };
    if let Some(worker) = worker {
        let _ = worker.join();
    }
    for capture in &captures {
        capture.join_worker();
    }
    let snapshot = {
        let Ok(mut held) = scheduler().lock() else {
            return;
        };
        if !captures.is_empty() {
            held.complete_captures(&captures);
        }
        if was_persistent {
            Some(held.snapshot_state(was_armed, false))
        } else {
            None
        }
    };
    if let Some(snapshot) = snapshot {
        persist_snapshot_best_effort(snapshot, timing.lease_ttl_ms);
    }
}

/// Immediately propagate persisted runtime settings (including
/// `capture_scheduler.episode_title`, timing parameters, and live split queue
/// policy) onto the scheduler and any currently running scheduled captures'
/// metrics timelines.
pub(crate) fn sync_runtime_settings(
    registry: &disc_library::settings_registry::SettingsRegistry,
) {
    if let Ok(mut held) = scheduler().lock() {
        held.sync_runtime_settings(registry);
    }
}

/// The loop the armed scheduler runs.
///
/// Any capture reaching duration expiry or natural completion is joined
/// OUTSIDE the global `scheduler()` mutex, then atomically removed from
/// `running` together with publishing its `last_parts`, `last_boundaries`,
/// and `last_error`.
fn run_scheduler(stop: Arc<StopSignal>, initial_interval: Duration) {
    let mut last_lease_renew = std::time::Instant::now()
        .checked_sub(Duration::from_secs(60))
        .unwrap_or_else(std::time::Instant::now);
    while !stop.is_stopped() {
        let now = SystemTime::now();
        let (finishing, mut persist_now, mut sleep_interval, mut lease_ttl_ms) = {
            match scheduler().lock() {
                Ok(mut held) => {
                    if stop.is_stopped() {
                        break;
                    }
                    let interval = Duration::from_millis(held.effective_tick_interval_ms());
                    let ttl = held.timing.lease_ttl_ms;
                    let finishing = held.begin_tick_finish(now);
                    let mut snap = None;
                    if finishing.is_empty() {
                        let prev_fired_len = held.fired.len();
                        let prev_err = held.last_error.clone();
                        held.tick_start_due(now);
                        let changed = held.fired.len() != prev_fired_len
                            || held.last_error != prev_err;
                        let renew_due = last_lease_renew.elapsed()
                            >= Duration::from_millis((ttl / 2).max(250));
                        if held.persist_state && (changed || renew_due) {
                            snap = Some(held.snapshot_state(true, true));
                        }
                    }
                    (finishing, snap, interval, ttl)
                }
                Err(_) => (Vec::new(), None, initial_interval, disc_library::settings_registry::DEFAULT_LEASE_TTL_MS),
            }
        };
        if !finishing.is_empty() {
            for capture in &finishing {
                capture.join_worker();
            }
            if let Ok(mut held) = scheduler().lock() {
                held.complete_captures(&finishing);
                if !stop.is_stopped() {
                    held.tick_start_due(SystemTime::now());
                }
                sleep_interval = Duration::from_millis(held.effective_tick_interval_ms());
                lease_ttl_ms = held.timing.lease_ttl_ms;
                if held.persist_state {
                    persist_now = Some(held.snapshot_state(held.armed(), held.armed()));
                }
            }
        }
        if let Some(snapshot) = persist_now {
            persist_snapshot_best_effort(snapshot, lease_ttl_ms);
            last_lease_renew = std::time::Instant::now();
        }
        stop.wait_timeout(sleep_interval);
    }
}

/// Whether the thing a signal watches for is there now.
fn signal_stands(signal: &StartSignal) -> bool {
    match signal {
        // The content signal is measured from the picture itself, so the
        // scheduler reads the display through the probe instead.
        StartSignal::Content => false,
        StartSignal::WindowTitle { contains } => {
            match disc_os_ffi::capture_devices::active_window_info() {
                Some((title, _)) => title.to_lowercase().contains(&contains.to_lowercase()),
                None => false,
            }
        }
        StartSignal::Process { contains } => {
            match disc_os_ffi::capture_devices::active_window_info() {
                Some((_, process)) => process.to_lowercase().contains(&contains.to_lowercase()),
                None => false,
            }
        }
    }
}

/// Watch the picture for playing content.
///
/// The "record when it starts" schedule has to know when the thing being
/// recorded began, and the capture engine already measures that: a picture
/// that moved between two looks is a picture that is playing, and a still
/// desktop is not. The probe reads the same display the studio records and
/// answers that question for the scheduler.
struct ContentProbe {
    source: DisplaySource,
    previous: Option<Frame>,
}

impl ContentProbe {
    /// A probe that reads the display the studio would record.
    fn for_display(settings: &crate::screen_capture::config::EngineSettings) -> R<Self> {
        let rect = DisplaySource::configured_display(settings)?;
        Ok(Self {
            source: DisplaySource::new(rect, Arc::new(AtomicU64::new(0))),
            previous: None,
        })
    }

    /// Look at the picture now and report whether something is playing.
    fn content_stands(&mut self) -> bool {
        let frame = match self.source.read_frame() {
            Ok(Some(frame)) => frame,
            Ok(None) | Err(_) => return false,
        };
        let stands = content_moved(self.previous.as_ref(), &frame);
        self.previous = Some(frame);
        stands
    }
}

/// Whether the picture moved between two looks, which is what a playing
/// programme does and a still desktop does not.
fn content_moved(previous: Option<&Frame>, frame: &Frame) -> bool {
    let analysis = analyze_frame(frame, previous, None);
    // A picture that has not moved since the last look is not playing, and a
    // black picture is not playing either.
    analysis.visual != VisualKind::Black && analysis.motion_energy > 0
}

/// Whether YOLO mode is active in the runtime settings registry or shared
/// R16 memory budget state.
fn registry_or_shared_yolo(
    registry: Option<&disc_library::settings_registry::SettingsRegistry>,
) -> bool {
    let registry_yolo = registry
        .and_then(|reg| reg.get_text("memory_budget.mode").ok())
        .is_some_and(|mode| mode.trim().eq_ignore_ascii_case("yolo"));
    registry_yolo || disc_library::memory_budget::shared_mode().is_yolo()
}

/// Resolve the effective live split metrics queue limit and YOLO state from
/// per-schedule overrides, runtime settings, and global R16 resource mode.
fn resolve_split_metrics_queue_policy(
    schedule_capacity: Option<usize>,
    schedule_yolo: bool,
    rules: &SplitRules,
    registry: Option<&disc_library::settings_registry::SettingsRegistry>,
) -> (SplitMetricsQueueLimit, bool) {
    let yolo = schedule_yolo || registry_or_shared_yolo(registry);
    let configured = schedule_capacity.or(Some(rules.split_metrics_queue_capacity));
    let limit = SplitMetricsQueueLimit::resolve(configured, yolo);
    (limit, yolo)
}

/// Drain queued live split metrics samples from `control` (or fall back to
/// `latest_metrics` if the queue is empty and a newer frame arrived) and feed
/// each sample into `splitter` using the episode title stamped on that
/// sample's `pts_ms` metrics-timeline position.
fn drain_and_observe_split_metrics<F>(
    control: &Arc<Mutex<LiveCaptureControl>>,
    splitter: &mut LiveSplitter,
    unit: SplitUnit,
    last_metrics_pts: &mut Option<u64>,
    initial_episode_title: &mut Option<String>,
    mut on_boundary: F,
) where
    F: FnMut(&capture_splitter::Boundary),
{
    let (queued, fallback_sample) = match control.lock() {
        Ok(mut held) => {
            let drained: Vec<_> = held.split_metrics_queue.drain(..).collect();
            let fallback = if drained.is_empty() {
                held.latest_metrics.as_ref().map(|metrics| {
                    crate::screen_capture::studio::recorder::SplitMetricsSample {
                        pts_ms: metrics.pts_ms,
                        audio_rms_dbfs_tenths: metrics.audio_rms_dbfs_tenths,
                        motion_energy: metrics.motion_energy,
                        window_title: held.window_title.clone(),
                        episode_title: held.active_episode_title(),
                    }
                })
            } else {
                None
            };
            (drained, fallback)
        }
        Err(_) => (Vec::new(), None),
    };

    let mut feed_sample =
        |sample: crate::screen_capture::studio::recorder::SplitMetricsSample| {
            *last_metrics_pts = Some(sample.pts_ms);
            let resolved_title = resolve_live_episode_title(
                sample.episode_title.as_deref(),
                None,
                &sample.window_title,
                unit,
            );
            let tick = SplitTick {
                at_ms: sample.pts_ms,
                audio_dbfs_tenths: Some(sample.audio_rms_dbfs_tenths),
                motion_energy: sample.motion_energy,
                episode_title: resolved_title.clone(),
            };
            let mut emitted = false;
            while let Some(boundary) = splitter.observe(&tick) {
                emitted = true;
                on_boundary(&boundary);
                // Only request one rotation per observed boundary; drain any
                // additional boundary queued on the same tick cleanly.
                break;
            }
            if !emitted && initial_episode_title.is_none() && splitter.boundaries().is_empty() {
                if let Some(title) = resolved_title {
                    *initial_episode_title = Some(title);
                }
            }
        };

    if !queued.is_empty() {
        for sample in queued {
            feed_sample(sample);
        }
    } else if let Some(sample) = fallback_sample {
        drop(feed_sample);
        if *last_metrics_pts != Some(sample.pts_ms) {
            *last_metrics_pts = Some(sample.pts_ms);
            let resolved_title = resolve_live_episode_title(
                sample.episode_title.as_deref(),
                None,
                &sample.window_title,
                unit,
            );
            let tick = SplitTick {
                at_ms: sample.pts_ms,
                audio_dbfs_tenths: Some(sample.audio_rms_dbfs_tenths),
                motion_energy: sample.motion_energy,
                episode_title: resolved_title.clone(),
            };
            let mut emitted = false;
            while let Some(boundary) = splitter.observe(&tick) {
                emitted = true;
                on_boundary(&boundary);
                break;
            }
            if !emitted && initial_episode_title.is_none() && splitter.boundaries().is_empty() {
                if let Some(title) = resolved_title {
                    *initial_episode_title = Some(title);
                }
            }
        }
    }
}

/// Resolve capture engine settings along the full product precedence chain:
/// persisted `capture-settings`, GUI extra choices, `studio.json` runtime
/// settings, and top-layer CLI/environment overrides (including
/// `--capture-container` and `DISC_CAPTURE_CONTAINER`).
fn resolve_capture_settings() -> crate::screen_capture::config::EngineSettings {
    let mut settings = crate::screen_capture::config::EngineSettings::load();
    let cfg = crate::queue::Config::load();
    crate::screen_capture::settings::promote_extra(&mut settings, &cfg.extra);
    if let Ok(runtime_reg) = crate::engine_cli::runtime_settings() {
        let _ = crate::screen_capture::settings::apply_studio(&mut settings, &runtime_reg);
    }
    crate::screen_capture::settings::apply_overrides(&mut settings);
    settings
}

/// Open a recording for a schedule.
///
/// The recording runs on the unified capture engine, and the automatic split
/// runs beside it: the engine publishes what it measures, the split reads
/// the measurements and asks the recording to open the next file when it
/// finds a boundary.
fn launch(schedule: &CaptureSchedule) -> R<RunningCapture> {
    let folder = if schedule.folder.as_os_str().is_empty() {
        crate::queue::home().join("recordings")
    } else {
        schedule.folder.clone()
    };
    std::fs::create_dir_all(&folder)
        .map_err(|e| format!("Could not create {}: {e}", folder.display()))?;
    let stop = Arc::new(AtomicBool::new(false));
    let state = Arc::new(Mutex::new(CaptureState::Starting));
    let episode_title = Arc::new(Mutex::new(schedule.episode_title.clone()));
    let split_queue_override = Arc::new(Mutex::new((
        schedule.split_metrics_queue_capacity,
        schedule.yolo,
    )));
    let registry = crate::engine_cli::runtime_settings().ok();
    let rules = registry
        .as_ref()
        .map(capture_splitter::SplitRules::from_registry)
        .unwrap_or_default();
    let initial_timing = registry
        .as_ref()
        .map(SchedulerTiming::from_registry)
        .unwrap_or_default();
    let split = schedule.split && rules.enabled && schedule.can_split();
    let (queue_limit, queue_yolo) = resolve_split_metrics_queue_policy(
        schedule.split_metrics_queue_capacity,
        schedule.yolo,
        &rules,
        registry.as_ref(),
    );
    let initial_settings_title = registry.as_ref().and_then(capture_splitter::episode_title);
    let mut ctrl = LiveCaptureControl::default();
    ctrl.split_metrics_enabled = split;
    ctrl.split_metrics_queue_limit = queue_limit;
    ctrl.split_metrics_yolo = queue_yolo;
    ctrl.set_split_schedule_episode_title(schedule.episode_title.clone());
    ctrl.set_split_settings_episode_title(initial_settings_title);
    let initial_explicit_title = ctrl.active_episode_title();
    let control = Arc::new(Mutex::new(ctrl));

    let boundaries = Arc::new(Mutex::new(Vec::<capture_splitter::Boundary>::new()));
    let parts = Arc::new(Mutex::new(Vec::<PathBuf>::new()));
    let worker_stop = stop.clone();
    let worker_state = state.clone();
    let worker_control = control.clone();
    let worker_queue_override = split_queue_override.clone();
    let worker_boundaries = boundaries.clone();
    let worker_parts = parts.clone();
    let worker_schedule = schedule.clone();
    let worker_folder = folder.clone();
    let handle = std::thread::spawn(move || {
        let settings = resolve_capture_settings();
        let name = recording_name(&worker_schedule);
        let started = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        let handle = match crate::screen_capture::engine::start_capture_with_replay(
            worker_schedule.engine_mode(),
            &settings,
            &worker_folder,
            &name,
            None,
            Some(worker_control.clone()),
        ) {
            Ok(handle) => handle,
            Err(reason) => {
                if let Ok(mut held) = worker_state.lock() {
                    *held = CaptureState::Failed(reason);
                }
                return;
            }
        };
        // `start_studio_capture` can return a live handle after its startup
        // wait elapses even when the worker has not emitted a picture yet.
        // Keep the schedule in Starting until the capture handle reports a
        // delivered frame, and surface an early worker exit as a scoped error.
        while handle.frames() == 0 && !worker_stop.load(Ordering::Acquire) {
            if handle.finished() {
                let reason = match handle.stop() {
                    Ok(summary) if summary.frames == 0 => {
                        "Studio capture ended before delivering its first frame".to_owned()
                    }
                    Ok(summary) => format!(
                        "Studio capture ended before its first frame was observed ({} frames)",
                        summary.frames
                    ),
                    Err(reason) => reason,
                };
                if let Ok(mut held) = worker_state.lock() {
                    *held = CaptureState::Failed(reason);
                }
                return;
            }
            std::thread::sleep(Duration::from_millis(
                initial_timing.split_poll_interval_ms.max(1),
            ));
        }
        if handle.frames() > 0 {
            if let Ok(mut held) = worker_state.lock() {
                *held = CaptureState::Recording;
            }
        }
        let mut splitter = LiveSplitter::new(rules.clone());
        let mut last_metrics_pts: Option<u64> = None;
        let mut initial_episode_title = initial_explicit_title;
        if let Some(ref title) = initial_episode_title {
            splitter.seed_episode_title(title);
        }
        let mut split_errors: Vec<String> = Vec::new();
        let mut poll_count: u32 = 0;
        let mut active_timing = initial_timing;

        while !worker_stop.load(Ordering::Acquire) {
            if split {
                // First drain samples already stamped on the metrics timeline so
                // any out-of-process settings refresh below only applies to
                // subsequent frames and never rewrites earlier timestamps.
                drain_and_observe_split_metrics(
                    &worker_control,
                    &mut splitter,
                    rules.unit,
                    &mut last_metrics_pts,
                    &mut initial_episode_title,
                    |boundary| {
                        if let Ok(mut held) = worker_boundaries.lock() {
                            held.push(boundary.clone());
                        }
                        if let Err(err) = request_split() {
                            split_errors.push(format!(
                                "Failed to request live split at {} ms ({}): {err}",
                                boundary.at_ms,
                                boundary.kind.as_str()
                            ));
                        }
                    },
                );
                poll_count = poll_count.wrapping_add(1);
                let refresh_every = active_timing.settings_refresh_polls.max(1);
                if poll_count % refresh_every == 0 {
                    if let Ok(fresh) = crate::engine_cli::runtime_settings() {
                        active_timing = SchedulerTiming::from_registry(&fresh);
                        let fresh_settings_title = capture_splitter::episode_title(&fresh);
                        let fresh_rules = capture_splitter::SplitRules::from_registry(&fresh);
                        let (sched_cap, sched_yolo) = worker_queue_override
                            .lock()
                            .map(|held| *held)
                            .unwrap_or((
                                worker_schedule.split_metrics_queue_capacity,
                                worker_schedule.yolo,
                            ));
                        let (fresh_limit, fresh_yolo) = resolve_split_metrics_queue_policy(
                            sched_cap,
                            sched_yolo,
                            &fresh_rules,
                            Some(&fresh),
                        );
                        if let Ok(mut held) = worker_control.lock() {
                            held.set_split_settings_episode_title(fresh_settings_title);
                            held.split_metrics_queue_limit = fresh_limit;
                            held.split_metrics_yolo = fresh_yolo;
                        }
                    }
                }
            }
            std::thread::sleep(Duration::from_millis(
                active_timing.split_poll_interval_ms.max(1),
            ));
        }
        let summary = handle.stop();
        let final_state = match summary {
            Err(reason) => CaptureState::Failed(reason),
            Ok(summary) => {
                if split {
                    let default_registry =
                        disc_library::settings_registry::SettingsRegistry::default();
                    let reg = registry.as_ref().unwrap_or(&default_registry);
                    if !splitter.boundaries().is_empty() {
                        match name_the_parts(
                            &summary,
                            splitter.boundaries(),
                            rules,
                            reg,
                            started,
                            &worker_schedule.name,
                            initial_episode_title.as_deref(),
                        ) {
                            Ok(written) => {
                                if let Ok(mut held) = worker_parts.lock() {
                                    *held = written;
                                }
                            }
                            Err(err) => {
                                split_errors.push(err);
                            }
                        }
                    } else if let Ok(mut held) = worker_parts.lock() {
                        held.push(summary.output.clone());
                    }
                } else if let Ok(mut held) = worker_parts.lock() {
                    held.push(summary.output.clone());
                }
                if split_errors.is_empty() {
                    CaptureState::Finished
                } else {
                    CaptureState::Failed(split_errors.join("; "))
                }
            }
        };
        if let Ok(mut held) = worker_state.lock() {
            *held = final_state;
        }
    });
    Ok(RunningCapture {
        instance_id: NEXT_CAPTURE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
        schedule_id: schedule.id.clone(),
        name: schedule.name.clone(),
        folder,
        started_epoch_secs: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0),
        duration_minutes: schedule.duration_minutes,
        stop,
        state,
        control,
        episode_title,
        split_queue_override,
        boundaries,
        parts,
        worker: Arc::new(WorkerSlot::from_handle(handle)),
    })
}

/// Resolve the active episode title for a live split observation from the
/// schedule override, runtime setting, or (in episode mode) live window title.
fn resolve_live_episode_title(
    schedule_title: Option<&str>,
    settings_title: Option<&str>,
    window_title: &str,
    unit: SplitUnit,
) -> Option<String> {
    if let Some(title) = schedule_title.map(str::trim).filter(|t| !t.is_empty()) {
        return Some(title.to_owned());
    }
    if let Some(title) = settings_title.map(str::trim).filter(|t| !t.is_empty()) {
        return Some(title.to_owned());
    }
    if unit == SplitUnit::Episode {
        let trimmed = window_title.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_owned());
        }
    }
    None
}

/// Name the files a cut recording produced, apply planned pre/post-roll timing,
/// and write the title of each into the file.
fn name_the_parts(
    summary: &CaptureSummary,
    boundaries: &[capture_splitter::Boundary],
    rules: SplitRules,
    registry: &disc_library::settings_registry::SettingsRegistry,
    started_epoch_secs: u64,
    schedule_name: &str,
    initial_episode_title: Option<&str>,
) -> R<Vec<PathBuf>> {
    if boundaries.is_empty() {
        return Ok(vec![summary.output.clone()]);
    }
    let mut segments = capture_splitter::plan(boundaries, summary.duration_ms, &rules);
    if let (Some(first), Some(title)) = (segments.first_mut(), initial_episode_title) {
        first.title = capture_splitter::segment_title(rules.unit, first.index, Some(title));
    }
    let template = capture_splitter::naming_template(registry)?;
    let (date, time) = capture_splitter::date_and_time(started_epoch_secs);
    let scene = summary
        .output
        .file_stem()
        .and_then(|stem| stem.to_str())
        .unwrap_or("capture")
        .to_owned();
    capture_splitter::name_segments(
        &summary.output,
        &segments,
        &template,
        &date,
        &time,
        &scene,
        schedule_name,
    )
}

/// Ask the recording that is running to open the next file.
fn request_split() -> R<()> {
    let session = disc_library::live_chapter_markers::current().ok_or_else(|| {
        "No active live recording marker session is registered to receive the split request"
            .to_owned()
    })?;
    let held = session
        .lock()
        .map_err(|_| "The active recording marker session is busy".to_owned())?;
    if !held.split_supported() {
        return Err("The active recording sink does not support live splitting".to_owned());
    }
    held.request_split();
    Ok(())
}

/// The name a scheduled recording is written under.
fn recording_name(schedule: &CaptureSchedule) -> String {
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut name = schedule.name.clone();
    name.retain(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == ' ');
    let name = name.trim().replace(' ', "-");
    if name.is_empty() {
        format!("scheduled-{stamp}")
    } else {
        format!("{name}-{stamp}")
    }
}

/// The rules the automatic split runs on, read from the saved settings.
#[allow(dead_code)]
pub fn split_rules() -> SplitRules {
    crate::engine_cli::runtime_settings()
        .map(|registry| capture_splitter::SplitRules::from_registry(&registry))
        .unwrap_or_default()
}

/// The name the automatic split gives its parts, read from the saved
/// settings.
pub fn naming_template() -> String {
    crate::engine_cli::runtime_settings()
        .and_then(|registry| capture_splitter::naming_template(&registry))
        .map(|template| template.as_str().to_owned())
        .unwrap_or_else(|_| capture_splitter::DEFAULT_NAMING_TEMPLATE.to_owned())
}

/// The fields each action of the operation accepts.
pub fn allowed_fields(action: &str) -> &'static [&'static str] {
    match action {
        "list" | "disarm" | "status" | "stop" | "rules" => &["action"],
        "arm" => &["action", "tick_interval_ms"],
        "due" => &["action", "minute"],
        "remove" | "enable" | "disable" => &["action", "id"],
        "start" => &["action", "id"],
        "add" | "update" => &[
            "action",
            "id",
            "name",
            "trigger",
            "trigger_kind",
            "minute",
            "every_minutes",
            "from_minute",
            "signal",
            "contains",
            "duration_minutes",
            "folder",
            "mode",
            "split",
            "episode_title",
            "split_metrics_queue_capacity",
            "yolo",
        ],
        _ => &[],
    }
}

/// Refuse a request that names a field the action does not accept.
pub fn validate_request(action: &str, fields: &Map<String, Value>) -> R<()> {
    if !ACTIONS.contains(&action) {
        return Err(format!("Unknown capture_scheduler action {action}"));
    }
    let allowed = allowed_fields(action);
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("Unknown capture_scheduler field {key:?}"));
        }
    }
    Ok(())
}

/// Run the operation.
pub fn operation(input: &Value) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("list")
        .to_owned();
    validate_request(&action, object(input)?)?;
    match action.as_str() {
        "list" => list(),
        "add" => add(input),
        "update" => update(input),
        "remove" => remove(input),
        "enable" => set_enabled(input, true),
        "disable" => set_enabled(input, false),
        "arm" => arm(input),
        "disarm" => disarm(),
        "status" => status(),
        "start" => start(input),
        "stop" => stop(),
        "rules" => rules(),
        "due" => due(input),
        other => Err(format!("Unknown capture_scheduler action {other}")),
    }
}

/// The object an input holds.
fn object(input: &Value) -> R<&Map<String, Value>> {
    input
        .as_object()
        .ok_or_else(|| "The capture scheduler takes a JSON object".to_owned())
}

/// The schedules the program holds.
fn list() -> R<Value> {
    let store = ScheduleStore::try_load()?;
    Ok(json!({
        "action": "list",
        "count": store.schedules.len(),
        "schedules": store.schedules.iter().map(CaptureSchedule::to_value).collect::<Vec<_>>(),
    }))
}

/// Add a schedule under a bounded expiring writer lease.
fn add(input: &Value) -> R<Value> {
    let name = required_text(input, "name")?;
    let trigger = trigger_from_input(input)?
        .ok_or_else(|| "The schedule needs a trigger".to_owned())?;
    let yolo = optional_bool(input, "yolo")?.unwrap_or(false);
    let registry = crate::engine_cli::runtime_settings().ok();
    let timing = registry
        .as_ref()
        .map(SchedulerTiming::from_registry)
        .unwrap_or_default();
    let effective_yolo = yolo || registry_or_shared_yolo(registry.as_ref());
    let duration_minutes =
        optional_minutes(input, timing.max_duration_minutes, effective_yolo)?;
    if duration_minutes.is_none() && !matches!(trigger, ScheduleTrigger::OnStart { .. }) {
        return Err("A timed schedule needs a length in minutes".to_owned());
    }
    let mode = optional_text(input, "mode")?.unwrap_or_else(|| "studio".to_owned());
    let measured = CaptureSchedule::engine_mode_for(&mode) == EngineMode::Studio;
    let split = optional_bool(input, "split")?.unwrap_or(measured);
    let folder = PathBuf::from(optional_text(input, "folder")?.unwrap_or_default());
    let episode_title = optional_text(input, "episode_title")?;
    let split_metrics_queue_capacity = optional_usize(input, "split_metrics_queue_capacity")?;
    let lease_ttl_ms = timing.lease_ttl_ms;

    let schedule = ScheduleStore::mutate_with_lease(
        &ScheduleStore::default_path(),
        lease_ttl_ms,
        |store| {
            let schedule = CaptureSchedule {
                id: store.fresh_id(&name),
                name,
                enabled: true,
                trigger,
                duration_minutes,
                folder,
                mode,
                split,
                episode_title,
                split_metrics_queue_capacity,
                yolo,
            };
            if schedule.split && !schedule.can_split() {
                return Err(SPLIT_NEEDS_A_MEASURED_RECORDING.to_owned());
            }
            if let Some(clash) = find_conflict(store, &schedule) {
                return Err(format!(
                    "The schedule clashes with {}: {}",
                    clash.name, clash.reason
                ));
            }
            store.schedules.push(schedule.clone());
            Ok(schedule)
        },
    )?;
    Ok(json!({ "action": "add", "schedule": schedule.to_value() }))
}

/// Change a schedule under a bounded expiring writer lease.
fn update(input: &Value) -> R<Value> {
    let id = required_text(input, "id")?;
    let new_name = optional_text(input, "name")?;
    let new_trigger = trigger_from_input(input)?;
    let duration_updated = input.get("duration_minutes").is_some();
    let new_folder = optional_text(input, "folder")?;
    let new_mode = optional_text(input, "mode")?;
    let split_updated = input.get("split").is_some();
    let new_split = if split_updated {
        optional_bool(input, "split")?.unwrap_or(false)
    } else {
        false
    };
    let episode_title_updated = input.get("episode_title").is_some();
    let new_episode_title = if episode_title_updated {
        optional_text(input, "episode_title")?
    } else {
        None
    };
    let capacity_updated = input.get("split_metrics_queue_capacity").is_some();
    let new_capacity = if capacity_updated {
        optional_usize(input, "split_metrics_queue_capacity")?
    } else {
        None
    };
    let yolo_updated = input.get("yolo").is_some();
    let new_yolo = if yolo_updated {
        optional_bool(input, "yolo")?.unwrap_or(false)
    } else {
        false
    };
    let queue_policy_updated = capacity_updated || yolo_updated;
    let registry = crate::engine_cli::runtime_settings().ok();
    let timing = registry
        .as_ref()
        .map(SchedulerTiming::from_registry)
        .unwrap_or_default();
    let global_yolo = registry_or_shared_yolo(registry.as_ref());
    let lease_ttl_ms = timing.lease_ttl_ms;

    let schedule = ScheduleStore::mutate_with_lease(
        &ScheduleStore::default_path(),
        lease_ttl_ms,
        |store| {
            let position = store
                .schedules
                .iter()
                .position(|s| s.id == id)
                .ok_or_else(|| format!("There is no schedule called {id}"))?;
            let mut schedule = store.schedules[position].clone();
            if let Some(name) = new_name {
                schedule.name = name;
            }
            if let Some(trigger) = new_trigger {
                schedule.trigger = trigger;
            }
            if yolo_updated {
                schedule.yolo = new_yolo;
            }
            if duration_updated {
                let effective_yolo = schedule.yolo || global_yolo;
                schedule.duration_minutes =
                    optional_minutes(input, timing.max_duration_minutes, effective_yolo)?;
            }
            if schedule.duration_minutes.is_none()
                && !matches!(schedule.trigger, ScheduleTrigger::OnStart { .. })
            {
                return Err("A timed schedule needs a length in minutes".to_owned());
            }
            if let Some(folder) = new_folder {
                schedule.folder = folder.into();
            }
            if let Some(mode) = new_mode {
                schedule.mode = mode;
            }
            if split_updated {
                schedule.split = new_split;
            }
            if episode_title_updated {
                schedule.episode_title = new_episode_title;
            }
            if capacity_updated {
                schedule.split_metrics_queue_capacity = new_capacity;
            }
            if schedule.split && !schedule.can_split() {
                return Err(SPLIT_NEEDS_A_MEASURED_RECORDING.to_owned());
            }
            if let Some(clash) = find_conflict(store, &schedule) {
                return Err(format!(
                    "The schedule clashes with {}: {}",
                    clash.name, clash.reason
                ));
            }
            store.schedules[position] = schedule.clone();
            Ok(schedule)
        },
    )?;
    if episode_title_updated || queue_policy_updated {
        if let Ok(held) = scheduler().lock() {
            if episode_title_updated {
                held.set_live_episode_title(&schedule.id, schedule.episode_title.clone());
            }
            if queue_policy_updated {
                held.set_live_split_queue_override(
                    &schedule.id,
                    schedule.split_metrics_queue_capacity,
                    schedule.yolo,
                );
            }
        }
    }
    Ok(json!({ "action": "update", "schedule": schedule.to_value() }))
}

/// Remove a schedule under a bounded expiring writer lease.
fn remove(input: &Value) -> R<Value> {
    let id = required_text(input, "id")?;
    let lease_ttl_ms = SchedulerTiming::current().lease_ttl_ms;
    let removed = ScheduleStore::mutate_with_lease(
        &ScheduleStore::default_path(),
        lease_ttl_ms,
        |store| {
            let position = store
                .schedules
                .iter()
                .position(|s| s.id == id)
                .ok_or_else(|| format!("There is no schedule called {id}"))?;
            Ok(store.schedules.remove(position))
        },
    )?;
    Ok(json!({
        "action": "remove",
        "id": removed.id,
        "name": removed.name,
        "removed": true,
    }))
}

/// Turn a schedule on or off under a bounded expiring writer lease.
fn set_enabled(input: &Value, enabled: bool) -> R<Value> {
    let id = required_text(input, "id")?;
    let lease_ttl_ms = SchedulerTiming::current().lease_ttl_ms;
    let schedule = ScheduleStore::mutate_with_lease(
        &ScheduleStore::default_path(),
        lease_ttl_ms,
        |store| {
            let position = store
                .schedules
                .iter()
                .position(|s| s.id == id)
                .ok_or_else(|| format!("There is no schedule called {id}"))?;
            store.schedules[position].enabled = enabled;
            Ok(store.schedules[position].clone())
        },
    )?;
    Ok(json!({
        "action": if enabled { "enable" } else { "disable" },
        "schedule": schedule.to_value(),
    }))
}

/// Arm the scheduler, persisting durable armed intent and expiring runner
/// ownership so long-lived served hosts resume automatically on restart and
/// status reports truthful cadence and continuation ownership.
fn arm(input: &Value) -> R<Value> {
    let tick_override_ms = optional_positive_u64(input, "tick_interval_ms")?;
    let timing = SchedulerTiming::current();
    let persisted_prior = PersistedSchedulerState::try_load()?;
    let (snapshot, cadence_ms) = {
        let mut held = scheduler()
            .lock()
            .map_err(|_| "The scheduler is busy".to_owned())?;
        if held.fired.is_empty() {
            held.fired = persisted_prior.fired;
        }
        if !held.has_runtime_results
            && (!persisted_prior.last_parts.is_empty()
                || !persisted_prior.last_boundaries.is_empty()
                || persisted_prior.last_error.is_some())
        {
            held.last_parts = persisted_prior.last_parts;
            held.last_boundaries = persisted_prior.last_boundaries;
            held.last_error = persisted_prior.last_error;
            held.has_runtime_results = true;
        }
        held.arm_durable(tick_override_ms);
        let cadence_ms = held.effective_tick_interval_ms();
        let snapshot = held.snapshot_state(true, true);
        (snapshot, cadence_ms)
    };
    snapshot.save_to(&PersistedSchedulerState::default_path(), timing.lease_ttl_ms)?;
    Ok(json!({
        "action": "arm",
        "armed": true,
        "persisted_armed": true,
        "cadence_ms": cadence_ms,
        "owner_pid": snapshot.owner_pid,
        "lease_expires_epoch_ms": snapshot.lease_expires_epoch_ms,
        "lease_ttl_ms": timing.lease_ttl_ms,
    }))
}

/// Disarm the scheduler, join its clock worker and any running capture
/// workers outside the mutex, persist durable disarmed state and finalized
/// results, and deliver `parts`, `boundaries`, `last_parts`,
/// `last_boundaries`, and `last_error`.
///
/// The mutex guard is released BEFORE joining threads so a clock worker
/// blocked on `scheduler().lock()` can acquire the lock, observe its stop
/// signal, and exit cleanly without deadlocking.
fn disarm() -> R<Value> {
    let (worker, captures, was_persistent, lease_ttl_ms) = {
        let mut held = scheduler()
            .lock()
            .map_err(|_| "The scheduler is busy".to_owned())?;
        let was_persistent = held.persist_state;
        let ttl = held.timing.lease_ttl_ms;
        let (worker, captures) = held.begin_disarm();
        (worker, captures, was_persistent, ttl)
    };
    if let Some(worker) = worker {
        let _ = worker.join();
    }
    for capture in &captures {
        capture.join_worker();
    }
    let summary = collect_capture_results(&captures);
    let (last_parts, last_boundaries, last_error, snapshot_to_save) = {
        let mut held = scheduler()
            .lock()
            .map_err(|_| "The scheduler is busy".to_owned())?;
        if !captures.is_empty() {
            held.complete_captures(&captures);
        }
        held.persist_state = false;
        let should_persist =
            was_persistent || PersistedSchedulerState::default_path().exists();
        let snap = if should_persist {
            Some(held.snapshot_state(false, false))
        } else {
            None
        };
        (
            held.last_parts
                .iter()
                .map(|p| p.to_string_lossy().into_owned())
                .collect::<Vec<String>>(),
            held.last_boundaries
                .iter()
                .map(capture_splitter::Boundary::to_value)
                .collect::<Vec<Value>>(),
            held.last_error.clone(),
            snap,
        )
    };
    if let Some(snapshot) = snapshot_to_save {
        snapshot.save_to(&PersistedSchedulerState::default_path(), lease_ttl_ms)?;
    }
    let parts_json: Vec<String> = summary
        .parts
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let boundaries_json: Vec<Value> = summary
        .boundaries
        .iter()
        .map(capture_splitter::Boundary::to_value)
        .collect();
    Ok(json!({
        "action": "disarm",
        "armed": false,
        "persisted_armed": false,
        "stopped": summary.stopped,
        "parts": parts_json,
        "boundaries": boundaries_json,
        "last_parts": last_parts,
        "last_boundaries": last_boundaries,
        "last_error": last_error,
    }))
}

/// What the scheduler is doing.
fn status() -> R<Value> {
    let store = ScheduleStore::try_load()?;
    let persisted = PersistedSchedulerState::try_load()?;
    let registry = crate::engine_cli::runtime_settings().ok();
    let rules = registry
        .as_ref()
        .map(capture_splitter::SplitRules::from_registry)
        .unwrap_or_default();
    let timing = registry
        .as_ref()
        .map(SchedulerTiming::from_registry)
        .unwrap_or_default();
    let (queue_limit, queue_yolo) =
        resolve_split_metrics_queue_policy(None, false, &rules, registry.as_ref());
    let held = scheduler()
        .lock()
        .map_err(|_| "The scheduler is busy".to_owned())?;
    let minute = now_minute();
    let now_ms = now_epoch_ms();
    let due = store
        .due_at(minute)
        .into_iter()
        .map(CaptureSchedule::to_value)
        .collect::<Vec<_>>();
    let running = held
        .running()
        .iter()
        .map(|capture| {
            let state = capture
                .state
                .lock()
                .map(|held| held.to_value())
                .unwrap_or(Value::Null);
            let (latest_metrics_pts_ms, active_episode_title) = capture
                .control
                .lock()
                .map(|ctrl| {
                    (
                        ctrl.latest_metrics.as_ref().map(|m| m.pts_ms),
                        ctrl.active_episode_title(),
                    )
                })
                .unwrap_or((None, None));
            let boundaries: Vec<Value> = capture
                .boundaries()
                .iter()
                .map(capture_splitter::Boundary::to_value)
                .collect();
            json!({
                "schedule_id": capture.schedule_id,
                "name": capture.name,
                "folder": capture.folder.to_string_lossy(),
                "started_epoch_secs": capture.started_epoch_secs,
                "state": state,
                "episode_title": active_episode_title,
                "latest_metrics_pts_ms": latest_metrics_pts_ms,
                "boundaries": boundaries,
            })
        })
        .collect::<Vec<_>>();
    let use_runtime = held.has_runtime_results
        || !held.last_parts.is_empty()
        || !held.last_boundaries.is_empty()
        || held.last_error.is_some();
    let last_parts: Vec<String> = if use_runtime {
        held.last_parts
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect()
    } else {
        persisted
            .last_parts
            .iter()
            .map(|p| p.to_string_lossy().into_owned())
            .collect()
    };
    let last_boundaries: Vec<Value> = if use_runtime {
        held.last_boundaries
            .iter()
            .map(capture_splitter::Boundary::to_value)
            .collect()
    } else {
        persisted
            .last_boundaries
            .iter()
            .map(capture_splitter::Boundary::to_value)
            .collect()
    };
    let running_error = held.running.iter().find_map(|capture| match capture.state() {
        CaptureState::Failed(reason) => Some(reason),
        _ => None,
    });
    let last_error = running_error.or_else(|| {
        if use_runtime {
            held.last_error.clone()
        } else {
            persisted.last_error.clone()
        }
    });
    let in_process_armed = held.armed();
    let active_runner_lease_valid = persisted.has_active_runner_lease(now_ms);
    let continuation_active = in_process_armed || active_runner_lease_valid;
    let cadence_ms = if in_process_armed {
        held.effective_tick_interval_ms()
    } else {
        persisted.tick_interval_ms.unwrap_or(timing.tick_interval_ms)
    };
    Ok(json!({
        "action": "status",
        "armed": in_process_armed,
        "persisted_armed": persisted.armed,
        "continuation_active": continuation_active,
        "cadence_ms": cadence_ms,
        "active_runner_pid": if in_process_armed {
            Some(std::process::id())
        } else if active_runner_lease_valid {
            persisted.owner_pid
        } else {
            None
        },
        "lease_expires_epoch_ms": if active_runner_lease_valid {
            persisted.lease_expires_epoch_ms
        } else {
            None
        },
        "lease_ttl_ms": timing.lease_ttl_ms,
        "timing": timing.to_value(),
        "count": store.schedules.len(),
        "enabled": store.schedules.iter().filter(|s| s.enabled).count(),
        "minute_of_day": minute,
        "due_now": due,
        "running": running,
        "last_error": last_error,
        "last_parts": last_parts,
        "last_boundaries": last_boundaries,
        "split_rules": rules.to_value(),
        "split_metrics_queue_uncapped": matches!(queue_limit, SplitMetricsQueueLimit::Uncapped),
        "yolo": queue_yolo,
    }))
}

/// Start a scheduled recording now.
fn start(input: &Value) -> R<Value> {
    let id = required_text(input, "id")?;
    let store = ScheduleStore::try_load()?;
    let schedule = store
        .find(&id)
        .ok_or_else(|| format!("There is no schedule called {id}"))?
        .clone();
    let mut held = scheduler()
        .lock()
        .map_err(|_| "The scheduler is busy".to_owned())?;
    let capture = held.start(&schedule)?;
    Ok(json!({
        "action": "start",
        "schedule": schedule.to_value(),
        "recording": {
            "schedule_id": capture.schedule_id,
            "name": capture.name,
            "folder": capture.folder.to_string_lossy(),
        },
    }))
}

/// Stop the recording the scheduler is running and wait for its finalization
/// and split-part naming to complete so any scoped split/naming error surfaces.
fn stop() -> R<Value> {
    let captures = {
        let mut held = scheduler()
            .lock()
            .map_err(|_| "The scheduler is busy".to_owned())?;
        held.begin_stop_all()
    };
    for capture in &captures {
        capture.join_worker();
    }
    let summary = collect_capture_results(&captures);
    let persist = if !captures.is_empty() {
        if let Ok(mut held) = scheduler().lock() {
            held.complete_captures(&captures);
            if held.persist_state || PersistedSchedulerState::default_path().exists() {
                Some((
                    held.snapshot_state(held.armed(), held.armed()),
                    held.timing.lease_ttl_ms,
                ))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    if let Some((snapshot, ttl_ms)) = persist {
        persist_snapshot_best_effort(snapshot, ttl_ms);
    }
    if !summary.errors.is_empty() {
        return Err(summary.errors.join("; "));
    }
    let parts_json: Vec<String> = summary
        .parts
        .iter()
        .map(|p| p.to_string_lossy().into_owned())
        .collect();
    let boundaries_json: Vec<Value> = summary
        .boundaries
        .iter()
        .map(capture_splitter::Boundary::to_value)
        .collect();
    Ok(json!({
        "action": "stop",
        "stopped": summary.stopped,
        "parts": parts_json,
        "boundaries": boundaries_json,
    }))
}

/// The rules the automatic split and scheduler run on.
fn rules() -> R<Value> {
    let registry = crate::engine_cli::runtime_settings().ok();
    let rules = registry
        .as_ref()
        .map(capture_splitter::SplitRules::from_registry)
        .unwrap_or_default();
    let timing = registry
        .as_ref()
        .map(SchedulerTiming::from_registry)
        .unwrap_or_default();
    let (queue_limit, queue_yolo) =
        resolve_split_metrics_queue_policy(None, false, &rules, registry.as_ref());
    let mut shown = rules.to_value();
    shown["naming_template"] = json!(naming_template());
    shown["episode_title"] = json!(registry.as_ref().and_then(capture_splitter::episode_title));
    shown["split_metrics_queue_uncapped"] =
        json!(matches!(queue_limit, SplitMetricsQueueLimit::Uncapped));
    shown["yolo"] = json!(queue_yolo);
    shown["tick_interval_ms"] = json!(timing.tick_interval_ms);
    shown["split_poll_interval_ms"] = json!(timing.split_poll_interval_ms);
    shown["settings_refresh_polls"] = json!(timing.settings_refresh_polls);
    shown["signal_cooldown_seconds"] = json!(timing.signal_cooldown_seconds);
    shown["lease_ttl_ms"] = json!(timing.lease_ttl_ms);
    shown["max_duration_minutes"] = json!(timing.max_duration_minutes);
    Ok(json!({
        "action": "rules",
        "rules": shown,
        "timing": timing.to_value(),
        "units": SplitUnit::all()
            .iter()
            .map(|unit| unit.as_str())
            .collect::<Vec<_>>(),
        "settings": SPLIT_SETTINGS,
    }))
}

/// The schedules that fire at a minute of the day.
fn due(input: &Value) -> R<Value> {
    let minute = match input.get("minute").and_then(Value::as_u64) {
        Some(value) if value < MINUTES_PER_DAY as u64 => value as u32,
        Some(_) => {
            return Err(format!(
                "The minute must be between 0 and {}",
                MINUTES_PER_DAY - 1
            ))
        }
        None => now_minute(),
    };
    let store = ScheduleStore::try_load()?;
    let due = store
        .due_at(minute)
        .into_iter()
        .map(CaptureSchedule::to_value)
        .collect::<Vec<_>>();
    Ok(json!({
        "action": "due",
        "minute": minute,
        "count": due.len(),
        "schedules": due,
    }))
}

/// The minute of the day it is now.
fn now_minute() -> u32 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    ((secs / 60) % MINUTES_PER_DAY as u64) as u32
}

/// The text a request holds.
fn required_text(input: &Value, field: &str) -> R<String> {
    let text = input
        .get(field)
        .and_then(Value::as_str)
        .ok_or_else(|| format!("The capture scheduler needs {field}"))?
        .trim()
        .to_owned();
    if text.is_empty() {
        return Err(format!("The capture scheduler needs {field}"));
    }
    Ok(text)
}

/// The text a request holds, when it holds one.
fn optional_text(input: &Value, field: &str) -> R<Option<String>> {
    match input.get(field) {
        None => Ok(None),
        Some(Value::String(text)) => {
            let text = text.trim().to_owned();
            Ok(if text.is_empty() { None } else { Some(text) })
        }
        Some(_) => Err(format!("The capture scheduler field {field} must be text")),
    }
}

/// The flag a request holds, when it holds one.
fn optional_bool(input: &Value, field: &str) -> R<Option<bool>> {
    match input.get(field) {
        None => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(_) => Err(format!("The capture scheduler field {field} must be true or false")),
    }
}

/// An optional positive whole number (`>= 1`) with no artificial upper cap
/// (`null` leaves it unset).
fn optional_positive_u64(input: &Value, field: &str) -> R<Option<u64>> {
    match input.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let value = number.as_u64().ok_or_else(|| {
                format!("The capture scheduler field {field} must be a positive whole number")
            })?;
            if value == 0 {
                return Err(format!(
                    "The capture scheduler field {field} must be at least 1"
                ));
            }
            Ok(Some(value))
        }
        Some(_) => Err(format!(
            "The capture scheduler field {field} must be a positive whole number"
        )),
    }
}

/// An optional non-negative whole number with no artificial upper cap (`null`
/// clears the override).
fn optional_usize(input: &Value, field: &str) -> R<Option<usize>> {
    match input.get(field) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let value = number.as_u64().ok_or_else(|| {
                format!("The capture scheduler field {field} must be a non-negative whole number")
            })?;
            let capacity = usize::try_from(value).map_err(|_| {
                format!("The capture scheduler field {field} exceeds host addressable range")
            })?;
            Ok(Some(capacity))
        }
        Some(_) => Err(format!(
            "The capture scheduler field {field} must be a non-negative whole number"
        )),
    }
}

/// Read the trigger a request holds.
///
/// A request may carry the trigger as the nested object the program speaks,
/// or as the flat fields a panel can offer: the kind of trigger, the minute
/// it fires at, how often it comes back and the thing it watches for.
fn trigger_from_input(input: &Value) -> R<Option<ScheduleTrigger>> {
    if let Some(value) = input.get("trigger") {
        return Ok(Some(ScheduleTrigger::from_value(value)?));
    }
    let Some(kind) = optional_text(input, "trigger_kind")? else {
        return Ok(None);
    };
    let trigger = match kind.as_str() {
        "at" => ScheduleTrigger::At {
            minute: minute_of_day(input, "minute")?,
        },
        "every" => ScheduleTrigger::Every {
            every_minutes: repeating_minutes(input)?,
            from_minute: optional_minute(input, "from_minute")?.unwrap_or(0),
        },
        "on_start" => {
            let signal = match optional_text(input, "signal")?
                .unwrap_or_else(|| "content".to_owned())
                .as_str()
            {
                "content" => StartSignal::Content,
                "window_title" => StartSignal::WindowTitle {
                    contains: required_text(input, "contains")?,
                },
                "process" => StartSignal::Process {
                    contains: required_text(input, "contains")?,
                },
                other => return Err(format!("Unknown start signal {other}")),
            };
            ScheduleTrigger::OnStart { signal }
        }
        other => return Err(format!("Unknown schedule trigger {other}")),
    };
    Ok(Some(trigger))
}

/// How often a repeating schedule comes back, in minutes.
fn repeating_minutes(input: &Value) -> R<u32> {
    let minutes = input
        .get("every_minutes")
        .and_then(Value::as_u64)
        .ok_or_else(|| "The repeating schedule needs every_minutes".to_owned())?;
    if minutes == 0 || minutes > MINUTES_PER_DAY as u64 {
        return Err(format!(
            "The repeating schedule needs every_minutes between 1 and {MINUTES_PER_DAY}"
        ));
    }
    Ok(minutes as u32)
}

/// The minute of the day a request holds, when it holds one.
fn optional_minute(input: &Value, field: &str) -> R<Option<u32>> {
    match input.get(field) {
        None => Ok(None),
        Some(Value::Number(number)) => {
            let minute = number
                .as_u64()
                .ok_or_else(|| format!("The capture scheduler field {field} must be a whole number"))?;
            if minute >= MINUTES_PER_DAY as u64 {
                return Err(format!(
                    "The capture scheduler field {field} must be between 0 and {}",
                    MINUTES_PER_DAY - 1
                ));
            }
            Ok(Some(minute as u32))
        }
        Some(_) => Err(format!(
            "The capture scheduler field {field} must be a whole number"
        )),
    }
}

/// The length a request holds, when it holds one.
///
/// Minimum is 1 minute (matching the JSON schema). The optional upper bound
/// comes from `capture_scheduler.max_duration_minutes` (`0` = uncapped) and is
/// lifted whenever YOLO mode is active per R16.
fn optional_minutes(input: &Value, max_duration_minutes: u64, yolo: bool) -> R<Option<u32>> {
    match input.get("duration_minutes") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            let minutes = number.as_u64().ok_or_else(|| {
                "The capture scheduler field duration_minutes must be a whole number".to_owned()
            })?;
            if minutes == 0 {
                return Err(
                    "The capture scheduler field duration_minutes must be at least 1".to_owned(),
                );
            }
            if !yolo && max_duration_minutes > 0 && minutes > max_duration_minutes {
                return Err(format!(
                    "The capture scheduler field duration_minutes ({minutes}) exceeds configured capture_scheduler.max_duration_minutes ({max_duration_minutes}); raise capture_scheduler.max_duration_minutes, set it to 0 for uncapped, or enable yolo"
                ));
            }
            let minutes_u32 = u32::try_from(minutes).map_err(|_| {
                "The capture scheduler field duration_minutes exceeds 32-bit range".to_owned()
            })?;
            Ok(Some(minutes_u32))
        }
        Some(_) => Err(
            "The capture scheduler field duration_minutes must be a whole number".to_owned(),
        ),
    }
}

/// The lines the operation reports show.
pub fn format_operation_lines(response: &Value) -> Vec<String> {
    let mut lines = Vec::new();
    match response["action"].as_str().unwrap_or("") {
        "list" => {
            lines.push(format!(
                "Schedules held: {}",
                response["count"].as_u64().unwrap_or(0)
            ));
            if let Some(schedules) = response["schedules"].as_array() {
                for schedule in schedules {
                    lines.push(format!(
                        "{} - {} - {}",
                        schedule["id"].as_str().unwrap_or(""),
                        schedule["name"].as_str().unwrap_or(""),
                        schedule["trigger"]["kind"].as_str().unwrap_or("")
                    ));
                }
            }
        }
        "add" | "update" | "enable" | "disable" => {
            let schedule = &response["schedule"];
            lines.push(format!(
                "Schedule held: {} - {}",
                schedule["id"].as_str().unwrap_or(""),
                schedule["name"].as_str().unwrap_or("")
            ));
        }
        "remove" => {
            lines.push(format!(
                "Schedule removed: {}",
                response["name"].as_str().unwrap_or("")
            ));
        }
        "arm" => {
            if let Some(cadence) = response["cadence_ms"].as_u64() {
                lines.push(format!("The scheduler is armed (cadence: {cadence} ms)"));
            } else {
                lines.push("The scheduler is armed".to_owned());
            }
        }
        "disarm" => {
            lines.push("The scheduler is disarmed".to_owned());
            let stopped = response["stopped"].as_u64().unwrap_or(0);
            if stopped > 0 {
                lines.push(format!("Recordings stopped: {stopped}"));
            }
            if let Some(parts) = response["parts"]
                .as_array()
                .filter(|arr| !arr.is_empty())
                .or_else(|| {
                    response["last_parts"]
                        .as_array()
                        .filter(|arr| !arr.is_empty())
                })
            {
                lines.push(format!("Last parts: {}", parts.len()));
                for part in parts {
                    if let Some(path) = part.as_str().filter(|s| !s.is_empty()) {
                        lines.push(format!("Part: {path}"));
                    }
                }
            }
            if let Some(error) = response["last_error"].as_str().filter(|s| !s.is_empty()) {
                lines.push(format!("Last error: {error}"));
            }
        }
        "status" => {
            lines.push(format!(
                "Scheduler armed: {} (persisted: {}, continuation active: {})",
                response["armed"].as_bool().unwrap_or(false),
                response["persisted_armed"].as_bool().unwrap_or(false),
                response["continuation_active"].as_bool().unwrap_or(false),
            ));
            if let Some(cadence) = response["cadence_ms"].as_u64() {
                lines.push(format!("Cadence: {cadence} ms"));
            }
            lines.push(format!(
                "Schedules held: {} ({} taking part)",
                response["count"].as_u64().unwrap_or(0),
                response["enabled"].as_u64().unwrap_or(0)
            ));
            if let Some(running) = response["running"].as_array() {
                for capture in running {
                    lines.push(format!(
                        "Recording: {}",
                        capture["name"].as_str().unwrap_or("")
                    ));
                }
            }
            if let Some(parts) = response["last_parts"]
                .as_array()
                .filter(|arr| !arr.is_empty())
            {
                lines.push(format!("Last parts: {}", parts.len()));
                for part in parts {
                    if let Some(path) = part.as_str().filter(|s| !s.is_empty()) {
                        lines.push(format!("Part: {path}"));
                    }
                }
            }
            if let Some(error) = response["last_error"].as_str().filter(|s| !s.is_empty()) {
                lines.push(format!("Last error: {error}"));
            }
        }
        "start" => {
            lines.push(format!(
                "Recording started: {}",
                response["schedule"]["name"].as_str().unwrap_or("")
            ));
        }
        "stop" => {
            lines.push(format!(
                "Recordings stopped: {}",
                response["stopped"].as_u64().unwrap_or(0)
            ));
            if let Some(parts) = response["parts"]
                .as_array()
                .filter(|arr| !arr.is_empty())
            {
                lines.push(format!("Parts written: {}", parts.len()));
                for part in parts {
                    if let Some(path) = part.as_str().filter(|s| !s.is_empty()) {
                        lines.push(format!("Part: {path}"));
                    }
                }
            }
        }
        "rules" => {
            let rules = &response["rules"];
            lines.push(format!(
                "Automatic split: {} - {}",
                if rules["enabled"].as_bool().unwrap_or(false) {
                    "on"
                } else {
                    "off"
                },
                rules["unit"].as_str().unwrap_or("")
            ));
        }
        "due" => {
            lines.push(format!(
                "Schedules due at minute {}: {}",
                response["minute"].as_u64().unwrap_or(0),
                response["count"].as_u64().unwrap_or(0)
            ));
        }
        _ => {}
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(minute: u32) -> ScheduleTrigger {
        ScheduleTrigger::At { minute }
    }

    fn schedule(id: &str, trigger: ScheduleTrigger, minutes: Option<u32>) -> CaptureSchedule {
        CaptureSchedule {
            id: id.to_owned(),
            name: id.to_owned(),
            enabled: true,
            trigger,
            duration_minutes: minutes,
            folder: PathBuf::new(),
            mode: "studio".to_owned(),
            split: false,
            episode_title: None,
            split_metrics_queue_capacity: None,
            yolo: false,
        }
    }

    #[test]
    fn a_timed_schedule_fires_at_its_minute() {
        assert_eq!(at(600).fire_minutes(), vec![600]);
        let every = ScheduleTrigger::Every {
            every_minutes: 360,
            from_minute: 600,
        };
        // The day ends at midnight, so the last firing is the one before it.
        assert_eq!(every.fire_minutes(), vec![600, 960, 1320]);
    }

    #[test]
    fn a_repeating_schedule_that_starts_late_never_fires_past_the_day() {
        let every = ScheduleTrigger::Every {
            every_minutes: 600,
            from_minute: 1_200,
        };
        assert_eq!(every.fire_minutes(), vec![1_200]);
    }

    #[test]
    fn two_schedules_that_record_at_the_same_time_clash() {
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule("early", at(600), Some(60)));
        let candidate = schedule("late", at(630), Some(60));
        let clash = find_conflict(&store, &candidate).expect("the two clash");
        assert_eq!(clash.id, "early");
    }

    #[test]
    fn only_the_measured_recording_can_be_cut_into_parts() {
        let mut schedule = schedule("studio", at(600), Some(30));
        assert_eq!(schedule.engine_mode(), EngineMode::Studio);
        assert!(schedule.can_split());
        schedule.mode = "automatic".to_owned();
        assert_eq!(schedule.engine_mode(), EngineMode::Standard);
        assert!(
            !schedule.can_split(),
            "the plain recording is not measured while it runs"
        );
    }

    #[test]
    fn two_schedules_that_record_at_different_times_do_not_clash() {
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule("early", at(600), Some(60)));
        let candidate = schedule("late", at(700), Some(60));
        assert!(find_conflict(&store, &candidate).is_none());
    }

    #[test]
    fn a_repeating_schedule_clashes_with_a_one_shot_it_reaches_later_in_the_day() {
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule("late", at(960), Some(30)));
        let candidate = schedule(
            "repeating",
            ScheduleTrigger::Every {
                every_minutes: 360,
                from_minute: 600,
            },
            Some(30),
        );
        let clash = find_conflict(&store, &candidate).expect("the two clash");
        assert_eq!(clash.id, "late");
        assert!(
            clash.reason.contains("960"),
            "the clash names the minute of the day: {}",
            clash.reason
        );
    }

    #[test]
    fn a_schedule_that_is_off_does_not_clash() {
        let mut store = ScheduleStore::default();
        let mut off = schedule("early", at(600), Some(60));
        off.enabled = false;
        store.schedules.push(off);
        let candidate = schedule("late", at(630), Some(60));
        assert!(find_conflict(&store, &candidate).is_none());
    }

    #[test]
    fn two_schedules_that_watch_the_same_thing_clash() {
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule(
            "one",
            ScheduleTrigger::OnStart {
                signal: StartSignal::WindowTitle { contains: "Stream".into() },
            },
            None,
        ));
        let candidate = schedule(
            "two",
            ScheduleTrigger::OnStart {
                signal: StartSignal::WindowTitle { contains: "Stream".into() },
            },
            None,
        );
        assert!(find_conflict(&store, &candidate).is_some());
    }

    #[test]
    fn two_schedules_that_watch_different_things_do_not_clash() {
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule(
            "one",
            ScheduleTrigger::OnStart {
                signal: StartSignal::WindowTitle { contains: "Stream".into() },
            },
            None,
        ));
        let candidate = schedule(
            "two",
            ScheduleTrigger::OnStart {
                signal: StartSignal::Process { contains: "vlc".into() },
            },
            None,
        );
        assert!(find_conflict(&store, &candidate).is_none());
    }

    #[test]
    fn the_schedules_survive_a_write_and_a_read() {
        let folder = std::env::temp_dir().join(format!("dl-schedules-{}", std::process::id()));
        let path = folder.join(STORE_FILE);
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule("news", at(1_200), Some(60)));
        store.save_to(&path).expect("the schedules are written");
        let read = ScheduleStore::try_load_from(&path).expect("the schedules read");
        assert_eq!(read.schedules.len(), 1);
        assert_eq!(read.schedules[0].id, "news");
        assert_eq!(read.schedules[0].trigger, at(1_200));
        let _ = std::fs::remove_dir_all(&folder);
    }

    #[test]
    fn a_new_schedule_gets_a_name_that_is_not_taken() {
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule("evening-news", at(1_200), Some(60)));
        assert_eq!(store.fresh_id("Evening News"), "evening-news-2");
        assert_eq!(store.fresh_id("Morning"), "morning");
    }

    #[test]
    fn the_schedules_that_are_due_are_the_ones_that_fire_now() {
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule("news", at(1_200), Some(60)));
        store.schedules.push(schedule("sport", at(1_300), Some(60)));
        assert_eq!(store.due_at(1_200).len(), 1);
        assert_eq!(store.due_at(1_300).len(), 1);
        assert_eq!(store.due_at(1_400).len(), 0);
    }

    #[test]
    fn a_trigger_is_read_from_a_request() {
        let value = json!({ "kind": "every", "every_minutes": 60, "from_minute": 600 });
        let trigger = ScheduleTrigger::from_value(&value).expect("the trigger reads");
        assert_eq!(
            trigger,
            ScheduleTrigger::Every {
                every_minutes: 60,
                from_minute: 600
            }
        );
        let value = json!({
            "kind": "on_start",
            "signal": { "kind": "window_title", "contains": "Stream" }
        });
        let trigger = ScheduleTrigger::from_value(&value).expect("the trigger reads");
        assert_eq!(
            trigger,
            ScheduleTrigger::OnStart {
                signal: StartSignal::WindowTitle { contains: "Stream".into() }
            }
        );
        assert!(ScheduleTrigger::from_value(&json!({ "kind": "whenever" })).is_err());
        assert!(ScheduleTrigger::from_value(&json!({ "kind": "at", "minute": 2_000 })).is_err());
    }

    #[test]
    fn the_report_shows_a_trigger_as_the_request_spoke_it() {
        for value in [
            json!({ "kind": "at", "minute": 600 }),
            json!({ "kind": "every", "every_minutes": 30, "from_minute": 600 }),
            json!({ "kind": "on_start", "signal": { "kind": "content" } }),
            json!({
                "kind": "on_start",
                "signal": { "kind": "window_title", "contains": "Streamer" }
            }),
            json!({
                "kind": "on_start",
                "signal": { "kind": "process", "contains": "player" }
            }),
        ] {
            let trigger = ScheduleTrigger::from_value(&value).expect("the trigger reads");
            let shown = serde_json::to_value(&trigger).expect("the trigger shows");
            assert_eq!(shown, value, "the trigger shows as it was asked for");
        }
    }

    #[test]
    fn an_action_refuses_a_field_it_does_not_accept() {
        let fields = json!({ "action": "list", "id": "news" });
        assert!(validate_request("list", fields.as_object().unwrap()).is_err());
        let fields = json!({ "action": "list" });
        assert!(validate_request("list", fields.as_object().unwrap()).is_ok());
        assert!(validate_request("whenever", fields.as_object().unwrap()).is_err());
    }

    #[test]
    fn recurring_and_daily_schedules_fire_on_subsequent_days_and_weeks() {
        let mut sched = Scheduler::new();
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule(
            "daily-news",
            ScheduleTrigger::At { minute: 600 },
            Some(30),
        ));
        store.schedules.push(schedule(
            "repeating-show",
            ScheduleTrigger::Every {
                every_minutes: 360,
                from_minute: 720,
            },
            Some(30),
        ));

        let at_day_minute = |day: u64, minute: u64, extra_secs: u64| {
            UNIX_EPOCH + Duration::from_secs(day * 86_400 + minute * 60 + extra_secs)
        };

        // Day 1 at minute 600: daily-news fires once, then deduplicates within the same minute.
        let d1_600 = sched.collect_due(&store, at_day_minute(20_000, 600, 0));
        assert_eq!(d1_600.len(), 1);
        assert_eq!(d1_600[0].id, "daily-news");
        assert!(
            sched.collect_due(&store, at_day_minute(20_000, 600, 15)).is_empty(),
            "must not double-fire within the same minute on day 1"
        );
        assert!(
            sched.collect_due(&store, at_day_minute(20_000, 600, 59)).is_empty(),
            "must not double-fire before minute boundary"
        );

        // Day 1 repeating slots at minutes 720 and 1080 both fire once.
        let d1_720 = sched.collect_due(&store, at_day_minute(20_000, 720, 0));
        assert_eq!(d1_720.len(), 1);
        assert_eq!(d1_720[0].id, "repeating-show");
        assert!(sched.collect_due(&store, at_day_minute(20_000, 720, 30)).is_empty());

        let d1_1080 = sched.collect_due(&store, at_day_minute(20_000, 1080, 0));
        assert_eq!(d1_1080.len(), 1);
        assert_eq!(d1_1080[0].id, "repeating-show");

        // Day 2 at minute 600 and 720: must fire again (not stuck after day 1).
        let d2_600 = sched.collect_due(&store, at_day_minute(20_001, 600, 0));
        assert_eq!(d2_600.len(), 1, "daily schedule must fire on day 2");
        assert_eq!(d2_600[0].id, "daily-news");
        assert!(sched.collect_due(&store, at_day_minute(20_001, 600, 20)).is_empty());

        let d2_720 = sched.collect_due(&store, at_day_minute(20_001, 720, 0));
        assert_eq!(d2_720.len(), 1, "repeating schedule must fire on day 2");
        assert_eq!(d2_720[0].id, "repeating-show");

        // Day 8 (one week later): must still fire and keep fired map bounded.
        let d8_600 = sched.collect_due(&store, at_day_minute(20_007, 600, 0));
        assert_eq!(d8_600.len(), 1, "schedule must fire again on week 2");
        assert_eq!(d8_600[0].id, "daily-news");
        assert_eq!(
            sched.fired.len(),
            1,
            "stale fired entries from prior minutes/days must be pruned"
        );
    }

    #[test]
    fn disarm_releases_scheduler_mutex_before_joining_worker_without_deadlock() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-disarm-deadlock");
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let handle = std::thread::spawn(move || {
            for _ in 0..40 {
                {
                    let mut held = scheduler().lock().expect("scheduler lock");
                    held.arm_with_interval(Duration::from_millis(1));
                }
                // Let the worker contend on `scheduler().lock()` across ticks.
                std::thread::sleep(Duration::from_millis(2));
                // Acquire lock while worker is spinning, then immediately call
                // disarm() to exercise the exact worker-waiting-on-lock race.
                let res = disarm();
                assert!(res.is_ok(), "disarm failed: {res:?}");
            }
            let _ = done_tx.send(());
        });
        done_rx
            .recv_timeout(Duration::from_secs(10))
            .expect("disarm() deadlocked against run_scheduler worker lock");
        handle.join().expect("stress thread panicked");
        assert!(!scheduler().lock().unwrap().armed());
    }

    #[test]
    fn scene_change_from_real_analyze_frame_triggers_live_splitter() {
        use crate::screen_capture::analysis::analyze_frame;
        let mut rules = SplitRules::defaults();
        rules.min_segment_ms = 1_000;
        let mut splitter = LiveSplitter::new(rules);

        let dark = Frame::solid([20, 20, 20, 255], 32, 32, 0);
        let transition = Frame::solid([180, 180, 180, 255], 32, 32, 0);
        let bright = Frame::solid([40, 220, 240, 255], 32, 32, 0);

        // Steady baseline scene for 2 seconds.
        for step in 0..20 {
            let analysis = analyze_frame(&dark, Some(&dark), None);
            assert!(splitter
                .observe(&SplitTick {
                    at_ms: step * 100,
                    audio_dbfs_tenths: Some(-200),
                    motion_energy: analysis.motion_energy,
                    episode_title: None,
                })
                .is_none());
        }
        // Two consecutive real scene-transition frame pairs measured by analyze_frame.
        let a1 = analyze_frame(&transition, Some(&dark), None);
        assert!(a1.motion_energy <= capture_splitter::MAX_MOTION_ENERGY);
        assert!(splitter
            .observe(&SplitTick {
                at_ms: 2_000,
                audio_dbfs_tenths: Some(-200),
                motion_energy: a1.motion_energy,
                episode_title: None,
            })
            .is_none());

        let a2 = analyze_frame(&bright, Some(&transition), None);
        assert!(a2.motion_energy <= capture_splitter::MAX_MOTION_ENERGY);
        let boundary = splitter
            .observe(&SplitTick {
                at_ms: 2_100,
                audio_dbfs_tenths: Some(-200),
                motion_energy: a2.motion_energy,
                episode_title: None,
            })
            .expect("real analyze_frame scene transition must trigger LiveSplitter");
        assert_eq!(boundary.kind, capture_splitter::BoundaryKind::SceneChange);
    }

    #[test]
    fn resolve_live_episode_title_wires_schedule_settings_and_episode_window() {
        // Schedule override wins first.
        assert_eq!(
            resolve_live_episode_title(
                Some("Show S01E01"),
                Some("Settings Ep"),
                "Window Ep",
                SplitUnit::Track
            ),
            Some("Show S01E01".to_owned())
        );
        // Runtime setting wins when schedule has no episode_title.
        assert_eq!(
            resolve_live_episode_title(None, Some("Settings Ep"), "Window Ep", SplitUnit::Track),
            Some("Settings Ep".to_owned())
        );
        // Window title is used in Episode mode when neither schedule nor setting sets a title.
        assert_eq!(
            resolve_live_episode_title(None, None, "Player - Episode 2", SplitUnit::Episode),
            Some("Player - Episode 2".to_owned())
        );
        // Window title does not trigger spurious episode cuts in Track mode.
        assert_eq!(
            resolve_live_episode_title(None, None, "Random Window", SplitUnit::Track),
            None
        );
    }

    #[test]
    fn request_split_errors_when_no_session_or_unsupported() {
        let _guard = crate::overrides::test_env_lock();
        // With no active live marker session, request_split must return an error.
        let err = request_split().expect_err("request_split must fail without an active session");
        assert!(
            err.contains("No active live recording marker session"),
            "unexpected error: {err}"
        );

        // With an active session that does not support live split, request_split must error.
        let dir = std::env::temp_dir().join(format!(
            "dl-sched-req-split-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let output = dir.join("rec.mp4");
        let session = disc_library::live_chapter_markers::LiveMarkerSession::start(
            output,
            disc_library::live_chapter_markers::LiveSettings::default(),
        )
        .unwrap();
        session.lock().unwrap().set_split_supported(false);
        disc_library::live_chapter_markers::register(session.clone());
        let err = request_split()
            .expect_err("request_split must fail when sink reports split_supported=false");
        assert!(
            err.contains("does not support live splitting"),
            "unexpected error: {err}"
        );

        // Once split_supported is true, request_split succeeds and arms the flag.
        session.lock().unwrap().set_split_supported(true);
        request_split().expect("request_split succeeds when supported");
        assert!(session.lock().unwrap().take_split());
        disc_library::live_chapter_markers::clear_if_same(&session);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn hard_scene_cut_with_anchor_triggers_splitter_and_rejects_flash() {
        use crate::screen_capture::analysis::{analyze_frame, mean_channel_motion};

        let mut rules = SplitRules::defaults();
        rules.min_segment_ms = 1_000;
        let mut splitter = LiveSplitter::new(rules);

        let dark = Frame::solid([15, 15, 15, 255], 32, 32, 0);
        let bright = Frame::solid([240, 240, 240, 255], 32, 32, 0);

        let run_frame = |cur: &Frame,
                         prev: &Option<Frame>,
                         anchor: &mut Option<Frame>|
         -> u32 {
            let analysis = analyze_frame(cur, prev.as_ref(), None);
            if let Some(saved) = anchor.take() {
                let anchor_motion = mean_channel_motion(cur, &saved);
                if anchor_motion >= capture_splitter::SCENE_FLOOR {
                    analysis.motion_energy.max(anchor_motion)
                } else {
                    anchor_motion
                }
            } else if analysis.motion_energy >= capture_splitter::SCENE_FLOOR {
                *anchor = prev.clone();
                analysis.motion_energy
            } else {
                analysis.motion_energy
            }
        };

        let mut prev: Option<Frame> = None;
        let mut anchor: Option<Frame> = None;

        // 15 frames of steady dark baseline.
        for i in 0..15u64 {
            let m = run_frame(&dark, &prev, &mut anchor);
            prev = Some(dark.clone());
            assert!(splitter
                .observe(&SplitTick {
                    at_ms: i * 100,
                    audio_dbfs_tenths: Some(-200),
                    motion_energy: m,
                    episode_title: None,
                })
                .is_none());
        }

        // Single-frame flash (dark -> bright -> dark) must NOT trigger a cut.
        let m_flash = run_frame(&bright, &prev, &mut anchor);
        prev = Some(bright.clone());
        assert!(splitter
            .observe(&SplitTick {
                at_ms: 1_500,
                audio_dbfs_tenths: Some(-200),
                motion_energy: m_flash,
                episode_title: None,
            })
            .is_none());
        let m_back = run_frame(&dark, &prev, &mut anchor);
        prev = Some(dark.clone());
        assert!(splitter
            .observe(&SplitTick {
                at_ms: 1_600,
                audio_dbfs_tenths: Some(-200),
                motion_energy: m_back,
                episode_title: None,
            })
            .is_none());

        // Real hard scene cut (dark -> bright -> bright) MUST trigger a cut!
        let m_cut1 = run_frame(&bright, &prev, &mut anchor);
        prev = Some(bright.clone());
        assert!(splitter
            .observe(&SplitTick {
                at_ms: 2_000,
                audio_dbfs_tenths: Some(-200),
                motion_energy: m_cut1,
                episode_title: None,
            })
            .is_none());
        let m_cut2 = run_frame(&bright, &prev, &mut anchor);
        let boundary = splitter
            .observe(&SplitTick {
                at_ms: 2_100,
                audio_dbfs_tenths: Some(-200),
                motion_energy: m_cut2,
                episode_title: None,
            })
            .expect("real hard scene cut (dark -> bright -> bright) must trigger split");
        assert_eq!(boundary.kind, capture_splitter::BoundaryKind::SceneChange);
        assert_eq!(boundary.at_ms, 2_000);
    }

    #[test]
    fn name_the_parts_propagates_error_on_missing_expected_part() {
        let dir = std::env::temp_dir().join(format!(
            "dl-sched-missing-part-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let output = dir.join("scheduled.mp4");
        std::fs::write(&output, b"stub").unwrap();
        let summary = CaptureSummary {
            mode: EngineMode::Studio,
            output,
            duration_ms: 10_000,
            frames: 300,
            backend: "test".to_owned(),
            chapters_sidecar: None,
            warnings: Vec::new(),
        };
        let boundaries = vec![capture_splitter::Boundary {
            at_ms: 5_000,
            kind: capture_splitter::BoundaryKind::SceneChange,
            title: None,
            pre_roll_ms: 0,
            post_roll_ms: 0,
        }];
        let reg = disc_library::settings_registry::SettingsRegistry::default();
        let err = name_the_parts(
            &summary,
            &boundaries,
            SplitRules::defaults(),
            &reg,
            1_700_000_000,
            "Evening",
            None,
        )
        .expect_err("missing _part2 must fail name_the_parts");
        assert!(
            err.contains("part 2") || err.contains("scheduled_part2.mp4"),
            "error must report missing part: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn cross_midnight_schedules_clash_and_adjacent_midnight_boundary_does_not() {
        // 23:30 for 120 minutes occupies 23:30..01:30 next day and clashes with 00:30..01:00.
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule("late-night", at(1_410), Some(120)));
        let early_morning = schedule("after-midnight", at(30), Some(30));
        let clash = find_conflict(&store, &early_morning)
            .expect("23:30+120m must overlap 00:30+30m across midnight");
        assert_eq!(clash.id, "late-night");

        // Symmetric order: 00:30+30m already stored, 23:30+120m candidate.
        let mut reverse_store = ScheduleStore::default();
        reverse_store
            .schedules
            .push(schedule("after-midnight", at(30), Some(30)));
        let late_candidate = schedule("late-night", at(1_410), Some(120));
        let reverse_clash = find_conflict(&reverse_store, &late_candidate)
            .expect("00:30+30m must overlap incoming 23:30+120m across midnight");
        assert_eq!(reverse_clash.id, "after-midnight");

        // Exact midnight boundary touch (23:30+30m ends at 00:00, next starts at 00:00) must NOT clash.
        let mut exact_store = ScheduleStore::default();
        exact_store
            .schedules
            .push(schedule("ends-at-midnight", at(1_410), Some(30)));
        assert!(
            find_conflict(&exact_store, &schedule("starts-at-midnight", at(0), Some(30))).is_none(),
            "adjacent schedules touching at exact midnight must not clash"
        );

        // One minute over midnight (23:30+31m -> 00:01) MUST clash with 00:00+30m.
        let mut spillover_store = ScheduleStore::default();
        spillover_store
            .schedules
            .push(schedule("spills-one-minute", at(1_410), Some(31)));
        assert!(
            find_conflict(&spillover_store, &schedule("starts-at-midnight", at(0), Some(30)))
                .is_some(),
            "23:30+31m must clash with 00:00+30m"
        );

        // Repeating schedule whose last daily firing crosses midnight (1380 + 120 -> 01:00) clashes with 00:30.
        let mut repeat_store = ScheduleStore::default();
        repeat_store.schedules.push(schedule(
            "repeating-night",
            ScheduleTrigger::Every {
                every_minutes: 360,
                from_minute: 300,
            },
            Some(120),
        ));
        assert!(
            find_conflict(&repeat_store, &schedule("after-midnight", at(30), Some(30))).is_some(),
            "repeating schedule firing at 23:00 for 120m must clash with 00:30"
        );
    }

    #[test]
    fn weekly_wraparound_detects_saturday_into_sunday_overlap_only_on_adjacent_days() {
        let sat_late = schedule("saturday-late", at(1_410), Some(120));
        let sun_early = schedule("sunday-early", at(30), Some(30));
        let sun_exact = schedule("sunday-midnight", at(0), Some(30));
        let sat_exact = schedule("saturday-ends-midnight", at(1_410), Some(30));

        // Saturday (day 6) 23:30 + 120m wraps into Sunday (day 0) 00:00..01:30.
        let sat_mask = 1u8 << 6;
        let sun_mask = 1u8 << 0;
        let mon_mask = 1u8 << 1;

        assert!(
            clash_with_days(
                &sat_late.trigger,
                &sun_early.trigger,
                &sat_late,
                sat_mask,
                &sun_early,
                sun_mask,
            )
            .is_some(),
            "Saturday 23:30+120m must clash with Sunday 00:30+30m across weekly wraparound"
        );
        assert!(
            clash_with_days(
                &sat_late.trigger,
                &sun_early.trigger,
                &sat_late,
                sat_mask,
                &sun_early,
                mon_mask,
            )
            .is_none(),
            "Saturday 23:30+120m must not clash with Monday 00:30+30m"
        );
        assert!(
            clash_with_days(
                &sat_exact.trigger,
                &sun_exact.trigger,
                &sat_exact,
                sat_mask,
                &sun_exact,
                sun_mask,
            )
            .is_none(),
            "Saturday 23:30+30m ending at exact week boundary must not clash with Sunday 00:00"
        );
    }

    #[test]
    fn tick_records_scheduled_start_failure_in_last_error_and_stays_scoped() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("sched-tick-failure");

        // Create a real file at the output folder path so create_dir_all fails authentically.
        let blocked_folder = data.path.join("blocked-output-file");
        std::fs::write(&blocked_folder, b"blocking-file").expect("blocking file written");

        let mut store = ScheduleStore::default();
        let mut sched_entry = schedule("blocked-show", at(600), Some(30));
        sched_entry.folder = blocked_folder.clone();
        store.schedules.push(sched_entry);
        store.save().expect("store saved");

        let mut sched = Scheduler::new();
        sched.armed = true;
        let now = UNIX_EPOCH + Duration::from_secs(20_000 * 86_400 + 600 * 60);
        sched.tick(now);

        assert!(sched.armed(), "scoped start failure must not disarm scheduler");
        assert!(sched.running().is_empty(), "failed start must leave running empty");
        let err = sched
            .last_error
            .as_deref()
            .expect("scheduled start failure must be recorded in last_error");
        assert!(
            err.contains("blocked-show") && err.contains("Could not create"),
            "last_error must name the failed schedule and actual launch error, got: {err}"
        );

        let lines = format_operation_lines(&json!({
            "action": "status",
            "armed": true,
            "count": 1,
            "enabled": 1,
            "running": [],
            "last_error": err,
        }));
        assert!(
            lines.iter().any(|l| l.contains("Last error:") && l.contains("blocked-show")),
            "status UI formatting must surface last_error: {lines:?}"
        );
    }

    #[test]
    fn split_metrics_queue_honors_runtime_capacity_and_uncaps_in_yolo_mode() {
        use crate::screen_capture::studio::recorder::SplitMetricsSample;
        use disc_library::memory_budget::{self, BudgetConfig, ResourceMode};

        let _lock = crate::overrides::test_env_lock();
        struct RestoreBudget(BudgetConfig);
        impl Drop for RestoreBudget {
            fn drop(&mut self) {
                let _ = memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = RestoreBudget(memory_budget::shared_config());
        let _ = memory_budget::apply_shared_config(BudgetConfig::new(ResourceMode::Standard));

        let sample = |pts: u64| SplitMetricsSample {
            pts_ms: pts,
            audio_rms_dbfs_tenths: -200,
            motion_energy: 50,
            window_title: String::new(),
            episode_title: None,
        };

        // 1. Custom small runtime capacity bounds the queue to the newest N samples.
        let mut bounded_small = LiveCaptureControl::default();
        bounded_small.split_metrics_queue_limit = SplitMetricsQueueLimit::resolve(Some(5), false);
        for pts in 0..12u64 {
            bounded_small.push_split_metrics_sample(sample(pts));
        }
        assert_eq!(bounded_small.split_metrics_queue.len(), 5);
        assert_eq!(bounded_small.split_metrics_queue.front().unwrap().pts_ms, 7);
        assert_eq!(bounded_small.split_metrics_queue.back().unwrap().pts_ms, 11);

        // 2. Runtime capacity above the old 2048 ceiling is honored without artificial clamping.
        let mut bounded_large = LiveCaptureControl::default();
        bounded_large.split_metrics_queue_limit =
            SplitMetricsQueueLimit::resolve(Some(3_000), false);
        for pts in 0..2_500u64 {
            bounded_large.push_split_metrics_sample(sample(pts));
        }
        assert_eq!(bounded_large.split_metrics_queue.len(), 2_500);

        // 3. Explicit 0 capacity lifts the cap completely.
        let mut explicit_uncapped = LiveCaptureControl::default();
        explicit_uncapped.split_metrics_queue_limit =
            SplitMetricsQueueLimit::resolve(Some(0), false);
        assert_eq!(
            explicit_uncapped.split_metrics_queue_limit,
            SplitMetricsQueueLimit::Uncapped
        );
        for pts in 0..2_600u64 {
            explicit_uncapped.push_split_metrics_sample(sample(pts));
        }
        assert_eq!(explicit_uncapped.split_metrics_queue.len(), 2_600);

        // 4. Per-schedule YOLO flag lifts even a small configured cap.
        let mut per_schedule_yolo = LiveCaptureControl::default();
        per_schedule_yolo.split_metrics_queue_limit = SplitMetricsQueueLimit::Bounded(4);
        per_schedule_yolo.split_metrics_yolo = true;
        for pts in 0..2_600u64 {
            per_schedule_yolo.push_split_metrics_sample(sample(pts));
        }
        assert_eq!(per_schedule_yolo.split_metrics_queue.len(), 2_600);

        // 5. Global R16 YOLO mode lifts the queue cap dynamically even with a small Bounded limit.
        let _ = memory_budget::apply_shared_config(BudgetConfig::new(ResourceMode::Yolo));
        assert_eq!(
            SplitMetricsQueueLimit::resolve(Some(8), false),
            SplitMetricsQueueLimit::Uncapped
        );
        let mut global_yolo = LiveCaptureControl::default();
        global_yolo.split_metrics_queue_limit = SplitMetricsQueueLimit::Bounded(4);
        for pts in 0..2_600u64 {
            global_yolo.push_split_metrics_sample(sample(pts));
        }
        assert_eq!(global_yolo.split_metrics_queue.len(), 2_600);
    }

    #[test]
    fn live_episode_title_changes_align_with_metrics_timeline_without_backdating_or_dropping() {
        use crate::screen_capture::studio::recorder::SplitMetricsSample;

        let mut rules = SplitRules::defaults();
        rules.unit = SplitUnit::Episode;
        rules.min_segment_ms = 1_000;
        rules.pre_roll_ms = 200;
        rules.post_roll_ms = 200;

        let mut ctrl = LiveCaptureControl::default();
        ctrl.split_metrics_enabled = true;
        ctrl.set_split_schedule_episode_title(Some("Show S01E01".to_owned()));
        let control = Arc::new(Mutex::new(ctrl));

        let push_frame = |control: &Arc<Mutex<LiveCaptureControl>>, pts_ms: u64| {
            let mut held = control.lock().unwrap();
            let episode_title = held.active_episode_title();
            held.push_split_metrics_sample(SplitMetricsSample {
                pts_ms,
                audio_rms_dbfs_tenths: -200,
                motion_energy: 5,
                window_title: String::new(),
                episode_title,
            });
        };

        // 1. Frames 0..1900ms captured under "Show S01E01" sit in the queue
        //    before the split monitor drains them.
        for step in 0..20u64 {
            push_frame(&control, step * 100);
        }

        // 2. Live title changes to "Show S01E02" right before pts = 2000ms.
        control
            .lock()
            .unwrap()
            .set_split_schedule_episode_title(Some("Show S01E02".to_owned()));
        for step in 20..40u64 {
            push_frame(&control, step * 100);
        }

        // 3. Second live title change to "Show S01E03" right before pts = 4000ms,
        //    still before the split monitor has drained the backlog.
        control
            .lock()
            .unwrap()
            .set_split_schedule_episode_title(Some("Show S01E03".to_owned()));
        for step in 40..50u64 {
            push_frame(&control, step * 100);
        }

        let mut splitter = LiveSplitter::new(rules.clone());
        let mut last_metrics_pts = None;
        let mut initial_episode_title = Some("Show S01E01".to_owned());
        splitter.seed_episode_title("Show S01E01");
        let mut split_points = Vec::new();

        drain_and_observe_split_metrics(
            &control,
            &mut splitter,
            rules.unit,
            &mut last_metrics_pts,
            &mut initial_episode_title,
            |boundary| split_points.push((boundary.at_ms, boundary.kind, boundary.title.clone())),
        );

        assert_eq!(initial_episode_title.as_deref(), Some("Show S01E01"));
        assert_eq!(last_metrics_pts, Some(4_900));
        assert_eq!(
            split_points,
            vec![
                (
                    2_000,
                    capture_splitter::BoundaryKind::Episode,
                    Some("Show S01E02".to_owned()),
                ),
                (
                    4_000,
                    capture_splitter::BoundaryKind::Episode,
                    Some("Show S01E03".to_owned()),
                ),
            ],
            "each live episode-title change must split at its exact metrics-timeline pts_ms"
        );
    }

    #[test]
    fn live_settings_episode_title_sync_binds_to_metrics_timeline() {
        use crate::screen_capture::studio::recorder::SplitMetricsSample;
        use disc_library::settings_registry::{Origin, SettingValue, SettingsRegistry};

        let mut rules = SplitRules::defaults();
        rules.unit = SplitUnit::Episode;
        rules.min_segment_ms = 1_000;

        let mut reg = SettingsRegistry::new();
        reg.set(
            disc_library::settings_registry::EPISODE_TITLE_KEY,
            SettingValue::Text("Settings Ep 1".to_owned()),
            Origin::UserOverride,
        )
        .unwrap();

        let mut ctrl = LiveCaptureControl::default();
        ctrl.split_metrics_enabled = true;
        ctrl.set_split_settings_episode_title(capture_splitter::episode_title(&reg));
        let control = Arc::new(Mutex::new(ctrl));

        let mut sched = Scheduler::new();
        sched.running.push(RunningCapture {
            instance_id: NEXT_CAPTURE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            schedule_id: "live-settings-test".to_owned(),
            name: "Live Settings".to_owned(),
            folder: PathBuf::new(),
            started_epoch_secs: 0,
            duration_minutes: Some(10),
            stop: Arc::new(AtomicBool::new(false)),
            state: Arc::new(Mutex::new(CaptureState::Recording)),
            control: control.clone(),
            episode_title: Arc::new(Mutex::new(None)),
            split_queue_override: Arc::new(Mutex::new((None, false))),
            boundaries: Arc::new(Mutex::new(Vec::new())),
            parts: Arc::new(Mutex::new(Vec::new())),
            worker: Arc::new(WorkerSlot::empty()),
        });

        let push_frame = |control: &Arc<Mutex<LiveCaptureControl>>, pts_ms: u64| {
            let mut held = control.lock().unwrap();
            let episode_title = held.active_episode_title();
            held.push_split_metrics_sample(SplitMetricsSample {
                pts_ms,
                audio_rms_dbfs_tenths: -200,
                motion_energy: 5,
                window_title: String::new(),
                episode_title,
            });
        };

        for pts in [0u64, 500, 1_000, 1_500] {
            push_frame(&control, pts);
        }

        // Change runtime setting live and sync onto running captures.
        reg.set(
            disc_library::settings_registry::EPISODE_TITLE_KEY,
            SettingValue::Text("Settings Ep 2".to_owned()),
            Origin::UserOverride,
        )
        .unwrap();
        sched.sync_runtime_settings(&reg);

        for pts in [2_100u64, 2_600] {
            push_frame(&control, pts);
        }

        let mut splitter = LiveSplitter::new(rules.clone());
        let mut last_metrics_pts = None;
        let mut initial_episode_title = Some("Settings Ep 1".to_owned());
        splitter.seed_episode_title("Settings Ep 1");
        let mut split_points = Vec::new();
        drain_and_observe_split_metrics(
            &control,
            &mut splitter,
            rules.unit,
            &mut last_metrics_pts,
            &mut initial_episode_title,
            |boundary| split_points.push((boundary.at_ms, boundary.kind, boundary.title.clone())),
        );

        assert_eq!(
            split_points,
            vec![(
                2_100,
                capture_splitter::BoundaryKind::Episode,
                Some("Settings Ep 2".to_owned()),
            )],
            "live settings episode_title update must split at exact metrics-timeline pts_ms"
        );
    }

    #[test]
    fn bounded_queue_eviction_still_splits_at_metrics_pts_with_seeded_initial_title() {
        use crate::screen_capture::studio::recorder::SplitMetricsSample;
        use disc_library::memory_budget::{self, BudgetConfig, ResourceMode};

        let _lock = crate::overrides::test_env_lock();
        struct RestoreBudget(BudgetConfig);
        impl Drop for RestoreBudget {
            fn drop(&mut self) {
                let _ = memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = RestoreBudget(memory_budget::shared_config());
        let _ = memory_budget::apply_shared_config(BudgetConfig::new(ResourceMode::Standard));

        let mut rules = SplitRules::defaults();
        rules.unit = SplitUnit::Episode;
        rules.min_segment_ms = 1_000;

        let mut ctrl = LiveCaptureControl::default();
        ctrl.split_metrics_enabled = true;
        ctrl.split_metrics_queue_limit = SplitMetricsQueueLimit::Bounded(3);
        ctrl.set_split_schedule_episode_title(Some("Seeded Ep 1".to_owned()));
        let control = Arc::new(Mutex::new(ctrl));

        let push_frame = |control: &Arc<Mutex<LiveCaptureControl>>, pts_ms: u64| {
            let mut held = control.lock().unwrap();
            let episode_title = held.active_episode_title();
            held.push_split_metrics_sample(SplitMetricsSample {
                pts_ms,
                audio_rms_dbfs_tenths: -200,
                motion_energy: 5,
                window_title: String::new(),
                episode_title,
            });
        };

        // Push initial frames, change title at 1_800ms, and push enough new
        // frames to evict all old "Seeded Ep 1" samples from the 3-slot queue.
        for pts in [0u64, 600, 1_200] {
            push_frame(&control, pts);
        }
        control
            .lock()
            .unwrap()
            .set_split_schedule_episode_title(Some("Seeded Ep 2".to_owned()));
        for pts in [1_800u64, 2_000, 2_200] {
            push_frame(&control, pts);
        }

        let mut splitter = LiveSplitter::new(rules.clone());
        splitter.seed_episode_title("Seeded Ep 1");
        let mut last_metrics_pts = None;
        let mut initial_episode_title = Some("Seeded Ep 1".to_owned());
        let mut boundaries = Vec::new();
        drain_and_observe_split_metrics(
            &control,
            &mut splitter,
            rules.unit,
            &mut last_metrics_pts,
            &mut initial_episode_title,
            |boundary| boundaries.push(boundary.clone()),
        );

        assert_eq!(boundaries.len(), 1);
        assert_eq!(boundaries[0].kind, capture_splitter::BoundaryKind::Episode);
        assert_eq!(boundaries[0].at_ms, 1_800);
        assert_eq!(boundaries[0].title.as_deref(), Some("Seeded Ep 2"));
    }

    fn spawn_async_test_capture(
        schedule_id: &str,
        name: &str,
        started_epoch_secs: u64,
        duration_minutes: Option<u32>,
        finalize_delay: Duration,
        written_parts: Vec<PathBuf>,
        written_boundaries: Vec<capture_splitter::Boundary>,
        final_state: CaptureState,
    ) -> RunningCapture {
        let stop = Arc::new(AtomicBool::new(false));
        let state = Arc::new(Mutex::new(CaptureState::Recording));
        let boundaries = Arc::new(Mutex::new(Vec::<capture_splitter::Boundary>::new()));
        let parts = Arc::new(Mutex::new(Vec::<PathBuf>::new()));

        let worker_stop = stop.clone();
        let worker_state = state.clone();
        let worker_boundaries = boundaries.clone();
        let worker_parts = parts.clone();
        let handle = std::thread::spawn(move || {
            while !worker_stop.load(Ordering::Acquire) {
                std::thread::sleep(Duration::from_millis(2));
            }
            // Simulate real asynchronous recorder stop + auto-split finalization.
            std::thread::sleep(finalize_delay);
            if let Ok(mut held) = worker_parts.lock() {
                *held = written_parts;
            }
            if let Ok(mut held) = worker_boundaries.lock() {
                *held = written_boundaries;
            }
            if let Ok(mut held) = worker_state.lock() {
                *held = final_state;
            }
        });

        RunningCapture {
            instance_id: NEXT_CAPTURE_INSTANCE_ID.fetch_add(1, Ordering::Relaxed),
            schedule_id: schedule_id.to_owned(),
            name: name.to_owned(),
            folder: PathBuf::from("/tmp/test-capture"),
            started_epoch_secs,
            duration_minutes,
            stop,
            state,
            control: Arc::new(Mutex::new(LiveCaptureControl::default())),
            episode_title: Arc::new(Mutex::new(None)),
            split_queue_override: Arc::new(Mutex::new((None, false))),
            boundaries,
            parts,
            worker: Arc::new(WorkerSlot::from_handle(handle)),
        }
    }

    #[test]
    fn duration_expiry_joins_worker_and_preserves_last_parts_and_boundaries() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-expiry-parts");
        let part1 = PathBuf::from("/tmp/test-capture/Show-1.mp4");
        let part2 = PathBuf::from("/tmp/test-capture/Show-2.mp4");
        let boundary = capture_splitter::Boundary {
            at_ms: 30_000,
            kind: capture_splitter::BoundaryKind::Episode,
            title: Some("Show Ep 2".to_owned()),
            pre_roll_ms: 250,
            post_roll_ms: 250,
        };
        let started_epoch_secs = 1_700_000_000u64;
        let capture = spawn_async_test_capture(
            "expiry-parts",
            "Expiry Parts",
            started_epoch_secs,
            Some(1),
            Duration::from_millis(60),
            vec![part1.clone(), part2.clone()],
            vec![boundary.clone()],
            CaptureState::Finished,
        );

        let mut sched = Scheduler::new();
        sched.armed = true;
        sched.running.push(capture);

        let expired_now = UNIX_EPOCH + Duration::from_secs(started_epoch_secs + 60);
        sched.tick(expired_now);

        assert!(sched.armed(), "duration expiry keeps scheduler armed");
        assert!(sched.running().is_empty(), "expired capture removed after join");
        assert_eq!(sched.last_error, None);
        assert_eq!(sched.last_parts, vec![part1.clone(), part2.clone()]);
        assert_eq!(sched.last_boundaries, vec![boundary]);

        let lines = format_operation_lines(&json!({
            "action": "status",
            "armed": true,
            "count": 1,
            "enabled": 1,
            "running": [],
            "last_parts": [part1.to_string_lossy(), part2.to_string_lossy()],
            "last_error": null,
        }));
        assert!(
            lines.iter().any(|l| l.contains("Last parts: 2")),
            "status UI formatting must display last_parts count: {lines:?}"
        );
        assert!(
            lines.iter().any(|l| l.contains("Show-1.mp4")),
            "status UI formatting must display part paths: {lines:?}"
        );
    }

    #[test]
    fn duration_expiry_joins_worker_and_preserves_last_error_on_split_failure() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-expiry-error");
        let started_epoch_secs = 1_700_000_000u64;
        let err_msg = "Expected split part 2 missing on disk".to_owned();
        let capture = spawn_async_test_capture(
            "expiry-error",
            "Expiry Error",
            started_epoch_secs,
            Some(1),
            Duration::from_millis(60),
            Vec::new(),
            Vec::new(),
            CaptureState::Failed(err_msg.clone()),
        );

        let mut sched = Scheduler::new();
        sched.armed = true;
        sched.running.push(capture);

        let expired_now = UNIX_EPOCH + Duration::from_secs(started_epoch_secs + 60);
        sched.tick(expired_now);

        assert!(sched.armed(), "scoped split failure on expiry must not disarm scheduler");
        assert!(sched.running().is_empty());
        assert_eq!(sched.last_error.as_deref(), Some(err_msg.as_str()));
        assert!(sched.last_parts.is_empty());
    }

    #[test]
    fn disarm_joins_running_capture_worker_and_preserves_parts_and_error() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-disarm-results");
        let _ = disarm();

        // 1. Disarm while a capture is running and finalizes cleanly with parts.
        let part1 = PathBuf::from("/tmp/test-capture/Disarm-1.mp4");
        let boundary = capture_splitter::Boundary {
            at_ms: 12_000,
            kind: capture_splitter::BoundaryKind::Silence,
            title: None,
            pre_roll_ms: 100,
            post_roll_ms: 100,
        };
        {
            let mut held = scheduler().lock().expect("scheduler lock");
            held.arm_with_interval(Duration::from_millis(50));
            held.running.push(spawn_async_test_capture(
                "disarm-parts",
                "Disarm Parts",
                1_700_000_000,
                Some(30),
                Duration::from_millis(60),
                vec![part1.clone()],
                vec![boundary.clone()],
                CaptureState::Finished,
            ));
        }

        let disarmed = disarm().expect("disarm succeeds");
        assert_eq!(disarmed["armed"], json!(false));
        assert_eq!(disarmed["stopped"], json!(1));
        assert_eq!(disarmed["parts"], json!([part1.to_string_lossy()]));
        assert_eq!(disarmed["last_parts"], json!([part1.to_string_lossy()]));
        assert_eq!(disarmed["last_error"], Value::Null);
        assert_eq!(disarmed["last_boundaries"].as_array().unwrap().len(), 1);

        let st = status().expect("status after disarm");
        assert_eq!(st["armed"], json!(false));
        assert_eq!(st["running"], json!([]));
        assert_eq!(st["last_parts"], json!([part1.to_string_lossy()]));
        assert_eq!(st["last_error"], Value::Null);
        assert_eq!(st["last_boundaries"].as_array().unwrap().len(), 1);

        let disarm_lines = format_operation_lines(&disarmed);
        assert!(
            disarm_lines.iter().any(|l| l.contains("Disarm-1.mp4")),
            "disarm UI formatting must display materialized parts: {disarm_lines:?}"
        );

        // 2. Idle disarm after completion must preserve prior last_parts.
        let idle_disarm = disarm().expect("idle disarm succeeds");
        assert_eq!(idle_disarm["stopped"], json!(0));
        assert_eq!(idle_disarm["last_parts"], json!([part1.to_string_lossy()]));
        let st_after_idle = status().expect("status after idle disarm");
        assert_eq!(st_after_idle["last_parts"], json!([part1.to_string_lossy()]));

        // 3. Disarm while a capture fails during finalization preserves last_error.
        let err_msg = "Failed to name split part 2 on disarm".to_owned();
        {
            let mut held = scheduler().lock().expect("scheduler lock");
            held.arm_with_interval(Duration::from_millis(50));
            held.running.push(spawn_async_test_capture(
                "disarm-err",
                "Disarm Error",
                1_700_000_000,
                Some(30),
                Duration::from_millis(60),
                Vec::new(),
                Vec::new(),
                CaptureState::Failed(err_msg.clone()),
            ));
        }

        let disarmed_err = disarm().expect("disarm succeeds even when stopped capture failed");
        assert_eq!(disarmed_err["armed"], json!(false));
        assert_eq!(disarmed_err["stopped"], json!(1));
        assert_eq!(disarmed_err["last_error"], json!(err_msg));
        assert_eq!(disarmed_err["last_parts"], json!([]));

        let st_err = status().expect("status after failing disarm");
        assert_eq!(st_err["armed"], json!(false));
        assert_eq!(st_err["running"], json!([]));
        assert_eq!(st_err["last_error"], json!(err_msg));

        let err_lines = format_operation_lines(&disarmed_err);
        assert!(
            err_lines.iter().any(|l| l.contains("Last error:") && l.contains(&err_msg)),
            "disarm UI formatting must surface last_error: {err_lines:?}"
        );
    }

    #[test]
    fn run_scheduler_duration_expiry_publishes_final_results_atomically_via_status() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-atomic-expiry");
        let _ = disarm();

        let part = PathBuf::from("/tmp/test-capture/Atomic-Expiry-1.mp4");
        let boundary = capture_splitter::Boundary {
            at_ms: 5_000,
            kind: capture_splitter::BoundaryKind::SceneChange,
            title: None,
            pre_roll_ms: 200,
            post_roll_ms: 200,
        };
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        {
            let mut held = scheduler().lock().expect("scheduler lock");
            held.last_error = None;
            held.last_parts.clear();
            held.last_boundaries.clear();
            held.running.push(spawn_async_test_capture(
                "atomic-expiry",
                "Atomic Expiry",
                now_secs.saturating_sub(61),
                Some(1),
                Duration::from_millis(80),
                vec![part.clone()],
                vec![boundary],
                CaptureState::Finished,
            ));
            held.arm_with_interval(Duration::from_millis(10));
        }

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let final_status = loop {
            let st = status().expect("status succeeds while worker finalizes");
            if st["running"].as_array().unwrap().is_empty() {
                break st;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "background scheduler did not finalize expired capture in time: {st}"
            );
            std::thread::sleep(Duration::from_millis(5));
        };

        // Atomicity invariant: the very first status observation with running=[]
        // MUST already carry last_parts and last_boundaries (zero empty window).
        assert_eq!(final_status["armed"], json!(true));
        assert_eq!(final_status["last_error"], Value::Null);
        assert_eq!(
            final_status["last_parts"],
            json!([part.to_string_lossy()])
        );
        assert_eq!(
            final_status["last_boundaries"].as_array().unwrap().len(),
            1
        );

        let disarmed = disarm().expect("disarm cleans up armed thread");
        assert_eq!(disarmed["armed"], json!(false));
        assert_eq!(
            disarmed["last_parts"],
            json!([part.to_string_lossy()]),
            "idle disarm preserves finalized duration-expiry parts"
        );
    }

    #[test]
    fn consecutive_due_captures_preserve_expired_results_while_next_capture_runs() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-consecutive-due");

        // Capture A runs at minute 600 for 1 minute; Capture B is due right at minute 601.
        let mut store = ScheduleStore::default();
        store.schedules.push(schedule("first-show", at(600), Some(1)));
        store.schedules.push(schedule("second-show", at(601), Some(1)));
        store.save().expect("store saved");

        let base_day_secs = 20_000u64 * 86_400;
        let first_start_secs = base_day_secs + 600 * 60;
        let second_start_secs = base_day_secs + 601 * 60;

        let first_part1 = PathBuf::from("/tmp/test-capture/First-1.mp4");
        let first_part2 = PathBuf::from("/tmp/test-capture/First-2.mp4");
        let first_boundary = capture_splitter::Boundary {
            at_ms: 25_000,
            kind: capture_splitter::BoundaryKind::Episode,
            title: Some("First Ep 2".to_owned()),
            pre_roll_ms: 200,
            post_roll_ms: 200,
        };
        let second_part1 = PathBuf::from("/tmp/test-capture/Second-1.mp4");
        let second_boundary = capture_splitter::Boundary {
            at_ms: 40_000,
            kind: capture_splitter::BoundaryKind::Silence,
            title: None,
            pre_roll_ms: 150,
            post_roll_ms: 150,
        };

        let first_capture = spawn_async_test_capture(
            "first-show",
            "First Show",
            first_start_secs,
            Some(1),
            Duration::from_millis(30),
            vec![first_part1.clone(), first_part2.clone()],
            vec![first_boundary.clone()],
            CaptureState::Finished,
        );

        let mut sched = Scheduler::new();
        sched.armed = true;
        sched.running.push(first_capture);

        // Tick at minute 601: first-show expires AND second-show is immediately due.
        let second_part_for_launch = second_part1.clone();
        let second_boundary_for_launch = second_boundary.clone();
        let mut launched_ids = Vec::new();
        sched.tick_with_launcher(
            UNIX_EPOCH + Duration::from_secs(second_start_secs),
            |s| {
                launched_ids.push(s.id.clone());
                Ok(spawn_async_test_capture(
                    &s.id,
                    &s.name,
                    second_start_secs,
                    s.duration_minutes,
                    Duration::from_millis(30),
                    vec![second_part_for_launch.clone()],
                    vec![second_boundary_for_launch.clone()],
                    CaptureState::Finished,
                ))
            },
        );

        assert_eq!(launched_ids, vec!["second-show".to_owned()]);
        assert_eq!(sched.running().len(), 1);
        assert_eq!(sched.running()[0].schedule_id, "second-show");
        // Critical regression check: starting second-show MUST NOT clear first-show's results.
        assert_eq!(sched.last_error, None);
        assert_eq!(
            sched.last_parts,
            vec![first_part1.clone(), first_part2.clone()],
            "expired capture's last_parts must remain preserved while the next due capture runs"
        );
        assert_eq!(
            sched.last_boundaries,
            vec![first_boundary.clone()],
            "expired capture's last_boundaries must remain preserved while the next due capture runs"
        );

        // Once second-show expires at minute 602, last_parts and last_boundaries update atomically.
        sched.tick_with_launcher(
            UNIX_EPOCH + Duration::from_secs(second_start_secs + 60),
            |_| panic!("no third schedule is due at minute 602"),
        );
        assert!(sched.running().is_empty());
        assert_eq!(sched.last_error, None);
        assert_eq!(sched.last_parts, vec![second_part1]);
        assert_eq!(sched.last_boundaries, vec![second_boundary]);
    }

    #[test]
    fn consecutive_due_captures_preserve_expired_error_until_next_capture_finishes() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-consecutive-err");

        let mut store = ScheduleStore::default();
        store.schedules.push(schedule("first-err", at(610), Some(1)));
        store.schedules.push(schedule("second-ok", at(611), Some(1)));
        store.save().expect("store saved");

        let base_day_secs = 20_000u64 * 86_400;
        let first_start_secs = base_day_secs + 610 * 60;
        let second_start_secs = base_day_secs + 611 * 60;
        let err_msg = "Expected split part 2 missing on disk".to_owned();
        let second_part = PathBuf::from("/tmp/test-capture/Second-OK-1.mp4");

        let mut sched = Scheduler::new();
        sched.armed = true;
        sched.running.push(spawn_async_test_capture(
            "first-err",
            "First Err",
            first_start_secs,
            Some(1),
            Duration::from_millis(20),
            Vec::new(),
            Vec::new(),
            CaptureState::Failed(err_msg.clone()),
        ));

        let part_clone = second_part.clone();
        sched.tick_with_launcher(
            UNIX_EPOCH + Duration::from_secs(second_start_secs),
            |s| {
                Ok(spawn_async_test_capture(
                    &s.id,
                    &s.name,
                    second_start_secs,
                    s.duration_minutes,
                    Duration::from_millis(20),
                    vec![part_clone.clone()],
                    Vec::new(),
                    CaptureState::Finished,
                ))
            },
        );

        assert_eq!(sched.running().len(), 1);
        assert_eq!(sched.running()[0].schedule_id, "second-ok");
        assert_eq!(
            sched.last_error.as_deref(),
            Some(err_msg.as_str()),
            "expired capture's last_error must remain visible while the next due capture runs"
        );

        // Once second-ok finishes cleanly, last_error clears and last_parts updates.
        sched.tick_with_launcher(
            UNIX_EPOCH + Duration::from_secs(second_start_secs + 60),
            |_| panic!("no schedule due at 612"),
        );
        assert!(sched.running().is_empty());
        assert_eq!(sched.last_error, None);
        assert_eq!(sched.last_parts, vec![second_part]);
    }

    #[test]
    fn consecutive_due_capture_start_failure_preserves_prior_parts_and_records_error() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-consecutive-start-fail");

        let mut store = ScheduleStore::default();
        store.schedules.push(schedule("first-ok", at(620), Some(1)));
        store.schedules.push(schedule("second-blocked", at(621), Some(1)));
        store.save().expect("store saved");

        let base_day_secs = 20_000u64 * 86_400;
        let first_start_secs = base_day_secs + 620 * 60;
        let second_start_secs = base_day_secs + 621 * 60;
        let first_part = PathBuf::from("/tmp/test-capture/First-Preserved-1.mp4");
        let first_boundary = capture_splitter::Boundary {
            at_ms: 15_000,
            kind: capture_splitter::BoundaryKind::SceneChange,
            title: None,
            pre_roll_ms: 100,
            post_roll_ms: 100,
        };

        let mut sched = Scheduler::new();
        sched.armed = true;
        sched.running.push(spawn_async_test_capture(
            "first-ok",
            "First OK",
            first_start_secs,
            Some(1),
            Duration::from_millis(20),
            vec![first_part.clone()],
            vec![first_boundary.clone()],
            CaptureState::Finished,
        ));

        sched.tick_with_launcher(
            UNIX_EPOCH + Duration::from_secs(second_start_secs),
            |_| Err("Could not create blocked output folder".to_owned()),
        );

        assert!(sched.running().is_empty());
        assert!(sched.armed());
        assert_eq!(
            sched.last_parts,
            vec![first_part],
            "failed start of next due schedule must not erase prior finished capture's last_parts"
        );
        assert_eq!(
            sched.last_boundaries,
            vec![first_boundary],
            "failed start of next due schedule must not erase prior finished capture's last_boundaries"
        );
        let err = sched
            .last_error
            .as_deref()
            .expect("launch failure must be recorded in last_error");
        assert!(
            err.contains("second-blocked") && err.contains("Could not create blocked output folder"),
            "unexpected last_error: {err}"
        );
    }

    #[test]
    fn run_scheduler_consecutive_due_capture_preserves_expired_results_in_status() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("sched-bg-consecutive");
        let _ = disarm();

        // Add a due every-1-minute schedule pointing to a blocked file path so
        // `run_scheduler` immediately executes `tick_start_due` -> `start()` right
        // after `complete_captures(&finishing)` even on a headless host.
        let blocked_folder = data.path.join("blocked-next");
        std::fs::write(&blocked_folder, b"not-a-dir").unwrap();
        let mut store = ScheduleStore::default();
        let mut next_due = schedule(
            "due-next",
            ScheduleTrigger::Every {
                every_minutes: 1,
                from_minute: 0,
            },
            Some(1),
        );
        next_due.folder = blocked_folder;
        store.schedules.push(next_due);
        store.save().expect("store saved");

        let part = PathBuf::from("/tmp/test-capture/BG-Expired-1.mp4");
        let boundary = capture_splitter::Boundary {
            at_ms: 8_000,
            kind: capture_splitter::BoundaryKind::Silence,
            title: None,
            pre_roll_ms: 100,
            post_roll_ms: 100,
        };
        let now_secs = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        {
            let mut held = scheduler().lock().expect("scheduler lock");
            held.last_error = None;
            held.last_parts.clear();
            held.last_boundaries.clear();
            held.fired.clear();
            held.running.push(spawn_async_test_capture(
                "bg-expired",
                "BG Expired",
                now_secs.saturating_sub(61),
                Some(1),
                Duration::from_millis(40),
                vec![part.clone()],
                vec![boundary],
                CaptureState::Finished,
            ));
            held.arm_with_interval(Duration::from_millis(10));
        }

        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let st = loop {
            let st = status().expect("status succeeds");
            if st["running"].as_array().unwrap().is_empty()
                && st["last_error"].as_str().is_some_and(|e| e.contains("due-next"))
            {
                break st;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "run_scheduler did not finish expired capture and attempt due-next: {st}"
            );
            std::thread::sleep(Duration::from_millis(10));
        };

        // Even though `tick_start_due` immediately ran `start()` for `due-next`,
        // `bg-expired`'s finalized `last_parts` and `last_boundaries` are preserved!
        assert_eq!(st["last_parts"], json!([part.to_string_lossy()]));
        assert_eq!(st["last_boundaries"].as_array().unwrap().len(), 1);
        assert!(st["last_error"].as_str().unwrap().contains("due-next"));

        let _ = disarm();
    }

    #[test]
    fn malformed_schedule_store_returns_error_without_overwriting_file() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("sched-malformed-store");
        let store_path = data.path.join(STORE_FILE);
        let corrupt = "{ not valid json !!!";
        std::fs::write(&store_path, corrupt).expect("corrupt store written");

        // Direct load, list, add, and due must all fail truthfully.
        let load_err = ScheduleStore::try_load_from(&store_path)
            .expect_err("malformed store must not silently return empty");
        assert!(load_err.contains("Could not parse schedule store"), "{load_err}");

        let list_err = operation(&json!({"action": "list"}))
            .expect_err("list must fail on malformed schedule store");
        assert!(list_err.contains("Could not parse schedule store"), "{list_err}");

        let add_err = operation(&json!({
            "action": "add",
            "name": "Must Not Clobber",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 30
        }))
        .expect_err("add must fail rather than overwriting malformed schedule store");
        assert!(add_err.contains("Could not parse schedule store"), "{add_err}");

        // The malformed file on disk must remain untouched.
        assert_eq!(
            std::fs::read_to_string(&store_path).unwrap(),
            corrupt,
            "malformed schedule store must not be overwritten"
        );

        // Unrelated operations (`rules`) still succeed (scoped failure isolation).
        let rules_res = operation(&json!({"action": "rules"}))
            .expect("rules must remain available when schedule store is malformed");
        assert_eq!(rules_res["action"], json!("rules"));

        // An armed scheduler tick records the store error without disarming.
        let mut sched = Scheduler::new();
        sched.armed = true;
        sched.tick(UNIX_EPOCH + Duration::from_secs(20_000 * 86_400 + 600 * 60));
        assert!(sched.armed(), "malformed store must not disarm scheduler");
        assert!(
            sched
                .last_error
                .as_deref()
                .is_some_and(|e| e.contains("Could not parse schedule store")),
            "tick must surface store parse error in last_error: {:?}",
            sched.last_error
        );
    }

    #[test]
    fn writer_lease_blocks_unexpired_conflict_and_reclaims_expired_lease() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("sched-writer-lease");
        let store_path = data.path.join(STORE_FILE);
        let lease_path = StoreWriterLease::lease_path_for(&store_path);

        // 1. An active unexpired lease held by another process blocks concurrent acquisition.
        let unexpired = WriterLeaseRecord {
            pid: 999_999,
            token: 42,
            acquired_epoch_ms: now_epoch_ms(),
            expires_epoch_ms: now_epoch_ms().saturating_add(60_000),
        };
        std::fs::write(&lease_path, serde_json::to_vec(&unexpired).unwrap()).unwrap();
        let err = StoreWriterLease::acquire(&store_path, 50)
            .expect_err("unexpired writer lease must block overlapping writer");
        assert!(
            err.contains("999999") && err.contains("writer lease"),
            "unexpected lease contention error: {err}"
        );

        // 2. An expired lease is reclaimed cleanly and removed on drop.
        let expired = WriterLeaseRecord {
            pid: 999_999,
            token: 43,
            acquired_epoch_ms: 1,
            expires_epoch_ms: 2,
        };
        std::fs::write(&lease_path, serde_json::to_vec(&expired).unwrap()).unwrap();
        {
            let _lease = StoreWriterLease::acquire(&store_path, 5_000)
                .expect("expired lease must be reclaimed");
            assert!(lease_path.exists());
        }
        assert!(
            !lease_path.exists(),
            "writer lease file must be released on drop"
        );
    }

    #[test]
    fn durable_scheduler_state_persists_armed_intent_cadence_and_resumes() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-durable-resume");
        let _ = disarm();

        // 1. Arm with an explicit cadence override and verify durable state is persisted.
        let armed = operation(&json!({
            "action": "arm",
            "tick_interval_ms": 125
        }))
        .expect("arm with custom cadence succeeds");
        assert_eq!(armed["armed"], json!(true));
        assert_eq!(armed["persisted_armed"], json!(true));
        assert_eq!(armed["cadence_ms"], json!(125));
        assert!(armed["owner_pid"].as_u64().is_some());
        assert!(armed["lease_expires_epoch_ms"].as_u64().is_some());

        let persisted = PersistedSchedulerState::try_load().expect("persisted state reads");
        assert!(persisted.armed);
        assert_eq!(persisted.tick_interval_ms, Some(125));
        assert_eq!(persisted.owner_pid, Some(std::process::id()));

        // 2. Graceful shutdown stops the worker and releases the active runner
        //    lease while preserving `armed: true` for the next startup.
        shutdown();
        let after_shutdown = PersistedSchedulerState::try_load().expect("persisted state reads");
        assert!(after_shutdown.armed, "shutdown must preserve durable armed intent");
        assert_eq!(after_shutdown.owner_pid, None, "shutdown must release runner lease");
        assert_eq!(after_shutdown.lease_expires_epoch_ms, None);

        // Status truthfully reports in-process armed=false, persisted_armed=true, continuation_active=false.
        let st_down = status().expect("status succeeds after shutdown");
        assert_eq!(st_down["armed"], json!(false));
        assert_eq!(st_down["persisted_armed"], json!(true));
        assert_eq!(st_down["continuation_active"], json!(false));
        assert_eq!(st_down["cadence_ms"], json!(125));

        // 3. `resume_if_armed()` restores the armed runner and cadence automatically.
        resume_if_armed();
        let st_resumed = status().expect("status succeeds after resume");
        assert_eq!(st_resumed["armed"], json!(true));
        assert_eq!(st_resumed["persisted_armed"], json!(true));
        assert_eq!(st_resumed["continuation_active"], json!(true));
        assert_eq!(st_resumed["cadence_ms"], json!(125));

        // 4. Explicit disarm clears durable armed intent too.
        let disarmed = disarm().expect("disarm succeeds");
        assert_eq!(disarmed["armed"], json!(false));
        assert_eq!(disarmed["persisted_armed"], json!(false));
        let after_disarm = PersistedSchedulerState::try_load().expect("persisted state reads");
        assert!(!after_disarm.armed);
    }

    #[test]
    fn scheduler_timing_parameters_read_uncapped_values_from_registry() {
        use disc_library::settings_registry::{Origin, SettingValue, SettingsRegistry};

        let mut reg = SettingsRegistry::new();
        reg.set("capture_scheduler.tick_interval_ms", SettingValue::Int(2_500), Origin::UserOverride)
            .unwrap();
        reg.set("capture_scheduler.split_poll_interval_ms", SettingValue::Int(75), Origin::UserOverride)
            .unwrap();
        reg.set("capture_scheduler.settings_refresh_polls", SettingValue::Int(25), Origin::UserOverride)
            .unwrap();
        reg.set("capture_scheduler.signal_cooldown_seconds", SettingValue::Int(300), Origin::UserOverride)
            .unwrap();
        reg.set("capture_scheduler.lease_ttl_ms", SettingValue::Int(45_000), Origin::UserOverride)
            .unwrap();
        reg.set("capture_scheduler.max_duration_minutes", SettingValue::Int(2_880), Origin::UserOverride)
            .unwrap();

        let timing = SchedulerTiming::from_registry(&reg);
        assert_eq!(timing.tick_interval_ms, 2_500);
        assert_eq!(timing.split_poll_interval_ms, 75);
        assert_eq!(timing.settings_refresh_polls, 25);
        assert_eq!(timing.signal_cooldown_seconds, 300);
        assert_eq!(timing.lease_ttl_ms, 45_000);
        assert_eq!(timing.max_duration_minutes, 2_880);
    }

    #[test]
    fn duration_minutes_bound_is_runtime_configurable_and_lifted_for_explicit_or_yolo() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-duration-bounds");

        // 1. Zero is rejected to match the JSON schema minimum of 1.
        let err_zero = operation(&json!({
            "action": "add",
            "name": "Zero Duration",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 0
        }))
        .expect_err("duration_minutes=0 must be rejected");
        assert!(err_zero.contains("at least 1"), "unexpected error: {err_zero}");

        // 2. Default max_duration_minutes=0 (uncapped) accepts explicit durations > 1440.
        let added = operation(&json!({
            "action": "add",
            "name": "Marathon Stream",
            "trigger": {"kind": "at", "minute": 600},
            "duration_minutes": 2880
        }))
        .expect("explicit duration > 1440 must be accepted by default");
        assert_eq!(added["schedule"]["duration_minutes"], 2880);
        let marathon_id = added["schedule"]["id"].as_str().unwrap().to_owned();

        // 3. A configured runtime bound (capture_scheduler.max_duration_minutes) is
        //    enforced for non-YOLO requests and lifted when YOLO is enabled.
        let mut reg = crate::engine_cli::runtime_settings().expect("runtime settings");
        reg.set(
            disc_library::settings_registry::MAX_DURATION_MINUTES_KEY,
            disc_library::settings_registry::SettingValue::Int(120),
            disc_library::settings_registry::Origin::UserOverride,
        )
        .unwrap();
        let studio_path = crate::queue::home().join("studio.json");
        std::fs::write(&studio_path, reg.to_json().to_string()).unwrap();

        let err_capped = operation(&json!({
            "action": "update",
            "id": marathon_id,
            "duration_minutes": 180
        }))
        .expect_err("non-YOLO duration above configured max_duration_minutes must fail");
        assert!(
            err_capped.contains("max_duration_minutes") && err_capped.contains("120"),
            "error must reference runtime max_duration_minutes: {err_capped}"
        );

        let lifted = operation(&json!({
            "action": "update",
            "id": marathon_id,
            "duration_minutes": 4320,
            "yolo": true
        }))
        .expect("YOLO mode must lift configured max_duration_minutes cap");
        assert_eq!(lifted["schedule"]["duration_minutes"], 4320);
        assert_eq!(lifted["schedule"]["yolo"], true);

        // 4. Setting duration_minutes: null clears duration on on_start schedules,
        //    while timed schedules still require a positive duration.
        let on_start = operation(&json!({
            "action": "add",
            "name": "On Start Null",
            "trigger": {"kind": "on_start", "signal": {"kind": "content"}},
            "duration_minutes": 60
        }))
        .expect("on_start schedule added");
        let on_start_id = on_start["schedule"]["id"].as_str().unwrap().to_owned();
        let cleared = operation(&json!({
            "action": "update",
            "id": on_start_id,
            "duration_minutes": null
        }))
        .expect("on_start schedule allows clearing duration_minutes to null");
        assert_eq!(cleared["schedule"]["duration_minutes"], Value::Null);

        let err_timed_null = operation(&json!({
            "action": "update",
            "id": marathon_id,
            "duration_minutes": null
        }))
        .expect_err("timed schedule must reject null duration_minutes");
        assert!(err_timed_null.contains("length"), "{err_timed_null}");
    }

    #[test]
    fn resolve_capture_settings_applies_env_and_cli_container_overrides() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("sched-container-overrides");
        let prev_env = std::env::var_os("DISC_CAPTURE_CONTAINER");
        crate::overrides::clear_cli_overrides();

        std::env::set_var("DISC_CAPTURE_CONTAINER", "mkv");
        let from_env = resolve_capture_settings();
        assert_eq!(from_env.studio.container, "mkv");
        assert_eq!(from_env.basic.container, "mkv");

        crate::overrides::set_cli_override("capture_container", "--capture-container", "mov");
        let from_cli = resolve_capture_settings();
        assert_eq!(from_cli.studio.container, "mov");
        assert_eq!(from_cli.basic.container, "mov");

        crate::overrides::clear_cli_overrides();
        match prev_env {
            Some(v) => std::env::set_var("DISC_CAPTURE_CONTAINER", v),
            None => std::env::remove_var("DISC_CAPTURE_CONTAINER"),
        }
    }
}
