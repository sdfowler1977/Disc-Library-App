//! Pure-Rust broadcast audio capture: radio discovery, live/timed/parallel
//! station recording with automatic track splitting and playback-only tagging,
//! wish-list matching, podcast discovery/subscription/episode downloading, and
//! one-time/weekly scheduled station recording.
//!
//! Zero external binaries, zero `unsafe` blocks, zero provenance metadata, and
//! full R16 resource-mode compliance (`standard`, `performance`, `yolo`).

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::audio_track_splitter::stream::{
    decode_input, detect_format, detect_ogg_codec, render_output, resolve_output_format,
    InputFormat, OutputFormat,
};
use crate::audio_track_splitter::tags::{prepend_id3v2, TrackTags};
use crate::memory_budget::{host_cpu_cores, ResourceMode};
use crate::stream_ingest::{fetch_url, resolve_url, ParsedUrl};

pub type R<T> = Result<T, String>;

pub const OPERATION: &str = "broadcast_capture";
const STATE_FILE: &str = "broadcast-capture.json";
const DEFAULT_MAX_STREAM_BYTES_STANDARD: usize = 64 * 1024 * 1024;
const DEFAULT_MAX_STREAM_BYTES_PERFORMANCE: usize = 256 * 1024 * 1024;
const DEFAULT_MAX_ENCLOSURE_BYTES_STANDARD: usize = 128 * 1024 * 1024;

pub const ACTIONS: &[&str] = &[
    "status",
    "radio_discover",
    "radio_station_add",
    "radio_station_list",
    "radio_station_remove",
    "radio_record",
    "radio_record_parallel",
    "wishlist_add",
    "wishlist_remove",
    "wishlist_list",
    "wishlist_match",
    "podcast_discover",
    "podcast_subscribe",
    "podcast_unsubscribe",
    "podcast_list",
    "podcast_download",
    "podcast_sync",
    "schedule_add",
    "schedule_remove",
    "schedule_list",
    "schedule_run_due",
    "schedule_start",
    "schedule_stop",
    "schedule_status",
];

const DEFAULT_SCHEDULE_POLL_MS: u64 = 1_000;
const MIN_SCHEDULE_POLL_MS: u64 = 50;
const MAX_SCHEDULE_POLL_MS: u64 = 60_000;
const SCHEDULE_ERROR_BACKOFF_SECS: u64 = 5;

// ---------------------------------------------------------------------------
// Durable State Model
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BroadcastState {
    #[serde(default)]
    pub next_id: u64,
    #[serde(default)]
    pub stations: Vec<RadioStation>,
    #[serde(default)]
    pub wishlist: Vec<WishlistRule>,
    #[serde(default)]
    pub podcasts: Vec<PodcastSubscription>,
    #[serde(default)]
    pub schedules: Vec<RecordingSchedule>,
    #[serde(default)]
    pub schedule_lease_until_epoch: u64,
    #[serde(default)]
    pub schedule_lease_owner_pid: u32,
    #[serde(default)]
    pub runner_auto_executed_count: u64,
    #[serde(default)]
    pub runner_last_poll_epoch_sec: u64,
    #[serde(default)]
    pub runner_last_run_epoch_sec: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioStation {
    pub id: String,
    pub name: String,
    pub stream_url: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub country: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub codec: String,
    #[serde(default)]
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub homepage: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WishlistRule {
    pub id: String,
    #[serde(default)]
    pub artist: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub min_bitrate_kbps: u32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default = "default_true")]
    pub deduplicate: bool,
    #[serde(default)]
    pub fulfilled_count: u64,
    #[serde(default)]
    pub matched_tracks: Vec<WishlistMatchRecord>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WishlistMatchRecord {
    pub station: String,
    pub artist: String,
    pub title: String,
    pub path: String,
    pub matched_epoch_sec: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PodcastSubscription {
    pub id: String,
    pub title: String,
    pub feed_url: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub downloaded_guids: Vec<String>,
    #[serde(default)]
    pub last_sync_epoch_sec: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastEpisode {
    pub guid: String,
    pub title: String,
    pub enclosure_url: String,
    pub mime_type: String,
    pub length_bytes: u64,
    pub pub_date: String,
    pub duration: String,
    pub episode_number: Option<u16>,
    pub season_number: Option<u16>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct ParsedPodcastFeed {
    pub title: String,
    pub author: String,
    pub genre: String,
    pub description: String,
    pub episodes: Vec<PodcastEpisode>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordingSchedule {
    pub id: String,
    pub name: String,
    pub station_id: Option<String>,
    pub stream_url: String,
    /// `"once"` or `"weekly"`.
    pub schedule_kind: String,
    /// For `"once"`, target UTC epoch seconds.
    #[serde(default)]
    pub start_epoch_sec: u64,
    /// For `"weekly"`, weekday tokens `["mon", "tue", "wed", "thu", "fri", "sat", "sun"]`.
    #[serde(default)]
    pub weekdays: Vec<String>,
    /// For `"weekly"`, UTC `"HH:MM"`.
    #[serde(default)]
    pub time_of_day: String,
    pub duration_seconds: u64,
    #[serde(default)]
    pub max_bytes: Option<usize>,
    #[serde(default)]
    pub output_dir: String,
    #[serde(default = "default_source_format")]
    pub output_format: String,
    #[serde(default = "default_true")]
    pub auto_split: bool,
    #[serde(default = "default_true")]
    pub write_tags: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub next_run_epoch_sec: u64,
    #[serde(default)]
    pub last_run_epoch_sec: u64,
    #[serde(default)]
    pub run_count: u64,
}

fn default_true() -> bool {
    true
}

fn default_source_format() -> String {
    "source".to_owned()
}

fn now_epoch_sec() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

impl BroadcastState {
    fn alloc_id(&mut self, prefix: &str) -> String {
        self.next_id = self.next_id.saturating_add(1);
        format!("{prefix}-{}", self.next_id)
    }

    pub fn load(data_dir: &Path) -> R<Self> {
        let path = data_dir.join(STATE_FILE);
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path).map_err(|e| {
            format!(
                "Cannot read broadcast capture state {}: {e}",
                path.display()
            )
        })?;
        serde_json::from_str(&raw)
            .map_err(|e| format!("Corrupt broadcast capture state {}: {e}", path.display()))
    }

    pub fn save(&self, data_dir: &Path) -> R<()> {
        static SAVE_SEQ: AtomicU64 = AtomicU64::new(0);
        fs::create_dir_all(data_dir)
            .map_err(|e| format!("Cannot create data directory {}: {e}", data_dir.display()))?;
        let path = data_dir.join(STATE_FILE);
        let seq = SAVE_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = data_dir.join(format!("{STATE_FILE}.tmp.{}.{seq}", std::process::id()));
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| format!("Cannot serialize broadcast capture state: {e}"))?;
        fs::write(&tmp, text)
            .map_err(|e| format!("Cannot write temporary broadcast capture state: {e}"))?;
        if let Err(first_err) = fs::rename(&tmp, &path) {
            if path.exists() {
                let _ = fs::remove_file(&path);
            }
            if let Err(second_err) = fs::rename(&tmp, &path) {
                let _ = fs::remove_file(&tmp);
                return Err(format!(
                    "Cannot commit broadcast capture state {} ({first_err}; retry: {second_err})",
                    path.display()
                ));
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Per-Directory State Serialization & Unattended Background Schedule Runner
// ---------------------------------------------------------------------------

fn normalize_dir_key(data_dir: &Path) -> PathBuf {
    fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf())
}

fn state_mutex_for(data_dir: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<BTreeMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let key = normalize_dir_key(data_dir);
    let mut map = LOCKS
        .get_or_init(|| Mutex::new(BTreeMap::new()))
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    Arc::clone(map.entry(key).or_insert_with(|| Arc::new(Mutex::new(()))))
}

#[derive(Debug)]
struct RunnerWake {
    wake_seq: u64,
    poll_interval_ms: u64,
    stop: bool,
}

struct ScheduleRunnerHandle {
    data_dir: PathBuf,
    stop: Arc<AtomicBool>,
    wake: Arc<(Mutex<RunnerWake>, Condvar)>,
    poll_count: Arc<AtomicU64>,
    auto_executed_count: Arc<AtomicU64>,
    last_poll_epoch_sec: Arc<AtomicU64>,
    last_run_epoch_sec: Arc<AtomicU64>,
    last_error: Arc<Mutex<Option<String>>>,
    resource_mode: Arc<Mutex<ResourceMode>>,
    thread: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl ScheduleRunnerHandle {
    fn is_live(&self) -> bool {
        if self.stop.load(Ordering::Acquire) {
            return false;
        }
        let guard = self.thread.lock().unwrap_or_else(|e| e.into_inner());
        guard.as_ref().is_some_and(|h| !h.is_finished())
    }

    fn poll_interval_ms(&self) -> u64 {
        let (lock, _) = &*self.wake;
        lock.lock()
            .unwrap_or_else(|e| e.into_inner())
            .poll_interval_ms
    }

    fn status_json(&self) -> Value {
        let running = self.is_live();
        let last_poll = self.last_poll_epoch_sec.load(Ordering::Acquire);
        let last_run = self.last_run_epoch_sec.load(Ordering::Acquire);
        let last_error = self
            .last_error
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone();
        json!({
            "running": running,
            "continuation_mode": if running { "background-worker" } else { "one-shot-cli" },
            "data_dir": self.data_dir.display().to_string(),
            "pid": if running { json!(std::process::id()) } else { Value::Null },
            "poll_interval_ms": self.poll_interval_ms(),
            "poll_count": self.poll_count.load(Ordering::Acquire),
            "auto_executed_count": self.auto_executed_count.load(Ordering::Acquire),
            "last_poll_epoch_sec": last_poll,
            "last_poll_utc": if last_poll > 0 { Value::String(format_utc_timestamp(last_poll)) } else { Value::Null },
            "last_run_epoch_sec": last_run,
            "last_run_utc": if last_run > 0 { Value::String(format_utc_timestamp(last_run)) } else { Value::Null },
            "last_error": last_error,
        })
    }
}

fn runner_registry() -> &'static Mutex<BTreeMap<PathBuf, Arc<ScheduleRunnerHandle>>> {
    static RUNNERS: OnceLock<Mutex<BTreeMap<PathBuf, Arc<ScheduleRunnerHandle>>>> = OnceLock::new();
    RUNNERS.get_or_init(|| Mutex::new(BTreeMap::new()))
}

fn clamp_poll_interval_ms(ms: u64) -> u64 {
    ms.clamp(MIN_SCHEDULE_POLL_MS, MAX_SCHEDULE_POLL_MS)
}

/// Returns true when a real unattended background schedule runner thread is
/// actively running in this process for `data_dir`.
pub fn is_schedule_runner_active(data_dir: &Path) -> bool {
    let key = normalize_dir_key(data_dir);
    let map = runner_registry().lock().unwrap_or_else(|e| e.into_inner());
    map.get(&key).is_some_and(|h| h.is_live())
}

/// Truthful continuation mode label for responses: `"background-worker"` only
/// when an active background scheduler thread is running for `data_dir`,
/// otherwise `"one-shot-cli"`.
pub fn continuation_mode_for(data_dir: &Path) -> &'static str {
    if is_schedule_runner_active(data_dir) {
        "background-worker"
    } else {
        "one-shot-cli"
    }
}

/// Live status snapshot of the unattended schedule runner for `data_dir`.
pub fn schedule_runner_status(data_dir: &Path) -> Value {
    let key = normalize_dir_key(data_dir);
    let handle = {
        let map = runner_registry().lock().unwrap_or_else(|e| e.into_inner());
        map.get(&key).cloned()
    };
    if let Some(h) = handle {
        if h.is_live() {
            return h.status_json();
        }
    }
    let persisted = BroadcastState::load(data_dir).unwrap_or_default();
    let last_poll = persisted.runner_last_poll_epoch_sec;
    let last_run = persisted.runner_last_run_epoch_sec;
    json!({
        "running": false,
        "continuation_mode": "one-shot-cli",
        "data_dir": data_dir.display().to_string(),
        "pid": Value::Null,
        "poll_interval_ms": Value::Null,
        "poll_count": 0,
        "auto_executed_count": persisted.runner_auto_executed_count,
        "last_poll_epoch_sec": last_poll,
        "last_poll_utc": if last_poll > 0 { Value::String(format_utc_timestamp(last_poll)) } else { Value::Null },
        "last_run_epoch_sec": last_run,
        "last_run_utc": if last_run > 0 { Value::String(format_utc_timestamp(last_run)) } else { Value::Null },
        "last_error": Value::Null,
    })
}

/// Wake an active background schedule runner for `data_dir` immediately after a
/// schedule mutation (`schedule_add`, `schedule_remove`).
pub fn notify_schedule_runner(data_dir: &Path) {
    let key = normalize_dir_key(data_dir);
    let handle = {
        let map = runner_registry().lock().unwrap_or_else(|e| e.into_inner());
        map.get(&key).cloned()
    };
    if let Some(h) = handle {
        let (lock, cvar) = &*h.wake;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.wake_seq = guard.wake_seq.saturating_add(1);
        cvar.notify_all();
    }
}

/// Ensure an unattended background schedule runner OS thread is running for
/// `data_dir`. Idempotent: if already running, updates its poll interval and
/// wakes it cleanly.
pub fn ensure_schedule_runner(
    data_dir: &Path,
    poll_interval_ms: u64,
    resource_mode: ResourceMode,
) -> R<Value> {
    fs::create_dir_all(data_dir).map_err(|e| {
        format!(
            "Cannot create schedule runner data_dir {}: {e}",
            data_dir.display()
        )
    })?;
    let key = normalize_dir_key(data_dir);
    let poll_ms = clamp_poll_interval_ms(if poll_interval_ms == 0 {
        DEFAULT_SCHEDULE_POLL_MS
    } else {
        poll_interval_ms
    });

    let mut map = runner_registry().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = map.get(&key) {
        if existing.is_live() {
            {
                let mut rm = existing
                    .resource_mode
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                *rm = resource_mode;
            }
            {
                let (lock, cvar) = &*existing.wake;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                guard.poll_interval_ms = poll_ms;
                guard.wake_seq = guard.wake_seq.saturating_add(1);
                cvar.notify_all();
            }
            let mut status = existing.status_json();
            if let Some(obj) = status.as_object_mut() {
                obj.insert("already_running".into(), json!(true));
            }
            return Ok(status);
        }
    }

    let persisted = BroadcastState::load(&key).unwrap_or_default();
    let stop = Arc::new(AtomicBool::new(false));
    let wake = Arc::new((
        Mutex::new(RunnerWake {
            wake_seq: 0,
            poll_interval_ms: poll_ms,
            stop: false,
        }),
        Condvar::new(),
    ));
    let poll_count = Arc::new(AtomicU64::new(0));
    let auto_executed_count = Arc::new(AtomicU64::new(persisted.runner_auto_executed_count));
    let last_poll_epoch_sec = Arc::new(AtomicU64::new(persisted.runner_last_poll_epoch_sec));
    let last_run_epoch_sec = Arc::new(AtomicU64::new(persisted.runner_last_run_epoch_sec));
    let last_error: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let rm_arc = Arc::new(Mutex::new(resource_mode));

    let t_dir = key.clone();
    let t_stop = Arc::clone(&stop);
    let t_wake = Arc::clone(&wake);
    let t_poll_count = Arc::clone(&poll_count);
    let t_auto_exec = Arc::clone(&auto_executed_count);
    let t_last_poll = Arc::clone(&last_poll_epoch_sec);
    let t_last_run = Arc::clone(&last_run_epoch_sec);
    let t_last_err = Arc::clone(&last_error);
    let t_rm = Arc::clone(&rm_arc);

    let join = std::thread::Builder::new()
        .name("broadcast-schedule-runner".into())
        .spawn(move || {
            let mut retry_after: BTreeMap<String, Instant> = BTreeMap::new();
            let mut seen_seq = 0u64;
            while !t_stop.load(Ordering::Acquire) && !disc_os_ffi::fs::shutdown_requested() {
                let now = now_epoch_sec();
                let mode = *t_rm.lock().unwrap_or_else(|e| e.into_inner());
                let default_out = t_dir.join("broadcast");
                match run_due_schedules_internal(
                    &t_dir,
                    &default_out,
                    now,
                    mode,
                    Duration::from_secs(15),
                    true,
                    Some(&mut retry_after),
                ) {
                    Ok(report) => {
                        t_poll_count.fetch_add(1, Ordering::AcqRel);
                        t_last_poll.store(now, Ordering::Release);
                        if report.executed_count > 0 {
                            t_auto_exec.fetch_add(report.executed_count as u64, Ordering::AcqRel);
                            t_last_run.store(now, Ordering::Release);
                        }
                        if let Some(err_msg) = report.first_error {
                            *t_last_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err_msg);
                        } else if report.executed_count > 0 {
                            *t_last_err.lock().unwrap_or_else(|e| e.into_inner()) = None;
                        }
                    }
                    Err(err) => {
                        t_poll_count.fetch_add(1, Ordering::AcqRel);
                        t_last_poll.store(now, Ordering::Release);
                        // Active lease held by another caller is expected contention, not fatal.
                        if !err.contains("lease is active") {
                            *t_last_err.lock().unwrap_or_else(|e| e.into_inner()) = Some(err);
                        }
                    }
                }

                if t_stop.load(Ordering::Acquire) || disc_os_ffi::fs::shutdown_requested() {
                    break;
                }

                let next_due = {
                    let state_lock = state_mutex_for(&t_dir);
                    let _g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
                    BroadcastState::load(&t_dir).ok().and_then(|st| {
                        st.schedules
                            .iter()
                            .filter(|s| s.enabled && s.next_run_epoch_sec > 0)
                            .map(|s| s.next_run_epoch_sec)
                            .min()
                    })
                };

                let (lock, cvar) = &*t_wake;
                let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                if guard.stop || t_stop.load(Ordering::Acquire) {
                    break;
                }
                if guard.wake_seq != seen_seq {
                    seen_seq = guard.wake_seq;
                    retry_after.clear();
                    continue;
                }
                let poll_dur =
                    Duration::from_millis(clamp_poll_interval_ms(guard.poll_interval_ms));
                let sleep_dur = match next_due {
                    Some(due_sec) => {
                        let cur = now_epoch_sec();
                        if due_sec <= cur {
                            poll_dur
                        } else {
                            let until = Duration::from_secs(due_sec.saturating_sub(cur));
                            poll_dur
                                .min(until)
                                .max(Duration::from_millis(MIN_SCHEDULE_POLL_MS))
                        }
                    }
                    None => poll_dur,
                };
                let (new_guard, _) = cvar
                    .wait_timeout(guard, sleep_dur)
                    .unwrap_or_else(|e| e.into_inner());
                if new_guard.wake_seq != seen_seq {
                    seen_seq = new_guard.wake_seq;
                    retry_after.clear();
                }
            }
        })
        .map_err(|e| format!("Failed to spawn broadcast schedule runner thread: {e}"))?;

    let handle = Arc::new(ScheduleRunnerHandle {
        data_dir: key.clone(),
        stop,
        wake,
        poll_count,
        auto_executed_count,
        last_poll_epoch_sec,
        last_run_epoch_sec,
        last_error,
        resource_mode: rm_arc,
        thread: Mutex::new(Some(join)),
    });
    let mut status = handle.status_json();
    if let Some(obj) = status.as_object_mut() {
        obj.insert("already_running".into(), json!(false));
    }
    map.insert(key, handle);
    Ok(status)
}

/// Stop the background schedule runner thread for `data_dir`, joining it
/// cleanly before returning.
pub fn stop_schedule_runner(data_dir: &Path) -> Value {
    let key = normalize_dir_key(data_dir);
    let removed = {
        let mut map = runner_registry().lock().unwrap_or_else(|e| e.into_inner());
        map.remove(&key)
    };
    if let Some(handle) = removed {
        handle.stop.store(true, Ordering::Release);
        {
            let (lock, cvar) = &*handle.wake;
            let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
            guard.stop = true;
            guard.wake_seq = guard.wake_seq.saturating_add(1);
            cvar.notify_all();
        }
        let join = handle
            .thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(j) = join {
            let _ = j.join();
        }
        let mut status = handle.status_json();
        if let Some(obj) = status.as_object_mut() {
            obj.insert("was_running".into(), json!(true));
        }
        status
    } else {
        let mut status = schedule_runner_status(data_dir);
        if let Some(obj) = status.as_object_mut() {
            obj.insert("was_running".into(), json!(false));
        }
        status
    }
}

/// Stop and join all active background schedule runners in this process.
pub fn stop_all_schedule_runners() {
    let handles: Vec<Arc<ScheduleRunnerHandle>> = {
        let mut map = runner_registry().lock().unwrap_or_else(|e| e.into_inner());
        std::mem::take(&mut *map).into_values().collect()
    };
    for handle in &handles {
        handle.stop.store(true, Ordering::Release);
        let (lock, cvar) = &*handle.wake;
        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
        guard.stop = true;
        guard.wake_seq = guard.wake_seq.saturating_add(1);
        cvar.notify_all();
    }
    for handle in handles {
        let join = handle
            .thread
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .take();
        if let Some(j) = join {
            let _ = j.join();
        }
    }
}

struct DueRunOutcome {
    due_count: usize,
    executed_count: usize,
    results_json: Vec<Value>,
    first_error: Option<String>,
}

fn run_due_schedules_internal(
    data_dir: &Path,
    default_output_dir: &Path,
    now: u64,
    resource_mode: ResourceMode,
    timeout: Duration,
    from_background_runner: bool,
    mut retry_after: Option<&mut BTreeMap<String, Instant>>,
) -> R<DueRunOutcome> {
    let (max_parallel_workers, default_stream_cap, _) = resolve_resource_limits(resource_mode);
    let state_lock = state_mutex_for(data_dir);

    // Phase 1 (locked): check expiring lease, select due schedules, persist lease.
    let reqs: Vec<(String, String, PathBuf, RadioCaptureRequest)> = {
        let _guard = state_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = BroadcastState::load(data_dir)?;
        if state.schedule_lease_until_epoch > now {
            return Err(format!(
                "Scheduled station recording lease is active until {}",
                format_utc_timestamp(state.schedule_lease_until_epoch)
            ));
        }
        let now_instant = Instant::now();
        let due_indices: Vec<usize> = state
            .schedules
            .iter()
            .enumerate()
            .filter(|(_, s)| {
                if !s.enabled || s.next_run_epoch_sec == 0 || s.next_run_epoch_sec > now {
                    return false;
                }
                if let Some(ref map) = retry_after {
                    if map.get(&s.id).is_some_and(|&until| now_instant < until) {
                        return false;
                    }
                }
                true
            })
            .map(|(i, _)| i)
            .collect();

        if due_indices.is_empty() {
            return Ok(DueRunOutcome {
                due_count: 0,
                executed_count: 0,
                results_json: Vec::new(),
                first_error: None,
            });
        }

        let max_dur = due_indices
            .iter()
            .map(|&i| state.schedules[i].duration_seconds)
            .max()
            .unwrap_or(60);
        state.schedule_lease_until_epoch = now.saturating_add(max_dur.saturating_add(30));
        state.schedule_lease_owner_pid = std::process::id();
        if from_background_runner {
            state.runner_last_poll_epoch_sec = now;
        }
        state.save(data_dir)?;

        due_indices
            .iter()
            .map(|&i| {
                let s = &state.schedules[i];
                let out_d = if s.output_dir.trim().is_empty() {
                    default_output_dir.to_path_buf()
                } else {
                    PathBuf::from(&s.output_dir)
                };
                let genre = s
                    .station_id
                    .as_deref()
                    .and_then(|sid| state.stations.iter().find(|st| st.id == sid))
                    .map(|st| st.genre.clone())
                    .unwrap_or_default();
                let br = s
                    .station_id
                    .as_deref()
                    .and_then(|sid| state.stations.iter().find(|st| st.id == sid))
                    .map(|st| st.bitrate_kbps)
                    .unwrap_or(0);
                (
                    s.id.clone(),
                    s.schedule_kind.clone(),
                    out_d.clone(),
                    RadioCaptureRequest {
                        station_name: s.name.clone(),
                        stream_url: s.stream_url.clone(),
                        genre,
                        bitrate_kbps: br,
                        output_dir: out_d,
                        output_format: s.output_format.clone(),
                        duration_seconds: s.duration_seconds,
                        max_bytes: s.max_bytes.unwrap_or(default_stream_cap),
                        auto_split: s.auto_split,
                        acoustic_split: true,
                        write_tags: s.write_tags,
                        track_sheet: true,
                        timeout,
                    },
                )
            })
            .collect()
    };

    // Phase 2 (unlocked): capture all due radio streams in parallel respecting R16 workers.
    let due_count = reqs.len();
    let workers = reqs.len().min(max_parallel_workers).max(1);
    let mut exec_outcomes: Vec<(String, String, PathBuf, R<StationCaptureResult>)> =
        Vec::with_capacity(reqs.len());
    for batch in reqs.chunks(workers) {
        let batch_out: Vec<(String, String, PathBuf, R<StationCaptureResult>)> =
            std::thread::scope(|scope| {
                let handles: Vec<_> = batch
                    .iter()
                    .map(|(id, kind, out_d, req)| {
                        (
                            id.clone(),
                            kind.clone(),
                            out_d.clone(),
                            scope.spawn(|| capture_single_radio_station(req)),
                        )
                    })
                    .collect();
                handles
                    .into_iter()
                    .map(|(id, kind, out_d, h)| {
                        (
                            id,
                            kind,
                            out_d,
                            h.join().unwrap_or_else(|_| {
                                Err("Scheduled radio capture worker panicked".into())
                            }),
                        )
                    })
                    .collect()
            });
        exec_outcomes.extend(batch_out);
    }

    // Phase 3 (locked): reload latest state to preserve concurrent mutations, commit outcomes, release lease.
    let mut results_json = Vec::with_capacity(exec_outcomes.len());
    let mut executed_count = 0usize;
    let mut first_error = None;
    {
        let _guard = state_lock.lock().unwrap_or_else(|e| e.into_inner());
        let mut state = BroadcastState::load(data_dir)?;
        for (sched_id, sched_kind, sched_out_dir, outcome) in exec_outcomes {
            match outcome {
                Ok(cap) => {
                    executed_count += 1;
                    if let Some(ref mut map) = retry_after {
                        map.remove(&sched_id);
                    }
                    let wl = apply_wishlist_to_tracks(&mut state, &cap.tracks, &sched_out_dir);
                    let mut next_utc = None;
                    if let Some(s) = state.schedules.iter_mut().find(|s| s.id == sched_id) {
                        s.last_run_epoch_sec = now;
                        s.run_count = s.run_count.saturating_add(1);
                        if sched_kind == "once" {
                            s.enabled = false;
                            s.next_run_epoch_sec = 0;
                        } else {
                            s.next_run_epoch_sec =
                                next_weekly_occurrence(&s.weekdays, &s.time_of_day, now + 60)
                                    .unwrap_or(0);
                        }
                        next_utc = (s.next_run_epoch_sec > 0)
                            .then(|| format_utc_timestamp(s.next_run_epoch_sec));
                    }
                    results_json.push(json!({
                        "schedule_id": sched_id,
                        "schedule_kind": sched_kind,
                        "status": "completed",
                        "station": cap.station_name,
                        "tracks_saved": cap.tracks.len(),
                        "bytes_written": cap.bytes_written,
                        "wishlist_matches": wl,
                        "next_run_utc": next_utc,
                    }));
                }
                Err(err) => {
                    if first_error.is_none() {
                        first_error = Some(err.clone());
                    }
                    if let Some(ref mut map) = retry_after {
                        map.insert(
                            sched_id.clone(),
                            Instant::now() + Duration::from_secs(SCHEDULE_ERROR_BACKOFF_SECS),
                        );
                    }
                    results_json.push(json!({
                        "schedule_id": sched_id,
                        "schedule_kind": sched_kind,
                        "status": "failed",
                        "error": err,
                    }));
                }
            }
        }
        state.schedule_lease_until_epoch = 0;
        state.schedule_lease_owner_pid = 0;
        if from_background_runner {
            state.runner_last_poll_epoch_sec = now;
            if executed_count > 0 {
                state.runner_auto_executed_count = state
                    .runner_auto_executed_count
                    .saturating_add(executed_count as u64);
                state.runner_last_run_epoch_sec = now;
            }
        }
        state.save(data_dir)?;
    }

    Ok(DueRunOutcome {
        due_count,
        executed_count,
        results_json,
        first_error,
    })
}

// ---------------------------------------------------------------------------
// Path Hygiene & Sanitization
// ---------------------------------------------------------------------------

fn refuse_parent_segments(path: &Path, ctx: &str) -> R<()> {
    if path.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!("Invalid {ctx} path: '..' segments are not allowed"));
    }
    Ok(())
}

fn sanitize_name(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => ' ',
            c if c.is_control() => ' ',
            _ => c,
        })
        .collect();
    let compact = cleaned
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .trim_matches('.')
        .trim()
        .to_owned();
    if compact.is_empty() {
        fallback.to_owned()
    } else if compact.len() > 120 {
        compact.chars().take(120).collect()
    } else {
        compact
    }
}

fn validate_http_url(url: &str, ctx: &str) -> R<String> {
    let trimmed = url.trim();
    if trimmed.is_empty() {
        return Err(format!("Invalid {ctx}: URL must not be empty"));
    }
    let parsed = ParsedUrl::parse(trimmed)?;
    if !matches!(parsed.scheme.as_str(), "http" | "https") {
        return Err(format!("Invalid {ctx}: expected http:// or https:// URL"));
    }
    Ok(trimmed.to_owned())
}

// ---------------------------------------------------------------------------
// UTC Calendar & Schedule Math (Zero External Crates)
// ---------------------------------------------------------------------------

/// Civil date `(year, month 1..=12, day 1..=31)` from days since 1970-01-01.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = y + i64::from(m <= 2);
    (year, m as u32, d as u32)
}

/// Days since 1970-01-01 from civil date `(year, month 1..=12, day 1..=31)`.
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m_adj = if m > 2 { m - 3 } else { m + 9 } as u64;
    let doy = (153 * m_adj + 2) / 5 + u64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + (doe as i64) - 719_468
}

/// Weekday index `0 = mon .. 6 = sun` for days since 1970-01-01 (1970-01-01 was Thursday = 3).
fn weekday_index_from_days(days: i64) -> u8 {
    ((days + 3).rem_euclid(7)) as u8
}

pub fn format_utc_timestamp(epoch_sec: u64) -> String {
    let days = (epoch_sec / 86_400) as i64;
    let rem = epoch_sec % 86_400;
    let hour = rem / 3600;
    let min = (rem % 3600) / 60;
    let sec = rem % 60;
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}Z")
}

/// Parse ISO-8601 UTC timestamp `YYYY-MM-DDTHH:MM:SSZ` (or `YYYY-MM-DD HH:MM:SS`).
pub fn parse_utc_timestamp(raw: &str) -> R<u64> {
    let s = raw.trim().trim_end_matches('Z').trim_end_matches('z');
    let (date_part, time_part) = s
        .split_once('T')
        .or_else(|| s.split_once('t'))
        .or_else(|| s.split_once(' '))
        .ok_or_else(|| format!("Invalid UTC timestamp {raw:?} (expected YYYY-MM-DDTHH:MM:SSZ)"))?;
    let mut d_it = date_part.split('-');
    let y: i64 = d_it
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("Invalid year in {raw:?}"))?;
    let m: u32 = d_it
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("Invalid month in {raw:?}"))?;
    let d: u32 = d_it
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("Invalid day in {raw:?}"))?;
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return Err(format!("Calendar date out of range in {raw:?}"));
    }
    let mut t_it = time_part.split(':');
    let hh: u64 = t_it
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("Invalid hour in {raw:?}"))?;
    let mm: u64 = t_it
        .next()
        .and_then(|v| v.parse().ok())
        .ok_or_else(|| format!("Invalid minute in {raw:?}"))?;
    let ss: u64 = t_it
        .next()
        .map(|v| v.split('.').next().unwrap_or(v).parse::<u64>())
        .transpose()
        .map_err(|_| format!("Invalid second in {raw:?}"))?
        .unwrap_or(0);
    if hh >= 24 || mm >= 60 || ss >= 60 {
        return Err(format!("Clock time out of range in {raw:?}"));
    }
    let days = days_from_civil(y, m, d);
    if days < 0 {
        return Err(format!(
            "Timestamp before 1970-01-01 is unsupported: {raw:?}"
        ));
    }
    Ok((days as u64) * 86_400 + hh * 3600 + mm * 60 + ss)
}

fn parse_weekday_token(raw: &str) -> R<(&'static str, u8)> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "mon" | "monday" | "1" => Ok(("mon", 0)),
        "tue" | "tues" | "tuesday" | "2" => Ok(("tue", 1)),
        "wed" | "wednesday" | "3" => Ok(("wed", 2)),
        "thu" | "thur" | "thurs" | "thursday" | "4" => Ok(("thu", 3)),
        "fri" | "friday" | "5" => Ok(("fri", 4)),
        "sat" | "saturday" | "6" => Ok(("sat", 5)),
        "sun" | "sunday" | "0" | "7" => Ok(("sun", 6)),
        other => Err(format!(
            "Invalid weekday {other:?} (expected mon, tue, wed, thu, fri, sat, or sun)"
        )),
    }
}

fn parse_time_of_day(raw: &str) -> R<(u64, u64, u64)> {
    let parts: Vec<&str> = raw.trim().split(':').collect();
    if parts.len() < 2 || parts.len() > 3 {
        return Err(format!(
            "Invalid time_of_day {raw:?} (expected HH:MM or HH:MM:SS)"
        ));
    }
    let hh: u64 = parts[0]
        .parse()
        .map_err(|_| format!("Invalid hour in time_of_day {raw:?}"))?;
    let mm: u64 = parts[1]
        .parse()
        .map_err(|_| format!("Invalid minute in time_of_day {raw:?}"))?;
    let ss: u64 = if parts.len() == 3 {
        parts[2]
            .parse()
            .map_err(|_| format!("Invalid second in time_of_day {raw:?}"))?
    } else {
        0
    };
    if hh >= 24 || mm >= 60 || ss >= 60 {
        return Err(format!("time_of_day out of range: {raw:?}"));
    }
    Ok((hh, mm, ss))
}

/// Compute the earliest UTC epoch `>= from_epoch_sec` matching any of `weekdays`
/// at `time_of_day`.
pub fn next_weekly_occurrence(
    weekdays: &[String],
    time_of_day: &str,
    from_epoch_sec: u64,
) -> R<u64> {
    let (hh, mm, ss) = parse_time_of_day(time_of_day)?;
    let sec_of_day = hh * 3600 + mm * 60 + ss;
    let mut allowed = [false; 7];
    for w in weekdays {
        let (_, idx) = parse_weekday_token(w)?;
        allowed[usize::from(idx)] = true;
    }
    if !allowed.iter().any(|&b| b) {
        return Err("Weekly schedule requires at least one weekday".into());
    }
    let start_day = (from_epoch_sec / 86_400) as i64;
    for delta in 0..=8i64 {
        let cand_day = start_day + delta;
        let wd = weekday_index_from_days(cand_day);
        if allowed[usize::from(wd)] {
            let cand_epoch = (cand_day as u64) * 86_400 + sec_of_day;
            if cand_epoch >= from_epoch_sec {
                return Ok(cand_epoch);
            }
        }
    }
    Err("Failed to resolve next weekly schedule timestamp".into())
}

// ---------------------------------------------------------------------------
// Radio Directory & Playlist Parsers (JSON, Icecast, M3U, PLS, XSPF)
// ---------------------------------------------------------------------------

pub fn parse_radio_directory(body: &[u8], base_url: &str) -> R<Vec<RadioStation>> {
    let text = String::from_utf8_lossy(body);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') || trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            let mut stations = Vec::new();
            // 1. Icecast status-json.xsl: {"icestats": {"source": [...] or {...}}}
            if let Some(src) = val.pointer("/icestats/source") {
                let items: Vec<&Value> = match src {
                    Value::Array(arr) => arr.iter().collect(),
                    Value::Object(_) => vec![src],
                    _ => Vec::new(),
                };
                for (i, item) in items.into_iter().enumerate() {
                    let listen = item
                        .get("listenurl")
                        .or_else(|| item.get("url"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if listen.is_empty() {
                        continue;
                    }
                    let stream_url =
                        resolve_url(base_url, listen).unwrap_or_else(|_| listen.to_owned());
                    let name = item
                        .get("server_name")
                        .or_else(|| item.get("name"))
                        .and_then(Value::as_str)
                        .unwrap_or("Radio Station")
                        .trim()
                        .to_owned();
                    let genre = item
                        .get("genre")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_owned();
                    let bitrate_kbps = item
                        .get("bitrate")
                        .or_else(|| item.get("ice-bitrate"))
                        .and_then(|v| {
                            v.as_u64()
                                .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                        })
                        .unwrap_or(0) as u32;
                    let codec = item
                        .get("server_type")
                        .or_else(|| item.get("codec"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_owned();
                    stations.push(RadioStation {
                        id: format!("disc-ice-{}", i + 1),
                        name,
                        stream_url,
                        genre,
                        country: String::new(),
                        language: String::new(),
                        codec,
                        bitrate_kbps,
                        homepage: item
                            .get("server_url")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                    });
                }
                return Ok(stations);
            }
            // 2. Generic JSON array or {"stations": [...]}
            let arr_opt = val
                .as_array()
                .or_else(|| val.get("stations").and_then(Value::as_array));
            if let Some(arr) = arr_opt {
                for (i, item) in arr.iter().enumerate() {
                    let raw_url = item
                        .get("stream_url")
                        .or_else(|| item.get("url_resolved"))
                        .or_else(|| item.get("url"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if raw_url.is_empty() {
                        continue;
                    }
                    let stream_url =
                        resolve_url(base_url, raw_url).unwrap_or_else(|_| raw_url.to_owned());
                    stations.push(RadioStation {
                        id: item
                            .get("id")
                            .or_else(|| item.get("stationuuid"))
                            .and_then(Value::as_str)
                            .map(str::to_owned)
                            .unwrap_or_else(|| format!("disc-{}", i + 1)),
                        name: item
                            .get("name")
                            .or_else(|| item.get("title"))
                            .and_then(Value::as_str)
                            .unwrap_or("Radio Station")
                            .trim()
                            .to_owned(),
                        stream_url,
                        genre: item
                            .get("genre")
                            .or_else(|| item.get("tags"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_owned(),
                        country: item
                            .get("country")
                            .or_else(|| item.get("countrycode"))
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_owned(),
                        language: item
                            .get("language")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_owned(),
                        codec: item
                            .get("codec")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_owned(),
                        bitrate_kbps: item
                            .get("bitrate_kbps")
                            .or_else(|| item.get("bitrate"))
                            .and_then(|v| {
                                v.as_u64()
                                    .or_else(|| v.as_str().and_then(|s| s.parse().ok()))
                            })
                            .unwrap_or(0) as u32,
                        homepage: item
                            .get("homepage")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .trim()
                            .to_owned(),
                    });
                }
                return Ok(stations);
            }
        }
    }

    // 3. PLS playlist (`[playlist]` / `File1=...` / `Title1=...`)
    if trimmed.to_ascii_lowercase().contains("[playlist]") {
        let mut files: std::collections::BTreeMap<usize, String> =
            std::collections::BTreeMap::new();
        let mut titles: std::collections::BTreeMap<usize, String> =
            std::collections::BTreeMap::new();
        for line in trimmed.lines() {
            let line = line.trim();
            if let Some((k, v)) = line.split_once('=') {
                let kl = k.trim().to_ascii_lowercase();
                if let Some(num) = kl
                    .strip_prefix("file")
                    .and_then(|n| n.parse::<usize>().ok())
                {
                    files.insert(num, v.trim().to_owned());
                } else if let Some(num) = kl
                    .strip_prefix("title")
                    .and_then(|n| n.parse::<usize>().ok())
                {
                    titles.insert(num, v.trim().to_owned());
                }
            }
        }
        let mut stations = Vec::new();
        for (idx, raw_url) in files {
            let stream_url = resolve_url(base_url, &raw_url).unwrap_or(raw_url);
            let name = titles
                .get(&idx)
                .cloned()
                .unwrap_or_else(|| format!("Station {idx}"));
            stations.push(RadioStation {
                id: format!("pls-{idx}"),
                name,
                stream_url,
                genre: String::new(),
                country: String::new(),
                language: String::new(),
                codec: String::new(),
                bitrate_kbps: 0,
                homepage: String::new(),
            });
        }
        return Ok(stations);
    }

    // 4. XSPF XML (`<track><location>...</location><title>...</title></track>`)
    if trimmed.contains("<track") && trimmed.contains("<location") {
        let mut stations = Vec::new();
        for (i, block) in extract_xml_blocks(trimmed, "track").into_iter().enumerate() {
            let Some(loc) = extract_xml_tag_text(&block, "location") else {
                continue;
            };
            let loc = xml_unescape(loc.trim());
            if loc.is_empty() {
                continue;
            }
            let stream_url = resolve_url(base_url, &loc).unwrap_or(loc);
            let name = extract_xml_tag_text(&block, "title")
                .map(|t| xml_unescape(t.trim()))
                .filter(|t| !t.is_empty())
                .unwrap_or_else(|| format!("Station {}", i + 1));
            stations.push(RadioStation {
                id: format!("xspf-{}", i + 1),
                name,
                stream_url,
                genre: extract_xml_tag_text(&block, "annotation")
                    .map(|t| xml_unescape(t.trim()))
                    .unwrap_or_default(),
                country: String::new(),
                language: String::new(),
                codec: String::new(),
                bitrate_kbps: 0,
                homepage: String::new(),
            });
        }
        return Ok(stations);
    }

    // 5. M3U / M3U8 radio playlist (`#EXTINF:-1,Station Name` followed by URL)
    let mut stations = Vec::new();
    let mut pending_title: Option<String> = None;
    for line in trimmed.lines() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(rest) = line.strip_prefix("#EXTINF:") {
            if let Some((_, name)) = rest.split_once(',') {
                let n = name.trim();
                if !n.is_empty() {
                    pending_title = Some(n.to_owned());
                }
            }
            continue;
        }
        if line.starts_with('#') {
            continue;
        }
        let stream_url = resolve_url(base_url, line).unwrap_or_else(|_| line.to_owned());
        let name = pending_title
            .take()
            .unwrap_or_else(|| format!("Station {}", stations.len() + 1));
        stations.push(RadioStation {
            id: format!("m3u-{}", stations.len() + 1),
            name,
            stream_url,
            genre: String::new(),
            country: String::new(),
            language: String::new(),
            codec: String::new(),
            bitrate_kbps: 0,
            homepage: String::new(),
        });
    }
    Ok(stations)
}

// ---------------------------------------------------------------------------
// Pure-Rust XML / RSS / Atom / OPML Parsers (Zero External XML Crates)
// ---------------------------------------------------------------------------

fn xml_unescape(s: &str) -> String {
    let mut out = s
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'");
    if let Some(inner) = out
        .strip_prefix("<![CDATA[")
        .and_then(|v| v.strip_suffix("]]>"))
    {
        out = inner.to_owned();
    }
    out
}

fn extract_xml_blocks(xml: &str, tag: &str) -> Vec<String> {
    let lower = xml.to_ascii_lowercase();
    let open_pat = format!("<{}", tag.to_ascii_lowercase());
    let close_pat = format!("</{}>", tag.to_ascii_lowercase());
    let mut blocks = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = lower[cursor..].find(&open_pat) {
        let start = cursor + rel;
        let after_name = start + open_pat.len();
        let next_ch = lower.as_bytes().get(after_name).copied().unwrap_or(b' ');
        if !matches!(next_ch, b'>' | b' ' | b'\t' | b'\r' | b'\n' | b'/') {
            cursor = after_name;
            continue;
        }
        let Some(gt_rel) = lower[after_name..].find('>') else {
            break;
        };
        let open_end = after_name + gt_rel + 1;
        if xml.as_bytes().get(open_end.saturating_sub(2)) == Some(&b'/') {
            blocks.push(xml[start..open_end].to_owned());
            cursor = open_end;
            continue;
        }
        let Some(end_rel) = lower[open_end..].find(&close_pat) else {
            break;
        };
        let close_start = open_end + end_rel;
        blocks.push(xml[open_end..close_start].to_owned());
        cursor = close_start + close_pat.len();
    }
    blocks
}

fn extract_xml_tag_text(xml: &str, tag: &str) -> Option<String> {
    extract_xml_blocks(xml, tag)
        .into_iter()
        .next()
        .map(|s| xml_unescape(s.trim()))
}

fn parse_xml_attr(tag_slice: &str, attr_name: &str) -> Option<String> {
    let lower = tag_slice.to_ascii_lowercase();
    let needle = format!("{}=", attr_name.to_ascii_lowercase());
    let mut search_from = 0usize;
    while let Some(pos) = lower[search_from..].find(&needle) {
        let abs = search_from + pos;
        let prev_ok = abs == 0
            || matches!(
                lower.as_bytes()[abs - 1],
                b' ' | b'\t' | b'\r' | b'\n' | b'<'
            );
        if !prev_ok {
            search_from = abs + needle.len();
            continue;
        }
        let val_start = abs + needle.len();
        let rest = &tag_slice[val_start..];
        let mut chars = rest.chars();
        let quote = chars.next()?;
        if quote == '"' || quote == '\'' {
            let after_q = &rest[quote.len_utf8()..];
            let end = after_q.find(quote)?;
            return Some(xml_unescape(&after_q[..end]));
        }
        return None;
    }
    None
}

fn find_xml_open_tags<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let lower = xml.to_ascii_lowercase();
    let open_pat = format!("<{}", tag.to_ascii_lowercase());
    let mut out = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = lower[cursor..].find(&open_pat) {
        let start = cursor + rel;
        let after_name = start + open_pat.len();
        let next_ch = lower.as_bytes().get(after_name).copied().unwrap_or(b' ');
        if !matches!(next_ch, b'>' | b' ' | b'\t' | b'\r' | b'\n' | b'/') {
            cursor = after_name;
            continue;
        }
        let Some(gt_rel) = lower[after_name..].find('>') else {
            break;
        };
        let end = after_name + gt_rel + 1;
        out.push(&xml[start..end]);
        cursor = end;
    }
    out
}

/// Parse an RSS 2.0 or Atom 1.0 podcast feed into show metadata and episodes.
pub fn parse_podcast_feed(xml_bytes: &[u8], base_url: &str) -> R<ParsedPodcastFeed> {
    let xml = String::from_utf8_lossy(xml_bytes);
    let lower = xml.to_ascii_lowercase();
    if lower.contains("<rss") || lower.contains("<channel") {
        let channel = extract_xml_blocks(&xml, "channel")
            .into_iter()
            .next()
            .unwrap_or_else(|| xml.to_string());
        let header_slice = channel
            .find("<item")
            .or_else(|| channel.find("<ITEM"))
            .map(|i| &channel[..i])
            .unwrap_or(&channel);
        let title = extract_xml_tag_text(header_slice, "title")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Podcast".to_owned());
        let author = extract_xml_tag_text(header_slice, "itunes:author")
            .or_else(|| extract_xml_tag_text(header_slice, "author"))
            .or_else(|| extract_xml_tag_text(header_slice, "managingEditor"))
            .unwrap_or_default();
        let description = extract_xml_tag_text(header_slice, "description").unwrap_or_default();
        let genre = find_xml_open_tags(header_slice, "itunes:category")
            .into_iter()
            .find_map(|t| parse_xml_attr(t, "text"))
            .or_else(|| extract_xml_tag_text(header_slice, "category"))
            .unwrap_or_else(|| "Podcast".to_owned());

        let mut episodes = Vec::new();
        for (idx, item) in extract_xml_blocks(&channel, "item").into_iter().enumerate() {
            let enc_tag = find_xml_open_tags(&item, "enclosure").into_iter().next();
            let Some(enc_url_raw) = enc_tag.and_then(|t| parse_xml_attr(t, "url")) else {
                continue;
            };
            let enclosure_url = resolve_url(base_url, enc_url_raw.trim())
                .unwrap_or_else(|_| enc_url_raw.trim().to_owned());
            let mime_type = enc_tag
                .and_then(|t| parse_xml_attr(t, "type"))
                .unwrap_or_else(|| "audio/mpeg".to_owned());
            let length_bytes = enc_tag
                .and_then(|t| parse_xml_attr(t, "length"))
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let ep_title = extract_xml_tag_text(&item, "title")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Episode {}", idx + 1));
            let guid = extract_xml_tag_text(&item, "guid")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| enclosure_url.clone());
            let pub_date = extract_xml_tag_text(&item, "pubDate").unwrap_or_default();
            let duration = extract_xml_tag_text(&item, "itunes:duration").unwrap_or_default();
            let episode_number = extract_xml_tag_text(&item, "itunes:episode")
                .and_then(|s| s.parse::<u16>().ok())
                .or(Some((idx + 1) as u16));
            let season_number =
                extract_xml_tag_text(&item, "itunes:season").and_then(|s| s.parse::<u16>().ok());
            episodes.push(PodcastEpisode {
                guid,
                title: ep_title,
                enclosure_url,
                mime_type,
                length_bytes,
                pub_date,
                duration,
                episode_number,
                season_number,
            });
        }
        return Ok(ParsedPodcastFeed {
            title,
            author,
            genre,
            description,
            episodes,
        });
    }

    if lower.contains("<feed") {
        let header_slice = xml
            .find("<entry")
            .or_else(|| xml.find("<ENTRY"))
            .map(|i| &xml[..i])
            .unwrap_or(&xml);
        let title = extract_xml_tag_text(header_slice, "title")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Podcast".to_owned());
        let author = extract_xml_tag_text(header_slice, "name")
            .or_else(|| extract_xml_tag_text(header_slice, "author"))
            .unwrap_or_default();
        let description = extract_xml_tag_text(header_slice, "subtitle").unwrap_or_default();
        let mut episodes = Vec::new();
        for (idx, entry) in extract_xml_blocks(&xml, "entry").into_iter().enumerate() {
            let link_tag = find_xml_open_tags(&entry, "link").into_iter().find(|t| {
                parse_xml_attr(t, "rel").is_some_and(|r| r.eq_ignore_ascii_case("enclosure"))
            });
            let Some(href_raw) = link_tag.and_then(|t| parse_xml_attr(t, "href")) else {
                continue;
            };
            let enclosure_url = resolve_url(base_url, href_raw.trim())
                .unwrap_or_else(|_| href_raw.trim().to_owned());
            let mime_type = link_tag
                .and_then(|t| parse_xml_attr(t, "type"))
                .unwrap_or_else(|| "audio/mpeg".to_owned());
            let length_bytes = link_tag
                .and_then(|t| parse_xml_attr(t, "length"))
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let ep_title = extract_xml_tag_text(&entry, "title")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Episode {}", idx + 1));
            let guid = extract_xml_tag_text(&entry, "id")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| enclosure_url.clone());
            let pub_date = extract_xml_tag_text(&entry, "updated")
                .or_else(|| extract_xml_tag_text(&entry, "published"))
                .unwrap_or_default();
            episodes.push(PodcastEpisode {
                guid,
                title: ep_title,
                enclosure_url,
                mime_type,
                length_bytes,
                pub_date,
                duration: String::new(),
                episode_number: Some((idx + 1) as u16),
                season_number: None,
            });
        }
        return Ok(ParsedPodcastFeed {
            title,
            author,
            genre: "Podcast".to_owned(),
            description,
            episodes,
        });
    }

    Err("Unrecognized podcast feed format (expected RSS 2.0 or Atom 1.0 XML)".into())
}

/// Parse podcast directory entries from JSON or OPML XML.
pub fn parse_podcast_directory(body: &[u8], base_url: &str) -> R<Vec<Value>> {
    let text = String::from_utf8_lossy(body);
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.starts_with('[') || trimmed.starts_with('{') {
        if let Ok(val) = serde_json::from_str::<Value>(trimmed) {
            let arr_opt = val
                .as_array()
                .or_else(|| val.get("podcasts").and_then(Value::as_array))
                .or_else(|| val.get("feeds").and_then(Value::as_array));
            if let Some(arr) = arr_opt {
                let mut out = Vec::new();
                for item in arr {
                    let raw_feed = item
                        .get("feed_url")
                        .or_else(|| item.get("url"))
                        .or_else(|| item.get("xml_url"))
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if raw_feed.is_empty() {
                        continue;
                    }
                    let feed_url =
                        resolve_url(base_url, raw_feed).unwrap_or_else(|_| raw_feed.to_owned());
                    out.push(json!({
                        "title": item.get("title").or_else(|| item.get("name")).and_then(Value::as_str).unwrap_or("Podcast"),
                        "feed_url": feed_url,
                        "author": item.get("author").and_then(Value::as_str).unwrap_or(""),
                        "genre": item.get("genre").or_else(|| item.get("category")).and_then(Value::as_str).unwrap_or("Podcast"),
                        "description": item.get("description").and_then(Value::as_str).unwrap_or(""),
                    }));
                }
                return Ok(out);
            }
        }
    }
    if trimmed.to_ascii_lowercase().contains("<opml")
        || trimmed.to_ascii_lowercase().contains("<outline")
    {
        let mut out = Vec::new();
        for tag in find_xml_open_tags(trimmed, "outline") {
            let Some(xml_url) = parse_xml_attr(tag, "xmlUrl") else {
                continue;
            };
            let feed_url =
                resolve_url(base_url, xml_url.trim()).unwrap_or_else(|_| xml_url.trim().to_owned());
            let title = parse_xml_attr(tag, "title")
                .or_else(|| parse_xml_attr(tag, "text"))
                .unwrap_or_else(|| "Podcast".to_owned());
            out.push(json!({
                "title": title,
                "feed_url": feed_url,
                "author": "",
                "genre": parse_xml_attr(tag, "category").unwrap_or_else(|| "Podcast".to_owned()),
                "description": parse_xml_attr(tag, "description").unwrap_or_default(),
            }));
        }
        return Ok(out);
    }
    // Single RSS/Atom feed directly supplied as discovery URL.
    if let Ok(feed) = parse_podcast_feed(body, base_url) {
        return Ok(vec![json!({
            "title": feed.title,
            "feed_url": base_url,
            "author": feed.author,
            "genre": feed.genre,
            "description": feed.description,
            "episode_count": feed.episodes.len(),
        })]);
    }
    Err("Unrecognized podcast directory format (expected JSON, OPML, RSS, or Atom)".into())
}

// ---------------------------------------------------------------------------
// Pure-Rust ICY HTTP/HTTPS Radio Stream Capture & Demuxer
// ---------------------------------------------------------------------------

enum StreamTransport {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for StreamTransport {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for StreamTransport {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.write(buf),
            Self::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::Plain(s) => s.flush(),
            Self::Tls(s) => s.flush(),
        }
    }
}

#[derive(Clone, Debug)]
struct IcyStreamHeaders {
    station_name: String,
    genre: String,
    bitrate_kbps: u32,
    content_type: String,
    metaint: Option<usize>,
}

#[derive(Clone, Debug)]
struct CapturedRadioSegment {
    artist: String,
    title: String,
    audio_bytes: Vec<u8>,
}

/// Parse `StreamTitle='Artist - Title';StreamUrl='...';` from an ICY metadata frame.
pub fn parse_icy_stream_title(meta_block: &[u8]) -> Option<(String, String)> {
    let text = String::from_utf8_lossy(meta_block);
    let trimmed = text.trim_end_matches('\0').trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_ascii_lowercase();
    let idx = lower.find("streamtitle=")?;
    let rest = &trimmed[idx + "streamtitle=".len()..];
    let raw_title = if let Some(after_q) = rest.strip_prefix('\'') {
        let end = after_q
            .find("';")
            .or_else(|| after_q.rfind('\''))
            .unwrap_or(after_q.len());
        &after_q[..end]
    } else if let Some(after_q) = rest.strip_prefix('"') {
        let end = after_q
            .find("\";")
            .or_else(|| after_q.rfind('"'))
            .unwrap_or(after_q.len());
        &after_q[..end]
    } else {
        rest.split(';').next().unwrap_or(rest)
    };
    let clean = raw_title.trim();
    if clean.is_empty() {
        return None;
    }
    if let Some((artist, title)) = clean.split_once(" - ") {
        let a = artist.trim();
        let t = title.trim();
        if !a.is_empty() && !t.is_empty() {
            return Some((a.to_owned(), t.to_owned()));
        }
    }
    Some(("Unknown Artist".to_owned(), clean.to_owned()))
}

fn extension_for_mime(mime: &str, bytes: &[u8]) -> &'static str {
    if let Some(fmt) = detect_format(bytes) {
        return match fmt {
            InputFormat::Wav => "wav",
            InputFormat::Flac => "flac",
            InputFormat::Mp3 => "mp3",
            InputFormat::Ogg => match detect_ogg_codec(bytes) {
                Some("opus") => "opus",
                Some("flac") => "flac",
                _ => "ogg",
            },
            InputFormat::Mp4 => "m4a",
            InputFormat::Aiff => "aiff",
            InputFormat::Mkv => "mka",
        };
    }
    let m = mime.to_ascii_lowercase();
    if m.contains("flac") {
        "flac"
    } else if m.contains("ogg") || m.contains("vorbis") {
        "ogg"
    } else if m.contains("opus") {
        "opus"
    } else if m.contains("aac") || m.contains("mp4") || m.contains("m4a") {
        "m4a"
    } else if m.contains("wav") || m.contains("wave") {
        "wav"
    } else {
        "mp3"
    }
}

fn open_icy_stream(
    url: &str,
    timeout: Duration,
) -> R<(StreamTransport, IcyStreamHeaders, Vec<u8>)> {
    let mut current = validate_http_url(url, "stream_url")?;
    for _hop in 0..6 {
        let parsed = ParsedUrl::parse(&current)?;
        let mut conn = if parsed.scheme == "https" {
            StreamTransport::Tls(disc_os_ffi::tls_http::TlsStream::connect(
                &parsed.host,
                parsed.port,
                timeout,
                false,
            )?)
        } else {
            let addr = format!("{}:{}", parsed.host, parsed.port)
                .to_socket_addrs()
                .map_err(|e| format!("DNS resolution failed for {}: {e}", parsed.host))?
                .next()
                .ok_or_else(|| format!("No socket address resolved for {}", parsed.host))?;
            let stream = TcpStream::connect_timeout(&addr, timeout)
                .map_err(|e| format!("Connect failed to {current}: {e}"))?;
            let _ = stream.set_read_timeout(Some(timeout));
            let _ = stream.set_write_timeout(Some(timeout));
            StreamTransport::Plain(stream)
        };

        let host_hdr = if (parsed.scheme == "http" && parsed.port == 80)
            || (parsed.scheme == "https" && parsed.port == 443)
        {
            parsed.host.clone()
        } else {
            format!("{}:{}", parsed.host, parsed.port)
        };
        let req = format!(
            "GET {} HTTP/1.1\r\nHost: {host_hdr}\r\nIcy-MetaData: 1\r\nAccept: */*\r\nConnection: close\r\n\r\n",
            parsed.path
        );
        conn.write_all(req.as_bytes())
            .map_err(|e| format!("Failed sending radio stream request: {e}"))?;
        conn.flush()
            .map_err(|e| format!("Failed flushing radio stream request: {e}"))?;

        let mut hdr_buf = Vec::with_capacity(2048);
        let mut tmp = [0u8; 1024];
        let header_end = loop {
            if hdr_buf.len() > 32 * 1024 {
                return Err(format!(
                    "Radio stream response header exceeded 32 KiB for {current}"
                ));
            }
            let n = conn
                .read(&mut tmp)
                .map_err(|e| format!("Failed reading radio stream header from {current}: {e}"))?;
            if n == 0 {
                return Err(format!(
                    "Radio stream closed before sending headers: {current}"
                ));
            }
            hdr_buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = hdr_buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break pos;
            }
        };
        let leftover = hdr_buf[header_end + 4..].to_vec();
        let hdr_text = String::from_utf8_lossy(&hdr_buf[..header_end]);
        let mut lines = hdr_text.lines();
        let status_line = lines.next().ok_or("Empty radio response status line")?;
        let status_code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("Invalid radio response status line: {status_line}"))?;

        let mut location = None;
        let mut station_name = String::new();
        let mut genre = String::new();
        let mut bitrate_kbps = 0u32;
        let mut content_type = "audio/mpeg".to_owned();
        let mut metaint = None;

        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let kl = k.trim().to_ascii_lowercase();
                let val = v.trim();
                match kl.as_str() {
                    "location" => location = Some(val.to_owned()),
                    "icy-name" => station_name = val.to_owned(),
                    "icy-genre" => genre = val.to_owned(),
                    "icy-br" => bitrate_kbps = val.parse::<u32>().unwrap_or(0),
                    "content-type" => content_type = val.to_owned(),
                    "icy-metaint" => {
                        metaint = val.parse::<usize>().ok().filter(|&n| n > 0);
                    }
                    _ => {}
                }
            }
        }

        if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
            if let Some(loc) = location {
                current = resolve_url(&current, &loc)?;
                continue;
            }
        }
        if !(200..300).contains(&status_code) {
            return Err(format!(
                "Radio stream returned HTTP {status_code} for {current}"
            ));
        }

        return Ok((
            conn,
            IcyStreamHeaders {
                station_name,
                genre,
                bitrate_kbps,
                content_type,
                metaint,
            },
            leftover,
        ));
    }
    Err(format!("Too many redirects opening radio stream {url}"))
}

#[derive(Clone, Debug)]
struct RadioCaptureRequest {
    station_name: String,
    stream_url: String,
    genre: String,
    bitrate_kbps: u32,
    output_dir: PathBuf,
    output_format: String,
    duration_seconds: u64,
    max_bytes: usize,
    auto_split: bool,
    acoustic_split: bool,
    write_tags: bool,
    track_sheet: bool,
    timeout: Duration,
}

#[derive(Clone, Debug)]
struct SavedRadioTrack {
    index: usize,
    station: String,
    artist: String,
    title: String,
    genre: String,
    bitrate_kbps: u32,
    path: PathBuf,
    bytes: u64,
    format: String,
    tagged: bool,
    split_source: String,
}

#[derive(Clone, Debug)]
struct StationCaptureResult {
    station_name: String,
    stream_url: String,
    genre: String,
    bitrate_kbps: u32,
    icy_metaint: Option<usize>,
    bytes_received: u64,
    bytes_written: u64,
    tracks: Vec<SavedRadioTrack>,
    track_sheet_path: Option<PathBuf>,
}

fn write_radio_track_file(
    raw_audio: &[u8],
    content_type: &str,
    req: &RadioCaptureRequest,
    station_name: &str,
    artist: &str,
    title: &str,
    genre: &str,
    track_number: u16,
    track_total: u16,
    split_source: &str,
) -> R<SavedRadioTrack> {
    let station_dir = sanitize_name(station_name, "Radio Station");
    let artist_dir = sanitize_name(artist, "Unknown Artist");
    let title_stem = sanitize_name(title, &format!("Track {track_number:02}"));

    let tags = if req.write_tags {
        TrackTags {
            title: Some(title.to_owned()),
            artist: Some(artist.to_owned()),
            album_artist: Some(station_name.to_owned()),
            album: Some(station_name.to_owned()),
            track_number: Some(track_number),
            track_total: Some(track_total),
            genre: (!genre.is_empty()).then(|| genre.to_owned()),
            ..TrackTags::default()
        }
    } else {
        TrackTags::default()
    };

    let dest_dir = req
        .output_dir
        .join("Radio")
        .join(&station_dir)
        .join(&artist_dir);
    fs::create_dir_all(&dest_dir).map_err(|e| {
        format!(
            "Cannot create radio output folder {}: {e}",
            dest_dir.display()
        )
    })?;

    let req_fmt = req.output_format.trim().to_ascii_lowercase();
    let detected = detect_format(raw_audio);
    let (ext, final_bytes, tagged) = if req_fmt == "source" || req_fmt.is_empty() {
        let ext = extension_for_mime(content_type, raw_audio).to_owned();
        if req.write_tags && ext == "mp3" {
            let tagged_bytes = prepend_id3v2(raw_audio.to_vec(), &tags);
            (ext, tagged_bytes, true)
        } else if req.write_tags {
            if let Some(in_fmt) = detected {
                let dummy_path = PathBuf::from(format!("track.{ext}"));
                let src_codec = if in_fmt == InputFormat::Ogg {
                    detect_ogg_codec(raw_audio)
                } else {
                    None
                };
                if let (Ok(pcm), Ok(out_fmt)) = (
                    decode_input(in_fmt, raw_audio, &dummy_path),
                    resolve_output_format(OutputFormat::Source, in_fmt, src_codec),
                ) {
                    if let Ok(rendered) = render_output(out_fmt, &pcm, &tags, req.bitrate_kbps) {
                        (out_fmt.extension().to_owned(), rendered, true)
                    } else {
                        (ext, raw_audio.to_vec(), false)
                    }
                } else {
                    (ext, raw_audio.to_vec(), false)
                }
            } else {
                (ext, raw_audio.to_vec(), false)
            }
        } else {
            (ext, raw_audio.to_vec(), false)
        }
    } else {
        let in_fmt = detected.ok_or_else(|| {
            format!(
                "Cannot transcode radio segment to {req_fmt}: unrecognized input audio format ({content_type})"
            )
        })?;
        let dummy_path = PathBuf::from(format!(
            "track.{}",
            extension_for_mime(content_type, raw_audio)
        ));
        let pcm = decode_input(in_fmt, raw_audio, &dummy_path)?;
        let requested_fmt = OutputFormat::from_option(&req_fmt)?;
        let src_codec = if in_fmt == InputFormat::Ogg {
            detect_ogg_codec(raw_audio)
        } else {
            None
        };
        let out_fmt = resolve_output_format(requested_fmt, in_fmt, src_codec)?;
        let rendered = render_output(out_fmt, &pcm, &tags, req.bitrate_kbps)?;
        let did_tag = req.write_tags && !matches!(out_fmt, OutputFormat::Wav);
        (out_fmt.extension().to_owned(), rendered, did_tag)
    };

    let filename = format!("{track_number:02} - {title_stem}.{ext}");
    let out_path = dest_dir.join(filename);
    fs::write(&out_path, &final_bytes)
        .map_err(|e| format!("Cannot write radio track {}: {e}", out_path.display()))?;

    Ok(SavedRadioTrack {
        index: usize::from(track_number),
        station: station_name.to_owned(),
        artist: artist.to_owned(),
        title: title.to_owned(),
        genre: genre.to_owned(),
        bitrate_kbps: req.bitrate_kbps,
        path: out_path,
        bytes: final_bytes.len() as u64,
        format: ext,
        tagged,
        split_source: split_source.to_owned(),
    })
}

fn capture_single_radio_station(req: &RadioCaptureRequest) -> R<StationCaptureResult> {
    let (mut conn, hdrs, leftover) = open_icy_stream(&req.stream_url, req.timeout)?;
    let station_name = if !req.station_name.trim().is_empty() {
        req.station_name.trim().to_owned()
    } else if !hdrs.station_name.is_empty() {
        hdrs.station_name.clone()
    } else {
        "Radio Station".to_owned()
    };
    let genre = if !req.genre.trim().is_empty() {
        req.genre.trim().to_owned()
    } else {
        hdrs.genre.clone()
    };
    let bitrate_kbps = if req.bitrate_kbps > 0 {
        req.bitrate_kbps
    } else {
        hdrs.bitrate_kbps
    };

    let deadline = Instant::now() + Duration::from_secs(req.duration_seconds.max(1));
    let mut raw_stream = leftover;
    let mut bytes_received = raw_stream.len() as u64;
    let mut read_buf = [0u8; 8192];

    while raw_stream.len() < req.max_bytes && Instant::now() < deadline {
        let want = (req.max_bytes - raw_stream.len()).min(read_buf.len());
        match conn.read(&mut read_buf[..want]) {
            Ok(0) => break,
            Ok(n) => {
                raw_stream.extend_from_slice(&read_buf[..n]);
                bytes_received = bytes_received.saturating_add(n as u64);
            }
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                if !raw_stream.is_empty() {
                    break;
                }
                return Err(format!("Timed out receiving audio from {}", req.stream_url));
            }
            Err(e) => {
                if !raw_stream.is_empty() {
                    break;
                }
                return Err(format!("Read error on {}: {e}", req.stream_url));
            }
        }
    }

    if raw_stream.is_empty() {
        return Err(format!(
            "Radio station {} returned zero audio bytes",
            req.stream_url
        ));
    }

    // Demux ICY metadata blocks if `icy-metaint` was advertised.
    let mut segments: Vec<CapturedRadioSegment> = Vec::new();
    let mut cur_artist = "Unknown Artist".to_owned();
    let mut cur_title = format!("{station_name} Live");
    let mut cur_audio: Vec<u8> = Vec::new();
    let mut saw_icy_title = false;

    if let Some(metaint) = hdrs.metaint {
        let mut pos = 0usize;
        while pos < raw_stream.len() {
            let audio_end = pos.saturating_add(metaint).min(raw_stream.len());
            cur_audio.extend_from_slice(&raw_stream[pos..audio_end]);
            pos = audio_end;
            if pos >= raw_stream.len() {
                break;
            }
            let meta_len = usize::from(raw_stream[pos]) * 16;
            pos += 1;
            let meta_end = pos.saturating_add(meta_len).min(raw_stream.len());
            if meta_len > 0 && meta_end <= raw_stream.len() {
                if let Some((new_artist, new_title)) =
                    parse_icy_stream_title(&raw_stream[pos..meta_end])
                {
                    if req.auto_split
                        && saw_icy_title
                        && !cur_audio.is_empty()
                        && (new_artist != cur_artist || new_title != cur_title)
                    {
                        segments.push(CapturedRadioSegment {
                            artist: cur_artist.clone(),
                            title: cur_title.clone(),
                            audio_bytes: std::mem::take(&mut cur_audio),
                        });
                    }
                    cur_artist = new_artist;
                    cur_title = new_title;
                    saw_icy_title = true;
                }
            }
            pos = meta_end;
        }
        if !cur_audio.is_empty() {
            segments.push(CapturedRadioSegment {
                artist: cur_artist,
                title: cur_title,
                audio_bytes: cur_audio,
            });
        }
    } else {
        segments.push(CapturedRadioSegment {
            artist: cur_artist,
            title: cur_title,
            audio_bytes: raw_stream,
        });
    }

    let mut saved_tracks: Vec<SavedRadioTrack> = Vec::new();

    // When no ICY title boundary split the capture and acoustic splitting is enabled,
    // delegate to the product's pure-Rust `audio_track_splitter` if decodable!
    if req.auto_split
        && req.acoustic_split
        && !saw_icy_title
        && segments.len() == 1
        && detect_format(&segments[0].audio_bytes).is_some()
    {
        let seg = &segments[0];
        let ext = extension_for_mime(&hdrs.content_type, &seg.audio_bytes);
        static TMP_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp_in = std::env::temp_dir().join(format!(
            "disc-lib-radio-split-{}-{seq}.{ext}",
            std::process::id()
        ));
        let split_dir = req
            .output_dir
            .join("Radio")
            .join(sanitize_name(&station_name, "Radio Station"))
            .join("Acoustic Splits");
        if fs::write(&tmp_in, &seg.audio_bytes).is_ok() {
            let split_req = json!({
                "action": "split",
                "input": tmp_in.display().to_string(),
                "output_dir": split_dir.display().to_string(),
                "output_format": req.output_format,
                "write_tags": req.write_tags,
                "track_sheet": false,
                "tags": {
                    "artist": seg.artist,
                    "album": station_name,
                    "genre": genre,
                }
            });
            let split_res = crate::audio_track_splitter::operation(&split_req);
            let _ = fs::remove_file(&tmp_in);
            if let Ok(val) = split_res {
                if let Some(arr) = val.get("tracks").and_then(Value::as_array) {
                    if arr.len() > 1 {
                        for (i, t) in arr.iter().enumerate() {
                            if let Some(p_str) = t.get("path").and_then(Value::as_str) {
                                let p = PathBuf::from(p_str);
                                let b = fs::metadata(&p).map(|m| m.len()).unwrap_or(0);
                                saved_tracks.push(SavedRadioTrack {
                                    index: i + 1,
                                    station: station_name.clone(),
                                    artist: seg.artist.clone(),
                                    title: t
                                        .get("title")
                                        .and_then(Value::as_str)
                                        .unwrap_or("Track")
                                        .to_owned(),
                                    genre: genre.clone(),
                                    bitrate_kbps,
                                    path: p,
                                    bytes: b,
                                    format: t
                                        .get("format")
                                        .and_then(Value::as_str)
                                        .unwrap_or(ext)
                                        .to_owned(),
                                    tagged: req.write_tags,
                                    split_source: "acoustic".to_owned(),
                                });
                            }
                        }
                    } else {
                        let _ = fs::remove_dir_all(&split_dir);
                    }
                }
            }
        }
    }

    if saved_tracks.is_empty() {
        let total = segments.len().min(u16::MAX as usize) as u16;
        let split_src = if saw_icy_title {
            "icy_metadata"
        } else {
            "single_stream"
        };
        let mut req_eff = req.clone();
        req_eff.bitrate_kbps = bitrate_kbps;
        for (idx, seg) in segments.iter().enumerate() {
            let saved = write_radio_track_file(
                &seg.audio_bytes,
                &hdrs.content_type,
                &req_eff,
                &station_name,
                &seg.artist,
                &seg.title,
                &genre,
                (idx + 1) as u16,
                total,
                split_src,
            )?;
            saved_tracks.push(saved);
        }
    }

    let bytes_written: u64 = saved_tracks.iter().map(|t| t.bytes).sum();
    let track_sheet_path = if req.track_sheet {
        let sheet_dir = req
            .output_dir
            .join("Radio")
            .join(sanitize_name(&station_name, "Radio Station"));
        fs::create_dir_all(&sheet_dir).ok();
        let p = sheet_dir.join("tracks.json");
        let doc = json!({
            "station": station_name,
            "genre": genre,
            "bitrate_kbps": bitrate_kbps,
            "icy_metaint": hdrs.metaint,
            "tracks": saved_tracks.iter().map(|t| json!({
                "index": t.index,
                "artist": t.artist,
                "title": t.title,
                "format": t.format,
                "bytes": t.bytes,
                "tagged": t.tagged,
                "split_source": t.split_source,
                "path": t.path.display().to_string(),
            })).collect::<Vec<_>>(),
        });
        if fs::write(&p, serde_json::to_string_pretty(&doc).unwrap_or_default()).is_ok() {
            Some(p)
        } else {
            None
        }
    } else {
        None
    };

    Ok(StationCaptureResult {
        station_name,
        stream_url: req.stream_url.clone(),
        genre,
        bitrate_kbps,
        icy_metaint: hdrs.metaint,
        bytes_received,
        bytes_written,
        tracks: saved_tracks,
        track_sheet_path,
    })
}

// ---------------------------------------------------------------------------
// Wish-List Evaluation & Fulfillment
// ---------------------------------------------------------------------------

fn rule_matches_track(
    rule: &WishlistRule,
    artist: &str,
    title: &str,
    genre: &str,
    bitrate_kbps: u32,
) -> bool {
    if !rule.enabled {
        return false;
    }
    let has_criterion = !rule.artist.trim().is_empty()
        || !rule.title.trim().is_empty()
        || !rule.genre.trim().is_empty();
    if !has_criterion {
        return false;
    }
    if rule.min_bitrate_kbps > 0 && bitrate_kbps > 0 && bitrate_kbps < rule.min_bitrate_kbps {
        return false;
    }
    let artist_l = artist.to_ascii_lowercase();
    let title_l = title.to_ascii_lowercase();
    let genre_l = genre.to_ascii_lowercase();
    if !rule.artist.trim().is_empty()
        && !artist_l.contains(&rule.artist.trim().to_ascii_lowercase())
    {
        return false;
    }
    if !rule.title.trim().is_empty() && !title_l.contains(&rule.title.trim().to_ascii_lowercase()) {
        return false;
    }
    if !rule.genre.trim().is_empty() && !genre_l.contains(&rule.genre.trim().to_ascii_lowercase()) {
        return false;
    }
    true
}

fn apply_wishlist_to_tracks(
    state: &mut BroadcastState,
    tracks: &[SavedRadioTrack],
    output_dir: &Path,
) -> Vec<Value> {
    let mut matches_out = Vec::new();
    let now = now_epoch_sec();
    for track in tracks {
        for rule in &mut state.wishlist {
            if !rule_matches_track(
                rule,
                &track.artist,
                &track.title,
                &track.genre,
                track.bitrate_kbps,
            ) {
                continue;
            }
            if rule.deduplicate
                && rule.matched_tracks.iter().any(|m| {
                    m.artist.eq_ignore_ascii_case(&track.artist)
                        && m.title.eq_ignore_ascii_case(&track.title)
                })
            {
                continue;
            }
            let wl_dir = output_dir
                .join("Wishlist")
                .join(sanitize_name(&track.artist, "Unknown Artist"));
            let _ = fs::create_dir_all(&wl_dir);
            let wl_path = wl_dir.join(
                track
                    .path
                    .file_name()
                    .map(|n| n.to_os_string())
                    .unwrap_or_else(|| {
                        format!(
                            "{:02} - {}.{}",
                            track.index,
                            sanitize_name(&track.title, "Track"),
                            track.format
                        )
                        .into()
                    }),
            );
            let copied = fs::copy(&track.path, &wl_path).is_ok();
            let saved_path = if copied {
                wl_path.display().to_string()
            } else {
                track.path.display().to_string()
            };
            rule.fulfilled_count = rule.fulfilled_count.saturating_add(1);
            rule.matched_tracks.push(WishlistMatchRecord {
                station: track.station.clone(),
                artist: track.artist.clone(),
                title: track.title.clone(),
                path: saved_path.clone(),
                matched_epoch_sec: now,
            });
            matches_out.push(json!({
                "rule_id": rule.id,
                "station": track.station,
                "artist": track.artist,
                "title": track.title,
                "path": saved_path,
            }));
        }
    }
    matches_out
}

// ---------------------------------------------------------------------------
// Podcast Episode Download
// ---------------------------------------------------------------------------

fn download_podcast_episode(
    show_title: &str,
    show_author: &str,
    ep: &PodcastEpisode,
    output_dir: &Path,
    write_tags: bool,
    timeout: Duration,
    max_bytes: usize,
) -> R<(PathBuf, u64, bool)> {
    let bytes = fetch_url(&ep.enclosure_url, &[], timeout)?;
    if bytes.is_empty() {
        return Err(format!(
            "Podcast episode {} returned empty body",
            ep.enclosure_url
        ));
    }
    if max_bytes > 0 && bytes.len() > max_bytes {
        return Err(format!(
            "Podcast episode ({} bytes) exceeds active memory budget ({max_bytes} bytes)",
            bytes.len()
        ));
    }
    let ext = extension_for_mime(&ep.mime_type, &bytes);
    let show_dir = output_dir
        .join("Podcasts")
        .join(sanitize_name(show_title, "Podcast"));
    fs::create_dir_all(&show_dir)
        .map_err(|e| format!("Cannot create podcast folder {}: {e}", show_dir.display()))?;
    let ep_num = ep.episode_number.unwrap_or(1);
    let stem = sanitize_name(&ep.title, &format!("Episode {ep_num:02}"));
    let out_path = show_dir.join(format!("{ep_num:02} - {stem}.{ext}"));

    let (final_bytes, tagged) = if write_tags && ext == "mp3" {
        let tags = TrackTags {
            title: Some(ep.title.clone()),
            artist: (!show_author.is_empty()).then(|| show_author.to_owned()),
            album_artist: (!show_author.is_empty()).then(|| show_author.to_owned()),
            album: Some(show_title.to_owned()),
            track_number: ep.episode_number,
            disc_number: ep.season_number,
            genre: Some("Podcast".to_owned()),
            ..TrackTags::default()
        };
        (prepend_id3v2(bytes, &tags), true)
    } else {
        (bytes, false)
    };
    fs::write(&out_path, &final_bytes)
        .map_err(|e| format!("Cannot write podcast episode {}: {e}", out_path.display()))?;
    Ok((out_path, final_bytes.len() as u64, tagged))
}

// ---------------------------------------------------------------------------
// Public Operation Entrypoint & Request Validation
// ---------------------------------------------------------------------------

pub fn validate_request(fields: &Map<String, Value>) -> R<()> {
    let action = match fields.get("action") {
        None | Some(Value::Null) => "status",
        Some(v) => v
            .as_str()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("broadcast_capture: action must be non-empty text")?,
    };
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "broadcast_capture has no {action:?} action (expected one of: {})",
            ACTIONS.join(", ")
        ));
    }
    const ALLOWED: &[&str] = &[
        "action",
        "id",
        "name",
        "url",
        "stream_url",
        "directory_url",
        "feed_url",
        "enclosure_url",
        "station_id",
        "station_ids",
        "stations",
        "podcast_id",
        "episode_guid",
        "episode_index",
        "query",
        "artist",
        "title",
        "genre",
        "country",
        "language",
        "codec",
        "min_bitrate_kbps",
        "bitrate_kbps",
        "limit",
        "max_episodes",
        "save_results",
        "output_dir",
        "output_format",
        "duration_seconds",
        "max_bytes",
        "auto_split",
        "acoustic_split",
        "write_tags",
        "track_sheet",
        "apply_wishlist",
        "deduplicate",
        "enabled",
        "schedule_kind",
        "start_utc",
        "start_epoch_sec",
        "weekdays",
        "time_of_day",
        "now_epoch_sec",
        "poll_interval_ms",
        "timeout_ms",
        "data_dir",
    ];
    for key in fields.keys() {
        if !ALLOWED.contains(&key.as_str()) {
            return Err(format!("broadcast_capture: unknown field {key:?}"));
        }
    }
    Ok(())
}

fn opt_str<'a>(fields: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    fields
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn opt_u64(fields: &Map<String, Value>, key: &str) -> R<Option<u64>> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(v) => v
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("broadcast_capture: {key} must be a non-negative integer")),
    }
}

fn opt_bool(fields: &Map<String, Value>, key: &str, default: bool) -> R<bool> {
    match fields.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("broadcast_capture: {key} must be a boolean")),
    }
}

fn resolve_resource_limits(mode: ResourceMode) -> (usize, usize, usize) {
    match mode {
        ResourceMode::Yolo => (usize::MAX, usize::MAX, 0),
        ResourceMode::Performance => (
            host_cpu_cores().saturating_mul(2).max(2),
            DEFAULT_MAX_STREAM_BYTES_PERFORMANCE,
            DEFAULT_MAX_ENCLOSURE_BYTES_STANDARD.saturating_mul(4),
        ),
        ResourceMode::Standard => (
            host_cpu_cores().max(1),
            DEFAULT_MAX_STREAM_BYTES_STANDARD,
            DEFAULT_MAX_ENCLOSURE_BYTES_STANDARD,
        ),
    }
}

/// Authoritative operation entry point called from CLI (`--broadcast-capture`),
/// MCP/ACP/A2A bridge, and the UI Operations panel.
pub fn operation_in(
    input: &Value,
    default_data_dir: &Path,
    resource_mode: ResourceMode,
) -> R<Value> {
    let started = Instant::now();
    let fields = input
        .as_object()
        .ok_or("broadcast_capture: expected a JSON object")?;
    validate_request(fields)?;
    let action = opt_str(fields, "action").unwrap_or("status");

    let data_dir = match opt_str(fields, "data_dir") {
        Some(raw) => {
            let p = PathBuf::from(raw);
            refuse_parent_segments(&p, "data_dir")?;
            p
        }
        None => default_data_dir.to_path_buf(),
    };
    let output_dir = match opt_str(fields, "output_dir") {
        Some(raw) => {
            let p = PathBuf::from(raw);
            refuse_parent_segments(&p, "output_dir")?;
            p
        }
        None => data_dir.join("broadcast"),
    };
    let (max_parallel_workers, default_stream_cap, default_enclosure_cap) =
        resolve_resource_limits(resource_mode);

    match action {
        "schedule_start" => {
            let poll_ms = opt_u64(fields, "poll_interval_ms")?.unwrap_or(DEFAULT_SCHEDULE_POLL_MS);
            if poll_ms < MIN_SCHEDULE_POLL_MS {
                return Err(format!(
                    "broadcast_capture: poll_interval_ms must be at least {MIN_SCHEDULE_POLL_MS}"
                ));
            }
            let scheduler = ensure_schedule_runner(&data_dir, poll_ms, resource_mode)?;
            return Ok(json!({
                "action": "schedule_start",
                "data_dir": data_dir.display().to_string(),
                "continuation_mode": continuation_mode_for(&data_dir),
                "scheduler": scheduler,
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }));
        }
        "schedule_stop" => {
            let scheduler = stop_schedule_runner(&data_dir);
            return Ok(json!({
                "action": "schedule_stop",
                "data_dir": data_dir.display().to_string(),
                "continuation_mode": continuation_mode_for(&data_dir),
                "scheduler": scheduler,
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }));
        }
        "schedule_status" => {
            let state_lock = state_mutex_for(&data_dir);
            let state = {
                let _g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
                BroadcastState::load(&data_dir)?
            };
            let enabled_count = state.schedules.iter().filter(|s| s.enabled).count();
            let next_sched = state
                .schedules
                .iter()
                .filter(|s| s.enabled && s.next_run_epoch_sec > 0)
                .map(|s| s.next_run_epoch_sec)
                .min();
            return Ok(json!({
                "action": "schedule_status",
                "data_dir": data_dir.display().to_string(),
                "schedules_count": state.schedules.len(),
                "enabled_schedules_count": enabled_count,
                "next_scheduled_epoch_sec": next_sched,
                "next_scheduled_utc": next_sched.map(format_utc_timestamp),
                "continuation_mode": continuation_mode_for(&data_dir),
                "scheduler": schedule_runner_status(&data_dir),
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }));
        }
        "schedule_run_due" => {
            let now = opt_u64(fields, "now_epoch_sec")?.unwrap_or_else(now_epoch_sec);
            let timeout =
                Duration::from_millis(opt_u64(fields, "timeout_ms")?.unwrap_or(15_000).max(500));
            let outcome = run_due_schedules_internal(
                &data_dir,
                &output_dir,
                now,
                resource_mode,
                timeout,
                false,
                None,
            )?;
            return Ok(json!({
                "action": "schedule_run_due",
                "evaluated_epoch_sec": now,
                "evaluated_utc": format_utc_timestamp(now),
                "due_count": outcome.due_count,
                "executed_count": outcome.executed_count,
                "results": outcome.results_json,
                "continuation_mode": continuation_mode_for(&data_dir),
                "scheduler": schedule_runner_status(&data_dir),
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }));
        }
        _ => {}
    }

    let state_lock = state_mutex_for(&data_dir);
    let mut state = {
        let _g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
        BroadcastState::load(&data_dir)?
    };

    match action {
        "status" => {
            let next_sched = state
                .schedules
                .iter()
                .filter(|s| s.enabled && s.next_run_epoch_sec > 0)
                .map(|s| s.next_run_epoch_sec)
                .min();
            Ok(json!({
                "action": "status",
                "data_dir": data_dir.display().to_string(),
                "output_dir": output_dir.display().to_string(),
                "resource_mode": resource_mode.key(),
                "parallel_station_limit": if resource_mode.is_yolo() { Value::Null } else { json!(max_parallel_workers) },
                "stations_count": state.stations.len(),
                "wishlist_count": state.wishlist.len(),
                "podcasts_count": state.podcasts.len(),
                "schedules_count": state.schedules.len(),
                "next_scheduled_epoch_sec": next_sched,
                "next_scheduled_utc": next_sched.map(format_utc_timestamp),
                "continuation_mode": continuation_mode_for(&data_dir),
                "scheduler": schedule_runner_status(&data_dir),
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }))
        }

        "radio_discover" => {
            let timeout =
                Duration::from_millis(opt_u64(fields, "timeout_ms")?.unwrap_or(15_000).max(500));
            let query = opt_str(fields, "query").map(str::to_ascii_lowercase);
            let genre_f = opt_str(fields, "genre").map(str::to_ascii_lowercase);
            let country_f = opt_str(fields, "country").map(str::to_ascii_lowercase);
            let lang_f = opt_str(fields, "language").map(str::to_ascii_lowercase);
            let codec_f = opt_str(fields, "codec").map(str::to_ascii_lowercase);
            let min_br = opt_u64(fields, "min_bitrate_kbps")?.unwrap_or(0) as u32;
            let limit = opt_u64(fields, "limit")?.unwrap_or(100) as usize;
            let save_results = opt_bool(fields, "save_results", false)?;

            let (source_label, mut candidates) = if let Some(dir_url) =
                opt_str(fields, "directory_url").or_else(|| opt_str(fields, "url"))
            {
                let valid = validate_http_url(dir_url, "directory_url")?;
                let body = fetch_url(&valid, &[], timeout)?;
                let parsed = parse_radio_directory(&body, &valid)?;
                (valid, parsed)
            } else {
                ("saved_catalog".to_owned(), state.stations.clone())
            };

            candidates.retain(|st| {
                if let Some(q) = &query {
                    let hay = format!("{} {} {} {}", st.name, st.genre, st.country, st.language)
                        .to_ascii_lowercase();
                    if !hay.contains(q) {
                        return false;
                    }
                }
                if let Some(g) = &genre_f {
                    if !st.genre.to_ascii_lowercase().contains(g) {
                        return false;
                    }
                }
                if let Some(c) = &country_f {
                    if !st.country.to_ascii_lowercase().contains(c) {
                        return false;
                    }
                }
                if let Some(l) = &lang_f {
                    if !st.language.to_ascii_lowercase().contains(l) {
                        return false;
                    }
                }
                if let Some(cd) = &codec_f {
                    if !st.codec.to_ascii_lowercase().contains(cd) {
                        return false;
                    }
                }
                if min_br > 0 && st.bitrate_kbps > 0 && st.bitrate_kbps < min_br {
                    return false;
                }
                true
            });
            candidates.truncate(limit.max(1));

            let mut saved_added = 0usize;
            if save_results {
                for st in &mut candidates {
                    if let Some(existing) = state
                        .stations
                        .iter()
                        .find(|existing| existing.stream_url == st.stream_url)
                    {
                        st.id = existing.id.clone();
                    } else {
                        let new_id = state.alloc_id("station");
                        st.id = new_id;
                        state.stations.push(st.clone());
                        saved_added += 1;
                    }
                }
                state.save(&data_dir)?;
            }

            Ok(json!({
                "action": "radio_discover",
                "source": source_label,
                "count": candidates.len(),
                "saved_added": saved_added,
                "stations": candidates,
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }))
        }

        "radio_station_add" => {
            let stream_url = validate_http_url(
                opt_str(fields, "stream_url")
                    .or_else(|| opt_str(fields, "url"))
                    .ok_or("radio_station_add requires stream_url or url")?,
                "stream_url",
            )?;
            let name = opt_str(fields, "name")
                .unwrap_or("Radio Station")
                .to_owned();
            let station = RadioStation {
                id: opt_str(fields, "id")
                    .map(str::to_owned)
                    .unwrap_or_else(|| state.alloc_id("station")),
                name,
                stream_url,
                genre: opt_str(fields, "genre").unwrap_or("").to_owned(),
                country: opt_str(fields, "country").unwrap_or("").to_owned(),
                language: opt_str(fields, "language").unwrap_or("").to_owned(),
                codec: opt_str(fields, "codec").unwrap_or("").to_owned(),
                bitrate_kbps: opt_u64(fields, "bitrate_kbps")?.unwrap_or(0) as u32,
                homepage: String::new(),
            };
            state.stations.retain(|s| s.id != station.id);
            state.stations.push(station.clone());
            state.save(&data_dir)?;
            Ok(json!({
                "action": "radio_station_add",
                "station": station,
                "total_stations": state.stations.len(),
            }))
        }

        "radio_station_list" => Ok(json!({
            "action": "radio_station_list",
            "count": state.stations.len(),
            "stations": state.stations,
        })),

        "radio_station_remove" => {
            let id = opt_str(fields, "id")
                .or_else(|| opt_str(fields, "station_id"))
                .ok_or("radio_station_remove requires id or station_id")?;
            let before = state.stations.len();
            state.stations.retain(|s| s.id != id);
            if state.stations.len() == before {
                return Err(format!("Radio station {id:?} not found"));
            }
            state.save(&data_dir)?;
            Ok(json!({
                "action": "radio_station_remove",
                "removed": id,
                "total_stations": state.stations.len(),
            }))
        }

        "radio_record" | "radio_record_parallel" => {
            let duration_seconds = opt_u64(fields, "duration_seconds")?.unwrap_or(30).max(1);
            let max_bytes = match opt_u64(fields, "max_bytes")? {
                Some(v) if v > 0 => v as usize,
                _ => default_stream_cap,
            };
            let output_format = opt_str(fields, "output_format")
                .unwrap_or("source")
                .to_owned();
            let auto_split = opt_bool(fields, "auto_split", true)?;
            let acoustic_split = opt_bool(fields, "acoustic_split", true)?;
            let write_tags = opt_bool(fields, "write_tags", true)?;
            let track_sheet = opt_bool(fields, "track_sheet", true)?;
            let apply_wishlist = opt_bool(fields, "apply_wishlist", true)?;
            let timeout =
                Duration::from_millis(opt_u64(fields, "timeout_ms")?.unwrap_or(15_000).max(500));

            let mut requests: Vec<RadioCaptureRequest> = Vec::new();
            if let Some(arr) = fields.get("stations").and_then(Value::as_array) {
                for entry in arr {
                    let obj = entry
                        .as_object()
                        .ok_or("stations entries must be JSON objects")?;
                    let url = validate_http_url(
                        obj.get("stream_url")
                            .or_else(|| obj.get("url"))
                            .and_then(Value::as_str)
                            .ok_or("Each station entry requires url or stream_url")?,
                        "stream_url",
                    )?;
                    requests.push(RadioCaptureRequest {
                        station_name: obj
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        stream_url: url,
                        genre: obj
                            .get("genre")
                            .and_then(Value::as_str)
                            .unwrap_or("")
                            .to_owned(),
                        bitrate_kbps: obj.get("bitrate_kbps").and_then(Value::as_u64).unwrap_or(0)
                            as u32,
                        output_dir: output_dir.clone(),
                        output_format: output_format.clone(),
                        duration_seconds,
                        max_bytes,
                        auto_split,
                        acoustic_split,
                        write_tags,
                        track_sheet,
                        timeout,
                    });
                }
            }
            if let Some(ids) = fields.get("station_ids").and_then(Value::as_array) {
                for id_val in ids {
                    let id = id_val.as_str().ok_or("station_ids entries must be text")?;
                    let st = state
                        .stations
                        .iter()
                        .find(|s| s.id == id)
                        .ok_or_else(|| format!("Radio station {id:?} not found"))?;
                    requests.push(RadioCaptureRequest {
                        station_name: st.name.clone(),
                        stream_url: st.stream_url.clone(),
                        genre: st.genre.clone(),
                        bitrate_kbps: st.bitrate_kbps,
                        output_dir: output_dir.clone(),
                        output_format: output_format.clone(),
                        duration_seconds,
                        max_bytes,
                        auto_split,
                        acoustic_split,
                        write_tags,
                        track_sheet,
                        timeout,
                    });
                }
            }
            if requests.is_empty() {
                if let Some(sid) = opt_str(fields, "station_id") {
                    let st = state
                        .stations
                        .iter()
                        .find(|s| s.id == sid)
                        .ok_or_else(|| format!("Radio station {sid:?} not found"))?;
                    requests.push(RadioCaptureRequest {
                        station_name: st.name.clone(),
                        stream_url: st.stream_url.clone(),
                        genre: st.genre.clone(),
                        bitrate_kbps: st.bitrate_kbps,
                        output_dir: output_dir.clone(),
                        output_format: output_format.clone(),
                        duration_seconds,
                        max_bytes,
                        auto_split,
                        acoustic_split,
                        write_tags,
                        track_sheet,
                        timeout,
                    });
                } else if let Some(url) =
                    opt_str(fields, "stream_url").or_else(|| opt_str(fields, "url"))
                {
                    let valid = validate_http_url(url, "stream_url")?;
                    requests.push(RadioCaptureRequest {
                        station_name: opt_str(fields, "name").unwrap_or("").to_owned(),
                        stream_url: valid,
                        genre: opt_str(fields, "genre").unwrap_or("").to_owned(),
                        bitrate_kbps: opt_u64(fields, "bitrate_kbps")?.unwrap_or(0) as u32,
                        output_dir: output_dir.clone(),
                        output_format: output_format.clone(),
                        duration_seconds,
                        max_bytes,
                        auto_split,
                        acoustic_split,
                        write_tags,
                        track_sheet,
                        timeout,
                    });
                }
            }
            if requests.is_empty() {
                return Err(format!(
                    "{action} requires url/stream_url, station_id, station_ids, or stations"
                ));
            }
            let workers = requests.len().min(max_parallel_workers).max(1);
            let mut results: Vec<StationCaptureResult> = Vec::with_capacity(requests.len());
            for batch in requests.chunks(workers) {
                let batch_res: Vec<R<StationCaptureResult>> = std::thread::scope(|scope| {
                    let handles: Vec<_> = batch
                        .iter()
                        .map(|req| scope.spawn(|| capture_single_radio_station(req)))
                        .collect();
                    handles
                        .into_iter()
                        .map(|h| {
                            h.join()
                                .unwrap_or_else(|_| Err("Radio capture worker panicked".into()))
                        })
                        .collect()
                });
                for res in batch_res {
                    results.push(res?);
                }
            }

            let mut all_wl_matches = Vec::new();
            if apply_wishlist && !state.wishlist.is_empty() {
                for st_res in &results {
                    let matched = apply_wishlist_to_tracks(&mut state, &st_res.tracks, &output_dir);
                    all_wl_matches.extend(matched);
                }
                if !all_wl_matches.is_empty() {
                    state.save(&data_dir)?;
                }
            }

            let total_tracks: usize = results.iter().map(|r| r.tracks.len()).sum();
            let total_received: u64 = results.iter().map(|r| r.bytes_received).sum();
            let total_written: u64 = results.iter().map(|r| r.bytes_written).sum();

            Ok(json!({
                "action": action,
                "resource_mode": resource_mode.key(),
                "workers": workers,
                "stations_recorded": results.len(),
                "tracks_saved": total_tracks,
                "bytes_received": total_received,
                "bytes_written": total_written,
                "wishlist_matches": all_wl_matches,
                "stations": results.iter().map(|r| json!({
                    "station": r.station_name,
                    "stream_url": r.stream_url,
                    "genre": r.genre,
                    "bitrate_kbps": r.bitrate_kbps,
                    "icy_metaint": r.icy_metaint,
                    "bytes_received": r.bytes_received,
                    "bytes_written": r.bytes_written,
                    "track_sheet": r.track_sheet_path.as_ref().map(|p| p.display().to_string()),
                    "tracks": r.tracks.iter().map(|t| json!({
                        "index": t.index,
                        "artist": t.artist,
                        "title": t.title,
                        "format": t.format,
                        "bytes": t.bytes,
                        "tagged": t.tagged,
                        "split_source": t.split_source,
                        "path": t.path.display().to_string(),
                    })).collect::<Vec<_>>(),
                })).collect::<Vec<_>>(),
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }))
        }

        "wishlist_add" => {
            let artist = opt_str(fields, "artist").unwrap_or("").to_owned();
            let title = opt_str(fields, "title").unwrap_or("").to_owned();
            let genre = opt_str(fields, "genre").unwrap_or("").to_owned();
            if artist.is_empty() && title.is_empty() && genre.is_empty() {
                return Err("wishlist_add requires at least one of artist, title, or genre".into());
            }
            let rule = WishlistRule {
                id: opt_str(fields, "id")
                    .map(str::to_owned)
                    .unwrap_or_else(|| state.alloc_id("wish")),
                artist,
                title,
                genre,
                min_bitrate_kbps: opt_u64(fields, "min_bitrate_kbps")?.unwrap_or(0) as u32,
                enabled: opt_bool(fields, "enabled", true)?,
                deduplicate: opt_bool(fields, "deduplicate", true)?,
                fulfilled_count: 0,
                matched_tracks: Vec::new(),
            };
            state.wishlist.retain(|r| r.id != rule.id);
            state.wishlist.push(rule.clone());
            state.save(&data_dir)?;
            Ok(json!({
                "action": "wishlist_add",
                "rule": rule,
                "total_rules": state.wishlist.len(),
            }))
        }

        "wishlist_list" => Ok(json!({
            "action": "wishlist_list",
            "count": state.wishlist.len(),
            "rules": state.wishlist,
        })),

        "wishlist_remove" => {
            let id = opt_str(fields, "id").ok_or("wishlist_remove requires id")?;
            let before = state.wishlist.len();
            state.wishlist.retain(|r| r.id != id);
            if state.wishlist.len() == before {
                return Err(format!("Wishlist rule {id:?} not found"));
            }
            state.save(&data_dir)?;
            Ok(json!({
                "action": "wishlist_remove",
                "removed": id,
                "total_rules": state.wishlist.len(),
            }))
        }

        "wishlist_match" => {
            let artist = opt_str(fields, "artist").unwrap_or("");
            let title = opt_str(fields, "title").unwrap_or("");
            let genre = opt_str(fields, "genre").unwrap_or("");
            let bitrate_kbps = opt_u64(fields, "bitrate_kbps")?.unwrap_or(0) as u32;
            let matched: Vec<&WishlistRule> = state
                .wishlist
                .iter()
                .filter(|r| rule_matches_track(r, artist, title, genre, bitrate_kbps))
                .collect();
            Ok(json!({
                "action": "wishlist_match",
                "matched": !matched.is_empty(),
                "match_count": matched.len(),
                "rules": matched,
            }))
        }

        "podcast_discover" => {
            let timeout =
                Duration::from_millis(opt_u64(fields, "timeout_ms")?.unwrap_or(15_000).max(500));
            let query = opt_str(fields, "query").map(str::to_ascii_lowercase);
            let genre_f = opt_str(fields, "genre").map(str::to_ascii_lowercase);
            let limit = opt_u64(fields, "limit")?.unwrap_or(100) as usize;
            let (source_label, mut items) = if let Some(url) = opt_str(fields, "directory_url")
                .or_else(|| opt_str(fields, "feed_url"))
                .or_else(|| opt_str(fields, "url"))
            {
                let valid = validate_http_url(url, "directory_url")?;
                let body = fetch_url(&valid, &[], timeout)?;
                let parsed = parse_podcast_directory(&body, &valid)?;
                (valid, parsed)
            } else {
                let saved: Vec<Value> = state
                    .podcasts
                    .iter()
                    .map(|p| {
                        json!({
                            "id": p.id,
                            "title": p.title,
                            "feed_url": p.feed_url,
                            "author": p.author,
                            "genre": p.genre,
                            "description": p.description,
                        })
                    })
                    .collect();
                ("saved_subscriptions".to_owned(), saved)
            };
            items.retain(|it| {
                if let Some(q) = &query {
                    let hay = format!(
                        "{} {} {} {}",
                        it["title"].as_str().unwrap_or(""),
                        it["author"].as_str().unwrap_or(""),
                        it["genre"].as_str().unwrap_or(""),
                        it["description"].as_str().unwrap_or("")
                    )
                    .to_ascii_lowercase();
                    if !hay.contains(q) {
                        return false;
                    }
                }
                if let Some(g) = &genre_f {
                    if !it["genre"]
                        .as_str()
                        .unwrap_or("")
                        .to_ascii_lowercase()
                        .contains(g)
                    {
                        return false;
                    }
                }
                true
            });
            items.truncate(limit.max(1));
            Ok(json!({
                "action": "podcast_discover",
                "source": source_label,
                "count": items.len(),
                "podcasts": items,
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }))
        }

        "podcast_subscribe" => {
            let feed_url = validate_http_url(
                opt_str(fields, "feed_url")
                    .or_else(|| opt_str(fields, "url"))
                    .ok_or("podcast_subscribe requires feed_url or url")?,
                "feed_url",
            )?;
            let timeout =
                Duration::from_millis(opt_u64(fields, "timeout_ms")?.unwrap_or(15_000).max(500));
            let body = fetch_url(&feed_url, &[], timeout)?;
            let parsed = parse_podcast_feed(&body, &feed_url)?;
            let id = opt_str(fields, "id")
                .map(str::to_owned)
                .unwrap_or_else(|| state.alloc_id("pod"));
            let sub = PodcastSubscription {
                id: id.clone(),
                title: opt_str(fields, "name")
                    .map(str::to_owned)
                    .unwrap_or(parsed.title.clone()),
                feed_url,
                author: parsed.author.clone(),
                genre: parsed.genre.clone(),
                description: parsed.description.clone(),
                downloaded_guids: Vec::new(),
                last_sync_epoch_sec: now_epoch_sec(),
            };
            state
                .podcasts
                .retain(|p| p.id != id && p.feed_url != sub.feed_url);
            state.podcasts.push(sub.clone());
            state.save(&data_dir)?;
            Ok(json!({
                "action": "podcast_subscribe",
                "subscription": sub,
                "available_episodes": parsed.episodes.len(),
                "episodes": parsed.episodes,
            }))
        }

        "podcast_unsubscribe" => {
            let id = opt_str(fields, "id")
                .or_else(|| opt_str(fields, "podcast_id"))
                .ok_or("podcast_unsubscribe requires id or podcast_id")?;
            let before = state.podcasts.len();
            state.podcasts.retain(|p| p.id != id);
            if state.podcasts.len() == before {
                return Err(format!("Podcast subscription {id:?} not found"));
            }
            state.save(&data_dir)?;
            Ok(json!({
                "action": "podcast_unsubscribe",
                "removed": id,
                "total_subscriptions": state.podcasts.len(),
            }))
        }

        "podcast_list" => Ok(json!({
            "action": "podcast_list",
            "count": state.podcasts.len(),
            "subscriptions": state.podcasts,
        })),

        "podcast_download" => {
            let timeout =
                Duration::from_millis(opt_u64(fields, "timeout_ms")?.unwrap_or(15_000).max(500));
            let write_tags = opt_bool(fields, "write_tags", true)?;
            let max_episodes = opt_u64(fields, "max_episodes")?.unwrap_or(1).max(1) as usize;
            let ep_guid = opt_str(fields, "episode_guid");
            let ep_index = opt_u64(fields, "episode_index")?.map(|v| v as usize);

            if let Some(enc_url) = opt_str(fields, "enclosure_url") {
                let valid = validate_http_url(enc_url, "enclosure_url")?;
                let show_title = opt_str(fields, "name").unwrap_or("Podcast");
                let ep_title = opt_str(fields, "title").unwrap_or("Episode 01");
                let ep = PodcastEpisode {
                    guid: valid.clone(),
                    title: ep_title.to_owned(),
                    enclosure_url: valid,
                    mime_type: "audio/mpeg".to_owned(),
                    length_bytes: 0,
                    pub_date: String::new(),
                    duration: String::new(),
                    episode_number: Some(1),
                    season_number: None,
                };
                let (path, bytes, tagged) = download_podcast_episode(
                    show_title,
                    opt_str(fields, "artist").unwrap_or(""),
                    &ep,
                    &output_dir,
                    write_tags,
                    timeout,
                    default_enclosure_cap,
                )?;
                return Ok(json!({
                    "action": "podcast_download",
                    "downloaded": 1,
                    "bytes_written": bytes,
                    "episodes": [{
                        "guid": ep.guid,
                        "title": ep.title,
                        "path": path.display().to_string(),
                        "bytes": bytes,
                        "tagged": tagged,
                    }],
                    "elapsed_ms": started.elapsed().as_millis() as u64,
                }));
            }

            let sub_idx = if let Some(pid) =
                opt_str(fields, "podcast_id").or_else(|| opt_str(fields, "id"))
            {
                Some(
                    state
                        .podcasts
                        .iter()
                        .position(|p| p.id == pid)
                        .ok_or_else(|| format!("Podcast subscription {pid:?} not found"))?,
                )
            } else {
                None
            };
            let feed_url = if let Some(idx) = sub_idx {
                state.podcasts[idx].feed_url.clone()
            } else {
                validate_http_url(
                    opt_str(fields, "feed_url")
                        .or_else(|| opt_str(fields, "url"))
                        .ok_or(
                            "podcast_download requires podcast_id, feed_url, or enclosure_url",
                        )?,
                    "feed_url",
                )?
            };
            let xml = fetch_url(&feed_url, &[], timeout)?;
            let feed = parse_podcast_feed(&xml, &feed_url)?;
            let selected: Vec<&PodcastEpisode> = if let Some(guid) = ep_guid {
                feed.episodes.iter().filter(|e| e.guid == guid).collect()
            } else if let Some(idx) = ep_index {
                feed.episodes.get(idx).into_iter().collect()
            } else {
                feed.episodes.iter().take(max_episodes).collect()
            };
            if selected.is_empty() {
                return Err("No matching podcast episode found in feed".into());
            }

            let mut downloaded = Vec::new();
            let mut total_bytes = 0u64;
            for ep in selected {
                let (path, bytes, tagged) = download_podcast_episode(
                    &feed.title,
                    &feed.author,
                    ep,
                    &output_dir,
                    write_tags,
                    timeout,
                    default_enclosure_cap,
                )?;
                total_bytes = total_bytes.saturating_add(bytes);
                if let Some(idx) = sub_idx {
                    if !state.podcasts[idx].downloaded_guids.contains(&ep.guid) {
                        state.podcasts[idx].downloaded_guids.push(ep.guid.clone());
                    }
                    state.podcasts[idx].last_sync_epoch_sec = now_epoch_sec();
                }
                downloaded.push(json!({
                    "guid": ep.guid,
                    "title": ep.title,
                    "path": path.display().to_string(),
                    "bytes": bytes,
                    "tagged": tagged,
                }));
            }
            if sub_idx.is_some() {
                state.save(&data_dir)?;
            }
            Ok(json!({
                "action": "podcast_download",
                "podcast": feed.title,
                "downloaded": downloaded.len(),
                "bytes_written": total_bytes,
                "episodes": downloaded,
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }))
        }

        "podcast_sync" => {
            let timeout =
                Duration::from_millis(opt_u64(fields, "timeout_ms")?.unwrap_or(15_000).max(500));
            let write_tags = opt_bool(fields, "write_tags", true)?;
            let max_episodes = opt_u64(fields, "max_episodes")?.unwrap_or(10).max(1) as usize;
            let filter_id = opt_str(fields, "podcast_id").or_else(|| opt_str(fields, "id"));

            let mut synced_shows = 0usize;
            let mut downloaded_total = 0usize;
            let mut skipped_existing = 0usize;
            let mut bytes_written = 0u64;
            let mut details = Vec::new();
            let now = now_epoch_sec();

            for sub in &mut state.podcasts {
                if let Some(fid) = filter_id {
                    if sub.id != fid {
                        continue;
                    }
                }
                synced_shows += 1;
                let xml = fetch_url(&sub.feed_url, &[], timeout)?;
                let feed = parse_podcast_feed(&xml, &sub.feed_url)?;
                let seen: BTreeSet<String> = sub.downloaded_guids.iter().cloned().collect();
                let mut show_eps = Vec::new();
                for ep in feed.episodes.iter().take(max_episodes) {
                    if seen.contains(&ep.guid) {
                        skipped_existing += 1;
                        continue;
                    }
                    let (path, bytes, tagged) = download_podcast_episode(
                        &sub.title,
                        &sub.author,
                        ep,
                        &output_dir,
                        write_tags,
                        timeout,
                        default_enclosure_cap,
                    )?;
                    sub.downloaded_guids.push(ep.guid.clone());
                    downloaded_total += 1;
                    bytes_written = bytes_written.saturating_add(bytes);
                    show_eps.push(json!({
                        "guid": ep.guid,
                        "title": ep.title,
                        "path": path.display().to_string(),
                        "bytes": bytes,
                        "tagged": tagged,
                    }));
                }
                sub.last_sync_epoch_sec = now;
                details.push(json!({
                    "id": sub.id,
                    "title": sub.title,
                    "new_downloads": show_eps.len(),
                    "episodes": show_eps,
                }));
            }
            if filter_id.is_some() && synced_shows == 0 {
                return Err(format!(
                    "Podcast subscription {:?} not found",
                    filter_id.unwrap()
                ));
            }
            state.save(&data_dir)?;
            Ok(json!({
                "action": "podcast_sync",
                "synced_shows": synced_shows,
                "downloaded": downloaded_total,
                "skipped_existing": skipped_existing,
                "bytes_written": bytes_written,
                "shows": details,
                "elapsed_ms": started.elapsed().as_millis() as u64,
            }))
        }

        "schedule_add" => {
            let kind = opt_str(fields, "schedule_kind")
                .unwrap_or("once")
                .to_ascii_lowercase();
            if !matches!(kind.as_str(), "once" | "weekly") {
                return Err("schedule_kind must be 'once' or 'weekly'".into());
            }
            let (station_id, stream_url, default_name) =
                if let Some(sid) = opt_str(fields, "station_id") {
                    let st = state
                        .stations
                        .iter()
                        .find(|s| s.id == sid)
                        .ok_or_else(|| format!("Radio station {sid:?} not found"))?;
                    (Some(st.id.clone()), st.stream_url.clone(), st.name.clone())
                } else {
                    let url = validate_http_url(
                        opt_str(fields, "stream_url")
                            .or_else(|| opt_str(fields, "url"))
                            .ok_or("schedule_add requires station_id or stream_url/url")?,
                        "stream_url",
                    )?;
                    (None, url, "Scheduled Station".to_owned())
                };
            let duration_seconds = opt_u64(fields, "duration_seconds")?.unwrap_or(60).max(1);
            let now = opt_u64(fields, "now_epoch_sec")?.unwrap_or_else(now_epoch_sec);

            let (start_epoch_sec, weekdays, time_of_day, next_run_epoch_sec) = if kind == "once" {
                let epoch = if let Some(ep) = opt_u64(fields, "start_epoch_sec")? {
                    ep
                } else if let Some(utc) = opt_str(fields, "start_utc") {
                    parse_utc_timestamp(utc)?
                } else {
                    return Err("One-time schedule requires start_utc or start_epoch_sec".into());
                };
                (epoch, Vec::new(), String::new(), epoch)
            } else {
                let raw_days: Vec<String> = match fields.get("weekdays") {
                    Some(Value::Array(arr)) => arr
                        .iter()
                        .map(|v| {
                            v.as_str()
                                .ok_or_else(|| "weekdays entries must be text".to_owned())
                                .and_then(|s| parse_weekday_token(s).map(|(tok, _)| tok.to_owned()))
                        })
                        .collect::<R<Vec<_>>>()?,
                    Some(Value::String(s)) => s
                        .split(',')
                        .filter(|p| !p.trim().is_empty())
                        .map(|p| parse_weekday_token(p).map(|(tok, _)| tok.to_owned()))
                        .collect::<R<Vec<_>>>()?,
                    _ => {
                        return Err(
                            "Weekly schedule requires weekdays (e.g. ['mon','wed','fri'])".into(),
                        )
                    }
                };
                if raw_days.is_empty() {
                    return Err("Weekly schedule requires at least one weekday".into());
                }
                let tod = opt_str(fields, "time_of_day")
                    .ok_or("Weekly schedule requires time_of_day (HH:MM UTC)")?
                    .to_owned();
                let next_ep = next_weekly_occurrence(&raw_days, &tod, now)?;
                (0, raw_days, tod, next_ep)
            };

            let sched = RecordingSchedule {
                id: opt_str(fields, "id")
                    .map(str::to_owned)
                    .unwrap_or_else(|| state.alloc_id("sched")),
                name: opt_str(fields, "name")
                    .map(str::to_owned)
                    .unwrap_or(default_name),
                station_id,
                stream_url,
                schedule_kind: kind,
                start_epoch_sec,
                weekdays,
                time_of_day,
                duration_seconds,
                max_bytes: opt_u64(fields, "max_bytes")?.map(|v| v as usize),
                output_dir: output_dir.display().to_string(),
                output_format: opt_str(fields, "output_format")
                    .unwrap_or("source")
                    .to_owned(),
                auto_split: opt_bool(fields, "auto_split", true)?,
                write_tags: opt_bool(fields, "write_tags", true)?,
                enabled: opt_bool(fields, "enabled", true)?,
                next_run_epoch_sec,
                last_run_epoch_sec: 0,
                run_count: 0,
            };
            {
                let _g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
                let mut latest = BroadcastState::load(&data_dir)?;
                latest.next_id = latest.next_id.max(state.next_id);
                latest.schedules.retain(|s| s.id != sched.id);
                latest.schedules.push(sched.clone());
                latest.save(&data_dir)?;
                state = latest;
            }
            notify_schedule_runner(&data_dir);
            Ok(json!({
                "action": "schedule_add",
                "schedule": sched,
                "next_run_utc": format_utc_timestamp(sched.next_run_epoch_sec),
                "total_schedules": state.schedules.len(),
                "continuation_mode": continuation_mode_for(&data_dir),
                "scheduler": schedule_runner_status(&data_dir),
            }))
        }

        "schedule_list" => Ok(json!({
            "action": "schedule_list",
            "count": state.schedules.len(),
            "schedules": state.schedules.iter().map(|s| json!({
                "id": s.id,
                "name": s.name,
                "station_id": s.station_id,
                "stream_url": s.stream_url,
                "schedule_kind": s.schedule_kind,
                "weekdays": s.weekdays,
                "time_of_day": s.time_of_day,
                "duration_seconds": s.duration_seconds,
                "enabled": s.enabled,
                "next_run_epoch_sec": s.next_run_epoch_sec,
                "next_run_utc": if s.next_run_epoch_sec > 0 { Value::String(format_utc_timestamp(s.next_run_epoch_sec)) } else { Value::Null },
                "last_run_epoch_sec": s.last_run_epoch_sec,
                "run_count": s.run_count,
            })).collect::<Vec<_>>(),
            "continuation_mode": continuation_mode_for(&data_dir),
            "scheduler": schedule_runner_status(&data_dir),
        })),

        "schedule_remove" => {
            let id = opt_str(fields, "id").ok_or("schedule_remove requires id")?;
            let total_schedules = {
                let _g = state_lock.lock().unwrap_or_else(|e| e.into_inner());
                let mut latest = BroadcastState::load(&data_dir)?;
                let before = latest.schedules.len();
                latest.schedules.retain(|s| s.id != id);
                if latest.schedules.len() == before {
                    return Err(format!("Recording schedule {id:?} not found"));
                }
                latest.save(&data_dir)?;
                latest.schedules.len()
            };
            notify_schedule_runner(&data_dir);
            Ok(json!({
                "action": "schedule_remove",
                "removed": id,
                "total_schedules": total_schedules,
            }))
        }

        other => Err(format!("broadcast_capture: unsupported action {other:?}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::audio_track_splitter::tags::parse_id3v2;
    use std::net::TcpListener;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "disc-lib-broadcast-unit-{}-{tag}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn synthetic_mp3_bytes(frames: usize) -> Vec<u8> {
        // Minimal valid MPEG-1 Layer III 128 kbps 44.1 kHz frame (417 bytes each)
        let mut frame = vec![0u8; 417];
        frame[0] = 0xFF;
        frame[1] = 0xFB;
        frame[2] = 0x90;
        frame[3] = 0x00;
        let mut out = Vec::with_capacity(frames * frame.len());
        for i in 0..frames {
            let mut f = frame.clone();
            f[4] = (i & 0xFF) as u8;
            out.extend_from_slice(&f);
        }
        out
    }

    fn build_icy_payload(metaint: usize, segments: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(title, audio) in segments {
            let mut offset = 0usize;
            let mut first = true;
            while offset < audio.len() {
                let end = (offset + metaint).min(audio.len());
                let chunk = &audio[offset..end];
                out.extend_from_slice(chunk);
                if chunk.len() < metaint {
                    out.resize(out.len() + (metaint - chunk.len()), 0);
                }
                if first {
                    let meta = format!("StreamTitle='{title}';");
                    let blocks = meta.len().div_ceil(16).max(1);
                    out.push(blocks as u8);
                    out.extend_from_slice(meta.as_bytes());
                    out.resize(out.len() + (blocks * 16 - meta.len()), 0);
                    first = false;
                } else {
                    out.push(0);
                }
                offset = end;
            }
        }
        out
    }

    #[test]
    fn icy_title_parser_and_utc_weekly_schedule_math() {
        assert_eq!(
            parse_icy_stream_title(b"StreamTitle='Miles Davis - So What';\0\0"),
            Some(("Miles Davis".into(), "So What".into()))
        );
        // 2026-12-28 is a Monday.
        let mon_08 = parse_utc_timestamp("2026-12-28T08:00:00Z").unwrap();
        assert_eq!(format_utc_timestamp(mon_08), "2026-12-28T08:00:00Z");
        let next_wed = next_weekly_occurrence(&["wed".into()], "09:30", mon_08).unwrap();
        assert_eq!(format_utc_timestamp(next_wed), "2026-12-30T09:30:00Z");
        let next_mon = next_weekly_occurrence(&["mon".into()], "07:00", mon_08).unwrap();
        assert_eq!(format_utc_timestamp(next_mon), "2027-01-04T07:00:00Z");
    }

    #[test]
    fn radio_discovery_parallel_icy_capture_wishlist_podcast_and_schedules_roundtrip() {
        let dir = temp_dir("full");
        let out_dir = dir.join("out");
        let mp3_a = synthetic_mp3_bytes(4);
        let mp3_b = synthetic_mp3_bytes(4);
        let metaint = 1024usize;
        let icy1 = build_icy_payload(
            metaint,
            &[
                ("Blue Quartet - Night Train", &mp3_a),
                ("Solar Ensemble - Morning Mist", &mp3_b),
            ],
        );
        let icy2 = build_icy_payload(metaint, &[("Harbor Brass - Golden Hour", &mp3_a)]);
        let pod_audio = synthetic_mp3_bytes(3);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{port}");
        let directory_json = serde_json::to_vec(&json!([
            {"id":"st1","name":"City Jazz FM","stream_url":format!("{base}/stream1"),"genre":"Jazz","country":"US","language":"en","codec":"mp3","bitrate_kbps":192},
            {"id":"st2","name":"Harbor Classic","stream_url":format!("{base}/stream2"),"genre":"Classical","country":"US","language":"en","codec":"mp3","bitrate_kbps":128}
        ])).unwrap();
        let rss_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Signal Craft Weekly</title>
    <itunes:author>Studio Desk</itunes:author>
    <itunes:category text="Technology"/>
    <item>
      <title>Episode One Mastering</title>
      <guid>ep-001</guid>
      <itunes:episode>1</itunes:episode>
      <enclosure url="{base}/pod1.mp3" length="{}" type="audio/mpeg"/>
    </item>
  </channel>
</rss>"#,
            pod_audio.len()
        )
        .into_bytes();

        let server = std::thread::spawn(move || {
            for _ in 0..9 {
                let Ok((mut s, _)) = listener.accept() else {
                    break;
                };
                let mut req = [0u8; 2048];
                let n = s.read(&mut req).unwrap_or(0);
                let path = String::from_utf8_lossy(&req[..n])
                    .lines()
                    .next()
                    .and_then(|l| l.split_whitespace().nth(1))
                    .unwrap_or("/")
                    .to_owned();
                match path.as_str() {
                    "/dir.json" => {
                        let hdr = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", directory_json.len());
                        let _ = s.write_all(hdr.as_bytes());
                        let _ = s.write_all(&directory_json);
                    }
                    "/stream1" => {
                        let hdr = format!("ICY 200 OK\r\nicy-name: City Jazz FM\r\nicy-genre: Jazz\r\nicy-br: 192\r\nicy-metaint: {metaint}\r\nContent-Type: audio/mpeg\r\n\r\n");
                        let _ = s.write_all(hdr.as_bytes());
                        let _ = s.write_all(&icy1);
                    }
                    "/stream2" => {
                        let hdr = format!("ICY 200 OK\r\nicy-name: Harbor Classic\r\nicy-genre: Classical\r\nicy-br: 128\r\nicy-metaint: {metaint}\r\nContent-Type: audio/mpeg\r\n\r\n");
                        let _ = s.write_all(hdr.as_bytes());
                        let _ = s.write_all(&icy2);
                    }
                    "/feed.xml" => {
                        let hdr = format!("HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", rss_xml.len());
                        let _ = s.write_all(hdr.as_bytes());
                        let _ = s.write_all(&rss_xml);
                    }
                    "/pod1.mp3" => {
                        let hdr = format!("HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", pod_audio.len());
                        let _ = s.write_all(hdr.as_bytes());
                        let _ = s.write_all(&pod_audio);
                    }
                    _ => {
                        let _ = s.write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n");
                    }
                }
            }
        });

        // 1. Discover stations & save to catalog
        let disc = operation_in(
            &json!({"action": "radio_discover", "directory_url": format!("{base}/dir.json"), "save_results": true}),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(disc["count"], 2);
        assert_eq!(disc["saved_added"], 2);

        // 2. Add wishlist rule matching "Night Train"
        let wl = operation_in(
            &json!({"action": "wishlist_add", "artist": "Blue Quartet", "title": "Night Train", "min_bitrate_kbps": 128}),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(wl["total_rules"], 1);

        // 3. Parallel recording of both stations with ICY splitting + ID3v2 tagging + wishlist matching
        let rec = operation_in(
            &json!({
                "action": "radio_record_parallel",
                "output_dir": out_dir,
                "duration_seconds": 3,
                "stations": [
                    {"name": "City Jazz FM", "url": format!("{base}/stream1"), "genre": "Jazz", "bitrate_kbps": 192},
                    {"name": "Harbor Classic", "url": format!("{base}/stream2"), "genre": "Classical", "bitrate_kbps": 128}
                ]
            }),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(rec["stations_recorded"], 2);
        assert_eq!(rec["tracks_saved"], 3);
        assert_eq!(rec["wishlist_matches"].as_array().unwrap().len(), 1);
        let first_track_path =
            PathBuf::from(rec["stations"][0]["tracks"][0]["path"].as_str().unwrap());
        let tagged = parse_id3v2(&fs::read(&first_track_path).unwrap()).unwrap();
        assert_eq!(tagged.artist.as_deref(), Some("Blue Quartet"));
        assert_eq!(tagged.title.as_deref(), Some("Night Train"));

        // 4. Podcast subscribe & sync (downloads episode + tags ID3v2 + deduplicates on 2nd sync)
        let sub = operation_in(
            &json!({"action": "podcast_subscribe", "feed_url": format!("{base}/feed.xml")}),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(sub["available_episodes"], 1);
        let sync1 = operation_in(
            &json!({"action": "podcast_sync", "output_dir": out_dir}),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(sync1["downloaded"], 1);
        let sync2 = operation_in(
            &json!({"action": "podcast_sync", "output_dir": out_dir}),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(sync2["downloaded"], 0);
        assert_eq!(sync2["skipped_existing"], 1);

        // 5. One-time and weekly station recording schedules + due execution
        let due_ts = parse_utc_timestamp("2026-12-28T10:00:00Z").unwrap();
        operation_in(
            &json!({
                "action": "schedule_add",
                "name": "Morning Jazz Once",
                "url": format!("{base}/stream1"),
                "schedule_kind": "once",
                "start_utc": "2026-12-28T10:00:00Z",
                "duration_seconds": 2,
                "output_dir": out_dir
            }),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        operation_in(
            &json!({
                "action": "schedule_add",
                "name": "Weekly Classic",
                "url": format!("{base}/stream2"),
                "schedule_kind": "weekly",
                "weekdays": ["mon", "fri"],
                "time_of_day": "10:00",
                "duration_seconds": 2,
                "now_epoch_sec": due_ts,
                "output_dir": out_dir
            }),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        let ran = operation_in(
            &json!({"action": "schedule_run_due", "now_epoch_sec": due_ts}),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(ran["due_count"], 2);
        assert_eq!(ran["executed_count"], 2);

        let _ = server.join();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_schedule_runner_executes_due_schedule_unattended() {
        let dir = temp_dir("bg-runner");
        let out_dir = dir.join("out");
        let mp3 = synthetic_mp3_bytes(3);
        let metaint = 512usize;
        let icy = build_icy_payload(metaint, &[("Trio North - Dawn Pulse", &mp3)]);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let stream_url = format!("http://127.0.0.1:{port}/live");
        let server = std::thread::spawn(move || {
            if let Ok((mut s, _)) = listener.accept() {
                let mut req = [0u8; 1024];
                let _ = s.read(&mut req);
                let hdr = format!(
                    "ICY 200 OK\r\nicy-name: Night Pulse FM\r\nicy-genre: Ambient\r\nicy-br: 192\r\nicy-metaint: {metaint}\r\nContent-Type: audio/mpeg\r\n\r\n"
                );
                let _ = s.write_all(hdr.as_bytes());
                let _ = s.write_all(&icy);
            }
        });

        // Before starting the runner, continuation_mode must honestly report one-shot-cli.
        let before = operation_in(
            &json!({"action": "schedule_status"}),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(before["continuation_mode"], "one-shot-cli");
        assert_eq!(before["scheduler"]["running"], false);

        // Start real unattended background runner with a fast poll interval.
        let started = operation_in(
            &json!({"action": "schedule_start", "poll_interval_ms": 100}),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(started["continuation_mode"], "background-worker");
        assert_eq!(started["scheduler"]["running"], true);

        // Add a one-time schedule due in 1 second; NEVER call schedule_run_due.
        let due_at = now_epoch_sec().saturating_add(1);
        let added = operation_in(
            &json!({
                "action": "schedule_add",
                "name": "Unattended Night Pulse",
                "url": stream_url,
                "schedule_kind": "once",
                "start_epoch_sec": due_at,
                "duration_seconds": 2,
                "output_dir": out_dir
            }),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(added["continuation_mode"], "background-worker");

        // Wait up to 8 seconds for the background runner to fire unattended.
        let deadline = Instant::now() + Duration::from_secs(8);
        let mut fired = false;
        while Instant::now() < deadline {
            let list = operation_in(
                &json!({"action": "schedule_list"}),
                &dir,
                ResourceMode::Standard,
            )
            .unwrap();
            let s = &list["schedules"][0];
            if s["run_count"].as_u64() == Some(1) && s["enabled"] == false {
                fired = true;
                break;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        assert!(
            fired,
            "background schedule runner did not execute due schedule unattended"
        );

        let status = operation_in(
            &json!({"action": "schedule_status"}),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert!(
            status["scheduler"]["auto_executed_count"]
                .as_u64()
                .unwrap_or(0)
                >= 1,
            "scheduler must report auto_executed_count >= 1: {status}"
        );

        let track_path = out_dir
            .join("Radio")
            .join("Unattended Night Pulse")
            .join("Trio North")
            .join("01 - Dawn Pulse.mp3");
        assert!(
            track_path.is_file(),
            "expected unattended track at {}",
            track_path.display()
        );
        let tagged = parse_id3v2(&fs::read(&track_path).unwrap()).unwrap();
        assert_eq!(tagged.artist.as_deref(), Some("Trio North"));
        assert_eq!(tagged.title.as_deref(), Some("Dawn Pulse"));

        let stopped = operation_in(
            &json!({"action": "schedule_stop"}),
            &dir,
            ResourceMode::Standard,
        )
        .unwrap();
        assert_eq!(stopped["continuation_mode"], "one-shot-cli");
        assert_eq!(stopped["scheduler"]["running"], false);

        let _ = server.join();
        let _ = fs::remove_dir_all(&dir);
    }
}
