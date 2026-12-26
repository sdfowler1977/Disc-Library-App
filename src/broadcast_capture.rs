//! Pure-Rust Broadcast Radio, Podcast, Direct Stream, Recording Timer, and
//! Wish-List Capture Engine.
//!
//! 100% owned Rust with zero external runtime binaries:
//! - **Internet radio recording (Shoutcast / Icecast HTTP & HTTPS)**:
//!   - Sends `Icy-MetaData: 1`, negotiates `icy-metaint`, demuxes inline ICY
//!     `StreamTitle='Artist - Title';` blocks without corrupting a single audio
//!     frame byte, streams chunks incrementally to bounded disk spool files so
//!     active RAM stays bounded against one shared R16 memory budget across all
//!     concurrent stations, automatically splits tracks at title transitions,
//!     embeds ID3v2.3 tags on MP3 streams (or re-encodes via `audio_codecs`
//!     when a target audio format is chosen), and records 100+ stations
//!     simultaneously (uncapped in YOLO mode).
//! - **Direct music/video streaming capture**:
//!   - Captures HLS, MPEG-DASH, RTSP, and MPEG-TS streams via
//!     `crate::stream_ingest` with wish-list matching and scheduled timer
//!     support.
//! - **Automatic recurring recording timers & scheduler**:
//!   - Persists one-shot and recurring (`once`, `daily`, `weekly`, `weekdays`,
//!     `weekends`) timers for radio stations, podcast feeds, and live streams
//!     with crash-safe atomic store updates, cross-process locking, bounded
//!     expiring execution leases, safe retry backoff, and an automatic
//!     background scheduler wired into both the desktop app and headless
//!     server.
//! - **Podcast RSS 2.0 / Atom capture & organization**:
//!   - Parses RSS 2.0 and Atom feeds in pure Rust, strictly verifies
//!     `Content-Length`, chunked transfer termination, timeout failure, and
//!     byte-cap completeness before publishing episodes atomically and
//!     recording episode GUIDs, organizing finished files into
//!     `Podcasts/<Show>/<Date> - <Episode>.<ext>`.
//! - **Wish-list auto-capture**:
//!   - Evaluates artist/title/genre/keyword + minimum-bitrate rules across
//!     live radio ICY tracks, podcast episodes, and direct music/video stream
//!     captures, publishing fulfilled captures atomically into `Wishlist/` with
//!     deduplication and fulfillment caps.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};

use crate::memory_budget::{self, ResourceMode};

pub type R<T> = Result<T, String>;

/// Default simultaneous radio station recording capacity in Standard/Performance
/// modes (meets the 100-station baseline; explicit higher values are honored,
/// and YOLO mode lifts all software caps).
pub const DEFAULT_MAX_PARALLEL_STATIONS: usize = 100;

/// Default podcast enclosure download limit in Standard/Performance modes
/// (256 MiB). Lifted in YOLO mode when no explicit `max_bytes` is passed.
pub const DEFAULT_PODCAST_MAX_BYTES: u64 = 256 * 1024 * 1024;

/// Maximum per-station RAM write buffer before flushing to the track spool file.
const STREAM_SPOOL_CHUNK_BYTES: usize = 64 * 1024;

/// Default background scheduler poll interval in seconds.
pub const DEFAULT_SCHEDULER_CADENCE_SECS: u64 = 5;

/// Every action accepted by the `broadcast_capture` operation across CLI, GUI,
/// and MCP/ACP/A2A.
pub const ACTIONS: &[&str] = &[
    "status",
    "station_add",
    "station_remove",
    "station_list",
    "radio_record",
    "stream_record",
    "timer_add",
    "timer_remove",
    "timer_list",
    "timer_run_due",
    "scheduler_status",
    "scheduler_start",
    "scheduler_stop",
    "podcast_subscribe",
    "podcast_unsubscribe",
    "podcast_list",
    "podcast_sync",
    "wishlist_add",
    "wishlist_remove",
    "wishlist_list",
    "wishlist_match",
];

pub const ALLOWED_FIELDS: &[&str] = &[
    "action",
    "data_dir",
    "output_dir",
    "output_format",
    "id",
    "name",
    "url",
    "urls",
    "stations",
    "genre",
    "bitrate_kbps",
    "favorite",
    "duration_seconds",
    "max_bytes",
    "max_tracks",
    "split_tracks",
    "write_tags",
    "timeout_seconds",
    "max_parallel_stations",
    "kind",
    "target",
    "schedule",
    "start_epoch_secs",
    "now_epoch_secs",
    "poll_interval_seconds",
    "enabled",
    "dry_run",
    "max_episodes",
    "artist",
    "title",
    "keyword",
    "min_bitrate_kbps",
    "max_captures",
];

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(1);

fn unique_temp_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    dir.join(format!(".{stem}.{}.{seq}.{ext}", std::process::id()))
}

struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn new(path: PathBuf) -> Self {
        Self { path, armed: true }
    }

    fn disarm(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> R<()> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let stem = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("broadcast");
    let tmp = unique_temp_path(parent, stem, "tmp");
    let mut guard = TempFileGuard::new(tmp.clone());
    {
        let mut f = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| format!("Cannot create temporary file {}: {e}", tmp.display()))?;
        f.write_all(bytes)
            .map_err(|e| format!("Cannot write {}: {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("Cannot sync {}: {e}", tmp.display()))?;
    }
    disc_os_ffi::fs::replace_file_atomic(&tmp, path)?;
    guard.disarm();
    Ok(())
}

fn copy_file_atomic(src: &Path, dst: &Path) -> R<()> {
    let parent = dst
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    let stem = dst
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("wishlist");
    let tmp = unique_temp_path(parent, stem, "tmp");
    let mut guard = TempFileGuard::new(tmp.clone());
    {
        let mut reader = File::open(src)
            .map_err(|e| format!("Cannot open {} for wish-list copy: {e}", src.display()))?;
        let mut writer = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp)
            .map_err(|e| format!("Cannot create {}: {e}", tmp.display()))?;
        std::io::copy(&mut reader, &mut writer)
            .map_err(|e| format!("Cannot copy {} -> {}: {e}", src.display(), tmp.display()))?;
        writer
            .sync_all()
            .map_err(|e| format!("Cannot sync {}: {e}", tmp.display()))?;
    }
    disc_os_ffi::fs::replace_file_atomic(&tmp, dst)?;
    guard.disarm();
    Ok(())
}

// ---------------------------------------------------------------------------
// Persisted state model & crash-safe locked BroadcastStore (P1-09)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RadioStation {
    pub id: String,
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub favorite: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct RecordingTimer {
    pub id: String,
    pub name: String,
    /// `"radio"`, `"podcast"`, or `"stream"`.
    pub kind: String,
    /// Station/subscription ID or direct URL.
    pub target: String,
    /// `"once"`, `"daily"`, `"weekly"`, `"weekdays"`, or `"weekends"`.
    pub schedule: String,
    pub start_epoch_secs: u64,
    pub duration_seconds: u64,
    #[serde(default)]
    pub output_dir: String,
    #[serde(default)]
    pub output_format: String,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub last_run_epoch_secs: Option<u64>,
    #[serde(default)]
    pub runs_completed: u64,
    /// Active execution lease owner (prevents overlapping runs across ticks/processes).
    #[serde(default)]
    pub lease_owner: Option<String>,
    /// Epoch timestamp when `lease_owner` expires so crashed runs recover automatically.
    #[serde(default)]
    pub lease_expires_epoch_secs: Option<u64>,
    /// Consecutive execution failure counter for bounded retry backoff.
    #[serde(default)]
    pub consecutive_failures: u32,
    /// Earliest epoch timestamp when a failed execution may be retried.
    #[serde(default)]
    pub next_retry_epoch_secs: Option<u64>,
    /// Most recent scoped failure message, if any.
    #[serde(default)]
    pub last_error: Option<String>,
    /// Truthful durable lifecycle state (`idle`, `running`, `succeeded`, `retrying`).
    #[serde(default = "default_idle")]
    pub last_status: String,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastSubscription {
    pub id: String,
    pub name: String,
    pub feed_url: String,
    #[serde(default)]
    pub output_dir: String,
    #[serde(default)]
    pub downloaded_guids: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct WishlistRule {
    pub id: String,
    #[serde(default)]
    pub artist: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub keyword: String,
    #[serde(default)]
    pub min_bitrate_kbps: u32,
    #[serde(default)]
    pub output_format: String,
    #[serde(default)]
    pub max_captures: u32,
    #[serde(default)]
    pub captures_count: u32,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub captured_keys: Vec<String>,
    #[serde(default)]
    pub captured_files: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct BroadcastStore {
    #[serde(default)]
    pub stations: Vec<RadioStation>,
    #[serde(default)]
    pub timers: Vec<RecordingTimer>,
    #[serde(default)]
    pub podcasts: Vec<PodcastSubscription>,
    #[serde(default)]
    pub wishlist: Vec<WishlistRule>,
}

fn default_true() -> bool {
    true
}

fn default_idle() -> String {
    "idle".to_owned()
}

fn store_process_mutex(data_dir: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<BTreeMap<PathBuf, Arc<Mutex<()>>>>> = OnceLock::new();
    let canonical = fs::canonicalize(data_dir).unwrap_or_else(|_| data_dir.to_path_buf());
    let map = LOCKS.get_or_init(|| Mutex::new(BTreeMap::new()));
    let mut guard = map.lock().unwrap_or_else(|e| e.into_inner());
    guard
        .entry(canonical)
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

struct StoreLockGuard {
    _arc: Arc<Mutex<()>>,
    _file: File,
}

fn with_store_lock<T>(data_dir: &Path, f: impl FnOnce() -> R<T>) -> R<T> {
    fs::create_dir_all(data_dir).map_err(|e| e.to_string())?;
    let arc = store_process_mutex(data_dir);
    let _mem_guard = arc.lock().unwrap_or_else(|e| e.into_inner());
    let lock_path = data_dir.join("broadcast_capture.lock");
    let lock_file = OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(&lock_path)
        .map_err(|e| format!("Cannot open broadcast store lock {}: {e}", lock_path.display()))?;
    lock_file
        .lock()
        .map_err(|e| format!("Cannot acquire exclusive broadcast store lock {}: {e}", lock_path.display()))?;
    let _guard = StoreLockGuard {
        _arc: arc.clone(),
        _file: lock_file,
    };
    f()
}

impl BroadcastStore {
    pub fn store_path(data_dir: &Path) -> PathBuf {
        data_dir.join("broadcast_capture.json")
    }

    pub fn load(data_dir: &Path) -> R<Self> {
        with_store_lock(data_dir, || Self::load_unlocked(data_dir))
    }

    fn load_unlocked(data_dir: &Path) -> R<Self> {
        let path = Self::store_path(data_dir);
        if !path.is_file() {
            return Ok(Self::default());
        }
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        serde_json::from_str(&text)
            .map_err(|e| format!("Malformed broadcast store {}: {e}", path.display()))
    }

    /// Crash-safe atomic persistence: writes to a unique temp file in
    /// `data_dir`, flushes with `sync_all`, and atomically replaces
    /// `broadcast_capture.json` without ever unlinking the existing store first.
    pub fn save(&self, data_dir: &Path) -> R<()> {
        with_store_lock(data_dir, || self.save_unlocked(data_dir))
    }

    fn save_unlocked(&self, data_dir: &Path) -> R<()> {
        fs::create_dir_all(data_dir).map_err(|e| e.to_string())?;
        let path = Self::store_path(data_dir);
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        write_bytes_atomic(&path, text.as_bytes())
    }

    /// Execute an atomic, locked read-modify-write transaction against
    /// `broadcast_capture.json`, preventing lost updates across concurrent
    /// CLI, GUI, served, and background scheduler calls.
    pub fn update<T>(data_dir: &Path, f: impl FnOnce(&mut Self) -> R<(T, bool)>) -> R<T> {
        with_store_lock(data_dir, || {
            let mut store = Self::load_unlocked(data_dir)?;
            let (out, dirty) = f(&mut store)?;
            if dirty {
                store.save_unlocked(data_dir)?;
            }
            Ok(out)
        })
    }
}

// ---------------------------------------------------------------------------
// Shared R16 Memory Budget Accounting (P1-03) & Filesystem Sanitizers
// ---------------------------------------------------------------------------

static GLOBAL_BROADCAST_RESERVED_BYTES: AtomicU64 = AtomicU64::new(0);
static GLOBAL_BROADCAST_PEAK_BYTES: AtomicU64 = AtomicU64::new(0);

/// Maximum concurrent OS worker threads for due timer execution in Standard mode.
pub const DEFAULT_MAX_STANDARD_TIMER_WORKERS: usize = 16;
/// Maximum concurrent OS worker threads for due timer execution in Performance mode.
pub const DEFAULT_MAX_PERFORMANCE_TIMER_WORKERS: usize = 32;

/// Resolve bounded worker-pool size for due broadcast timer execution.
///
/// - Standard mode: multicore bounded pool (`2 * cores`, clamped to `2..=16`,
///   capped by `due_count`) so bursts of due timers never spawn an unbounded OS
///   thread per timer.
/// - Performance mode: expanded bounded pool (`4 * cores`, clamped to `4..=32`).
/// - YOLO mode (R16): software thread cap lifted (`due_count`).
pub fn resolve_timer_worker_count(due_count: usize, mode: ResourceMode) -> usize {
    if due_count == 0 {
        return 0;
    }
    let cores = memory_budget::host_cpu_cores().max(1);
    match mode {
        ResourceMode::Yolo => due_count,
        ResourceMode::Performance => {
            let cap = cores
                .saturating_mul(4)
                .clamp(4, DEFAULT_MAX_PERFORMANCE_TIMER_WORKERS);
            due_count.min(cap).max(1)
        }
        ResourceMode::Standard => {
            let cap = cores
                .saturating_mul(2)
                .clamp(2, DEFAULT_MAX_STANDARD_TIMER_WORKERS);
            due_count.min(cap).max(1)
        }
    }
}

/// Shared atomic memory reservation tracker enforcing ONE aggregate process-wide
/// R16 memory ceiling across all concurrent station/podcast/timer operations
/// (lifted in YOLO mode).
#[derive(Debug)]
pub struct SharedCaptureBudget {
    mode: ResourceMode,
    ceiling_bytes: u64,
    enforce_process_wide: bool,
    active_bytes: AtomicU64,
    peak_bytes: AtomicU64,
}

impl SharedCaptureBudget {
    /// Construct a shared budget honoring the active process-wide R16 resource
    /// policy. All instances created via this constructor share one atomic
    /// process-wide reservation counter and ceiling.
    pub fn from_active_policy() -> Self {
        let policy = memory_budget::shared_policy();
        Self::process_wide_with_mode_and_ceiling(policy.mode, policy.system_ceiling())
    }

    /// Construct a process-wide shared budget with an explicit mode and ceiling
    /// contending on the single global atomic reservation counter.
    pub fn process_wide_with_mode_and_ceiling(mode: ResourceMode, ceiling_bytes: u64) -> Self {
        Self {
            mode,
            ceiling_bytes,
            enforce_process_wide: true,
            active_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
        }
    }

    /// Construct an isolated shared budget with an explicit mode and aggregate
    /// byte ceiling (used directly in deterministic single-budget concurrency tests).
    pub fn with_mode_and_ceiling(mode: ResourceMode, ceiling_bytes: u64) -> Self {
        Self {
            mode,
            ceiling_bytes,
            enforce_process_wide: false,
            active_bytes: AtomicU64::new(0),
            peak_bytes: AtomicU64::new(0),
        }
    }

    /// Current aggregate bytes reserved across all process-wide broadcast operations.
    pub fn global_reserved_bytes() -> u64 {
        GLOBAL_BROADCAST_RESERVED_BYTES.load(Ordering::Acquire)
    }

    /// Peak aggregate bytes observed across all process-wide broadcast operations.
    pub fn global_peak_bytes() -> u64 {
        GLOBAL_BROADCAST_PEAK_BYTES.load(Ordering::Acquire)
    }

    pub fn mode(&self) -> ResourceMode {
        self.mode
    }

    pub fn ceiling_bytes(&self) -> u64 {
        self.ceiling_bytes
    }

    pub fn active_bytes(&self) -> u64 {
        self.active_bytes.load(Ordering::Acquire)
    }

    pub fn peak_bytes(&self) -> u64 {
        self.peak_bytes.load(Ordering::Acquire)
    }

    pub fn is_bounded(&self) -> bool {
        self.mode != ResourceMode::Yolo
            && self.ceiling_bytes > 0
            && self.ceiling_bytes != memory_budget::UNBOUNDED_CEILING
    }

    /// Recommended per-worker RAM write buffer size so concurrent workers stay
    /// smoothly inside the aggregate shared ceiling without starving each other.
    pub fn recommended_chunk_bytes(&self, worker_count: usize) -> usize {
        if !self.is_bounded() {
            return STREAM_SPOOL_CHUNK_BYTES;
        }
        let headroom = if self.enforce_process_wide {
            let used = GLOBAL_BROADCAST_RESERVED_BYTES.load(Ordering::Acquire);
            self.ceiling_bytes.saturating_sub(used).max(1024)
        } else {
            self.ceiling_bytes
        };
        let share = headroom / (worker_count.max(1) as u64).saturating_mul(2);
        (share as usize).clamp(1024, STREAM_SPOOL_CHUNK_BYTES)
    }

    fn record_peak(slot: &AtomicU64, candidate: u64) {
        let mut peak = slot.load(Ordering::Relaxed);
        while candidate > peak {
            match slot.compare_exchange_weak(
                peak,
                candidate,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => peak = actual,
            }
        }
    }

    fn try_reserve(&self, delta: u64, purpose: &str) -> R<()> {
        if delta == 0 {
            return Ok(());
        }
        let bounded = self.is_bounded();
        if self.enforce_process_wide {
            let mut gcur = GLOBAL_BROADCAST_RESERVED_BYTES.load(Ordering::Acquire);
            loop {
                let gnext = gcur.saturating_add(delta);
                if bounded && gnext > self.ceiling_bytes {
                    return Err(format!(
                        "{purpose} requires {gnext} process-wide aggregate bytes across active capture operations, exceeding the {:?} shared memory ceiling ({} bytes)",
                        self.mode, self.ceiling_bytes
                    ));
                }
                match GLOBAL_BROADCAST_RESERVED_BYTES.compare_exchange_weak(
                    gcur,
                    gnext,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => {
                        Self::record_peak(&GLOBAL_BROADCAST_PEAK_BYTES, gnext);
                        let local_next = self
                            .active_bytes
                            .fetch_add(delta, Ordering::AcqRel)
                            .saturating_add(delta);
                        Self::record_peak(&self.peak_bytes, local_next);
                        return Ok(());
                    }
                    Err(actual) => gcur = actual,
                }
            }
        }
        let mut cur = self.active_bytes.load(Ordering::Acquire);
        loop {
            let next = cur.saturating_add(delta);
            if bounded && next > self.ceiling_bytes {
                return Err(format!(
                    "{purpose} requires {next} aggregate bytes across active capture workers, exceeding the {:?} shared memory ceiling ({} bytes)",
                    self.mode, self.ceiling_bytes
                ));
            }
            match self.active_bytes.compare_exchange_weak(
                cur,
                next,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => {
                    Self::record_peak(&self.peak_bytes, next);
                    return Ok(());
                }
                Err(actual) => cur = actual,
            }
        }
    }

    fn release(&self, delta: u64) {
        if delta == 0 {
            return;
        }
        self.active_bytes.fetch_sub(delta, Ordering::AcqRel);
        if self.enforce_process_wide {
            let mut cur = GLOBAL_BROADCAST_RESERVED_BYTES.load(Ordering::Acquire);
            loop {
                let next = cur.saturating_sub(delta);
                match GLOBAL_BROADCAST_RESERVED_BYTES.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => break,
                    Err(actual) => cur = actual,
                }
            }
        }
    }

    pub fn lease(&self) -> BudgetLease<'_> {
        BudgetLease {
            budget: self,
            reserved: 0,
        }
    }
}

/// RAII reservation guard bound to one [`SharedCaptureBudget`].
pub struct BudgetLease<'a> {
    budget: &'a SharedCaptureBudget,
    reserved: u64,
}

impl<'a> BudgetLease<'a> {
    pub fn reserve_more(&mut self, delta: u64, purpose: &str) -> R<()> {
        self.budget.try_reserve(delta, purpose)?;
        self.reserved = self.reserved.saturating_add(delta);
        Ok(())
    }

    pub fn release_all(&mut self) {
        if self.reserved > 0 {
            let amt = self.reserved;
            self.reserved = 0;
            self.budget.release(amt);
        }
    }

    pub fn reserved(&self) -> u64 {
        self.reserved
    }
}

impl Drop for BudgetLease<'_> {
    fn drop(&mut self) {
        self.release_all();
    }
}

fn check_capture_memory_budget(requested_bytes: u64, purpose: &str) -> R<()> {
    let policy = memory_budget::shared_policy();
    if policy.mode == ResourceMode::Yolo {
        return Ok(());
    }
    let ceiling = policy.system_ceiling();
    if ceiling > 0 && ceiling != memory_budget::UNBOUNDED_CEILING {
        let already = GLOBAL_BROADCAST_RESERVED_BYTES.load(Ordering::Acquire);
        let aggregate = already.saturating_add(requested_bytes);
        if aggregate > ceiling {
            return Err(format!(
                "{purpose} requires {aggregate} aggregate bytes which exceeds the active {:?} memory ceiling ({ceiling} bytes)",
                policy.mode
            ));
        }
    }
    Ok(())
}

fn sanitize_filename(raw: &str, fallback: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        let bad = matches!(ch, '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*')
            || ch.is_control();
        if bad {
            out.push(' ');
        } else {
            out.push(ch);
        }
    }
    let collapsed: String = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches(|c: char| c == '.' || c == ' ');
    let limited: String = trimmed.chars().take(120).collect();
    if limited.is_empty() {
        fallback.to_owned()
    } else {
        limited
    }
}

fn slug_id(raw: &str, fallback: &str) -> String {
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if !out.ends_with('-') && !out.is_empty() {
            out.push('-');
        }
    }
    let trimmed = out.trim_matches('-');
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn now_epoch_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

// ---------------------------------------------------------------------------
// Pure-Rust HTTP / OS-native HTTPS Client & Completeness-Verified Downloader
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct ParsedUrl {
    https: bool,
    host: String,
    port: u16,
    path_and_query: String,
}

fn parse_http_url(url: &str) -> R<ParsedUrl> {
    let trimmed = url.trim();
    let (https, rest) = if let Some(r) = trimmed.strip_prefix("https://") {
        (true, r)
    } else if let Some(r) = trimmed.strip_prefix("http://") {
        (false, r)
    } else {
        return Err(format!("Unsupported URL scheme (expected http:// or https://): {url}"));
    };
    let (authority, path_and_query) = match rest.find('/') {
        Some(idx) => (&rest[..idx], &rest[idx..]),
        None => (rest, "/"),
    };
    if authority.is_empty() {
        return Err(format!("Missing host in URL: {url}"));
    }
    let default_port = if https { 443 } else { 80 };
    let (host, port) = if let Some(bracket_end) = authority.rfind(']') {
        let h = &authority[1..bracket_end];
        let p = authority[bracket_end + 1..]
            .strip_prefix(':')
            .and_then(|s| s.parse::<u16>().ok())
            .unwrap_or(default_port);
        (h.to_owned(), p)
    } else if let Some(colon) = authority.rfind(':') {
        let h = &authority[..colon];
        let p = authority[colon + 1..]
            .parse::<u16>()
            .map_err(|_| format!("Invalid port in URL: {url}"))?;
        (h.to_owned(), p)
    } else {
        (authority.to_owned(), default_port)
    };
    Ok(ParsedUrl {
        https,
        host,
        port,
        path_and_query: path_and_query.to_owned(),
    })
}

enum HttpByteStream {
    Plain(TcpStream),
    Tls(disc_os_ffi::tls_http::TlsStream),
}

impl Read for HttpByteStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        match self {
            Self::Plain(s) => s.read(buf),
            Self::Tls(s) => s.read(buf),
        }
    }
}

impl Write for HttpByteStream {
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

struct OpenHttpResponse {
    status: u16,
    headers: Vec<(String, String)>,
    buffered_body: Vec<u8>,
    stream: HttpByteStream,
}

impl OpenHttpResponse {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case(name))
            .map(|(_, v)| v.as_str())
    }

    fn content_length(&self) -> R<Option<u64>> {
        let Some(raw) = self.header("content-length") else {
            return Ok(None);
        };
        let parsed = raw
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("Invalid Content-Length header {raw:?}"))?;
        Ok(Some(parsed))
    }
}

fn open_http_stream(
    url: &str,
    extra_headers: &[(&str, &str)],
    timeout: Duration,
    redirects_left: usize,
) -> R<OpenHttpResponse> {
    let parsed = parse_http_url(url)?;
    let mut stream = if parsed.https {
        HttpByteStream::Tls(disc_os_ffi::tls_http::TlsStream::connect(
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
        let tcp = TcpStream::connect_timeout(&addr, timeout)
            .map_err(|e| format!("Connect failed for {url}: {e}"))?;
        let _ = tcp.set_read_timeout(Some(timeout));
        let _ = tcp.set_write_timeout(Some(timeout));
        HttpByteStream::Plain(tcp)
    };

    let host_header =
        if (parsed.https && parsed.port == 443) || (!parsed.https && parsed.port == 80) {
            parsed.host.clone()
        } else {
            format!("{}:{}", parsed.host, parsed.port)
        };
    let mut req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: DiscLibraryBroadcast/1.0\r\nAccept: */*\r\nConnection: close\r\n",
        parsed.path_and_query, host_header
    );
    for (k, v) in extra_headers {
        req.push_str(&format!("{k}: {v}\r\n"));
    }
    req.push_str("\r\n");
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("HTTP request write failed for {url}: {e}"))?;
    stream
        .flush()
        .map_err(|e| format!("HTTP request flush failed for {url}: {e}"))?;

    // Read headers up to `\r\n\r\n` (accepting Shoutcast `ICY 200 OK` as well as `HTTP/1.x`).
    let mut head = Vec::with_capacity(1024);
    let mut chunk = [0u8; 1024];
    let split = loop {
        match stream.read(&mut chunk) {
            Ok(0) => {
                return Err(format!(
                    "Peer closed connection before completing response headers: {url}"
                ));
            }
            Ok(n) => {
                head.extend_from_slice(&chunk[..n]);
                if let Some(pos) = head.windows(4).position(|w| w == b"\r\n\r\n") {
                    break pos;
                }
                if head.len() > 64 * 1024 {
                    return Err(format!("HTTP response headers exceeded 64 KiB for {url}"));
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(format!("HTTP header read failed for {url}: {e}")),
        }
    };

    let header_text = String::from_utf8_lossy(&head[..split]);
    let mut lines = header_text.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("Invalid HTTP/ICY status line from {url}: {status_line:?}"))?;

    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_owned(), v.trim().to_owned()));
        }
    }

    if matches!(status, 301 | 302 | 303 | 307 | 308) {
        if redirects_left == 0 {
            return Err(format!("Too many HTTP redirects for {url}"));
        }
        if let Some((_, loc)) = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("location"))
        {
            let next_url = if loc.starts_with("http://") || loc.starts_with("https://") {
                loc.clone()
            } else {
                let scheme = if parsed.https { "https" } else { "http" };
                format!("{scheme}://{host_header}/{}", loc.trim_start_matches('/'))
            };
            return open_http_stream(&next_url, extra_headers, timeout, redirects_left - 1);
        }
    }

    Ok(OpenHttpResponse {
        status,
        headers,
        buffered_body: head[split + 4..].to_vec(),
        stream,
    })
}

/// Strictly decode an HTTP/1.1 `Transfer-Encoding: chunked` payload, refusing
/// truncated chunks or responses missing the terminating `0\r\n` chunk.
fn decode_http_chunked(raw: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::with_capacity(raw.len());
    let mut pos = 0usize;
    let mut saw_zero_terminator = false;
    while pos < raw.len() {
        let Some(crlf) = raw[pos..].windows(2).position(|w| w == b"\r\n") else {
            return Err("Truncated HTTP chunked header (missing CRLF)".into());
        };
        let size_str = std::str::from_utf8(&raw[pos..pos + crlf])
            .map_err(|_| "Non-UTF8 HTTP chunk size line")?
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        if size_str.is_empty() {
            return Err("Empty HTTP chunk size".into());
        }
        let size = usize::from_str_radix(size_str, 16)
            .map_err(|_| format!("Malformed HTTP chunk size {size_str:?}"))?;
        pos += crlf + 2;
        if size == 0 {
            // Verify trailing CRLF or trailer headers ending with `\r\n\r\n`.
            let rest = &raw[pos..];
            if rest.starts_with(b"\r\n") || rest.windows(4).any(|w| w == b"\r\n\r\n") {
                saw_zero_terminator = true;
                break;
            }
            return Err("Truncated HTTP chunked terminator (missing final CRLF)".into());
        }
        if pos.saturating_add(size).saturating_add(2) > raw.len() {
            return Err(format!(
                "Truncated HTTP chunk payload: declared {size} bytes, only {} bytes remain",
                raw.len().saturating_sub(pos)
            ));
        }
        out.extend_from_slice(&raw[pos..pos + size]);
        pos += size;
        if raw.get(pos..pos + 2) != Some(b"\r\n") {
            return Err("Malformed HTTP chunk terminator (missing CRLF after chunk payload)".into());
        }
        pos += 2;
    }
    if !saw_zero_terminator {
        return Err("Truncated HTTP chunked transfer (missing terminating 0-length chunk)".into());
    }
    Ok(out)
}

/// Fetch a complete HTTP/HTTPS payload into memory with strict completeness
/// validation (P1-01): refuses timeouts, over-cap truncation, `Content-Length`
/// mismatches, and incomplete chunked responses.
fn fetch_http_bytes(
    url: &str,
    timeout: Duration,
    max_bytes: usize,
) -> R<(Vec<(String, String)>, Vec<u8>)> {
    let mut resp = open_http_stream(url, &[], timeout, 5)?;
    if !(200..300).contains(&resp.status) {
        return Err(format!("HTTP {} fetching {url}", resp.status));
    }
    let chunked = resp
        .header("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let expected_len = if chunked { None } else { resp.content_length()? };

    if let Some(len) = expected_len {
        if max_bytes > 0 && len > max_bytes as u64 {
            return Err(format!(
                "HTTP payload size ({len} bytes) exceeds configured cap ({max_bytes} bytes) for {url}"
            ));
        }
        check_capture_memory_budget(len, "HTTP payload fetch")?;
    } else if max_bytes > 0 {
        check_capture_memory_budget(
            (max_bytes as u64).min(STREAM_SPOOL_CHUNK_BYTES as u64),
            "HTTP payload fetch",
        )?;
    }

    let budget = SharedCaptureBudget::from_active_policy();
    let mut lease = budget.lease();
    let mut raw = std::mem::take(&mut resp.buffered_body);
    if !raw.is_empty() {
        if max_bytes > 0 && !chunked && raw.len() > max_bytes {
            return Err(format!(
                "HTTP payload exceeded configured byte cap ({max_bytes} bytes) for {url}"
            ));
        }
        lease.reserve_more(raw.len() as u64, "HTTP payload buffer")?;
    }

    let mut buf = [0u8; 8192];
    loop {
        if let Some(expected) = expected_len {
            if raw.len() as u64 >= expected {
                break;
            }
        }
        match resp.stream.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                let next_len = raw.len().saturating_add(n);
                if max_bytes > 0 && !chunked && next_len > max_bytes {
                    return Err(format!(
                        "HTTP payload exceeded configured byte cap ({max_bytes} bytes) for {url}"
                    ));
                }
                // Guard chunked wire framing overhead cleanly while checking decoded cap below.
                if max_bytes > 0 && chunked && next_len > max_bytes.saturating_add(1024 * 1024) {
                    return Err(format!(
                        "Chunked HTTP payload exceeded configured byte cap ({max_bytes} bytes) for {url}"
                    ));
                }
                lease.reserve_more(n as u64, "HTTP payload buffer")?;
                raw.extend_from_slice(&buf[..n]);
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                return Err(format!(
                    "HTTP body read timed out before completion for {url} after {} bytes: {e}",
                    raw.len()
                ));
            }
            Err(e) => return Err(format!("HTTP body read failed for {url}: {e}")),
        }
    }

    let body = if chunked {
        let decoded = decode_http_chunked(&raw)?;
        if max_bytes > 0 && decoded.len() > max_bytes {
            return Err(format!(
                "Decoded HTTP payload ({} bytes) exceeds configured byte cap ({max_bytes} bytes) for {url}",
                decoded.len()
            ));
        }
        decoded
    } else {
        if let Some(expected) = expected_len {
            if raw.len() as u64 != expected {
                return Err(format!(
                    "Truncated HTTP response for {url}: expected {expected} bytes (Content-Length), received {} bytes",
                    raw.len()
                ));
            }
        }
        raw
    };
    Ok((resp.headers, body))
}

/// Stream an HTTP/HTTPS download directly to a temporary `.part` file on disk
/// using a bounded RAM buffer while enforcing exact `Content-Length`, strict
/// chunked completion, read timeout failure, and optional `max_bytes` ceiling.
fn download_http_to_part_file(
    url: &str,
    part_path: &Path,
    timeout: Duration,
    max_bytes: u64,
    budget: &SharedCaptureBudget,
) -> R<(Vec<(String, String)>, u64)> {
    let mut resp = open_http_stream(url, &[], timeout, 5)?;
    if !(200..300).contains(&resp.status) {
        return Err(format!("HTTP {} downloading {url}", resp.status));
    }
    let chunked = resp
        .header("transfer-encoding")
        .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"));
    let expected_len = if chunked { None } else { resp.content_length()? };

    if let Some(len) = expected_len {
        if max_bytes > 0 && len > max_bytes {
            return Err(format!(
                "Enclosure size ({len} bytes) exceeds configured cap ({max_bytes} bytes) for {url}"
            ));
        }
    }

    let mut out_file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(part_path)
        .map_err(|e| format!("Cannot create download part file {}: {e}", part_path.display()))?;

    let mut lease = budget.lease();
    let total_written: u64;

    if chunked {
        // Stream-read raw chunked framing (bounded by max_bytes + framing slack),
        // strictly verify chunk framing & 0\r\n terminator, then write decoded bytes.
        let mut raw = std::mem::take(&mut resp.buffered_body);
        if !raw.is_empty() {
            lease.reserve_more(raw.len() as u64, "Chunked podcast download buffer")?;
        }
        let mut buf = [0u8; 8192];
        loop {
            match resp.stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let next_len = (raw.len() as u64).saturating_add(n as u64);
                    if max_bytes > 0 && next_len > max_bytes.saturating_add(1024 * 1024) {
                        return Err(format!(
                            "Chunked enclosure exceeded configured byte cap ({max_bytes} bytes) for {url}"
                        ));
                    }
                    lease.reserve_more(n as u64, "Chunked podcast download buffer")?;
                    raw.extend_from_slice(&buf[..n]);
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    return Err(format!(
                        "Enclosure download timed out before completion for {url}: {e}"
                    ));
                }
                Err(e) => return Err(format!("Enclosure download read failed for {url}: {e}")),
            }
        }
        let decoded = decode_http_chunked(&raw)?;
        if max_bytes > 0 && (decoded.len() as u64) > max_bytes {
            return Err(format!(
                "Decoded enclosure ({} bytes) exceeds configured byte cap ({max_bytes} bytes) for {url}",
                decoded.len()
            ));
        }
        out_file
            .write_all(&decoded)
            .map_err(|e| format!("Failed writing {}: {e}", part_path.display()))?;
        total_written = decoded.len() as u64;
    } else {
        lease.reserve_more(STREAM_SPOOL_CHUNK_BYTES as u64, "Podcast stream read buffer")?;
        let mut written = 0u64;
        let initial = std::mem::take(&mut resp.buffered_body);
        if !initial.is_empty() {
            let next = written.saturating_add(initial.len() as u64);
            if max_bytes > 0 && next > max_bytes {
                return Err(format!(
                    "Enclosure exceeded configured byte cap ({max_bytes} bytes) for {url}"
                ));
            }
            out_file
                .write_all(&initial)
                .map_err(|e| format!("Failed writing {}: {e}", part_path.display()))?;
            written = next;
        }
        let mut buf = vec![0u8; STREAM_SPOOL_CHUNK_BYTES];
        loop {
            if let Some(expected) = expected_len {
                if written >= expected {
                    break;
                }
            }
            match resp.stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    let next = written.saturating_add(n as u64);
                    if max_bytes > 0 && next > max_bytes {
                        return Err(format!(
                            "Enclosure exceeded configured byte cap ({max_bytes} bytes) for {url}"
                        ));
                    }
                    out_file
                        .write_all(&buf[..n])
                        .map_err(|e| format!("Failed writing {}: {e}", part_path.display()))?;
                    written = next;
                }
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e)
                    if matches!(
                        e.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    return Err(format!(
                        "Enclosure download timed out before completion for {url} after {written} bytes: {e}"
                    ));
                }
                Err(e) => return Err(format!("Enclosure download read failed for {url}: {e}")),
            }
        }
        if let Some(expected) = expected_len {
            if written != expected {
                return Err(format!(
                    "Truncated enclosure download for {url}: expected {expected} bytes (Content-Length), received {written} bytes"
                ));
            }
        }
        total_written = written;
    }

    if total_written == 0 {
        return Err(format!("Enclosure download returned empty (0-byte) body for {url}"));
    }
    out_file
        .sync_all()
        .map_err(|e| format!("Failed syncing {}: {e}", part_path.display()))?;
    Ok((resp.headers, total_written))
}

// ---------------------------------------------------------------------------
// Shoutcast / Icecast ICY Inline Metadata Demuxer & ID3v2.3 Tagger
// ---------------------------------------------------------------------------

/// Stateful byte-exact ICY inline metadata demuxer.
///
/// Separates interleaved audio bytes and `L * 16`-byte metadata blocks at exact
/// `icy-metaint` intervals regardless of TCP packet framing boundaries.
#[derive(Debug)]
pub struct IcyStreamDemuxer {
    metaint: usize,
    audio_until_meta: usize,
    state: IcyState,
    meta_buf: Vec<u8>,
}

#[derive(Debug)]
enum IcyState {
    Audio,
    MetaLen,
    MetaPayload { remaining: usize },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IcyEvent {
    Audio(Vec<u8>),
    StreamTitle(String),
}

impl IcyStreamDemuxer {
    pub fn new(metaint: usize) -> Self {
        Self {
            metaint,
            audio_until_meta: metaint,
            state: IcyState::Audio,
            meta_buf: Vec::new(),
        }
    }

    /// Feed arbitrary chunk bytes from the network socket and emit clean audio
    /// byte runs + decoded `StreamTitle` transitions.
    pub fn push(&mut self, data: &[u8]) -> Vec<IcyEvent> {
        if self.metaint == 0 {
            if data.is_empty() {
                return Vec::new();
            }
            return vec![IcyEvent::Audio(data.to_vec())];
        }
        let mut events = Vec::new();
        let mut cursor = 0usize;
        while cursor < data.len() {
            match self.state {
                IcyState::Audio => {
                    let take = (data.len() - cursor).min(self.audio_until_meta);
                    if take > 0 {
                        events.push(IcyEvent::Audio(data[cursor..cursor + take].to_vec()));
                        cursor += take;
                        self.audio_until_meta -= take;
                    }
                    if self.audio_until_meta == 0 {
                        self.state = IcyState::MetaLen;
                    }
                }
                IcyState::MetaLen => {
                    let meta_len = usize::from(data[cursor]) * 16;
                    cursor += 1;
                    if meta_len == 0 {
                        self.audio_until_meta = self.metaint;
                        self.state = IcyState::Audio;
                    } else {
                        self.meta_buf.clear();
                        self.meta_buf.reserve(meta_len);
                        self.state = IcyState::MetaPayload {
                            remaining: meta_len,
                        };
                    }
                }
                IcyState::MetaPayload { remaining } => {
                    let take = (data.len() - cursor).min(remaining);
                    self.meta_buf.extend_from_slice(&data[cursor..cursor + take]);
                    cursor += take;
                    let left = remaining - take;
                    if left == 0 {
                        if let Some(title) = parse_icy_stream_title(&self.meta_buf) {
                            events.push(IcyEvent::StreamTitle(title));
                        }
                        self.meta_buf.clear();
                        self.audio_until_meta = self.metaint;
                        self.state = IcyState::Audio;
                    } else {
                        self.state = IcyState::MetaPayload { remaining: left };
                    }
                }
            }
        }
        events
    }
}

/// Extract `StreamTitle` from an ICY metadata block (e.g. `StreamTitle='Artist - Song';`).
pub fn parse_icy_stream_title(raw: &[u8]) -> Option<String> {
    let trimmed = raw
        .iter()
        .copied()
        .take_while(|&b| b != 0)
        .collect::<Vec<u8>>();
    let text = String::from_utf8_lossy(&trimmed);
    let lower = text.to_ascii_lowercase();
    let idx = lower.find("streamtitle='")?;
    let after = &text[idx + "streamtitle='".len()..];
    let end = after.find("';").or_else(|| after.rfind('\''))?;
    let title = after[..end].trim();
    if title.is_empty() {
        None
    } else {
        Some(title.to_owned())
    }
}

/// Split `"Artist - Title"` (common radio convention) into `(artist, title)`.
pub fn split_artist_title(stream_title: &str) -> (String, String) {
    if let Some((a, t)) = stream_title.split_once(" - ") {
        let a = a.trim();
        let t = t.trim();
        if !a.is_empty() && !t.is_empty() {
            return (a.to_owned(), t.to_owned());
        }
    }
    (String::new(), stream_title.trim().to_owned())
}

/// Build an ID3v2.3 tag header carrying `TIT2`, `TPE1`, `TALB`, and `TCON` frames.
pub fn build_id3v23_tag(title: &str, artist: &str, album: &str, genre: &str) -> Vec<u8> {
    let mut frames = Vec::new();
    let push_text_frame = |dst: &mut Vec<u8>, id: &[u8; 4], val: &str| {
        if val.trim().is_empty() {
            return;
        }
        let mut payload = Vec::with_capacity(1 + val.len());
        if val.is_ascii() {
            payload.push(0x00);
            payload.extend_from_slice(val.as_bytes());
        } else {
            payload.push(0x03);
            payload.extend_from_slice(val.as_bytes());
        }
        dst.extend_from_slice(id);
        dst.extend_from_slice(&(payload.len() as u32).to_be_bytes());
        dst.extend_from_slice(&[0x00, 0x00]);
        dst.extend_from_slice(&payload);
    };
    push_text_frame(&mut frames, b"TIT2", title);
    push_text_frame(&mut frames, b"TPE1", artist);
    push_text_frame(&mut frames, b"TALB", album);
    push_text_frame(&mut frames, b"TCON", genre);
    if frames.is_empty() {
        return Vec::new();
    }
    let sz = frames.len() as u32;
    let synchsafe = [
        ((sz >> 21) & 0x7F) as u8,
        ((sz >> 14) & 0x7F) as u8,
        ((sz >> 7) & 0x7F) as u8,
        (sz & 0x7F) as u8,
    ];
    let mut tag = Vec::with_capacity(10 + frames.len());
    tag.extend_from_slice(b"ID3");
    tag.extend_from_slice(&[0x03, 0x00, 0x00]);
    tag.extend_from_slice(&synchsafe);
    tag.extend_from_slice(&frames);
    tag
}

fn extension_for_content_type(content_type: &str, url: &str) -> &'static str {
    let ct = content_type.to_ascii_lowercase();
    if ct.contains("mpeg") || ct.contains("mp3") {
        "mp3"
    } else if ct.contains("aac") || ct.contains("mp4") {
        "aac"
    } else if ct.contains("ogg") || ct.contains("opus") || ct.contains("vorbis") {
        "ogg"
    } else if ct.contains("flac") {
        "flac"
    } else if ct.contains("wav") || ct.contains("wave") {
        "wav"
    } else {
        let lower = url.to_ascii_lowercase();
        let clean = lower.split('?').next().unwrap_or(&lower);
        if clean.ends_with(".aac") || clean.ends_with(".m4a") {
            "aac"
        } else if clean.ends_with(".ogg") || clean.ends_with(".opus") {
            "ogg"
        } else if clean.ends_with(".flac") {
            "flac"
        } else if clean.ends_with(".wav") {
            "wav"
        } else {
            "mp3"
        }
    }
}

// ---------------------------------------------------------------------------
// Internet Radio Recorder: Bounded Disk Spooling + Shared R16 Budget + 100+ Parallel
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct RadioRecordConfig {
    pub url: String,
    pub station_name: String,
    pub output_dir: PathBuf,
    pub output_format: String,
    pub duration_seconds: u64,
    pub max_bytes: u64,
    pub max_tracks: usize,
    pub split_tracks: bool,
    pub write_tags: bool,
    pub timeout_seconds: u64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RecordedTrack {
    pub index: usize,
    pub station: String,
    pub stream_title: String,
    pub artist: String,
    pub title: String,
    pub genre: String,
    pub bitrate_kbps: u32,
    pub bytes: u64,
    pub path: String,
    pub format: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioRecordResult {
    pub station: String,
    pub url: String,
    pub genre: String,
    pub bitrate_kbps: u32,
    pub icy_metaint: usize,
    pub content_type: String,
    pub total_audio_bytes: u64,
    pub tracks: Vec<RecordedTrack>,
}

/// Bounded streaming track spooler writing incoming audio chunks incrementally
/// to a unique `.part` file on disk so unlimited-duration radio captures stay
/// inside a tiny shared RAM reservation and never lose unflushed audio.
struct TrackDiskSpool<'a> {
    station_dir: PathBuf,
    part_path: Option<PathBuf>,
    part_file: Option<File>,
    ram_buf: Vec<u8>,
    ram_flush_threshold: usize,
    spooled_bytes: u64,
    lease: BudgetLease<'a>,
}

impl<'a> TrackDiskSpool<'a> {
    fn new(station_dir: PathBuf, budget: &'a SharedCaptureBudget, ram_flush_threshold: usize) -> Self {
        Self {
            station_dir,
            part_path: None,
            part_file: None,
            ram_buf: Vec::new(),
            ram_flush_threshold: ram_flush_threshold.max(1024),
            spooled_bytes: 0,
            lease: budget.lease(),
        }
    }

    fn is_empty(&self) -> bool {
        self.spooled_bytes == 0 && self.ram_buf.is_empty()
    }

    fn ensure_part_file(&mut self) -> R<()> {
        if self.part_file.is_some() {
            return Ok(());
        }
        let path = unique_temp_path(&self.station_dir, "radio_track", "part");
        let file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|e| format!("Cannot create radio track spool {}: {e}", path.display()))?;
        self.part_path = Some(path);
        self.part_file = Some(file);
        Ok(())
    }

    fn flush_ram_to_disk(&mut self) -> R<()> {
        if self.ram_buf.is_empty() {
            return Ok(());
        }
        self.ensure_part_file()?;
        if let Some(file) = self.part_file.as_mut() {
            file.write_all(&self.ram_buf)
                .map_err(|e| format!("Failed flushing radio spool to disk: {e}"))?;
        }
        self.spooled_bytes = self.spooled_bytes.saturating_add(self.ram_buf.len() as u64);
        self.ram_buf.clear();
        self.lease.release_all();
        Ok(())
    }

    /// Append bytes to the bounded RAM buffer, flushing to disk whenever the
    /// chunk threshold or shared R16 memory budget would be exceeded.
    fn push_bytes(&mut self, bytes: &[u8]) -> R<()> {
        let mut cursor = 0usize;
        while cursor < bytes.len() {
            let chunk_limit = self.ram_flush_threshold;
            let take = (bytes.len() - cursor).min(chunk_limit);
            if self.ram_buf.len().saturating_add(take) > chunk_limit {
                self.flush_ram_to_disk()?;
            }
            if let Err(err) = self
                .lease
                .reserve_more(take as u64, "Shared radio stream buffer")
            {
                // Flush any buffered RAM first to release shared reservation and retry once.
                if !self.ram_buf.is_empty() {
                    self.flush_ram_to_disk()?;
                    self.lease
                        .reserve_more(take as u64, "Shared radio stream buffer")?;
                } else {
                    return Err(err);
                }
            }
            self.ram_buf.extend_from_slice(&bytes[cursor..cursor + take]);
            cursor += take;
            if self.ram_buf.len() >= chunk_limit {
                self.flush_ram_to_disk()?;
            }
        }
        Ok(())
    }

    /// Finalize the current spooled track cleanly into `station_dir`, writing
    /// ID3v2.3 tags via streaming copy (never loading the full track into RAM)
    /// or transcoding if an explicit target format was requested.
    #[allow(clippy::too_many_arguments)]
    fn finalize_track(
        &mut self,
        cfg: &RadioRecordConfig,
        station_name: &str,
        genre: &str,
        bitrate_kbps: u32,
        native_ext: &str,
        title_str: &str,
        tracks: &mut Vec<RecordedTrack>,
        budget: &SharedCaptureBudget,
    ) -> R<()> {
        if self.is_empty() {
            return Ok(());
        }
        self.flush_ram_to_disk()?;
        if let Some(f) = self.part_file.take() {
            f.sync_all()
                .map_err(|e| format!("Failed syncing radio spool file: {e}"))?;
        }
        let Some(part_path) = self.part_path.take() else {
            return Ok(());
        };
        let mut part_guard = TempFileGuard::new(part_path.clone());
        let raw_len = self.spooled_bytes;
        self.spooled_bytes = 0;

        let track_idx = tracks.len() + 1;
        let display_title = if title_str.trim().is_empty() {
            format!("{station_name} - Track {track_idx:02}")
        } else {
            title_str.to_owned()
        };
        let (artist, title) = split_artist_title(&display_title);
        let safe_stem = sanitize_filename(
            &format!("{track_idx:02} - {display_title}"),
            &format!("track_{track_idx:02}"),
        );
        let out_fmt = cfg.output_format.trim().to_ascii_lowercase();
        let want_convert = !out_fmt.is_empty() && out_fmt != "source" && out_fmt != native_ext;

        let final_path: PathBuf;
        let final_ext: String;
        let final_bytes: u64;

        let mut converted_ok = None;
        if want_convert {
            // Reserve transcode buffer against shared R16 budget before loading.
            let mut conv_lease = budget.lease();
            if conv_lease
                .reserve_more(raw_len, "Radio track format conversion")
                .is_ok()
            {
                if let Ok(raw_bytes) = fs::read(&part_path) {
                    let conv_path = self.station_dir.join(format!("{safe_stem}.{out_fmt}"));
                    converted_ok = crate::audio_track_splitter::stream::detect_format(&raw_bytes)
                        .and_then(|in_fmt| {
                            crate::audio_track_splitter::stream::decode_input(
                                in_fmt,
                                &raw_bytes,
                                &conv_path,
                            )
                            .ok()
                        })
                        .and_then(|pcm| {
                            let target_fmt =
                                crate::audio_track_splitter::stream::OutputFormat::from_option(
                                    &out_fmt,
                                )
                                .ok()?;
                            let mut tags = crate::audio_track_splitter::tags::TrackTags::default();
                            if cfg.write_tags {
                                tags.title = (!title.is_empty()).then(|| title.clone());
                                tags.artist = (!artist.is_empty()).then(|| artist.clone());
                                tags.album = Some(station_name.to_owned());
                                tags.genre = (!genre.is_empty()).then(|| genre.to_owned());
                            }
                            crate::audio_track_splitter::stream::render_output(
                                target_fmt,
                                &pcm,
                                &tags,
                                bitrate_kbps.max(192),
                            )
                            .ok()
                        })
                        .map(|rendered| (conv_path, rendered));
                }
            }
        }

        if let Some((conv_path, rendered)) = converted_ok {
            write_bytes_atomic(&conv_path, &rendered)?;
            final_bytes = rendered.len() as u64;
            final_path = conv_path;
            final_ext = out_fmt;
        } else {
            final_path = self.station_dir.join(format!("{safe_stem}.{native_ext}"));
            let tag = if cfg.write_tags && native_ext == "mp3" {
                build_id3v23_tag(&title, &artist, station_name, genre)
            } else {
                Vec::new()
            };
            if tag.is_empty() {
                disc_os_ffi::fs::replace_file_atomic(&part_path, &final_path)?;
                part_guard.disarm();
                final_bytes = raw_len;
            } else {
                // Stream-prepend ID3v2.3 tag in 64 KiB chunks so multi-hour tracks
                // never expand into RAM during finalization.
                let tagged_tmp = unique_temp_path(&self.station_dir, "radio_tagged", "tmp");
                let mut tagged_guard = TempFileGuard::new(tagged_tmp.clone());
                let written = {
                    let mut out = OpenOptions::new()
                        .write(true)
                        .create_new(true)
                        .open(&tagged_tmp)
                        .map_err(|e| e.to_string())?;
                    out.write_all(&tag).map_err(|e| e.to_string())?;
                    let mut src = File::open(&part_path).map_err(|e| e.to_string())?;
                    let copied = std::io::copy(&mut src, &mut out).map_err(|e| e.to_string())?;
                    out.sync_all().map_err(|e| e.to_string())?;
                    (tag.len() as u64).saturating_add(copied)
                };
                disc_os_ffi::fs::replace_file_atomic(&tagged_tmp, &final_path)?;
                tagged_guard.disarm();
                final_bytes = written;
            }
            final_ext = native_ext.to_owned();
        }

        tracks.push(RecordedTrack {
            index: track_idx,
            station: station_name.to_owned(),
            stream_title: display_title,
            artist,
            title,
            genre: genre.to_owned(),
            bitrate_kbps,
            bytes: final_bytes,
            path: final_path.display().to_string(),
            format: final_ext,
        });
        Ok(())
    }
}

impl Drop for TrackDiskSpool<'_> {
    fn drop(&mut self) {
        self.part_file.take();
        if let Some(p) = self.part_path.take() {
            let _ = fs::remove_file(p);
        }
    }
}

pub fn record_radio_station(cfg: &RadioRecordConfig) -> R<RadioRecordResult> {
    let budget = SharedCaptureBudget::from_active_policy();
    record_radio_station_with_budget(cfg, &budget, 1)
}

pub fn record_radio_station_with_budget(
    cfg: &RadioRecordConfig,
    budget: &SharedCaptureBudget,
    concurrent_workers: usize,
) -> R<RadioRecordResult> {
    if cfg.url.trim().is_empty() {
        return Err("Radio recording requires a non-empty station URL".into());
    }
    fs::create_dir_all(&cfg.output_dir).map_err(|e| e.to_string())?;
    let timeout = Duration::from_secs(cfg.timeout_seconds.clamp(1, 120));
    let mut resp = open_http_stream(&cfg.url, &[("Icy-MetaData", "1")], timeout, 5)?;
    if !(200..300).contains(&resp.status) {
        return Err(format!(
            "Radio server returned HTTP {} for {}",
            resp.status, cfg.url
        ));
    }
    let icy_metaint = resp
        .header("icy-metaint")
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(0);
    let station_name = resp
        .header("icy-name")
        .filter(|s| !s.trim().is_empty())
        .map(str::to_owned)
        .unwrap_or_else(|| {
            if cfg.station_name.trim().is_empty() {
                "Radio Stream".to_owned()
            } else {
                cfg.station_name.clone()
            }
        });
    let genre = resp.header("icy-genre").unwrap_or("").to_owned();
    let bitrate_kbps = resp
        .header("icy-br")
        .and_then(|v| v.trim().parse::<u32>().ok())
        .unwrap_or(0);
    let content_type = resp
        .header("content-type")
        .unwrap_or("audio/mpeg")
        .to_owned();
    let native_ext = extension_for_content_type(&content_type, &cfg.url);

    let station_dir = cfg
        .output_dir
        .join("Radio")
        .join(sanitize_filename(&station_name, "Radio"));
    fs::create_dir_all(&station_dir).map_err(|e| e.to_string())?;

    let mut demux = IcyStreamDemuxer::new(icy_metaint);
    let mut current_title = String::new();
    let chunk_limit = budget.recommended_chunk_bytes(concurrent_workers);
    let mut spool = TrackDiskSpool::new(station_dir, budget, chunk_limit);
    let mut tracks: Vec<RecordedTrack> = Vec::new();
    let mut total_audio_bytes = 0u64;
    let deadline = if cfg.duration_seconds > 0 {
        Some(Instant::now() + Duration::from_secs(cfg.duration_seconds))
    } else {
        None
    };

    let mut process_chunk = |bytes: &[u8],
                             cur_title: &mut String,
                             spool: &mut TrackDiskSpool<'_>,
                             total_bytes: &mut u64,
                             tracks: &mut Vec<RecordedTrack>|
     -> R<bool> {
        for ev in demux.push(bytes) {
            match ev {
                IcyEvent::Audio(chunk) => {
                    let take = if cfg.max_bytes > 0 {
                        let remain = cfg.max_bytes.saturating_sub(*total_bytes) as usize;
                        chunk.len().min(remain)
                    } else {
                        chunk.len()
                    };
                    if take > 0 {
                        if let Err(budget_err) = spool.push_bytes(&chunk[..take]) {
                            // Never lose already-captured audio on memory pressure:
                            // flush & finalize the valid captured track before reporting.
                            if !spool.is_empty()
                                && (cfg.max_tracks == 0 || tracks.len() < cfg.max_tracks)
                            {
                                let _ = spool.finalize_track(
                                    cfg,
                                    &station_name,
                                    &genre,
                                    bitrate_kbps,
                                    native_ext,
                                    cur_title,
                                    tracks,
                                    budget,
                                );
                            }
                            return Err(budget_err);
                        }
                        *total_bytes += take as u64;
                    }
                    if cfg.max_bytes > 0 && *total_bytes >= cfg.max_bytes {
                        return Ok(true);
                    }
                }
                IcyEvent::StreamTitle(new_title) => {
                    if cfg.split_tracks && !spool.is_empty() && new_title != *cur_title {
                        spool.finalize_track(
                            cfg,
                            &station_name,
                            &genre,
                            bitrate_kbps,
                            native_ext,
                            cur_title,
                            tracks,
                            budget,
                        )?;
                        if cfg.max_tracks > 0 && tracks.len() >= cfg.max_tracks {
                            *cur_title = new_title;
                            return Ok(true);
                        }
                    }
                    *cur_title = new_title;
                }
            }
        }
        Ok(false)
    };

    let initial = std::mem::take(&mut resp.buffered_body);
    let mut stop = process_chunk(
        &initial,
        &mut current_title,
        &mut spool,
        &mut total_audio_bytes,
        &mut tracks,
    )?;

    let mut read_buf = [0u8; 8192];
    while !stop {
        if let Some(end) = deadline {
            if Instant::now() >= end {
                break;
            }
        }
        match resp.stream.read(&mut read_buf) {
            Ok(0) => break,
            Ok(n) => {
                stop = process_chunk(
                    &read_buf[..n],
                    &mut current_title,
                    &mut spool,
                    &mut total_audio_bytes,
                    &mut tracks,
                )?;
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(e)
                if matches!(
                    e.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                if total_audio_bytes == 0 && deadline.is_none() {
                    return Err(format!(
                        "Radio stream timed out before delivering any audio for {}: {e}",
                        cfg.url
                    ));
                }
                break;
            }
            Err(e) => {
                // Preserve whatever complete audio we already spooled on transient drop
                // only if caller can inspect error; clean up part file via Drop.
                return Err(format!("Radio stream read error for {}: {e}", cfg.url));
            }
        }
    }

    if !spool.is_empty() && (cfg.max_tracks == 0 || tracks.len() < cfg.max_tracks) {
        spool.finalize_track(
            cfg,
            &station_name,
            &genre,
            bitrate_kbps,
            native_ext,
            &current_title,
            &mut tracks,
            budget,
        )?;
    }

    Ok(RadioRecordResult {
        station: station_name,
        url: cfg.url.clone(),
        genre,
        bitrate_kbps,
        icy_metaint,
        content_type,
        total_audio_bytes,
        tracks,
    })
}

/// Resolve simultaneous station worker count honoring R16 YOLO (uncapped) and
/// the 100-station simultaneous baseline (P1-04).
pub fn resolve_station_parallelism(
    station_count: usize,
    requested_max_parallel: Option<usize>,
    mode: ResourceMode,
) -> usize {
    if station_count == 0 {
        return 0;
    }
    match requested_max_parallel.filter(|&v| v > 0) {
        Some(req) => req.min(station_count).max(1),
        None => {
            if mode == ResourceMode::Yolo {
                station_count
            } else {
                station_count.min(DEFAULT_MAX_PARALLEL_STATIONS).max(1)
            }
        }
    }
}

/// Record multiple radio stations simultaneously across concurrent worker
/// threads sharing ONE R16 memory budget (`SharedCaptureBudget`), with no
/// artificial `2 * cpu_cores` or `32` ceiling and no lockstep sequential
/// batching (P1-03 + P1-04).
pub fn record_radio_stations_parallel(
    configs: &[RadioRecordConfig],
    max_parallel: usize,
) -> Vec<R<RadioRecordResult>> {
    let budget = SharedCaptureBudget::from_active_policy();
    record_radio_stations_parallel_with_budget(
        configs,
        (max_parallel > 0).then_some(max_parallel),
        &budget,
    )
}

pub fn record_radio_stations_parallel_with_budget(
    configs: &[RadioRecordConfig],
    requested_max_parallel: Option<usize>,
    budget: &SharedCaptureBudget,
) -> Vec<R<RadioRecordResult>> {
    if configs.is_empty() {
        return Vec::new();
    }
    let worker_count = resolve_station_parallelism(configs.len(), requested_max_parallel, budget.mode());
    let slots: Vec<Mutex<Option<R<RadioRecordResult>>>> =
        (0..configs.len()).map(|_| Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);

    thread::scope(|s| {
        for _ in 0..worker_count {
            let next_ref = &next_idx;
            let slots_ref = &slots;
            s.spawn(move || loop {
                let idx = next_ref.fetch_add(1, Ordering::AcqRel);
                if idx >= configs.len() {
                    break;
                }
                let outcome = record_radio_station_with_budget(&configs[idx], budget, worker_count);
                *slots_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(outcome);
            });
        }
    });

    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or_else(|| Err("Radio worker thread did not produce a result".into()))
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Pure-Rust Podcast RSS 2.0 / Atom Parser & Verified Episode Capture
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct PodcastEpisode {
    pub guid: String,
    pub title: String,
    pub show_title: String,
    pub enclosure_url: String,
    pub media_type: String,
    pub pub_date: String,
    pub duration: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParsedPodcastFeed {
    pub title: String,
    pub episodes: Vec<PodcastEpisode>,
}

fn unescape_xml(raw: &str) -> String {
    let trimmed = raw.trim();
    let stripped = trimmed
        .strip_prefix("<![CDATA[")
        .and_then(|s| s.strip_suffix("]]>"))
        .unwrap_or(trimmed);
    stripped
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&#39;", "'")
        .trim()
        .to_owned()
}

fn extract_xml_tag_body(xml: &str, tag: &str) -> Option<String> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut search_from = 0usize;
    while let Some(rel) = xml[search_from..].find(&open) {
        let start = search_from + rel;
        let after_name = start + open.len();
        let next_ch = xml[after_name..].chars().next();
        if !matches!(next_ch, Some('>' | ' ' | '\t' | '\r' | '\n' | '/')) {
            search_from = after_name;
            continue;
        }
        let gt = xml[after_name..].find('>')? + after_name;
        if xml.as_bytes().get(gt.saturating_sub(1)) == Some(&b'/') {
            return Some(String::new());
        }
        let end = xml[gt + 1..].find(&close)? + gt + 1;
        return Some(unescape_xml(&xml[gt + 1..end]));
    }
    None
}

fn extract_xml_attr(tag_slice: &str, attr: &str) -> Option<String> {
    for quote in ['"', '\''] {
        let needle = format!("{attr}={quote}");
        if let Some(pos) = tag_slice.find(&needle) {
            let rest = &tag_slice[pos + needle.len()..];
            if let Some(end) = rest.find(quote) {
                return Some(unescape_xml(&rest[..end]));
            }
        }
    }
    None
}

fn extract_xml_blocks<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut blocks = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = xml[pos..].find(&open) {
        let start = pos + rel;
        let after = start + open.len();
        let next_ch = xml[after..].chars().next();
        if !matches!(next_ch, Some('>' | ' ' | '\t' | '\r' | '\n')) {
            pos = after;
            continue;
        }
        let Some(gt_rel) = xml[after..].find('>') else {
            break;
        };
        let body_start = after + gt_rel + 1;
        let Some(end_rel) = xml[body_start..].find(&close) else {
            break;
        };
        let body_end = body_start + end_rel;
        blocks.push(&xml[body_start..body_end]);
        pos = body_end + close.len();
    }
    blocks
}

fn normalize_pub_date(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.len() >= 10
        && trimmed.as_bytes()[4] == b'-'
        && trimmed.as_bytes()[7] == b'-'
        && trimmed[..4].chars().all(|c| c.is_ascii_digit())
    {
        return trimmed[..10].to_owned();
    }
    let tokens: Vec<&str> = trimmed
        .split(|c: char| c.is_whitespace() || c == ',')
        .filter(|t| !t.is_empty())
        .collect();
    for i in 0..tokens.len().saturating_sub(2) {
        let Ok(day) = tokens[i].parse::<u32>() else {
            continue;
        };
        let month = match tokens[i + 1].to_ascii_lowercase().as_str() {
            "jan" => Some(1u32),
            "feb" => Some(2),
            "mar" => Some(3),
            "apr" => Some(4),
            "may" => Some(5),
            "jun" => Some(6),
            "jul" => Some(7),
            "aug" => Some(8),
            "sep" => Some(9),
            "oct" => Some(10),
            "nov" => Some(11),
            "dec" => Some(12),
            _ => None,
        };
        let Ok(year) = tokens[i + 2].parse::<u32>() else {
            continue;
        };
        if let Some(m) = month {
            if (1..=31).contains(&day) && (1970..=2999).contains(&year) {
                return format!("{year:04}-{m:02}-{day:02}");
            }
        }
    }
    "undated".to_owned()
}

/// Parse an RSS 2.0 or Atom 1.0 podcast XML feed in pure Rust.
pub fn parse_podcast_feed(xml: &str) -> R<ParsedPodcastFeed> {
    let items = extract_xml_blocks(xml, "item");
    if !items.is_empty() {
        let head = xml.split("<item").next().unwrap_or(xml);
        let show_title = extract_xml_tag_body(head, "title")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Podcast".to_owned());
        let mut episodes = Vec::new();
        for (idx, item) in items.iter().enumerate() {
            let Some(enc_pos) = item.find("<enclosure") else {
                continue;
            };
            let enc_rest = &item[enc_pos..];
            let Some(enc_end) = enc_rest.find('>') else {
                continue;
            };
            let enc_tag = &enc_rest[..=enc_end];
            let Some(enclosure_url) = extract_xml_attr(enc_tag, "url") else {
                continue;
            };
            if enclosure_url.is_empty() {
                continue;
            }
            let media_type =
                extract_xml_attr(enc_tag, "type").unwrap_or_else(|| "audio/mpeg".into());
            let title = extract_xml_tag_body(item, "title")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Episode {}", idx + 1));
            let guid = extract_xml_tag_body(item, "guid")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| enclosure_url.clone());
            let pub_date = extract_xml_tag_body(item, "pubDate")
                .map(|d| normalize_pub_date(&d))
                .unwrap_or_else(|| "undated".to_owned());
            let duration = extract_xml_tag_body(item, "itunes:duration").unwrap_or_default();
            episodes.push(PodcastEpisode {
                guid,
                title,
                show_title: show_title.clone(),
                enclosure_url,
                media_type,
                pub_date,
                duration,
            });
        }
        return Ok(ParsedPodcastFeed {
            title: show_title,
            episodes,
        });
    }

    let entries = extract_xml_blocks(xml, "entry");
    if !entries.is_empty() {
        let head = xml.split("<entry").next().unwrap_or(xml);
        let show_title = extract_xml_tag_body(head, "title")
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Podcast".to_owned());
        let mut episodes = Vec::new();
        for (idx, entry) in entries.iter().enumerate() {
            let mut pos = 0usize;
            let mut found_enclosure = None;
            while let Some(rel) = entry[pos..].find("<link") {
                let s = pos + rel;
                let Some(e) = entry[s..].find('>') else {
                    break;
                };
                let tag = &entry[s..=s + e];
                if extract_xml_attr(tag, "rel").as_deref() == Some("enclosure") {
                    if let Some(href) = extract_xml_attr(tag, "href") {
                        let mtype = extract_xml_attr(tag, "type")
                            .unwrap_or_else(|| "audio/mpeg".into());
                        found_enclosure = Some((href, mtype));
                        break;
                    }
                }
                pos = s + e + 1;
            }
            let Some((enclosure_url, media_type)) = found_enclosure else {
                continue;
            };
            let title = extract_xml_tag_body(entry, "title")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("Episode {}", idx + 1));
            let guid = extract_xml_tag_body(entry, "id")
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| enclosure_url.clone());
            let pub_date = extract_xml_tag_body(entry, "published")
                .or_else(|| extract_xml_tag_body(entry, "updated"))
                .map(|d| normalize_pub_date(&d))
                .unwrap_or_else(|| "undated".to_owned());
            episodes.push(PodcastEpisode {
                guid,
                title,
                show_title: show_title.clone(),
                enclosure_url,
                media_type,
                pub_date,
                duration: String::new(),
            });
        }
        return Ok(ParsedPodcastFeed {
            title: show_title,
            episodes,
        });
    }

    Err("Feed contains neither RSS <item> nor Atom <entry> podcast episodes".into())
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DownloadedEpisode {
    pub guid: String,
    pub show: String,
    pub title: String,
    pub pub_date: String,
    pub bytes: u64,
    pub path: String,
}

pub fn sync_podcast_subscription(
    sub: &mut PodcastSubscription,
    default_output_dir: &Path,
    output_format: &str,
    max_episodes: usize,
    timeout: Duration,
) -> R<Vec<DownloadedEpisode>> {
    let default_cap = if memory_budget::shared_policy().mode == ResourceMode::Yolo {
        0
    } else {
        DEFAULT_PODCAST_MAX_BYTES
    };
    sync_podcast_subscription_with_limit(
        sub,
        default_output_dir,
        output_format,
        max_episodes,
        timeout,
        default_cap,
    )
}

pub fn sync_podcast_subscription_with_limit(
    sub: &mut PodcastSubscription,
    default_output_dir: &Path,
    output_format: &str,
    max_episodes: usize,
    timeout: Duration,
    max_enclosure_bytes: u64,
) -> R<Vec<DownloadedEpisode>> {
    let (_, feed_bytes) = fetch_http_bytes(&sub.feed_url, timeout, 8 * 1024 * 1024)?;
    let xml = String::from_utf8_lossy(&feed_bytes);
    let parsed = parse_podcast_feed(&xml)?;
    if sub.name.trim().is_empty() {
        sub.name = parsed.title.clone();
    }
    let show_name = if sub.name.trim().is_empty() {
        parsed.title.as_str()
    } else {
        sub.name.as_str()
    };
    let root_dir = if sub.output_dir.trim().is_empty() {
        default_output_dir.to_path_buf()
    } else {
        PathBuf::from(&sub.output_dir)
    };
    let show_dir = root_dir
        .join("Podcasts")
        .join(sanitize_filename(show_name, "Podcast"));
    fs::create_dir_all(&show_dir).map_err(|e| e.to_string())?;

    let budget = SharedCaptureBudget::from_active_policy();
    let mut seen: BTreeSet<String> = sub.downloaded_guids.iter().cloned().collect();
    let mut downloaded = Vec::new();
    let limit = if max_episodes == 0 {
        parsed.episodes.len()
    } else {
        max_episodes
    };

    for ep in parsed.episodes {
        if downloaded.len() >= limit {
            break;
        }
        if seen.contains(&ep.guid) {
            continue;
        }
        let part_path = unique_temp_path(&show_dir, "podcast_episode", "part");
        let mut part_guard = TempFileGuard::new(part_path.clone());
        let (hdrs, raw_bytes_len) = download_http_to_part_file(
            &ep.enclosure_url,
            &part_path,
            timeout,
            max_enclosure_bytes,
            &budget,
        )?;
        let ct = hdrs
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
            .map(|(_, v)| v.as_str())
            .unwrap_or(&ep.media_type);
        let native_ext = extension_for_content_type(ct, &ep.enclosure_url);
        let stem = sanitize_filename(&format!("{} - {}", ep.pub_date, ep.title), "episode");
        let target_fmt = output_format.trim().to_ascii_lowercase();
        let final_path: PathBuf;
        let final_bytes: u64;

        let mut converted_ok = None;
        if !target_fmt.is_empty() && target_fmt != "source" && target_fmt != native_ext {
            let mut conv_lease = budget.lease();
            if conv_lease
                .reserve_more(raw_bytes_len, "Podcast episode conversion")
                .is_ok()
            {
                if let Ok(body) = fs::read(&part_path) {
                    let out_path = show_dir.join(format!("{stem}.{target_fmt}"));
                    converted_ok = crate::audio_track_splitter::stream::detect_format(&body)
                        .and_then(|in_fmt| {
                            crate::audio_track_splitter::stream::decode_input(
                                in_fmt, &body, &out_path,
                            )
                            .ok()
                        })
                        .and_then(|pcm| {
                            let fmt =
                                crate::audio_track_splitter::stream::OutputFormat::from_option(
                                    &target_fmt,
                                )
                                .ok()?;
                            let mut tags = crate::audio_track_splitter::tags::TrackTags::default();
                            tags.title = Some(ep.title.clone());
                            tags.album = Some(show_name.to_owned());
                            crate::audio_track_splitter::stream::render_output(
                                fmt, &pcm, &tags, 192,
                            )
                            .ok()
                        })
                        .map(|rendered| (out_path, rendered));
                }
            }
        }

        if let Some((out_path, rendered)) = converted_ok {
            write_bytes_atomic(&out_path, &rendered)?;
            final_bytes = rendered.len() as u64;
            final_path = out_path;
        } else {
            final_path = show_dir.join(format!("{stem}.{native_ext}"));
            disc_os_ffi::fs::replace_file_atomic(&part_path, &final_path)?;
            part_guard.disarm();
            final_bytes = raw_bytes_len;
        }

        seen.insert(ep.guid.clone());
        sub.downloaded_guids.push(ep.guid.clone());
        downloaded.push(DownloadedEpisode {
            guid: ep.guid,
            show: show_name.to_owned(),
            title: ep.title,
            pub_date: ep.pub_date,
            bytes: final_bytes,
            path: final_path.display().to_string(),
        });
    }

    Ok(downloaded)
}

// ---------------------------------------------------------------------------
// Recording Timer Schedule Evaluator & Automatic Background Scheduler (P1-02)
// ---------------------------------------------------------------------------

/// Return whether `timer` is due to fire at `now_epoch_secs` (ignoring lease/retry
/// state; see [`timer_is_claimable`] for full scheduler eligibility).
pub fn timer_is_due(timer: &RecordingTimer, now_epoch_secs: u64) -> bool {
    if !timer.enabled || now_epoch_secs < timer.start_epoch_secs {
        return false;
    }
    let last = timer.last_run_epoch_secs;
    match timer.schedule.as_str() {
        "once" => last.is_none(),
        "daily" => match last {
            None => true,
            Some(prev) => now_epoch_secs.saturating_sub(prev) >= 86_400,
        },
        "weekly" => match last {
            None => true,
            Some(prev) => now_epoch_secs.saturating_sub(prev) >= 7 * 86_400,
        },
        "weekdays" => {
            let dow = (now_epoch_secs / 86_400 + 4) % 7;
            let is_weekday = (1..=5).contains(&dow);
            is_weekday
                && match last {
                    None => true,
                    Some(prev) => (now_epoch_secs / 86_400) > (prev / 86_400),
                }
        }
        "weekends" => {
            let dow = (now_epoch_secs / 86_400 + 4) % 7;
            let is_weekend = dow == 0 || dow == 6;
            is_weekend
                && match last {
                    None => true,
                    Some(prev) => (now_epoch_secs / 86_400) > (prev / 86_400),
                }
        }
        _ => false,
    }
}

/// Return whether `timer` is eligible to be claimed by a scheduler worker at
/// `now_epoch_secs`: it must be due, must not hold an unexpired lease, and must
/// have passed any failure retry backoff timestamp.
pub fn timer_is_claimable(timer: &RecordingTimer, now_epoch_secs: u64) -> bool {
    if !timer_is_due(timer, now_epoch_secs) {
        return false;
    }
    if let Some(exp) = timer.lease_expires_epoch_secs {
        if exp > now_epoch_secs {
            return false;
        }
    }
    if let Some(retry_at) = timer.next_retry_epoch_secs {
        if now_epoch_secs < retry_at {
            return false;
        }
    }
    true
}

fn retry_backoff_secs(consecutive_failures: u32) -> u64 {
    let shift = consecutive_failures.saturating_sub(1).min(5);
    30u64.saturating_mul(1u64 << shift).min(900)
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SchedulerRuntimeStatus {
    pub running: bool,
    pub owner_id: String,
    pub data_dir: String,
    pub output_dir: String,
    pub cadence_ms: u64,
    pub ticks: u64,
    pub last_tick_epoch_secs: Option<u64>,
    pub total_runs_executed: u64,
    pub total_runs_failed: u64,
    pub last_error: Option<String>,
}

impl Default for SchedulerRuntimeStatus {
    fn default() -> Self {
        Self {
            running: false,
            owner_id: String::new(),
            data_dir: String::new(),
            output_dir: String::new(),
            cadence_ms: DEFAULT_SCHEDULER_CADENCE_SECS * 1000,
            ticks: 0,
            last_tick_epoch_secs: None,
            total_runs_executed: 0,
            total_runs_failed: 0,
            last_error: None,
        }
    }
}

/// Live automatic background scheduler for persisted recurring capture timers.
pub struct BroadcastTimerScheduler {
    stop: Arc<AtomicBool>,
    status: Arc<Mutex<SchedulerRuntimeStatus>>,
    handle: Option<JoinHandle<()>>,
}

impl BroadcastTimerScheduler {
    /// Start an automatic background timer runner for `data_dir` polling every
    /// `cadence`. Dropping the returned handle stops the background thread cleanly.
    pub fn start(data_dir: PathBuf, output_dir: PathBuf, cadence: Duration) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let owner_id = format!(
            "scheduler:{}:{}",
            std::process::id(),
            TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed)
        );
        let cadence = cadence.max(Duration::from_millis(25));
        let status = Arc::new(Mutex::new(SchedulerRuntimeStatus {
            running: true,
            owner_id: owner_id.clone(),
            data_dir: data_dir.display().to_string(),
            output_dir: output_dir.display().to_string(),
            cadence_ms: cadence.as_millis() as u64,
            ticks: 0,
            last_tick_epoch_secs: None,
            total_runs_executed: 0,
            total_runs_failed: 0,
            last_error: None,
        }));
        let stop_bg = stop.clone();
        let status_bg = status.clone();
        let handle = thread::Builder::new()
            .name("broadcast-timer-scheduler".to_owned())
            .spawn(move || {
                while !stop_bg.load(Ordering::Acquire) {
                    let now = now_epoch_secs();
                    let tick_res = run_due_timers_for_dir(
                        &data_dir,
                        &output_dir,
                        now,
                        false,
                        0,
                        15,
                        &owner_id,
                    );
                    {
                        let mut st = status_bg.lock().unwrap_or_else(|e| e.into_inner());
                        st.ticks = st.ticks.saturating_add(1);
                        st.last_tick_epoch_secs = Some(now);
                        match tick_res {
                            Ok(val) => {
                                let ok_cnt = val["executed_count"].as_u64().unwrap_or(0);
                                let fail_cnt = val["failed_count"].as_u64().unwrap_or(0);
                                st.total_runs_executed = st.total_runs_executed.saturating_add(ok_cnt);
                                st.total_runs_failed = st.total_runs_failed.saturating_add(fail_cnt);
                                if fail_cnt > 0 {
                                    st.last_error = val["failed"]
                                        .as_array()
                                        .and_then(|arr| arr.first())
                                        .and_then(|item| item["error"].as_str())
                                        .map(str::to_owned);
                                }
                            }
                            Err(err) => {
                                st.total_runs_failed = st.total_runs_failed.saturating_add(1);
                                st.last_error = Some(err);
                            }
                        }
                    }
                    let wake_at = Instant::now() + cadence;
                    while !stop_bg.load(Ordering::Acquire) && Instant::now() < wake_at {
                        let left = wake_at.saturating_duration_since(Instant::now());
                        thread::sleep(left.min(Duration::from_millis(50)));
                    }
                }
                let mut st = status_bg.lock().unwrap_or_else(|e| e.into_inner());
                st.running = false;
            })
            .ok();
        Self {
            stop,
            status,
            handle,
        }
    }

    pub fn status(&self) -> SchedulerRuntimeStatus {
        self.status.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    pub fn stop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
        let mut st = self.status.lock().unwrap_or_else(|e| e.into_inner());
        st.running = false;
    }
}

impl Drop for BroadcastTimerScheduler {
    fn drop(&mut self) {
        self.stop();
    }
}

static GLOBAL_SCHEDULER: OnceLock<Mutex<Option<BroadcastTimerScheduler>>> = OnceLock::new();

fn global_scheduler_slot() -> &'static Mutex<Option<BroadcastTimerScheduler>> {
    GLOBAL_SCHEDULER.get_or_init(|| Mutex::new(None))
}

/// Start (or restart for a new data directory/cadence) the process-wide
/// automatic recurring timer scheduler. Invoked automatically on startup by
/// both the desktop application and headless `--serve` daemon.
pub fn start_global_timer_scheduler(
    data_dir: PathBuf,
    output_dir: PathBuf,
    cadence: Duration,
) -> SchedulerRuntimeStatus {
    let mut slot = global_scheduler_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(existing) = slot.as_ref() {
        let st = existing.status();
        if st.running
            && st.data_dir == data_dir.display().to_string()
            && st.cadence_ms == cadence.max(Duration::from_millis(25)).as_millis() as u64
        {
            return st;
        }
    }
    if let Some(mut old) = slot.take() {
        old.stop();
    }
    let sched = BroadcastTimerScheduler::start(data_dir, output_dir, cadence);
    let st = sched.status();
    *slot = Some(sched);
    st
}

/// Stop the process-wide automatic timer scheduler cleanly on shutdown.
pub fn stop_global_timer_scheduler() -> SchedulerRuntimeStatus {
    let mut slot = global_scheduler_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    if let Some(mut old) = slot.take() {
        old.stop();
        return old.status();
    }
    SchedulerRuntimeStatus::default()
}

/// Report truthful live status of the automatic timer scheduler.
pub fn global_timer_scheduler_status() -> SchedulerRuntimeStatus {
    let slot = global_scheduler_slot()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    slot.as_ref()
        .map(BroadcastTimerScheduler::status)
        .unwrap_or_default()
}

/// Default persistent broadcast data directory for the desktop app and server.
pub fn default_app_data_dir() -> PathBuf {
    if let Ok(env_dir) = std::env::var("DISC_LIBRARY_DATA") {
        if !env_dir.trim().is_empty() {
            return PathBuf::from(env_dir);
        }
    }
    std::env::temp_dir().join("disc-library-broadcast")
}

/// Execute all claimable due timers under durable lease ownership + safe retry.
pub fn run_due_timers_for_dir(
    data_dir: &Path,
    default_output_dir: &Path,
    now: u64,
    dry_run: bool,
    max_bytes: u64,
    timeout_seconds: u64,
    owner_id: &str,
) -> R<Value> {
    #[derive(Clone)]
    struct ClaimedTimer {
        timer: RecordingTimer,
        resolved_radio_url: Option<String>,
        resolved_podcast: Option<PodcastSubscription>,
    }

    let claimed: Vec<ClaimedTimer> = BroadcastStore::update(data_dir, |store| {
        let mut due = Vec::new();
        for timer in &mut store.timers {
            if !timer_is_claimable(timer, now) {
                continue;
            }
            let resolved_radio_url = if timer.kind == "radio" {
                Some(
                    store
                        .stations
                        .iter()
                        .find(|s| s.id == timer.target)
                        .map(|s| s.url.clone())
                        .unwrap_or_else(|| timer.target.clone()),
                )
            } else {
                None
            };
            let resolved_podcast = if timer.kind == "podcast" {
                store
                    .podcasts
                    .iter()
                    .find(|p| p.id == timer.target || p.feed_url == timer.target)
                    .cloned()
            } else {
                None
            };
            if !dry_run {
                let lease_ttl = timer.duration_seconds.saturating_add(120).max(120);
                timer.lease_owner = Some(owner_id.to_owned());
                timer.lease_expires_epoch_secs = Some(now.saturating_add(lease_ttl));
                timer.last_status = "running".to_owned();
            }
            due.push(ClaimedTimer {
                timer: timer.clone(),
                resolved_radio_url,
                resolved_podcast,
            });
        }
        let dirty = !dry_run && !due.is_empty();
        Ok((due, dirty))
    })?;

    if dry_run {
        let planned: Vec<Value> = claimed
            .iter()
            .map(|c| {
                json!({
                    "timer_id": c.timer.id,
                    "kind": c.timer.kind,
                    "target": c.timer.target,
                    "dry_run": true,
                })
            })
            .collect();
        return Ok(json!({
            "action": "timer_run_due",
            "now_epoch_secs": now,
            "dry_run": true,
            "executed_count": planned.len(),
            "failed_count": 0,
            "executed": planned,
            "failed": [],
        }));
    }

    if claimed.is_empty() {
        return Ok(json!({
            "action": "timer_run_due",
            "now_epoch_secs": now,
            "dry_run": false,
            "executed_count": 0,
            "failed_count": 0,
            "executed": [],
            "failed": [],
        }));
    }

    struct CaptureMeta {
        artist: String,
        title: String,
        genre: String,
        bitrate_kbps: u32,
        path: PathBuf,
        output_dir: PathBuf,
    }

    struct TimerOutcome {
        timer_id: String,
        kind: String,
        result: R<(Value, Vec<CaptureMeta>, Option<(String, Vec<String>)>)>,
    }

    let budget = SharedCaptureBudget::from_active_policy();
    let worker_count = resolve_timer_worker_count(claimed.len(), budget.mode());
    let slots: Vec<Mutex<Option<TimerOutcome>>> =
        (0..claimed.len()).map(|_| Mutex::new(None)).collect();
    let next_idx = AtomicUsize::new(0);
    let claimed_ref = &claimed;

    thread::scope(|s| {
        for _ in 0..worker_count {
            let budget_ref = &budget;
            let next_ref = &next_idx;
            let slots_ref = &slots;
            let default_out = default_output_dir.to_path_buf();
            s.spawn(move || loop {
                let idx = next_ref.fetch_add(1, Ordering::AcqRel);
                if idx >= claimed_ref.len() {
                    break;
                }
                let item = &claimed_ref[idx];
                let timer_out_dir = if item.timer.output_dir.trim().is_empty() {
                    default_out.clone()
                } else {
                    PathBuf::from(&item.timer.output_dir)
                };
                let res = match item.timer.kind.as_str() {
                    "radio" => {
                        let url = item
                            .resolved_radio_url
                            .clone()
                            .unwrap_or_else(|| item.timer.target.clone());
                        let cfg = RadioRecordConfig {
                            url,
                            station_name: item.timer.name.clone(),
                            output_dir: timer_out_dir.clone(),
                            output_format: item.timer.output_format.clone(),
                            duration_seconds: item.timer.duration_seconds,
                            max_bytes,
                            max_tracks: 0,
                            split_tracks: true,
                            write_tags: true,
                            timeout_seconds,
                        };
                        record_radio_station_with_budget(&cfg, budget_ref, worker_count).map(|rec| {
                            let metas: Vec<CaptureMeta> = rec
                                .tracks
                                .iter()
                                .map(|trk| CaptureMeta {
                                    artist: trk.artist.clone(),
                                    title: trk.title.clone(),
                                    genre: trk.genre.clone(),
                                    bitrate_kbps: trk.bitrate_kbps,
                                    path: PathBuf::from(&trk.path),
                                    output_dir: timer_out_dir.clone(),
                                })
                                .collect();
                            (
                                json!({
                                    "timer_id": item.timer.id,
                                    "kind": "radio",
                                    "tracks_recorded": rec.tracks.len(),
                                    "bytes": rec.total_audio_bytes,
                                }),
                                metas,
                                None,
                            )
                        })
                    }
                    "podcast" => {
                        let mut sub = item.resolved_podcast.clone().unwrap_or_else(|| {
                            PodcastSubscription {
                                id: item.timer.id.clone(),
                                name: item.timer.name.clone(),
                                feed_url: item.timer.target.clone(),
                                output_dir: timer_out_dir.display().to_string(),
                                downloaded_guids: Vec::new(),
                            }
                        });
                        let persisted_id = item.resolved_podcast.as_ref().map(|p| p.id.clone());
                        let cap = if max_bytes > 0 {
                            max_bytes
                        } else if memory_budget::shared_policy().mode == ResourceMode::Yolo {
                            0
                        } else {
                            DEFAULT_PODCAST_MAX_BYTES
                        };
                        sync_podcast_subscription_with_limit(
                            &mut sub,
                            &timer_out_dir,
                            &item.timer.output_format,
                            10,
                            Duration::from_secs(timeout_seconds),
                            cap,
                        )
                        .map(|eps| {
                            let new_guids: Vec<String> =
                                eps.iter().map(|e| e.guid.clone()).collect();
                            let metas: Vec<CaptureMeta> = eps
                                .iter()
                                .map(|ep| CaptureMeta {
                                    artist: ep.show.clone(),
                                    title: ep.title.clone(),
                                    genre: "podcast".to_owned(),
                                    bitrate_kbps: 0,
                                    path: PathBuf::from(&ep.path),
                                    output_dir: timer_out_dir.clone(),
                                })
                                .collect();
                            (
                                json!({
                                    "timer_id": item.timer.id,
                                    "kind": "podcast",
                                    "episodes_downloaded": eps.len(),
                                }),
                                metas,
                                persisted_id.map(|pid| (pid, new_guids)),
                            )
                        })
                    }
                    "stream" => {
                        let stop = AtomicBool::new(false);
                        let mut scfg = crate::stream_ingest::StreamIngestConfig::new(
                            timer_out_dir.clone(),
                            item.timer.name.clone(),
                        );
                        scfg.timeout = Duration::from_secs(timeout_seconds.clamp(1, 120));
                        if max_bytes > 0 {
                            scfg.max_bytes = Some(usize::try_from(max_bytes).unwrap_or(usize::MAX));
                        }
                        if item.timer.duration_seconds > 0 {
                            scfg.max_segments = Some((item.timer.duration_seconds / 2).max(1) as usize);
                        }
                        crate::stream_ingest::capture_stream(&item.timer.target, &scfg, &stop)
                            .map(|summary| {
                                let metas: Vec<CaptureMeta> = summary
                                    .output_files
                                    .iter()
                                    .map(|path| CaptureMeta {
                                        artist: String::new(),
                                        title: item.timer.name.clone(),
                                        genre: "stream".to_owned(),
                                        bitrate_kbps: 0,
                                        path: path.clone(),
                                        output_dir: timer_out_dir.clone(),
                                    })
                                    .collect();
                                (
                                    json!({
                                        "timer_id": item.timer.id,
                                        "kind": "stream",
                                        "files_captured": summary.output_files.len(),
                                        "bytes": summary.bytes_written,
                                    }),
                                    metas,
                                    None,
                                )
                            })
                    }
                    other => Err(format!("Unsupported timer kind {other:?}")),
                };
                *slots_ref[idx].lock().unwrap_or_else(|e| e.into_inner()) = Some(TimerOutcome {
                    timer_id: item.timer.id.clone(),
                    kind: item.timer.kind.clone(),
                    result: res,
                });
            });
        }
    });

    let outcomes: Vec<TimerOutcome> = slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .unwrap_or_else(|| TimerOutcome {
                    timer_id: "unknown".into(),
                    kind: "unknown".into(),
                    result: Err("Timer worker did not produce an outcome".into()),
                })
        })
        .collect();

    let mut executed = Vec::new();
    let mut failed = Vec::new();
    let mut wishlist_hits = Vec::new();

    BroadcastStore::update(data_dir, |store| {
        for out in outcomes {
            match out.result {
                Ok((summary, metas, podcast_guids)) => {
                    if let Some((pid, new_guids)) = podcast_guids {
                        if let Some(sub) = store.podcasts.iter_mut().find(|p| p.id == pid) {
                            for g in new_guids {
                                if !sub.downloaded_guids.contains(&g) {
                                    sub.downloaded_guids.push(g);
                                }
                            }
                        }
                    }
                    for meta in metas {
                        if let Ok(hits) = evaluate_wishlist_for_capture(
                            &mut store.wishlist,
                            &meta.artist,
                            &meta.title,
                            &meta.genre,
                            meta.bitrate_kbps,
                            &meta.path,
                            &meta.output_dir,
                        ) {
                            wishlist_hits.extend(hits);
                        }
                    }
                    if let Some(t) = store.timers.iter_mut().find(|t| t.id == out.timer_id) {
                        t.lease_owner = None;
                        t.lease_expires_epoch_secs = None;
                        t.last_run_epoch_secs = Some(now);
                        t.runs_completed = t.runs_completed.saturating_add(1);
                        t.consecutive_failures = 0;
                        t.next_retry_epoch_secs = None;
                        t.last_error = None;
                        t.last_status = "succeeded".to_owned();
                        if t.schedule == "once" {
                            t.enabled = false;
                        }
                    }
                    executed.push(summary);
                }
                Err(err) => {
                    if let Some(t) = store.timers.iter_mut().find(|t| t.id == out.timer_id) {
                        t.lease_owner = None;
                        t.lease_expires_epoch_secs = None;
                        t.consecutive_failures = t.consecutive_failures.saturating_add(1);
                        let backoff = retry_backoff_secs(t.consecutive_failures);
                        t.next_retry_epoch_secs = Some(now.saturating_add(backoff));
                        t.last_error = Some(err.clone());
                        t.last_status = "retrying".to_owned();
                    }
                    failed.push(json!({
                        "timer_id": out.timer_id,
                        "kind": out.kind,
                        "error": err,
                    }));
                }
            }
        }
        Ok(((), true))
    })?;

    Ok(json!({
        "action": "timer_run_due",
        "now_epoch_secs": now,
        "dry_run": false,
        "executed_count": executed.len(),
        "failed_count": failed.len(),
        "executed": executed,
        "failed": failed,
        "wishlist_matches": wishlist_hits,
    }))
}

// ---------------------------------------------------------------------------
// Wish-List Auto-Capture Matcher (Radio, Podcast, & Direct Music/Video Streams)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WishlistFulfillment {
    pub rule_id: String,
    pub artist: String,
    pub title: String,
    pub source_path: String,
    pub saved_path: String,
}

fn contains_ci(haystack: &str, needle: &str) -> bool {
    let n = needle.trim();
    if n.is_empty() {
        return true;
    }
    haystack
        .to_ascii_lowercase()
        .contains(&n.to_ascii_lowercase())
}

/// Evaluate wish-list rules against a captured radio track, podcast episode, or
/// music/video stream capture and atomically copy matching files into
/// `<output_dir>/Wishlist/`.
pub fn evaluate_wishlist_for_capture(
    rules: &mut [WishlistRule],
    artist: &str,
    title: &str,
    genre: &str,
    bitrate_kbps: u32,
    source_path: &Path,
    output_dir: &Path,
) -> R<Vec<WishlistFulfillment>> {
    let mut hits = Vec::new();
    let combined = format!("{artist} {title} {genre}");
    let dedup_key = format!(
        "{}|{}",
        artist.trim().to_ascii_lowercase(),
        title.trim().to_ascii_lowercase()
    );

    for rule in rules.iter_mut() {
        if !rule.enabled {
            continue;
        }
        if rule.max_captures > 0 && rule.captures_count >= rule.max_captures {
            continue;
        }
        if rule.min_bitrate_kbps > 0 && bitrate_kbps > 0 && bitrate_kbps < rule.min_bitrate_kbps {
            continue;
        }
        if rule.artist.trim().is_empty()
            && rule.title.trim().is_empty()
            && rule.genre.trim().is_empty()
            && rule.keyword.trim().is_empty()
        {
            continue;
        }
        let artist_ok = contains_ci(artist, &rule.artist) || contains_ci(title, &rule.artist);
        let title_ok = contains_ci(title, &rule.title);
        let genre_ok = contains_ci(genre, &rule.genre);
        let kw_ok = contains_ci(&combined, &rule.keyword);
        if !(artist_ok && title_ok && genre_ok && kw_ok) {
            continue;
        }
        if rule.captured_keys.contains(&dedup_key) {
            continue;
        }

        let wl_dir = output_dir.join("Wishlist");
        fs::create_dir_all(&wl_dir).map_err(|e| e.to_string())?;
        let ext = source_path
            .extension()
            .and_then(|s| s.to_str())
            .unwrap_or("mp3");
        let label = if artist.trim().is_empty() {
            title.to_owned()
        } else {
            format!("{artist} - {title}")
        };
        let safe_name = sanitize_filename(&label, "wishlist_track");
        let dest = wl_dir.join(format!("{safe_name}.{ext}"));
        if source_path.is_file() {
            copy_file_atomic(source_path, &dest)?;
        }
        rule.captures_count += 1;
        rule.captured_keys.push(dedup_key.clone());
        rule.captured_files.push(dest.display().to_string());
        hits.push(WishlistFulfillment {
            rule_id: rule.id.clone(),
            artist: artist.to_owned(),
            title: title.to_owned(),
            source_path: source_path.display().to_string(),
            saved_path: dest.display().to_string(),
        });
    }
    Ok(hits)
}

/// Evaluate active wish-list rules stored in `data_dir` against any captured
/// music or video stream file (used by `stream_ingest` and Studio recording
/// finalization so wish-list capture works across ALL media sources, P1-07).
pub fn evaluate_wishlist_against_store(
    data_dir: &Path,
    output_dir: &Path,
    artist: &str,
    title: &str,
    genre: &str,
    bitrate_kbps: u32,
    source_path: &Path,
) -> R<Vec<WishlistFulfillment>> {
    if !BroadcastStore::store_path(data_dir).is_file() {
        return Ok(Vec::new());
    }
    BroadcastStore::update(data_dir, |store| {
        let hits = evaluate_wishlist_for_capture(
            &mut store.wishlist,
            artist,
            title,
            genre,
            bitrate_kbps,
            source_path,
            output_dir,
        )?;
        let dirty = !hits.is_empty();
        Ok((hits, dirty))
    })
}

// ---------------------------------------------------------------------------
// Unified Operation Entry Point (CLI / GUI / MCP / ACP / A2A)
// ---------------------------------------------------------------------------

fn default_data_dir(map: &Map<String, Value>) -> PathBuf {
    if let Some(dir) = map
        .get("data_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return PathBuf::from(dir);
    }
    default_app_data_dir()
}

fn resolve_output_dir(map: &Map<String, Value>, data_dir: &Path) -> PathBuf {
    if let Some(dir) = map
        .get("output_dir")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
    {
        return PathBuf::from(dir);
    }
    data_dir.join("BroadcastCaptures")
}

fn validate_fields(map: &Map<String, Value>) -> R<()> {
    for key in map.keys() {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown broadcast_capture field {key:?}"));
        }
    }
    Ok(())
}

/// Execute one `broadcast_capture` request (radio recording, direct stream
/// capture, automatic recording timers, podcast RSS/Atom sync, and wish-list
/// auto-capture).
pub fn operation(input: &Value) -> R<Value> {
    let map = input
        .as_object()
        .ok_or("broadcast_capture expects a JSON object")?;
    validate_fields(map)?;
    let action = map
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "Unsupported broadcast_capture action {action:?} (expected one of: {})",
            ACTIONS.join(", ")
        ));
    }

    let data_dir = default_data_dir(map);
    let output_dir = resolve_output_dir(map, &data_dir);
    let output_format = map
        .get("output_format")
        .and_then(Value::as_str)
        .unwrap_or("source")
        .to_owned();
    let timeout_seconds = map
        .get("timeout_seconds")
        .and_then(Value::as_u64)
        .unwrap_or(15)
        .clamp(1, 120);

    match action {
        "status" => {
            let store = BroadcastStore::load(&data_dir)?;
            let sched = global_timer_scheduler_status();
            let policy = memory_budget::shared_policy();
            Ok(json!({
                "action": "status",
                "data_dir": data_dir.display().to_string(),
                "output_dir": output_dir.display().to_string(),
                "station_count": store.stations.len(),
                "timer_count": store.timers.len(),
                "podcast_count": store.podcasts.len(),
                "wishlist_count": store.wishlist.len(),
                "resource_mode": policy.mode.key(),
                "default_max_parallel_stations": if policy.mode == ResourceMode::Yolo {
                    Value::String("uncapped".into())
                } else {
                    json!(DEFAULT_MAX_PARALLEL_STATIONS)
                },
                "scheduler": sched,
                "capabilities": [
                    "internet_radio_icy_recording",
                    "icy_track_splitting_and_id3_tagging",
                    "bounded_streaming_disk_spool_shared_memory_budget",
                    "parallel_100_plus_multi_station_recording",
                    "direct_music_video_stream_recording",
                    "automatic_background_timer_scheduler",
                    "podcast_rss_atom_verified_capture_and_organization",
                    "cross_source_wishlist_auto_capture"
                ]
            }))
        }

        "scheduler_status" => Ok(json!({
            "action": "scheduler_status",
            "scheduler": global_timer_scheduler_status(),
        })),

        "scheduler_start" => {
            let secs = map
                .get("poll_interval_seconds")
                .and_then(Value::as_u64)
                .unwrap_or(DEFAULT_SCHEDULER_CADENCE_SECS)
                .clamp(1, 3600);
            let st = start_global_timer_scheduler(
                data_dir,
                output_dir,
                Duration::from_secs(secs),
            );
            Ok(json!({
                "action": "scheduler_start",
                "scheduler": st,
            }))
        }

        "scheduler_stop" => {
            let st = stop_global_timer_scheduler();
            Ok(json!({
                "action": "scheduler_stop",
                "scheduler": st,
            }))
        }

        "station_add" => {
            let url = map
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("station_add requires 'url'")?;
            let _ = parse_http_url(url)?;
            let name = map
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(url)
                .to_owned();
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id(&name, "station"));
            let station = RadioStation {
                id: id.clone(),
                name,
                url: url.to_owned(),
                genre: map
                    .get("genre")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                bitrate_kbps: map.get("bitrate_kbps").and_then(Value::as_u64).unwrap_or(0) as u32,
                favorite: map.get("favorite").and_then(Value::as_bool).unwrap_or(false),
            };
            let count = BroadcastStore::update(&data_dir, |store| {
                store.stations.retain(|s| s.id != id);
                store.stations.push(station.clone());
                Ok((store.stations.len(), true))
            })?;
            Ok(json!({
                "action": "station_add",
                "station": station,
                "station_count": count,
            }))
        }

        "station_remove" => {
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("station_remove requires 'id'")?;
            let (removed, count) = BroadcastStore::update(&data_dir, |store| {
                let before = store.stations.len();
                store.stations.retain(|s| s.id != id);
                Ok((before - store.stations.len(), store.stations.len()))
                    .map(|pair| (pair, true))
            })?;
            Ok(json!({
                "action": "station_remove",
                "id": id,
                "removed": removed,
                "station_count": count,
            }))
        }

        "station_list" => {
            let store = BroadcastStore::load(&data_dir)?;
            Ok(json!({
                "action": "station_list",
                "stations": store.stations,
                "station_count": store.stations.len(),
            }))
        }

        "radio_record" => {
            let store_snapshot = BroadcastStore::load(&data_dir)?;
            let duration_seconds = map
                .get("duration_seconds")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let max_bytes = map
                .get("max_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            let max_tracks = map
                .get("max_tracks")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let split_tracks = map
                .get("split_tracks")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let write_tags = map
                .get("write_tags")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            let requested_max_parallel = map
                .get("max_parallel_stations")
                .and_then(Value::as_u64)
                .map(|v| v as usize);

            let mut targets: Vec<(String, String)> = Vec::new();
            if let Some(arr) = map.get("stations").and_then(Value::as_array) {
                for entry in arr {
                    if let Some(id_or_url) = entry.as_str() {
                        if let Some(st) = store_snapshot.stations.iter().find(|s| s.id == id_or_url)
                        {
                            targets.push((st.name.clone(), st.url.clone()));
                        } else {
                            targets.push((String::new(), id_or_url.to_owned()));
                        }
                    } else if let Some(obj) = entry.as_object() {
                        let u = obj
                            .get("url")
                            .and_then(Value::as_str)
                            .ok_or("Each entry in 'stations' must include 'url'")?;
                        let n = obj.get("name").and_then(Value::as_str).unwrap_or("");
                        targets.push((n.to_owned(), u.to_owned()));
                    }
                }
            }
            if let Some(urls) = map.get("urls").and_then(Value::as_array) {
                for u in urls.iter().filter_map(Value::as_str) {
                    targets.push((String::new(), u.to_owned()));
                }
            }
            if targets.is_empty() {
                if let Some(url) = map
                    .get("url")
                    .and_then(Value::as_str)
                    .filter(|s| !s.trim().is_empty())
                {
                    let name = map
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned();
                    targets.push((name, url.to_owned()));
                } else if let Some(id) = map.get("id").and_then(Value::as_str) {
                    let st = store_snapshot
                        .stations
                        .iter()
                        .find(|s| s.id == id)
                        .ok_or_else(|| format!("Unknown radio station id {id:?}"))?;
                    targets.push((st.name.clone(), st.url.clone()));
                }
            }
            if targets.is_empty() {
                return Err("radio_record requires 'url', 'id', 'urls', or 'stations'".into());
            }

            let configs: Vec<RadioRecordConfig> = targets
                .into_iter()
                .map(|(station_name, url)| RadioRecordConfig {
                    url,
                    station_name,
                    output_dir: output_dir.clone(),
                    output_format: output_format.clone(),
                    duration_seconds,
                    max_bytes,
                    max_tracks,
                    split_tracks,
                    write_tags,
                    timeout_seconds,
                })
                .collect();

            let budget = SharedCaptureBudget::from_active_policy();
            let active_parallelism = resolve_station_parallelism(
                configs.len(),
                requested_max_parallel,
                budget.mode(),
            );
            let raw_results = if configs.len() == 1 {
                vec![record_radio_station_with_budget(&configs[0], &budget, 1)]
            } else {
                record_radio_stations_parallel_with_budget(
                    &configs,
                    requested_max_parallel,
                    &budget,
                )
            };

            let mut sessions = Vec::with_capacity(raw_results.len());
            for res in raw_results {
                sessions.push(res?);
            }

            let wishlist_hits = BroadcastStore::update(&data_dir, |store| {
                let mut hits = Vec::new();
                for rec in &sessions {
                    for trk in &rec.tracks {
                        hits.extend(evaluate_wishlist_for_capture(
                            &mut store.wishlist,
                            &trk.artist,
                            &trk.title,
                            &trk.genre,
                            trk.bitrate_kbps,
                            Path::new(&trk.path),
                            &output_dir,
                        )?);
                    }
                }
                let dirty = !hits.is_empty();
                Ok((hits, dirty))
            })?;

            let total_tracks: usize = sessions.iter().map(|s| s.tracks.len()).sum();
            Ok(json!({
                "action": "radio_record",
                "parallel_stations": sessions.len(),
                "concurrent_workers": active_parallelism,
                "peak_shared_buffer_bytes": budget.peak_bytes(),
                "total_tracks": total_tracks,
                "sessions": sessions,
                "wishlist_matches": wishlist_hits,
            }))
        }

        "stream_record" => {
            let url = map
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("stream_record requires 'url'")?;
            let title = map
                .get("title")
                .or_else(|| map.get("name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("Stream Capture")
                .to_owned();
            let artist = map
                .get("artist")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let genre = map
                .get("genre")
                .and_then(Value::as_str)
                .unwrap_or("stream")
                .trim()
                .to_owned();
            let bitrate_kbps = map
                .get("bitrate_kbps")
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32;
            let max_bytes = map.get("max_bytes").and_then(Value::as_u64).unwrap_or(0);
            let duration_seconds = map
                .get("duration_seconds")
                .and_then(Value::as_u64)
                .unwrap_or(0);

            let mut scfg =
                crate::stream_ingest::StreamIngestConfig::new(output_dir.clone(), title.clone());
            scfg.timeout = Duration::from_secs(timeout_seconds);
            if max_bytes > 0 {
                scfg.max_bytes = Some(usize::try_from(max_bytes).unwrap_or(usize::MAX));
            }
            if duration_seconds > 0 {
                scfg.max_segments = Some((duration_seconds / 2).max(1) as usize);
            }
            let stop = AtomicBool::new(false);
            let summary = crate::stream_ingest::capture_stream(url, &scfg, &stop)?;
            let wishlist_hits = BroadcastStore::update(&data_dir, |store| {
                let mut hits = Vec::new();
                for path in &summary.output_files {
                    hits.extend(evaluate_wishlist_for_capture(
                        &mut store.wishlist,
                        &artist,
                        &title,
                        &genre,
                        bitrate_kbps,
                        path,
                        &output_dir,
                    )?);
                }
                let dirty = !hits.is_empty();
                Ok((hits, dirty))
            })?;
            Ok(json!({
                "action": "stream_record",
                "url": url,
                "title": title,
                "protocol": summary.protocol.label(),
                "bytes_written": summary.bytes_written,
                "segments_captured": summary.segments_captured,
                "output_files": summary
                    .output_files
                    .iter()
                    .map(|p| p.display().to_string())
                    .collect::<Vec<_>>(),
                "wishlist_matches": wishlist_hits,
            }))
        }

        "timer_add" => {
            let kind = map
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or("radio")
                .to_ascii_lowercase();
            if !matches!(kind.as_str(), "radio" | "podcast" | "stream") {
                return Err(format!(
                    "Unsupported timer kind {kind:?} (expected radio, podcast, or stream)"
                ));
            }
            let target = map
                .get("target")
                .and_then(Value::as_str)
                .or_else(|| map.get("url").and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("timer_add requires 'target' (station/feed id or URL)")?
                .to_owned();
            let schedule = map
                .get("schedule")
                .and_then(Value::as_str)
                .unwrap_or("once")
                .to_ascii_lowercase();
            if !matches!(
                schedule.as_str(),
                "once" | "daily" | "weekly" | "weekdays" | "weekends"
            ) {
                return Err(format!(
                    "Unsupported timer schedule {schedule:?} (expected once, daily, weekly, weekdays, or weekends)"
                ));
            }
            let name = map
                .get("name")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .unwrap_or(&target)
                .to_owned();
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id(&name, "timer"));
            let timer = RecordingTimer {
                id: id.clone(),
                name,
                kind,
                target,
                schedule,
                start_epoch_secs: map
                    .get("start_epoch_secs")
                    .and_then(Value::as_u64)
                    .unwrap_or_else(now_epoch_secs),
                duration_seconds: map
                    .get("duration_seconds")
                    .and_then(Value::as_u64)
                    .unwrap_or(60),
                output_dir: map
                    .get("output_dir")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                output_format,
                enabled: map.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                last_run_epoch_secs: None,
                runs_completed: 0,
                lease_owner: None,
                lease_expires_epoch_secs: None,
                consecutive_failures: 0,
                next_retry_epoch_secs: None,
                last_error: None,
                last_status: "idle".to_owned(),
            };
            let count = BroadcastStore::update(&data_dir, |store| {
                store.timers.retain(|t| t.id != id);
                store.timers.push(timer.clone());
                Ok((store.timers.len(), true))
            })?;
            Ok(json!({
                "action": "timer_add",
                "timer": timer,
                "timer_count": count,
            }))
        }

        "timer_remove" => {
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("timer_remove requires 'id'")?;
            let (removed, count) = BroadcastStore::update(&data_dir, |store| {
                let before = store.timers.len();
                store.timers.retain(|t| t.id != id);
                Ok(((before - store.timers.len(), store.timers.len()), true))
            })?;
            Ok(json!({
                "action": "timer_remove",
                "id": id,
                "removed": removed,
                "timer_count": count,
            }))
        }

        "timer_list" => {
            let store = BroadcastStore::load(&data_dir)?;
            Ok(json!({
                "action": "timer_list",
                "timers": store.timers,
                "timer_count": store.timers.len(),
            }))
        }

        "timer_run_due" => {
            let now = map
                .get("now_epoch_secs")
                .and_then(Value::as_u64)
                .unwrap_or_else(now_epoch_secs);
            let dry_run = map.get("dry_run").and_then(Value::as_bool).unwrap_or(false);
            let max_bytes = map.get("max_bytes").and_then(Value::as_u64).unwrap_or(0);
            let owner = format!("manual:{}", std::process::id());
            run_due_timers_for_dir(
                &data_dir,
                &output_dir,
                now,
                dry_run,
                max_bytes,
                timeout_seconds,
                &owner,
            )
        }

        "podcast_subscribe" => {
            let feed_url = map
                .get("url")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or("podcast_subscribe requires 'url'")?;
            let _ = parse_http_url(feed_url)?;
            let name = map
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| {
                    slug_id(if name.is_empty() { feed_url } else { &name }, "podcast")
                });
            let sub = PodcastSubscription {
                id: id.clone(),
                name,
                feed_url: feed_url.to_owned(),
                output_dir: map
                    .get("output_dir")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                downloaded_guids: Vec::new(),
            };
            let count = BroadcastStore::update(&data_dir, |store| {
                store.podcasts.retain(|p| p.id != id);
                store.podcasts.push(sub.clone());
                Ok((store.podcasts.len(), true))
            })?;
            Ok(json!({
                "action": "podcast_subscribe",
                "subscription": sub,
                "podcast_count": count,
            }))
        }

        "podcast_unsubscribe" => {
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("podcast_unsubscribe requires 'id'")?;
            let (removed, count) = BroadcastStore::update(&data_dir, |store| {
                let before = store.podcasts.len();
                store.podcasts.retain(|p| p.id != id);
                Ok(((before - store.podcasts.len(), store.podcasts.len()), true))
            })?;
            Ok(json!({
                "action": "podcast_unsubscribe",
                "id": id,
                "removed": removed,
                "podcast_count": count,
            }))
        }

        "podcast_list" => {
            let store = BroadcastStore::load(&data_dir)?;
            Ok(json!({
                "action": "podcast_list",
                "subscriptions": store.podcasts,
                "podcast_count": store.podcasts.len(),
            }))
        }

        "podcast_sync" => {
            let max_episodes = map
                .get("max_episodes")
                .and_then(Value::as_u64)
                .unwrap_or(10) as usize;
            let explicit_cap = map.get("max_bytes").and_then(Value::as_u64).unwrap_or(0);
            let cap = if explicit_cap > 0 {
                explicit_cap
            } else if memory_budget::shared_policy().mode == ResourceMode::Yolo {
                0
            } else {
                DEFAULT_PODCAST_MAX_BYTES
            };
            let timeout = Duration::from_secs(timeout_seconds);

            if let Some(url) = map
                .get("url")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
            {
                let mut adhoc = PodcastSubscription {
                    id: slug_id(url, "podcast"),
                    name: map
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_owned(),
                    feed_url: url.to_owned(),
                    output_dir: output_dir.display().to_string(),
                    downloaded_guids: Vec::new(),
                };
                let eps = sync_podcast_subscription_with_limit(
                    &mut adhoc,
                    &output_dir,
                    &output_format,
                    max_episodes,
                    timeout,
                    cap,
                )?;
                let wishlist_hits = BroadcastStore::update(&data_dir, |store| {
                    let mut hits = Vec::new();
                    for ep in &eps {
                        hits.extend(evaluate_wishlist_for_capture(
                            &mut store.wishlist,
                            &ep.show,
                            &ep.title,
                            "podcast",
                            0,
                            Path::new(&ep.path),
                            &output_dir,
                        )?);
                    }
                    let dirty = !hits.is_empty();
                    Ok((hits, dirty))
                })?;
                Ok(json!({
                    "action": "podcast_sync",
                    "episodes_downloaded": eps.len(),
                    "episodes": eps,
                    "wishlist_matches": wishlist_hits,
                }))
            } else {
                let filter_id = map.get("id").and_then(Value::as_str).map(str::to_owned);
                let snapshot = BroadcastStore::load(&data_dir)?;
                let mut targets: Vec<PodcastSubscription> = snapshot
                    .podcasts
                    .into_iter()
                    .filter(|s| filter_id.as_deref().is_none_or(|want| s.id == want))
                    .collect();
                let mut all_downloaded = Vec::new();
                let mut updated_subs = Vec::new();
                for sub in &mut targets {
                    let eps = sync_podcast_subscription_with_limit(
                        sub,
                        &output_dir,
                        &output_format,
                        max_episodes,
                        timeout,
                        cap,
                    )?;
                    all_downloaded.extend(eps);
                    updated_subs.push(sub.clone());
                }
                let wishlist_hits = BroadcastStore::update(&data_dir, |store| {
                    for updated in &updated_subs {
                        if let Some(live) = store.podcasts.iter_mut().find(|p| p.id == updated.id) {
                            if live.name.trim().is_empty() {
                                live.name = updated.name.clone();
                            }
                            for g in &updated.downloaded_guids {
                                if !live.downloaded_guids.contains(g) {
                                    live.downloaded_guids.push(g.clone());
                                }
                            }
                        }
                    }
                    let mut hits = Vec::new();
                    for ep in &all_downloaded {
                        hits.extend(evaluate_wishlist_for_capture(
                            &mut store.wishlist,
                            &ep.show,
                            &ep.title,
                            "podcast",
                            0,
                            Path::new(&ep.path),
                            &output_dir,
                        )?);
                    }
                    let dirty = !all_downloaded.is_empty() || !hits.is_empty();
                    Ok((hits, dirty))
                })?;
                Ok(json!({
                    "action": "podcast_sync",
                    "episodes_downloaded": all_downloaded.len(),
                    "episodes": all_downloaded,
                    "wishlist_matches": wishlist_hits,
                }))
            }
        }

        "wishlist_add" => {
            let artist = map
                .get("artist")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let title = map
                .get("title")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let genre = map
                .get("genre")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            let keyword = map
                .get("keyword")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_owned();
            if artist.is_empty() && title.is_empty() && genre.is_empty() && keyword.is_empty() {
                return Err(
                    "wishlist_add requires at least one of 'artist', 'title', 'genre', or 'keyword'"
                        .into(),
                );
            }
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| slug_id(&format!("{artist}-{title}-{keyword}"), "wish"));
            let rule = WishlistRule {
                id: id.clone(),
                artist,
                title,
                genre,
                keyword,
                min_bitrate_kbps: map
                    .get("min_bitrate_kbps")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32,
                output_format,
                max_captures: map
                    .get("max_captures")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as u32,
                captures_count: 0,
                enabled: map.get("enabled").and_then(Value::as_bool).unwrap_or(true),
                captured_keys: Vec::new(),
                captured_files: Vec::new(),
            };
            let count = BroadcastStore::update(&data_dir, |store| {
                store.wishlist.retain(|r| r.id != id);
                store.wishlist.push(rule.clone());
                Ok((store.wishlist.len(), true))
            })?;
            Ok(json!({
                "action": "wishlist_add",
                "rule": rule,
                "wishlist_count": count,
            }))
        }

        "wishlist_remove" => {
            let id = map
                .get("id")
                .and_then(Value::as_str)
                .filter(|s| !s.trim().is_empty())
                .ok_or("wishlist_remove requires 'id'")?;
            let (removed, count) = BroadcastStore::update(&data_dir, |store| {
                let before = store.wishlist.len();
                store.wishlist.retain(|r| r.id != id);
                Ok(((before - store.wishlist.len(), store.wishlist.len()), true))
            })?;
            Ok(json!({
                "action": "wishlist_remove",
                "id": id,
                "removed": removed,
                "wishlist_count": count,
            }))
        }

        "wishlist_list" => {
            let store = BroadcastStore::load(&data_dir)?;
            Ok(json!({
                "action": "wishlist_list",
                "rules": store.wishlist,
                "wishlist_count": store.wishlist.len(),
            }))
        }

        "wishlist_match" => {
            let artist = map.get("artist").and_then(Value::as_str).unwrap_or("");
            let title = map.get("title").and_then(Value::as_str).unwrap_or("");
            let genre = map.get("genre").and_then(Value::as_str).unwrap_or("");
            let bitrate_kbps = map
                .get("bitrate_kbps")
                .and_then(Value::as_u64)
                .unwrap_or(0) as u32;
            let source_path = map
                .get("target")
                .and_then(Value::as_str)
                .map(PathBuf::from)
                .unwrap_or_default();
            let hits = BroadcastStore::update(&data_dir, |store| {
                let hits = evaluate_wishlist_for_capture(
                    &mut store.wishlist,
                    artist,
                    title,
                    genre,
                    bitrate_kbps,
                    &source_path,
                    &output_dir,
                )?;
                let dirty = !hits.is_empty();
                Ok((hits, dirty))
            })?;
            Ok(json!({
                "action": "wishlist_match",
                "matched": hits.len(),
                "matches": hits,
            }))
        }

        _ => unreachable!(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::Barrier;

    fn temp_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "disc-broadcast-{tag}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    fn build_icy_payload(metaint: usize, segments: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        for &(title, audio) in segments {
            let mut offset = 0usize;
            let mut title_sent = false;
            while offset < audio.len() {
                let take = (audio.len() - offset).min(metaint);
                out.extend_from_slice(&audio[offset..offset + take]);
                offset += take;
                if take == metaint {
                    if !title_sent {
                        let meta_str = format!("StreamTitle='{title}';");
                        let blocks = meta_str.len().div_ceil(16).max(1);
                        out.push(blocks as u8);
                        out.extend_from_slice(meta_str.as_bytes());
                        out.resize(out.len() + (blocks * 16 - meta_str.len()), 0);
                        title_sent = true;
                    } else {
                        out.push(0);
                    }
                }
            }
        }
        out
    }

    fn spawn_icy_radio_server(
        station_name: &str,
        genre: &str,
        bitrate: u32,
        metaint: usize,
        body: Vec<u8>,
    ) -> (String, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let name = station_name.to_owned();
        let gen = genre.to_owned();
        let handle = thread::spawn(move || {
            if let Ok((mut stream, _)) = listener.accept() {
                let mut req = [0u8; 1024];
                let _ = stream.read(&mut req);
                let hdr = format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: {name}\r\nicy-genre: {gen}\r\nicy-br: {bitrate}\r\nicy-metaint: {metaint}\r\nConnection: close\r\n\r\n"
                );
                let _ = stream.write_all(hdr.as_bytes());
                let _ = stream.write_all(&body);
                let _ = stream.flush();
            }
        });
        (format!("http://127.0.0.1:{port}/live.mp3"), handle)
    }

    #[test]
    fn icy_demuxer_splits_audio_and_titles_across_arbitrary_chunk_boundaries() {
        let metaint = 32;
        let track1 = vec![0xAAu8; 64];
        let track2 = vec![0xBBu8; 64];
        let stream = build_icy_payload(
            metaint,
            &[("Alpha - Song One", &track1), ("Beta - Song Two", &track2)],
        );
        let mut demux = IcyStreamDemuxer::new(metaint);
        let mut audio = Vec::new();
        let mut titles = Vec::new();
        for chunk in stream.chunks(7) {
            for ev in demux.push(chunk) {
                match ev {
                    IcyEvent::Audio(b) => audio.extend_from_slice(&b),
                    IcyEvent::StreamTitle(t) => titles.push(t),
                }
            }
        }
        assert_eq!(audio.len(), 128);
        assert!(audio[..64].iter().all(|&b| b == 0xAA));
        assert!(audio[64..].iter().all(|&b| b == 0xBB));
        assert_eq!(titles, vec!["Alpha - Song One", "Beta - Song Two"]);
    }

    #[test]
    fn radio_parallel_multi_station_recording_splits_tags_and_fulfills_wishlist() {
        let dir = temp_dir("radio-parallel");
        let data_dir = dir.join("data");
        let out_dir = dir.join("out");

        let body1 = build_icy_payload(
            64,
            &[
                ("Neon Horizon - Midnight Drive", &[0x11u8; 128]),
                ("Glass Waves - Harbor Lights", &[0x22u8; 128]),
            ],
        );
        let body2 = build_icy_payload(
            64,
            &[
                ("Velvet Echo - City Rain", &[0x33u8; 128]),
                ("Solar Drift - Dawn Chorus", &[0x44u8; 128]),
            ],
        );
        let (url1, h1) = spawn_icy_radio_server("Synth FM", "Electronic", 192, 64, body1);
        let (url2, h2) = spawn_icy_radio_server("Ambient Radio", "Ambient", 256, 64, body2);

        let wl = operation(&json!({
            "action": "wishlist_add",
            "data_dir": data_dir,
            "artist": "Neon Horizon",
            "min_bitrate_kbps": 128,
            "max_captures": 2
        }))
        .unwrap();
        assert_eq!(wl["wishlist_count"], 1);

        let rec = operation(&json!({
            "action": "radio_record",
            "data_dir": data_dir,
            "output_dir": out_dir,
            "stations": [
                {"name": "Synth FM", "url": url1},
                {"name": "Ambient Radio", "url": url2}
            ],
            "split_tracks": true,
            "write_tags": true,
            "max_parallel_stations": 2
        }))
        .unwrap();
        h1.join().unwrap();
        h2.join().unwrap();

        assert_eq!(rec["parallel_stations"], 2);
        assert!(rec["total_tracks"].as_u64().unwrap() >= 4);
        assert_eq!(rec["wishlist_matches"].as_array().unwrap().len(), 1);
        let saved_wl = PathBuf::from(rec["wishlist_matches"][0]["saved_path"].as_str().unwrap());
        assert!(saved_wl.is_file(), "wish-list match file must exist on disk");
        let wl_bytes = fs::read(&saved_wl).unwrap();
        assert_eq!(&wl_bytes[0..3], b"ID3", "MP3 track must carry ID3v2.3 tags");

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn podcast_rss_sync_organizes_deduplicates_and_timer_executes_due_schedule() {
        let dir = temp_dir("podcast-timer");
        let data_dir = dir.join("data");
        let out_dir = dir.join("out");

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{port}");
        let feed_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Signal &amp; Craft</title>
    <item>
      <title>Episode 01: Analog Mastering</title>
      <guid>ep-01</guid>
      <pubDate>Mon, 26 Dec 2026 10:00:00 GMT</pubDate>
      <enclosure url="{base}/ep1.mp3" type="audio/mpeg" length="8"/>
    </item>
    <item>
      <title>Episode 02: Tape Calibration</title>
      <guid>ep-02</guid>
      <pubDate>Tue, 27 Dec 2026 10:00:00 GMT</pubDate>
      <enclosure url="{base}/ep2.mp3" type="audio/mpeg" length="8"/>
    </item>
  </channel>
</rss>"#
        );
        let server = thread::spawn(move || {
            for _ in 0..4 {
                if let Ok((mut stream, _)) = listener.accept() {
                    let mut buf = [0u8; 1024];
                    let n = stream.read(&mut buf).unwrap_or(0);
                    let req = String::from_utf8_lossy(&buf[..n]);
                    let path = req.split_whitespace().nth(1).unwrap_or("/");
                    let (ct, body): (&str, Vec<u8>) = match path {
                        "/feed.xml" => ("application/rss+xml", feed_xml.as_bytes().to_vec()),
                        "/ep1.mp3" => ("audio/mpeg", vec![0xFF, 0xFB, 0x90, 0x00, 1, 2, 3, 4]),
                        "/ep2.mp3" => ("audio/mpeg", vec![0xFF, 0xFB, 0x90, 0x00, 5, 6, 7, 8]),
                        _ => ("text/plain", b"not found".to_vec()),
                    };
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: {ct}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                        body.len()
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(&body);
                }
            }
        });

        let sub = operation(&json!({
            "action": "podcast_subscribe",
            "data_dir": data_dir,
            "id": "signal-craft",
            "name": "Signal & Craft",
            "url": format!("{base}/feed.xml")
        }))
        .unwrap();
        assert_eq!(sub["podcast_count"], 1);

        let tadd = operation(&json!({
            "action": "timer_add",
            "data_dir": data_dir,
            "id": "sync-signal",
            "name": "Daily Signal Sync",
            "kind": "podcast",
            "target": "signal-craft",
            "schedule": "once",
            "start_epoch_secs": 1_700_000_000u64,
            "output_dir": out_dir
        }))
        .unwrap();
        assert_eq!(tadd["timer_count"], 1);

        let early = operation(&json!({
            "action": "timer_run_due",
            "data_dir": data_dir,
            "now_epoch_secs": 1_699_999_999u64
        }))
        .unwrap();
        assert_eq!(early["executed_count"], 0);

        let due = operation(&json!({
            "action": "timer_run_due",
            "data_dir": data_dir,
            "output_dir": out_dir,
            "now_epoch_secs": 1_700_000_010u64
        }))
        .unwrap();
        assert_eq!(due["executed_count"], 1);
        assert_eq!(due["executed"][0]["episodes_downloaded"], 2);

        let ep1 = out_dir
            .join("Podcasts")
            .join("Signal & Craft")
            .join("2026-12-26 - Episode 01 Analog Mastering.mp3");
        let ep2 = out_dir
            .join("Podcasts")
            .join("Signal & Craft")
            .join("2026-12-27 - Episode 02 Tape Calibration.mp3");
        assert!(ep1.is_file(), "episode 1 must be organized at {}", ep1.display());
        assert!(ep2.is_file(), "episode 2 must be organized at {}", ep2.display());

        let resync = operation(&json!({
            "action": "podcast_sync",
            "data_dir": data_dir,
            "output_dir": out_dir,
            "id": "signal-craft"
        }))
        .unwrap();
        assert_eq!(resync["episodes_downloaded"], 0);
        server.join().unwrap();

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn podcast_rejects_truncated_timeout_overcap_and_incomplete_chunked_without_marking_guid() {
        let dir = temp_dir("podcast-completeness");
        let out_dir = dir.join("out");

        // 1. Content-Length mismatch (declares 1000 bytes, closes after 120 bytes)
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let base = format!("http://127.0.0.1:{port}");
        let feed_xml = format!(
            r#"<rss version="2.0"><channel><title>Integrity Show</title>
            <item><title>Truncated Ep</title><guid>trunc-1</guid><pubDate>2026-12-26</pubDate>
            <enclosure url="{base}/ep.mp3" type="audio/mpeg"/></item></channel></rss>"#
        );
        let feed_clone = feed_xml.clone();
        let srv = thread::spawn(move || {
            // Serve 6 requests:
            // (1) feed + (2) short Content-Length
            // (3) feed + (4) stalled read timeout
            // (5) feed + (6) over-cap payload (512 bytes vs 100-byte cap)
            for req_idx in 0..6 {
                let (mut stream, _) = listener.accept().unwrap();
                let mut req = [0u8; 512];
                let _ = stream.read(&mut req);
                match req_idx {
                    0 | 2 | 4 => {
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: application/rss+xml\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            feed_clone.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(feed_clone.as_bytes());
                    }
                    1 => {
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: 1000\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&[0x55u8; 120]);
                    }
                    3 => {
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: 500\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&[0x66u8; 50]);
                        let _ = stream.flush();
                        thread::sleep(Duration::from_millis(1600));
                    }
                    5 => {
                        let payload = vec![0x77u8; 512];
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                            payload.len()
                        );
                        let _ = stream.write_all(hdr.as_bytes());
                        let _ = stream.write_all(&payload);
                    }
                    _ => {}
                }
            }
        });

        let mut sub = PodcastSubscription {
            id: "int-show".into(),
            name: "Integrity Show".into(),
            feed_url: format!("{base}/feed.xml"),
            output_dir: String::new(),
            downloaded_guids: Vec::new(),
        };

        // Short Content-Length must error and NOT record GUID or leave file.
        let err1 = sync_podcast_subscription_with_limit(
            &mut sub,
            &out_dir,
            "source",
            5,
            Duration::from_secs(2),
            1024 * 1024,
        )
        .unwrap_err();
        assert!(err1.contains("Truncated"), "expected truncation error, got: {err1}");
        assert!(sub.downloaded_guids.is_empty());

        // Timeout mid-body must error and NOT record GUID.
        let err2 = sync_podcast_subscription_with_limit(
            &mut sub,
            &out_dir,
            "source",
            5,
            Duration::from_secs(1),
            1024 * 1024,
        )
        .unwrap_err();
        assert!(err2.contains("timed out"), "expected timeout error, got: {err2}");
        assert!(sub.downloaded_guids.is_empty());

        // Over-cap payload must error and NOT record GUID.
        let err3 = sync_podcast_subscription_with_limit(
            &mut sub,
            &out_dir,
            "source",
            5,
            Duration::from_secs(2),
            100,
        )
        .unwrap_err();
        assert!(err3.contains("exceeds configured cap"), "expected cap error, got: {err3}");
        assert!(sub.downloaded_guids.is_empty());

        let show_dir = out_dir.join("Podcasts").join("Integrity Show");
        let saved_mp3s: Vec<_> = fs::read_dir(&show_dir)
            .unwrap()
            .flatten()
            .filter(|e| e.path().extension().and_then(|s| s.to_str()) == Some("mp3"))
            .collect();
        assert!(saved_mp3s.is_empty(), "no truncated episode file may be published");

        // Incomplete chunked response missing 0\r\n\r\n terminator must fail.
        assert!(decode_http_chunked(b"5\r\nhello\r\n").is_err());
        assert!(decode_http_chunked(b"5\r\nhel").is_err());
        assert_eq!(decode_http_chunked(b"5\r\nhello\r\n0\r\n\r\n").unwrap(), b"hello");

        srv.join().unwrap();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn broadcast_store_atomic_updates_are_race_free_under_concurrency() {
        let dir = temp_dir("store-atomic");
        let threads = 12usize;
        thread::scope(|s| {
            for idx in 0..threads {
                let d = dir.clone();
                s.spawn(move || {
                    operation(&json!({
                        "action": "station_add",
                        "data_dir": d,
                        "id": format!("st-{idx:02}"),
                        "name": format!("Station {idx:02}"),
                        "url": format!("http://127.0.0.1:9000/s{idx}.mp3"),
                    }))
                    .unwrap();
                });
            }
        });
        let loaded = BroadcastStore::load(&dir).unwrap();
        assert_eq!(loaded.stations.len(), threads);
        for idx in 0..threads {
            assert!(loaded.stations.iter().any(|s| s.id == format!("st-{idx:02}")));
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn hundred_radio_stations_record_simultaneously_and_share_bounded_memory() {
        let dir = temp_dir("radio-100-simultaneous");
        let out_dir = dir.join("out");
        let station_count = 100usize;

        // Single local listener accepting all 100 station connections concurrently
        // and synchronizing them on a Barrier so the test ONLY passes if all 100
        // stations are simultaneously active at the exact same instant!
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let barrier = Arc::new(Barrier::new(station_count));
        let active = Arc::new(AtomicUsize::new(0));
        let peak_active = Arc::new(AtomicUsize::new(0));

        let b_srv = barrier.clone();
        let act_srv = active.clone();
        let peak_srv = peak_active.clone();
        let server = thread::spawn(move || {
            let mut handlers = Vec::with_capacity(station_count);
            for i in 0..station_count {
                let (mut stream, _) = listener.accept().unwrap();
                let b = b_srv.clone();
                let act = act_srv.clone();
                let peak = peak_srv.clone();
                handlers.push(thread::spawn(move || {
                    let mut req = [0u8; 512];
                    let _ = stream.read(&mut req);
                    let cur = act.fetch_add(1, Ordering::SeqCst) + 1;
                    let _ = peak.fetch_max(cur, Ordering::SeqCst);
                    // Wait until ALL 100 stations are simultaneously connected!
                    b.wait();
                    let payload = build_icy_payload(
                        64,
                        &[(&format!("Artist {i} - Track {i}"), &[0x3Au8; 128])],
                    );
                    let hdr = format!(
                        "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-name: Station {i:03}\r\nicy-genre: Live\r\nicy-br: 128\r\nicy-metaint: 64\r\nConnection: close\r\n\r\n"
                    );
                    let _ = stream.write_all(hdr.as_bytes());
                    let _ = stream.write_all(&payload);
                    let _ = stream.flush();
                    act.fetch_sub(1, Ordering::SeqCst);
                }));
            }
            for h in handlers {
                h.join().unwrap();
            }
        });

        let configs: Vec<RadioRecordConfig> = (0..station_count)
            .map(|i| RadioRecordConfig {
                url: format!("http://127.0.0.1:{port}/st{i}.mp3"),
                station_name: format!("Station {i:03}"),
                output_dir: out_dir.clone(),
                output_format: "source".into(),
                duration_seconds: 0,
                max_bytes: 0,
                max_tracks: 0,
                split_tracks: true,
                write_tags: true,
                timeout_seconds: 15,
            })
            .collect();

        // Enforce a tight shared Standard ceiling (4 MiB aggregate across all 100 stations)
        // proving bounded disk-spooled streaming + aggregate accounting!
        let shared_budget =
            SharedCaptureBudget::with_mode_and_ceiling(ResourceMode::Standard, 4 * 1024 * 1024);
        let results = record_radio_stations_parallel_with_budget(&configs, None, &shared_budget);
        server.join().unwrap();

        assert_eq!(results.len(), station_count);
        assert_eq!(
            peak_active.load(Ordering::SeqCst),
            station_count,
            "all 100 radio stations must be connected and recording simultaneously"
        );
        assert!(
            shared_budget.peak_bytes() <= 4 * 1024 * 1024,
            "aggregate RAM across all 100 stations must remain within shared Standard budget"
        );
        assert_eq!(
            shared_budget.active_bytes(),
            0,
            "all memory leases must release cleanly after recording"
        );
        for (idx, res) in results.into_iter().enumerate() {
            let rec = res.unwrap_or_else(|e| panic!("station {idx} failed: {e}"));
            assert_eq!(rec.total_audio_bytes, 128);
            assert!(!rec.tracks.is_empty());
            assert!(Path::new(&rec.tracks[0].path).is_file());
        }

        // Verify YOLO mode removes any software parallelism ceiling (e.g. 150 > 100).
        assert_eq!(resolve_station_parallelism(150, None, ResourceMode::Yolo), 150);
        assert_eq!(resolve_station_parallelism(150, None, ResourceMode::Standard), 100);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn radio_streaming_spool_handles_unlimited_no_icy_stream_within_tiny_shared_ram_budget() {
        let dir = temp_dir("radio-spool-bounded");
        let out_dir = dir.join("out");

        // Stream 256 KiB of raw audio with ZERO ICY title transitions while enforcing
        // a 32 KiB shared Standard RAM ceiling — must succeed with peak RAM <= 32 KiB
        // and publish the complete 256 KiB track!
        let raw_audio = vec![0xA5u8; 256 * 1024];
        let (url, h) = spawn_icy_radio_server("NoIcy FM", "Talk", 128, 0, raw_audio.clone());
        let cfg = RadioRecordConfig {
            url,
            station_name: "NoIcy FM".into(),
            output_dir: out_dir.clone(),
            output_format: "source".into(),
            duration_seconds: 0,
            max_bytes: 0,
            max_tracks: 0,
            split_tracks: true,
            write_tags: false,
            timeout_seconds: 10,
        };
        let tight_budget = SharedCaptureBudget::with_mode_and_ceiling(ResourceMode::Standard, 32 * 1024);
        let rec = record_radio_station_with_budget(&cfg, &tight_budget, 1).unwrap();
        h.join().unwrap();

        assert_eq!(rec.total_audio_bytes, 256 * 1024);
        assert!(tight_budget.peak_bytes() <= 32 * 1024);
        assert_eq!(rec.tracks.len(), 1);
        assert_eq!(fs::read(&rec.tracks[0].path).unwrap(), raw_audio);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn background_timer_scheduler_executes_due_timer_automatically_with_lease_and_retry() {
        let dir = temp_dir("auto-scheduler");
        let data_dir = dir.join("data");
        let out_dir = dir.join("out");

        let body = build_icy_payload(64, &[("Auto Artist - Scheduled Song", &[0x5Cu8; 128])]);
        let (url, h) = spawn_icy_radio_server("Auto FM", "Jazz", 192, 64, body);

        // Add an already-due timer without calling timer_run_due manually.
        operation(&json!({
            "action": "timer_add",
            "data_dir": data_dir,
            "id": "auto-radio",
            "name": "Auto Jazz Capture",
            "kind": "radio",
            "target": url,
            "schedule": "once",
            "start_epoch_secs": now_epoch_secs().saturating_sub(10),
            "duration_seconds": 2,
            "output_dir": out_dir
        }))
        .unwrap();

        // Start the automatic background scheduler and wait for unattended firing.
        let mut sched = BroadcastTimerScheduler::start(
            data_dir.clone(),
            out_dir.clone(),
            Duration::from_millis(50),
        );
        let wait_until = Instant::now() + Duration::from_secs(5);
        while Instant::now() < wait_until {
            let store = BroadcastStore::load(&data_dir).unwrap();
            if store
                .timers
                .iter()
                .any(|t| t.id == "auto-radio" && t.runs_completed == 1)
            {
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        sched.stop();
        h.join().unwrap();

        let store = BroadcastStore::load(&data_dir).unwrap();
        let timer = store.timers.iter().find(|t| t.id == "auto-radio").unwrap();
        assert_eq!(timer.runs_completed, 1, "scheduler must fire due timer unattended");
        assert_eq!(timer.last_status, "succeeded");
        assert!(timer.lease_owner.is_none(), "lease must clear after execution");
        assert!(!timer.enabled, "once timer must disable after completion");
        assert!(sched.status().ticks >= 1);

        // Verify active unexpired lease prevents duplicate execution, while expired lease is claimable.
        let mut leased = timer.clone();
        leased.enabled = true;
        leased.schedule = "daily".into();
        leased.start_epoch_secs = 0;
        leased.last_run_epoch_secs = Some(1000);
        leased.lease_owner = Some("other-proc".into());
        leased.lease_expires_epoch_secs = Some(100_000);
        assert!(!timer_is_claimable(&leased, 90_000));
        assert!(timer_is_claimable(&leased, 100_001));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn process_wide_shared_capture_budget_enforces_single_atomic_ceiling_across_operations() {
        // Two independent operations creating separate SharedCaptureBudget handles
        // MUST contend atomically on ONE process-wide ceiling, never multiplying
        // the Standard budget by the number of concurrent operations.
        let baseline = SharedCaptureBudget::global_reserved_bytes();
        let ceiling = baseline.saturating_add(64 * 1024);

        let barrier = Arc::new(std::sync::Barrier::new(8));
        let successes = Arc::new(AtomicUsize::new(0));
        let peak_seen = Arc::new(AtomicU64::new(0));

        thread::scope(|s| {
            for _ in 0..8 {
                let b = barrier.clone();
                let ok_cnt = successes.clone();
                let pk = peak_seen.clone();
                s.spawn(move || {
                    let op_budget = SharedCaptureBudget::process_wide_with_mode_and_ceiling(
                        ResourceMode::Standard,
                        ceiling,
                    );
                    let mut lease = op_budget.lease();
                    b.wait();
                    if lease.reserve_more(20 * 1024, "concurrent-op").is_ok() {
                        ok_cnt.fetch_add(1, Ordering::AcqRel);
                        let now = SharedCaptureBudget::global_reserved_bytes();
                        let mut cur_pk = pk.load(Ordering::Relaxed);
                        while now > cur_pk {
                            match pk.compare_exchange_weak(
                                cur_pk,
                                now,
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                            ) {
                                Ok(_) => break,
                                Err(actual) => cur_pk = actual,
                            }
                        }
                        thread::sleep(Duration::from_millis(20));
                    }
                });
            }
        });

        let allowed = successes.load(Ordering::Acquire);
        assert!(
            allowed <= 3,
            "at most 3 concurrent 20 KiB ops can fit in a 64 KiB process-wide Standard ceiling, got {allowed}"
        );
        assert!(allowed >= 1, "at least one concurrent operation must succeed");
        assert!(
            peak_seen.load(Ordering::Acquire) <= ceiling,
            "process-wide atomic reservations exceeded ceiling ({} > {ceiling})",
            peak_seen.load(Ordering::Acquire)
        );

        // YOLO mode lifts software caps on the process-wide budget.
        let yolo_budget = SharedCaptureBudget::process_wide_with_mode_and_ceiling(
            ResourceMode::Yolo,
            1024,
        );
        let mut yolo_lease = yolo_budget.lease();
        yolo_lease
            .reserve_more(128 * 1024, "yolo-op")
            .expect("YOLO must lift software memory ceiling");
        drop(yolo_lease);
    }

    #[test]
    fn due_timers_use_bounded_worker_pool_in_standard_mode_and_lift_in_yolo() {
        assert_eq!(resolve_timer_worker_count(0, ResourceMode::Standard), 0);
        let std_workers = resolve_timer_worker_count(64, ResourceMode::Standard);
        assert!(
            (2..=DEFAULT_MAX_STANDARD_TIMER_WORKERS).contains(&std_workers),
            "Standard timer worker pool must stay bounded in 2..={DEFAULT_MAX_STANDARD_TIMER_WORKERS}, got {std_workers}"
        );
        assert!(
            std_workers < 64,
            "Standard mode must not spawn 1 OS thread per timer for 64 due timers"
        );
        assert_eq!(
            resolve_timer_worker_count(64, ResourceMode::Yolo),
            64,
            "YOLO mode must lift software timer worker caps"
        );

        // End-to-end execution of 24 simultaneous due timers against a local server
        // with concurrency bounded strictly by the Standard worker pool.
        let dir = temp_dir("bounded-timers");
        let data_dir = dir.join("data");
        let out_dir = dir.join("out");
        fs::create_dir_all(&data_dir).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let active_conns = Arc::new(AtomicUsize::new(0));
        let peak_conns = Arc::new(AtomicUsize::new(0));
        let total_timers = 24usize;
        let active_c = active_conns.clone();
        let peak_c = peak_conns.clone();
        let server = thread::spawn(move || {
            let mut handlers = Vec::new();
            for _ in 0..total_timers {
                if let Ok((mut stream, _)) = listener.accept() {
                    let ac = active_c.clone();
                    let pc = peak_c.clone();
                    handlers.push(thread::spawn(move || {
                        let cur = ac.fetch_add(1, Ordering::AcqRel) + 1;
                        let mut pk = pc.load(Ordering::Relaxed);
                        while cur > pk {
                            match pc.compare_exchange_weak(
                                pk,
                                cur,
                                Ordering::Relaxed,
                                Ordering::Relaxed,
                            ) {
                                Ok(_) => break,
                                Err(actual) => pk = actual,
                            }
                        }
                        let mut req = [0u8; 512];
                        let _ = stream.read(&mut req);
                        let body = build_icy_payload(
                            256,
                            &[("Bounded Pool - Test Track", &vec![0x55u8; 512])],
                        );
                        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nicy-metaint: 256\r\nConnection: close\r\n\r\n";
                        let _ = stream.write_all(hdr.as_bytes());
                        thread::sleep(Duration::from_millis(40));
                        let _ = stream.write_all(&body);
                        let _ = stream.flush();
                        ac.fetch_sub(1, Ordering::AcqRel);
                    }));
                }
            }
            for h in handlers {
                let _ = h.join();
            }
        });

        let now = now_epoch_secs();
        for idx in 0..total_timers {
            operation(&json!({
                "action": "timer_add",
                "data_dir": data_dir,
                "id": format!("t-{idx:02}"),
                "name": format!("Station {idx:02}"),
                "kind": "radio",
                "target": format!("http://{addr}/stream-{idx}"),
                "schedule": "once",
                "start_epoch_secs": now.saturating_sub(10),
                "duration_seconds": 1,
                "output_dir": out_dir
            }))
            .unwrap();
        }

        let res = run_due_timers_for_dir(
            &data_dir,
            &out_dir,
            now,
            false,
            256 * 1024,
            5,
            "bounded-pool-test",
        )
        .unwrap();
        server.join().unwrap();

        assert_eq!(res["executed_count"], total_timers as u64);
        assert_eq!(res["failed_count"], 0);
        let expected_cap = resolve_timer_worker_count(total_timers, memory_budget::shared_policy().mode);
        let observed_peak = peak_conns.load(Ordering::Acquire);
        assert!(
            observed_peak <= expected_cap,
            "peak concurrent due-timer connections ({observed_peak}) exceeded bounded worker pool ({expected_cap})"
        );

        let _ = fs::remove_dir_all(&dir);
    }
}
