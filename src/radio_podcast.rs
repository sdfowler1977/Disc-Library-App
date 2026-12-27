//! Pure-Rust internet radio recording, scheduled radio capture, and podcast
//! subscription management.
//!
//! Zero external binaries, zero `unsafe` blocks, and zero third-party downloads:
//! - **Internet Radio Recorder (`radio_recorder`)**:
//!   - Live HTTP/HTTPS Icecast & Shoutcast audio stream capture with `Icy-MetaData: 1`
//!     negotiation, `icy-name`/`icy-genre`/`icy-br`/`icy-metaint` header parsing,
//!     and byte-accurate interleaved ICY metadata demuxing (`StreamTitle`).
//!   - Automatic per-song track splitting on ICY `StreamTitle` transitions and/or
//!     silence/fade boundaries via `audio_track_splitter`, with playback tag
//!     embedding (ID3v2 / Vorbis / MP4) and format conversion (`source`, `wav`,
//!     `flac`, `mp3`, `mp2`, `ogg`, `opus`, `m4a`, `alac`, `aiff`).
//!   - Simultaneous multi-station parallel capture bounded by CPU/configured limits.
//!   - Song/artist wishlist matching with automatic wishlist copy archival.
//!   - Recently-played / captured track history persisted atomically.
//!   - Scheduled radio recordings (`once`, `daily`, `weekly`, `weekdays`, `weekends`)
//!     with exact UTC calendar arithmetic, due-schedule execution, and run receipts.
//! - **Podcast Subscription Manager (`podcast_manager`)**:
//!   - Pure-Rust RSS 2.0 & Atom XML feed parser (handling CDATA, XML entities,
//!     enclosures, duration, author, categories, artwork, and episode GUIDs).
//!   - Subscription catalog persistence, feed refresh/new-episode discovery without
//!     duplicating GUIDs, enclosure downloading over HTTP/HTTPS with redirects and
//!     chunked decoding, SHA-256 verification, optional owned-codec transcoding and
//!     playback tagging, and scheduled refresh/auto-download execution.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::audio_track_splitter;
use crate::memory_budget::{self, BudgetPolicy, Ceiling, ResourceMode};
use crate::stream_ingest::ParsedUrl;

pub type R<T> = Result<T, String>;

/// Supported actions for `radio_recorder`.
pub const RADIO_ACTIONS: [&str; 12] = [
    "status",
    "stations_list",
    "station_add",
    "station_remove",
    "record_station",
    "record_multi",
    "wishlist_list",
    "wishlist_add",
    "wishlist_remove",
    "schedule_list",
    "schedule_add",
    "schedule_remove",
];

/// Extended actions accepted by `radio_recorder` (including due-schedule execution & history).
pub const RADIO_ALL_ACTIONS: [&str; 14] = [
    "status",
    "stations_list",
    "station_add",
    "station_remove",
    "record_station",
    "record_multi",
    "wishlist_list",
    "wishlist_add",
    "wishlist_remove",
    "schedule_list",
    "schedule_add",
    "schedule_remove",
    "schedule_run_due",
    "history",
];

/// Supported actions for `podcast_manager`.
pub const PODCAST_ACTIONS: [&str; 9] = [
    "status",
    "list_subscriptions",
    "subscribe",
    "unsubscribe",
    "refresh",
    "episodes",
    "download_episode",
    "schedule_set",
    "schedule_run_due",
];

/// Supported output audio format options for radio and podcast capture.
pub const AUDIO_OUTPUT_FORMATS: [&str; 11] = [
    "source", "wav", "flac", "mp3", "mp2", "ogg", "opus", "m4a", "m4b", "alac", "aiff",
];

/// Supported radio schedule recurrence rules.
pub const SCHEDULE_RECURRENCES: [&str; 5] = ["once", "daily", "weekly", "weekdays", "weekends"];

const STATE_DIR: &str = "radio-podcast";
const STATIONS_FILE: &str = "radio_stations.json";
const SCHEDULES_FILE: &str = "radio_schedules.json";
const WISHLIST_FILE: &str = "radio_wishlist.json";
const HISTORY_FILE: &str = "radio_history.json";
const PODCASTS_FILE: &str = "podcast_subscriptions.json";
const RADIO_LEASE_FILE: &str = "radio_scheduler.lease.json";
const PODCAST_LEASE_FILE: &str = "podcast_scheduler.lease.json";
const DEFAULT_LEASE_TTL_SECS: i64 = 120;
const DEFAULT_SCHEDULE_POLL_MS: u64 = 5_000;

/// Standard-mode default single-station radio capture byte budget (32 MiB).
pub const STANDARD_RADIO_DEFAULT_BYTES: usize = 32 * 1024 * 1024;
/// Standard-mode single-station and scheduled radio capture byte ceiling (512 MiB).
pub const STANDARD_RADIO_MAX_BYTES: usize = 512 * 1024 * 1024;
/// Standard-mode default per-station multi-radio capture byte budget (16 MiB).
pub const STANDARD_MULTI_RADIO_DEFAULT_BYTES: usize = 16 * 1024 * 1024;
/// Standard-mode per-station multi-radio capture byte ceiling (256 MiB).
pub const STANDARD_MULTI_RADIO_MAX_BYTES: usize = 256 * 1024 * 1024;
/// Standard-mode podcast enclosure download ceiling (512 MiB).
pub const STANDARD_PODCAST_MAX_BYTES: usize = 512 * 1024 * 1024;

/// Non-digit, non-sequence alphabet for same-second collision disambiguation
/// (excludes digits, `a`, `v`, and `b` so generated tags never form sequence
/// numbers or version labels under R21/R22).
const UNIQUE_TAG_ALPHABET: &[u8] = b"cdfghjkmnpqrstwxyz";

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static RADIO_SCHED_MUTEX: Mutex<()> = Mutex::new(());
static PODCAST_SCHED_MUTEX: Mutex<()> = Mutex::new(());

// ---------------------------------------------------------------------------
// Data directory, resource-mode I/O budgets & atomic persistence
// ---------------------------------------------------------------------------

fn data_home() -> PathBuf {
    if let Ok(path) = std::env::var("DISC_LIBRARY_DATA") {
        let trimmed = path.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    if cfg!(windows) {
        std::env::var_os("APPDATA")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."))
            .join("disc-library")
    } else {
        std::env::var_os("XDG_DATA_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))
            .unwrap_or_else(|| PathBuf::from("."))
            .join("disc-library")
    }
}

fn state_dir_for(base: &Path) -> PathBuf {
    base.join(STATE_DIR)
}

fn state_dir() -> PathBuf {
    state_dir_for(&data_home())
}

fn default_radio_output_dir_for(base: &Path) -> PathBuf {
    base.join("recordings").join("radio")
}

fn default_radio_output_dir() -> PathBuf {
    default_radio_output_dir_for(&data_home())
}

fn default_podcast_output_dir_for(base: &Path) -> PathBuf {
    base.join("recordings").join("podcasts")
}

fn default_podcast_output_dir() -> PathBuf {
    default_podcast_output_dir_for(&data_home())
}

/// Reserve `additional` bytes in `buf` with truthful allocation-failure reporting
/// instead of aborting the process under memory exhaustion (R16).
pub fn try_reserve_capture_bytes(buf: &mut Vec<u8>, additional: usize, context: &str) -> R<()> {
    buf.try_reserve(additional).map_err(|err| {
        format!(
            "{context}: memory allocation failed while growing buffer from {} bytes by {} bytes: {err}",
            buf.len(),
            additional
        )
    })
}

fn try_extend_bytes(buf: &mut Vec<u8>, chunk: &[u8], context: &str) -> R<()> {
    try_reserve_capture_bytes(buf, chunk.len(), context)?;
    buf.extend_from_slice(chunk);
    Ok(())
}

/// Resolve the active R16 resource policy from an optional per-request
/// `resource_mode` override or the running process's shared `memory_budget`
/// policy (Standard / Performance / YOLO).
fn resolve_resource_policy(explicit_mode: Option<&str>) -> R<BudgetPolicy> {
    match explicit_mode.map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => {
            let mode = ResourceMode::parse(raw).ok_or_else(|| {
                format!(
                    "Invalid resource_mode {raw:?}; expected \"standard\", \"performance\", or \"yolo\""
                )
            })?;
            Ok(memory_budget::policy_for(mode))
        }
        None => Ok(memory_budget::shared_policy()),
    }
}

/// Resolve the effective capture byte cap under `policy`:
/// - **Standard**: bounded defaults (`standard_default`) clamped to `standard_max`
///   (512 MiB single / 256 MiB multi), or smaller if an explicit ceiling was set.
/// - **Performance**: raises the byte ceiling toward the host's measured usable
///   system capacity while keeping OS/driver reservation intact.
/// - **YOLO**: lifts software I/O caps completely (`None` when omitted, or honors
///   any explicit `requested` cap verbatim without 512 MiB / 256 MiB clamping).
pub fn resolve_radio_byte_cap(
    requested: Option<usize>,
    policy: &BudgetPolicy,
    standard_default: usize,
    standard_max: usize,
) -> Option<usize> {
    match policy.mode {
        ResourceMode::Yolo => requested.map(|n| n.max(1024)),
        ResourceMode::Performance => {
            let sys_ceil = usize::try_from(policy.system_ceiling()).unwrap_or(usize::MAX);
            let perf_cap = match policy.ceiling {
                Ceiling::Bytes(_) => sys_ceil.max(1024),
                Ceiling::Auto | Ceiling::Uncapped => sys_ceil.max(standard_max),
            };
            let perf_default = standard_default
                .saturating_mul(4)
                .min(perf_cap)
                .max(1024);
            Some(requested.unwrap_or(perf_default).clamp(1024, perf_cap))
        }
        ResourceMode::Standard => {
            let std_cap = match policy.ceiling {
                Ceiling::Bytes(bytes) => usize::try_from(bytes)
                    .unwrap_or(standard_max)
                    .min(standard_max)
                    .max(1024),
                Ceiling::Auto | Ceiling::Uncapped => standard_max,
            };
            let std_default = standard_default.min(std_cap).max(1024);
            Some(requested.unwrap_or(std_default).clamp(1024, std_cap))
        }
    }
}

fn resolve_multi_parallelism(requested: Option<usize>, policy: &BudgetPolicy) -> usize {
    match requested {
        Some(n) => n.max(1),
        None => {
            let cores = memory_budget::host_cpu_cores();
            match policy.mode {
                ResourceMode::Yolo => cores.max(1),
                ResourceMode::Performance => cores.clamp(2, 64),
                ResourceMode::Standard => cores.clamp(2, 16),
            }
        }
    }
}

fn write_bytes_atomic(target: &Path, bytes: &[u8]) -> R<()> {
    let parent = target.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
    let name = target
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("output");
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = parent.join(format!(".{name}.{}.{}.tmp", std::process::id(), seq));
    let write_res = (|| -> std::io::Result<()> {
        let mut f = File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp);
        return Err(format!("{}: {e}", target.display()));
    }
    if let Err(e) = fs::rename(&tmp, target) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("{}: {e}", target.display()));
    }
    Ok(())
}

fn write_json_atomic<T: Serialize>(dir: &Path, name: &str, value: &T) -> R<()> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let text = serde_json::to_string_pretty(value).map_err(|e| e.to_string())?;
    let seq = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!(".{name}.{}.{}.tmp", std::process::id(), seq));
    let target = dir.join(name);
    {
        let mut f = File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
        f.write_all(text.as_bytes())
            .map_err(|e| format!("{}: {e}", tmp.display()))?;
        f.sync_all()
            .map_err(|e| format!("{}: {e}", tmp.display()))?;
    }
    fs::rename(&tmp, &target).map_err(|e| format!("{}: {e}", target.display()))?;
    Ok(())
}

fn read_json_or_default<T: for<'de> Deserialize<'de> + Default>(dir: &Path, name: &str) -> R<T> {
    let path = dir.join(name);
    if !path.exists() {
        return Ok(T::default());
    }
    let text = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
}

fn validate_safe_dir(raw: &str) -> R<PathBuf> {
    let p = PathBuf::from(raw.trim());
    if raw.trim().is_empty() {
        return Err("Output directory must not be empty".into());
    }
    if p.components().any(|c| matches!(c, Component::ParentDir)) {
        return Err(format!(
            "Output directory must not contain parent traversal (..): {}",
            p.display()
        ));
    }
    Ok(p)
}

fn sanitize_filename(raw: &str, fallback: &str) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| match c {
            '<' | '>' | ':' | '"' | '/' | '\\' | '|' | '?' | '*' => '_',
            c if c.is_control() => ' ',
            _ => c,
        })
        .collect();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches('.').trim();
    if trimmed.is_empty() {
        fallback.to_owned()
    } else {
        trimmed.chars().take(120).collect()
    }
}

fn slug_id(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches('-').to_owned();
    if trimmed.is_empty() {
        let mut h = Sha256::new();
        h.update(raw.as_bytes());
        format!("{:x}", h.finalize())[..12].to_owned()
    } else {
        trimmed.chars().take(48).collect()
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(bytes);
    format!("{:x}", h.finalize())
}

// ---------------------------------------------------------------------------
// Exact UTC Civil Calendar & RFC 3339 Timestamp Arithmetic (pure Rust)
// ---------------------------------------------------------------------------

fn now_unix_secs() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

/// Convert civil `(year, month 1..=12, day 1..=31)` to days since 1970-01-01
/// using Howard Hinnant's exact civil-from-days inverse algorithm.
fn days_from_civil(year: i64, month: u32, day: u32) -> i64 {
    let y = year - i64::from(month <= 2);
    let era = if y >= 0 { y } else { y - 399 } / 400;
    let yoe = (y - era * 400) as u64;
    let m = u64::from(month);
    let d = u64::from(day);
    let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + d - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe as i64 - 719_468
}

/// Convert days since 1970-01-01 back to `(year, month 1..=12, day 1..=31)`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + i64::from(m <= 2), m as u32, d as u32)
}

/// Day of week from days since 1970-01-01 (Thursday): `0 = Sun, 1 = Mon .. 6 = Sat`.
fn weekday_from_days(days: i64) -> u8 {
    ((days + 4).rem_euclid(7)) as u8
}

fn parse_weekday_name(s: &str) -> R<u8> {
    match s.trim().to_ascii_lowercase().as_str() {
        "sun" | "sunday" => Ok(0),
        "mon" | "monday" => Ok(1),
        "tue" | "tues" | "tuesday" => Ok(2),
        "wed" | "wednesday" => Ok(3),
        "thu" | "thur" | "thurs" | "thursday" => Ok(4),
        "fri" | "friday" => Ok(5),
        "sat" | "saturday" => Ok(6),
        other => Err(format!(
            "Invalid day of week {other:?} (expected sun, mon, tue, wed, thu, fri, sat)"
        )),
    }
}

/// Parse RFC 3339 UTC timestamp `YYYY-MM-DDTHH:MM:SSZ` into Unix seconds.
pub fn parse_rfc3339_utc(s: &str) -> R<i64> {
    let t = s.trim();
    let core = t
        .strip_suffix('Z')
        .or_else(|| t.strip_suffix('z'))
        .ok_or_else(|| format!("Timestamp must end with Z (UTC RFC 3339): {s:?}"))?;
    let (date_part, time_part) = core
        .split_once('T')
        .or_else(|| core.split_once('t'))
        .ok_or_else(|| format!("Invalid RFC 3339 timestamp: {s:?}"))?;
    let d_parts: Vec<&str> = date_part.split('-').collect();
    let t_parts: Vec<&str> = time_part.split(':').collect();
    if d_parts.len() != 3 || t_parts.len() != 3 {
        return Err(format!("Invalid RFC 3339 timestamp: {s:?}"));
    }
    let year: i64 = d_parts[0].parse().map_err(|_| format!("Bad year in {s:?}"))?;
    let month: u32 = d_parts[1].parse().map_err(|_| format!("Bad month in {s:?}"))?;
    let day: u32 = d_parts[2].parse().map_err(|_| format!("Bad day in {s:?}"))?;
    let hour: u32 = t_parts[0].parse().map_err(|_| format!("Bad hour in {s:?}"))?;
    let min: u32 = t_parts[1].parse().map_err(|_| format!("Bad minute in {s:?}"))?;
    let sec_raw = t_parts[2].split('.').next().unwrap_or(t_parts[2]);
    let sec: u32 = sec_raw.parse().map_err(|_| format!("Bad second in {s:?}"))?;
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || min > 59
        || sec > 59
    {
        return Err(format!("Out-of-range RFC 3339 timestamp: {s:?}"));
    }
    let days = days_from_civil(year, month, day);
    let (cy, cm, cd) = civil_from_days(days);
    if (cy, cm, cd) != (year, month, day) {
        return Err(format!("Non-existent calendar date in {s:?}"));
    }
    Ok(days * 86_400 + i64::from(hour) * 3600 + i64::from(min) * 60 + i64::from(sec))
}

/// Format Unix seconds as RFC 3339 UTC `YYYY-MM-DDTHH:MM:SSZ`.
pub fn format_rfc3339_utc(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let sod = unix_secs.rem_euclid(86_400) as u32;
    let (y, m, d) = civil_from_days(days);
    let h = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;
    format!("{y:04}-{m:02}-{d:02}T{h:02}:{min:02}:{sec:02}Z")
}

/// Compute the next occurrence strictly after `after_unix` for a schedule recurrence.
fn advance_schedule_utc(
    current_unix: i64,
    after_unix: i64,
    recurrence: &str,
    days_of_week: &[u8],
) -> Option<i64> {
    if recurrence == "once" {
        return None;
    }
    let sod = current_unix.rem_euclid(86_400);
    let mut day = after_unix.div_euclid(86_400);
    for _ in 0..14 {
        let candidate = day * 86_400 + sod;
        if candidate > after_unix {
            let wd = weekday_from_days(day);
            let matches = match recurrence {
                "daily" => true,
                "weekdays" => (1..=5).contains(&wd),
                "weekends" => wd == 0 || wd == 6,
                "weekly" => {
                    if days_of_week.is_empty() {
                        wd == weekday_from_days(current_unix.div_euclid(86_400))
                    } else {
                        days_of_week.contains(&wd)
                    }
                }
                _ => false,
            };
            if matches {
                return Some(candidate);
            }
        }
        day += 1;
    }
    None
}

// ---------------------------------------------------------------------------
// Pure-Rust HTTP / ICY Streaming Client & Metadata Demuxer
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct IcyStreamCapture {
    final_url: String,
    content_type: String,
    icy_name: Option<String>,
    icy_genre: Option<String>,
    icy_bitrate_kbps: Option<u32>,
    icy_metaint: Option<usize>,
    segments: Vec<IcyTrackSegment>,
    total_audio_bytes: usize,
}

#[derive(Clone, Debug)]
pub struct IcyTrackSegment {
    pub stream_title: Option<String>,
    pub artist: Option<String>,
    pub title: Option<String>,
    pub audio_bytes: Vec<u8>,
}

/// Parse an ICY metadata block (`StreamTitle='Artist - Title';...`) into `(raw_title, artist, title)`.
pub fn parse_icy_stream_title(meta_bytes: &[u8]) -> Option<(String, Option<String>, String)> {
    let text = String::from_utf8_lossy(meta_bytes);
    let trimmed = text.trim_end_matches('\0');
    let marker = "StreamTitle='";
    let start = trimmed.find(marker)? + marker.len();
    let rest = &trimmed[start..];
    let end = rest
        .find("';")
        .or_else(|| rest.rfind('\''))
        .unwrap_or(rest.len());
    let raw = rest[..end].trim().to_owned();
    if raw.is_empty() {
        return None;
    }
    if let Some((a, t)) = raw.split_once(" - ") {
        let artist = a.trim().to_owned();
        let title = t.trim().to_owned();
        if !artist.is_empty() && !title.is_empty() {
            return Some((raw, Some(artist), title));
        }
    }
    Some((raw.clone(), None, raw))
}

fn extension_from_content_type(content_type: &str, url: &str) -> &'static str {
    let ct = content_type.split(';').next().unwrap_or("").trim().to_ascii_lowercase();
    match ct.as_str() {
        "audio/mpeg" | "audio/mp3" => "mp3",
        "audio/aac" | "audio/aacp" => "aac",
        "audio/mp4" | "audio/x-m4a" | "audio/m4a" => "m4a",
        "audio/flac" | "audio/x-flac" => "flac",
        "audio/ogg" | "application/ogg" => "ogg",
        "audio/opus" => "opus",
        "audio/wav" | "audio/wave" | "audio/x-wav" => "wav",
        "audio/aiff" | "audio/x-aiff" => "aiff",
        _ => {
            let path = url.split('?').next().unwrap_or(url).to_ascii_lowercase();
            if path.ends_with(".flac") {
                "flac"
            } else if path.ends_with(".wav") {
                "wav"
            } else if path.ends_with(".ogg") || path.ends_with(".oga") {
                "ogg"
            } else if path.ends_with(".opus") {
                "opus"
            } else if path.ends_with(".m4a") || path.ends_with(".mp4") {
                "m4a"
            } else if path.ends_with(".aac") {
                "aac"
            } else if path.ends_with(".aiff") || path.ends_with(".aif") {
                "aiff"
            } else {
                "mp3"
            }
        }
    }
}

fn chunked_body_complete(raw: &[u8]) -> bool {
    let mut i = 0usize;
    while i < raw.len() {
        let Some(rel_end) = raw[i..].windows(2).position(|w| w == b"\r\n") else {
            return false;
        };
        let size_line = std::str::from_utf8(&raw[i..i + rel_end])
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let Ok(size) = usize::from_str_radix(size_line, 16) else {
            return false;
        };
        i += rel_end + 2;
        if size == 0 {
            return raw.get(i..i + 2) == Some(b"\r\n")
                || raw[i..].windows(4).any(|w| w == b"\r\n\r\n");
        }
        if i.saturating_add(size).saturating_add(2) > raw.len() {
            return false;
        }
        i += size + 2;
    }
    false
}

fn decode_chunked_bytes(raw: &[u8]) -> R<Vec<u8>> {
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < raw.len() {
        let Some(rel_end) = raw[i..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_line = std::str::from_utf8(&raw[i..i + rel_end])
            .unwrap_or("")
            .split(';')
            .next()
            .unwrap_or("")
            .trim();
        let size = usize::from_str_radix(size_line, 16)
            .map_err(|_| format!("Invalid HTTP chunk size {size_line:?}"))?;
        i += rel_end + 2;
        if size == 0 {
            break;
        }
        let end = i.saturating_add(size).min(raw.len());
        try_extend_bytes(&mut out, &raw[i..end], "Chunked radio decode")?;
        i = end;
        if raw.get(i..i + 2) == Some(b"\r\n") {
            i += 2;
        }
    }
    Ok(out)
}

trait RadioStreamTransport: Read + Write {
    fn set_stream_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()>;
    fn shutdown_stream(&mut self) {}
}

impl RadioStreamTransport for TcpStream {
    fn set_stream_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        self.set_read_timeout(timeout)
    }

    fn shutdown_stream(&mut self) {
        let _ = self.shutdown(Shutdown::Both);
    }
}

impl RadioStreamTransport for disc_os_ffi::tls_http::TlsStream {
    fn set_stream_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
        self.set_read_timeout(timeout)
    }

    fn shutdown_stream(&mut self) {
        self.shutdown();
    }
}

enum CaptureHopOutcome {
    Redirect(String),
    Captured(IcyStreamCapture),
}

fn is_cancelled(cancel: Option<&AtomicBool>) -> bool {
    cancel.is_some_and(|c| c.load(Ordering::Relaxed))
}

fn format_host_header(scheme: &str, host: &str, port: u16) -> String {
    let default_port = (scheme == "http" && port == 80) || (scheme == "https" && port == 443);
    if default_port {
        host.to_owned()
    } else {
        format!("{host}:{port}")
    }
}

fn connect_tcp_with_timeout(host: &str, port: u16, timeout: Duration) -> R<TcpStream> {
    let clean_host = host.trim_start_matches('[').trim_end_matches(']');
    let addrs: Vec<_> = (clean_host, port)
        .to_socket_addrs()
        .map_err(|e| format!("Resolve {host}:{port}: {e}"))?
        .collect();
    if addrs.is_empty() {
        return Err(format!("Host {host} resolved to no addresses"));
    }
    let mut last_err = None;
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(stream) => return Ok(stream),
            Err(e) => last_err = Some(e),
        }
    }
    Err(format!(
        "Connect {host}:{port}: {}",
        last_err
            .map(|e| e.to_string())
            .unwrap_or_else(|| "connection failed".to_owned())
    ))
}

/// Shared HTTP/HTTPS + ICY streaming capture loop.
///
/// Honors `timeout` for header arrival and idle stalls, and honors `max_duration`
/// strictly for live audio capture on BOTH `http://` and `https://` streams
/// without truncating a shorter stream that finishes cleanly before `max_duration`.
fn capture_radio_over_stream<S: RadioStreamTransport>(
    stream: &mut S,
    parsed: &ParsedUrl,
    current: &str,
    max_duration: Duration,
    max_bytes: Option<usize>,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> R<CaptureHopOutcome> {
    if is_cancelled(cancel) {
        return Err("Radio capture cancelled".into());
    }
    let _ = stream.set_stream_read_timeout(Some(timeout.min(Duration::from_millis(500)).max(Duration::from_millis(25))));
    let host_hdr = format_host_header(&parsed.scheme, &parsed.host, parsed.port);
    let req = format!(
        "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: DiscLibraryRadioRecorder\r\nIcy-MetaData: 1\r\nConnection: close\r\n\r\n",
        parsed.path, host_hdr
    );
    stream
        .write_all(req.as_bytes())
        .map_err(|e| format!("Radio request write failed: {e}"))?;
    let _ = stream.flush();

    let started = Instant::now();
    let mut header_buf = Vec::with_capacity(2048);
    let mut byte_buf = [0u8; 8192];
    let header_end;
    loop {
        if let Some(pos) = header_buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos;
            break;
        }
        if is_cancelled(cancel) {
            stream.shutdown_stream();
            return Err("Radio capture cancelled".into());
        }
        if header_buf.len() > 32_768 {
            return Err("Radio response headers exceeded 32 KiB".into());
        }
        match stream.read(&mut byte_buf) {
            Ok(0) => return Err("Radio stream closed before sending headers".into()),
            Ok(n) => try_extend_bytes(&mut header_buf, &byte_buf[..n], "Radio header read")?,
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                if started.elapsed() >= timeout {
                    return Err("Timed out waiting for radio stream headers".into());
                }
            }
            Err(e) => return Err(format!("Radio header read failed: {e}")),
        }
    }

    let hdr_text = String::from_utf8_lossy(&header_buf[..header_end]);
    let mut lines = hdr_text.lines();
    let status_line = lines.next().ok_or("Empty radio status line")?;
    let status_code = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| format!("Invalid radio status line: {status_line}"))?;
    let mut headers = Vec::new();
    let mut content_type = String::new();
    let mut content_length: Option<usize> = None;
    let mut icy_name = None;
    let mut icy_genre = None;
    let mut icy_br = None;
    let mut icy_metaint = None;
    let mut chunked = false;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let key = k.trim().to_owned();
            let val = v.trim().to_owned();
            if key.eq_ignore_ascii_case("content-type") {
                content_type = val.clone();
            } else if key.eq_ignore_ascii_case("content-length") {
                content_length = val.parse::<usize>().ok();
            } else if key.eq_ignore_ascii_case("icy-name") {
                icy_name = Some(val.clone());
            } else if key.eq_ignore_ascii_case("icy-genre") {
                icy_genre = Some(val.clone());
            } else if key.eq_ignore_ascii_case("icy-br") {
                icy_br = val.parse::<u32>().ok();
            } else if key.eq_ignore_ascii_case("icy-metaint") {
                icy_metaint = val.parse::<usize>().ok().filter(|&n| n > 0);
            } else if key.eq_ignore_ascii_case("transfer-encoding")
                && val.to_ascii_lowercase().contains("chunked")
            {
                chunked = true;
            }
            headers.push((key, val));
        }
    }
    if matches!(status_code, 301 | 302 | 303 | 307 | 308) {
        if let Some((_, loc)) = headers
            .iter()
            .find(|(k, _)| k.eq_ignore_ascii_case("location"))
        {
            stream.shutdown_stream();
            let resolved = crate::stream_ingest::resolve_url(current, loc)?;
            return Ok(CaptureHopOutcome::Redirect(resolved));
        }
    }
    if !(200..300).contains(&status_code) {
        stream.shutdown_stream();
        return Err(format!("Radio stream returned HTTP {status_code}"));
    }

    let initial_body = &header_buf[header_end + 4..];
    let mut payload = Vec::new();
    let initial_take = match (max_bytes, content_length) {
        (Some(cap), Some(cl)) => initial_body.len().min(cap).min(cl),
        (Some(cap), None) => initial_body.len().min(cap),
        (None, Some(cl)) => initial_body.len().min(cl),
        (None, None) => initial_body.len(),
    };
    try_extend_bytes(
        &mut payload,
        &initial_body[..initial_take],
        "Radio stream capture",
    )?;

    let capture_start = Instant::now();
    let mut last_data = Instant::now();
    loop {
        if is_cancelled(cancel) {
            break;
        }
        if let Some(cap) = max_bytes {
            if payload.len() >= cap {
                break;
            }
        }
        if let Some(cl) = content_length {
            if payload.len() >= cl {
                break;
            }
        }
        if chunked && chunked_body_complete(&payload) {
            break;
        }
        let Some(remaining_dur) = max_duration.checked_sub(capture_start.elapsed()) else {
            break;
        };
        if remaining_dur.is_zero() {
            break;
        }
        let slice_timeout = remaining_dur
            .min(timeout)
            .min(Duration::from_millis(250))
            .max(Duration::from_millis(10));
        let _ = stream.set_stream_read_timeout(Some(slice_timeout));

        let mut to_read = byte_buf.len();
        if let Some(cap) = max_bytes {
            to_read = to_read.min(cap.saturating_sub(payload.len()));
        }
        if let Some(cl) = content_length {
            to_read = to_read.min(cl.saturating_sub(payload.len()));
        }
        if to_read == 0 {
            break;
        }
        match stream.read(&mut byte_buf[..to_read]) {
            Ok(0) => break,
            Ok(n) => {
                last_data = Instant::now();
                try_extend_bytes(&mut payload, &byte_buf[..n], "Radio stream capture")?;
            }
            Err(e)
                if e.kind() == std::io::ErrorKind::WouldBlock
                    || e.kind() == std::io::ErrorKind::TimedOut =>
            {
                if is_cancelled(cancel) || capture_start.elapsed() >= max_duration {
                    break;
                }
                if last_data.elapsed() >= timeout {
                    if payload.is_empty() {
                        stream.shutdown_stream();
                        return Err("Timed out waiting for radio audio stream data".into());
                    }
                    break;
                }
            }
            Err(e) => {
                if payload.is_empty() {
                    stream.shutdown_stream();
                    return Err(format!("Radio stream read failed: {e}"));
                }
                break;
            }
        }
    }
    stream.shutdown_stream();

    let body = if chunked {
        decode_chunked_bytes(&payload)?
    } else {
        payload
    };
    let segments = demux_icy_payload_checked(&body, icy_metaint)?;
    let total_audio_bytes: usize = segments.iter().map(|s| s.audio_bytes.len()).sum();
    if total_audio_bytes == 0 {
        return Err("Radio stream delivered zero audio bytes".into());
    }
    Ok(CaptureHopOutcome::Captured(IcyStreamCapture {
        final_url: current.to_owned(),
        content_type,
        icy_name,
        icy_genre,
        icy_bitrate_kbps: icy_br,
        icy_metaint,
        segments,
        total_audio_bytes,
    }))
}

/// Capture live audio + interleaved ICY metadata from an HTTP(S) radio stream
/// for at most `max_duration` and/or optional `max_bytes` (`None` = uncapped in
/// YOLO mode), honoring `timeout` separately for connect, TLS handshake, header
/// arrival, and idle stalls.
fn capture_radio_stream(
    url: &str,
    max_duration: Duration,
    max_bytes: Option<usize>,
    timeout: Duration,
    cancel: Option<&AtomicBool>,
) -> R<IcyStreamCapture> {
    let mut current = url.trim().to_owned();
    for _hop in 0..5 {
        if is_cancelled(cancel) {
            return Err("Radio capture cancelled".into());
        }
        let parsed = ParsedUrl::parse(&current)?;
        let outcome = match parsed.scheme.as_str() {
            "https" => {
                let mut tls = disc_os_ffi::tls_http::TlsStream::connect(
                    &parsed.host,
                    parsed.port,
                    timeout,
                    false,
                )
                .map_err(|e| format!("HTTPS radio capture failed for {current}: {e}"))?;
                capture_radio_over_stream(
                    &mut tls,
                    &parsed,
                    &current,
                    max_duration,
                    max_bytes,
                    timeout,
                    cancel,
                )?
            }
            "http" => {
                let mut tcp = connect_tcp_with_timeout(&parsed.host, parsed.port, timeout)?;
                let _ = tcp.set_write_timeout(Some(timeout));
                capture_radio_over_stream(
                    &mut tcp,
                    &parsed,
                    &current,
                    max_duration,
                    max_bytes,
                    timeout,
                    cancel,
                )?
            }
            _ => {
                return Err(format!(
                    "Radio recording supports http:// and https:// stream URLs, got {current:?}"
                ));
            }
        };
        match outcome {
            CaptureHopOutcome::Redirect(next) => {
                current = next;
                continue;
            }
            CaptureHopOutcome::Captured(cap) => return Ok(cap),
        }
    }
    Err(format!("Too many HTTP redirects capturing radio stream {url}"))
}

fn demux_icy_payload_checked(
    payload: &[u8],
    icy_metaint: Option<usize>,
) -> R<Vec<IcyTrackSegment>> {
    let Some(metaint) = icy_metaint.filter(|&m| m > 0) else {
        let mut audio_bytes = Vec::new();
        try_extend_bytes(&mut audio_bytes, payload, "Radio ICY demux")?;
        return Ok(vec![IcyTrackSegment {
            stream_title: None,
            artist: None,
            title: None,
            audio_bytes,
        }]);
    };

    let mut segments: Vec<IcyTrackSegment> = Vec::new();
    let mut current = IcyTrackSegment {
        stream_title: None,
        artist: None,
        title: None,
        audio_bytes: Vec::new(),
    };
    let mut pos = 0usize;
    while pos < payload.len() {
        let audio_end = (pos + metaint).min(payload.len());
        try_extend_bytes(
            &mut current.audio_bytes,
            &payload[pos..audio_end],
            "Radio ICY demux",
        )?;
        pos = audio_end;
        if pos >= payload.len() {
            break;
        }
        let meta_blocks = usize::from(payload[pos]);
        pos += 1;
        let meta_len = meta_blocks * 16;
        if meta_len == 0 {
            continue;
        }
        let meta_end = (pos + meta_len).min(payload.len());
        let meta_slice = &payload[pos..meta_end];
        pos = meta_end;
        if let Some((raw_title, artist, title)) = parse_icy_stream_title(meta_slice) {
            if current.stream_title.is_none() {
                current.stream_title = Some(raw_title);
                current.artist = artist;
                current.title = Some(title);
            } else if current.stream_title.as_deref() != Some(raw_title.as_str()) {
                if !current.audio_bytes.is_empty() {
                    segments.push(current);
                }
                current = IcyTrackSegment {
                    stream_title: Some(raw_title),
                    artist,
                    title: Some(title),
                    audio_bytes: Vec::new(),
                };
            }
        }
    }
    if !current.audio_bytes.is_empty() || segments.is_empty() {
        segments.push(current);
    }
    Ok(segments)
}

/// Demux raw Shoutcast/Icecast payload bytes with `icy-metaint` interval into
/// clean audio-only segments split at every `StreamTitle` change.
pub fn demux_icy_payload(payload: &[u8], icy_metaint: Option<usize>) -> Vec<IcyTrackSegment> {
    demux_icy_payload_checked(payload, icy_metaint).unwrap_or_default()
}

/// Fetch a URL (`http://`, `https://`, or local file path) returning `(bytes, content_type)`.
fn fetch_resource(url: &str, timeout: Duration, max_bytes: Option<usize>) -> R<(Vec<u8>, String)> {
    let trimmed = url.trim();
    if let Some(rest) = trimmed.strip_prefix("file://") {
        let path = Path::new(rest);
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        return Ok((bytes, String::new()));
    }
    if !trimmed.contains("://") && Path::new(trimmed).is_file() {
        let bytes = fs::read(trimmed).map_err(|e| format!("{trimmed}: {e}"))?;
        return Ok((bytes, String::new()));
    }
    let mut current = trimmed.to_owned();
    let max_reply = max_bytes.map_or(usize::MAX, |n| n.saturating_add(65_536));
    for _hop in 0..6 {
        let parsed = ParsedUrl::parse(&current)?;
        if parsed.scheme == "https" {
            let reply = disc_os_ffi::tls_http::send(&disc_os_ffi::tls_http::Request {
                verb: "GET",
                host: &parsed.host,
                port: parsed.port,
                path: &parsed.path,
                headers: &[("User-Agent", "DiscLibraryPodcastManager")],
                body: &[],
                connect_timeout: timeout,
                timeout,
                max_reply,
            })
            .map_err(|e| format!("HTTPS fetch failed for {current}: {e}"))?;
            if matches!(reply.code, 301 | 302 | 303 | 307 | 308) {
                if let Some((_, loc)) = reply
                    .headers
                    .iter()
                    .find(|(k, _)| k.eq_ignore_ascii_case("location"))
                {
                    current = crate::stream_ingest::resolve_url(&current, loc)?;
                    continue;
                }
            }
            if !(200..300).contains(&reply.code) {
                return Err(format!("HTTP {} fetching {current}", reply.code));
            }
            let ct = reply
                .headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("content-type"))
                .map(|(_, v)| v.clone())
                .unwrap_or_default();
            return Ok((reply.body, ct));
        }
        if parsed.scheme != "http" {
            return Err(format!("Unsupported URL scheme in {current:?}"));
        }
        let mut stream = connect_tcp_with_timeout(&parsed.host, parsed.port, timeout)?;
        let _ = stream.set_read_timeout(Some(timeout));
        let _ = stream.set_write_timeout(Some(timeout));
        let host_hdr = format_host_header(&parsed.scheme, &parsed.host, parsed.port);
        let req = format!(
            "GET {} HTTP/1.1\r\nHost: {}\r\nUser-Agent: DiscLibraryPodcastManager\r\nConnection: close\r\n\r\n",
            parsed.path, host_hdr
        );
        stream
            .write_all(req.as_bytes())
            .map_err(|e| format!("HTTP request failed: {e}"))?;
        let mut raw = Vec::new();
        let mut buf = [0u8; 8192];
        loop {
            match stream.read(&mut buf) {
                Ok(0) => break,
                Ok(n) => {
                    if raw.len().saturating_add(n) > max_reply {
                        return Err(format!("Response from {current} exceeded size limit"));
                    }
                    try_extend_bytes(&mut raw, &buf[..n], "HTTP resource fetch")?;
                }
                Err(e)
                    if e.kind() == std::io::ErrorKind::WouldBlock
                        || e.kind() == std::io::ErrorKind::TimedOut =>
                {
                    break;
                }
                Err(e) => return Err(format!("HTTP read failed: {e}")),
            }
        }
        let sep = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .ok_or("Malformed HTTP response (missing header terminator)")?;
        let hdr_text = String::from_utf8_lossy(&raw[..sep]);
        let mut lines = hdr_text.lines();
        let status_line = lines.next().ok_or("Empty HTTP status line")?;
        let code = status_line
            .split_whitespace()
            .nth(1)
            .and_then(|s| s.parse::<u16>().ok())
            .ok_or_else(|| format!("Invalid HTTP status line: {status_line}"))?;
        let mut resp_headers = Vec::new();
        let mut ct = String::new();
        let mut chunked = false;
        for line in lines {
            if let Some((k, v)) = line.split_once(':') {
                let key = k.trim().to_owned();
                let val = v.trim().to_owned();
                if key.eq_ignore_ascii_case("content-type") {
                    ct = val.clone();
                } else if key.eq_ignore_ascii_case("transfer-encoding")
                    && val.to_ascii_lowercase().contains("chunked")
                {
                    chunked = true;
                }
                resp_headers.push((key, val));
            }
        }
        if matches!(code, 301 | 302 | 303 | 307 | 308) {
            if let Some((_, loc)) = resp_headers
                .iter()
                .find(|(k, _)| k.eq_ignore_ascii_case("location"))
            {
                current = crate::stream_ingest::resolve_url(&current, loc)?;
                continue;
            }
        }
        if !(200..300).contains(&code) {
            return Err(format!("HTTP {code} fetching {current}"));
        }
        let body = if chunked {
            decode_chunked_bytes(&raw[sep + 4..])?
        } else {
            let mut out = Vec::new();
            try_extend_bytes(&mut out, &raw[sep + 4..], "HTTP response body")?;
            out
        };
        return Ok((body, ct));
    }
    Err(format!("Too many HTTP redirects fetching {url}"))
}

/// Write captured audio bytes either in original format or transcoded & tagged
/// through the product's owned `audio_track_splitter` codec/tag pipeline.
fn write_captured_audio_file(
    raw_audio: &[u8],
    source_ext: &str,
    output_dir: &Path,
    stem: &str,
    output_format: &str,
    write_tags: bool,
    title: &str,
    artist: Option<&str>,
    album: Option<&str>,
    genre: Option<&str>,
) -> R<(PathBuf, String, u64)> {
    fs::create_dir_all(output_dir).map_err(|e| format!("{}: {e}", output_dir.display()))?;
    let safe_stem = sanitize_filename(stem, "recording");
    let fmt = output_format.trim().to_ascii_lowercase();
    let wants_transcode = !fmt.is_empty() && fmt != "source" && fmt != source_ext;

    let mut target_ext = if wants_transcode {
        fmt.clone()
    } else {
        source_ext.to_owned()
    };

    // Decode & transcode/tag via our owned audio codec pipeline when requested.
    if wants_transcode || write_tags {
        let virtual_path = output_dir.join(format!("{safe_stem}.{source_ext}"));
        let decoded = audio_track_splitter::stream::detect_format(raw_audio)
            .ok_or_else(|| format!("Unrecognized audio container .{source_ext}"))
            .and_then(|in_fmt| {
                let pcm = audio_track_splitter::stream::decode_input(in_fmt, raw_audio, &virtual_path)?;
                Ok((in_fmt, pcm))
            });
        match decoded {
            Ok((in_fmt, pcm)) => {
                let req_fmt = audio_track_splitter::stream::OutputFormat::from_option(
                    if fmt.is_empty() { "source" } else { &fmt },
                )?;
                let out_fmt = audio_track_splitter::stream::resolve_output_format(
                    req_fmt,
                    in_fmt,
                    None,
                )?;
                target_ext = out_fmt.extension().to_owned();
                let mut tags = audio_track_splitter::tags::TrackTags::default();
                if write_tags {
                    tags.title = Some(title.to_owned());
                    tags.artist = artist.map(ToOwned::to_owned);
                    tags.album = album.map(ToOwned::to_owned);
                    tags.genre = genre.map(ToOwned::to_owned);
                }
                let rendered = audio_track_splitter::stream::render_output(
                    out_fmt,
                    &pcm,
                    &tags,
                    0,
                )?;
                let final_path = unique_output_path(output_dir, &safe_stem, &target_ext);
                write_bytes_atomic(&final_path, &rendered)?;
                return Ok((final_path, target_ext, rendered.len() as u64));
            }
            Err(decode_err) => {
                if wants_transcode {
                    return Err(format!(
                        "Cannot transcode captured .{source_ext} audio to {fmt}: {decode_err}"
                    ));
                }
                // Source format passthrough (e.g. raw AAC ADTS or unrecognized custom stream):
                // write the authentic captured bytes directly without faking transcoding.
                let final_path = unique_output_path(output_dir, &safe_stem, source_ext);
                write_bytes_atomic(&final_path, raw_audio)?;
                return Ok((final_path, source_ext.to_owned(), raw_audio.len() as u64));
            }
        }
    }

    let final_path = unique_output_path(output_dir, &safe_stem, &target_ext);
    write_bytes_atomic(&final_path, raw_audio)?;
    Ok((final_path, target_ext, raw_audio.len() as u64))
}

fn format_filename_utc_stamp(unix_secs: i64) -> String {
    let days = unix_secs.div_euclid(86_400);
    let sod = unix_secs.rem_euclid(86_400) as u32;
    let (y, m, d) = civil_from_days(days);
    let h = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;
    format!("{y:04}-{m:02}-{d:02}__{h:02}-{min:02}-{sec:02}Z")
}

fn random_non_sequence_tag() -> String {
    let mut raw = [0u8; 8];
    if getrandom::fill(&mut raw).is_err() {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let mut mix = nanos ^ (u128::from(std::process::id()) << 64);
        for slot in &mut raw {
            *slot = (mix & 0xFF) as u8;
            mix = mix.rotate_right(13) ^ 0x9E37_79B9_7F4A_7C15;
        }
    }
    raw.iter()
        .map(|&b| UNIQUE_TAG_ALPHABET[(b as usize) % UNIQUE_TAG_ALPHABET.len()] as char)
        .collect()
}

/// Produce a collision-free output path without sequence numbers or version
/// labels (R22): keeps `{stem}.{ext}` when unused, then uses a UTC timestamp
/// suffix (`{stem}__YYYY-MM-DD__HH-MM-SSZ.{ext}`), and for same-second
/// collisions appends a random non-digit alphabetic tag.
pub fn unique_output_path(dir: &Path, stem: &str, ext: &str) -> PathBuf {
    let base = dir.join(format!("{stem}.{ext}"));
    if !base.exists() {
        return base;
    }
    let stamp = format_filename_utc_stamp(now_unix_secs());
    let stamped = dir.join(format!("{stem}__{stamp}.{ext}"));
    if !stamped.exists() {
        return stamped;
    }
    loop {
        let tag = random_non_sequence_tag();
        let candidate = dir.join(format!("{stem}__{stamp}__{tag}.{ext}"));
        if !candidate.exists() {
            return candidate;
        }
    }
}

// ===========================================================================
// 1. Internet Radio Recorder & Scheduler (`radio_recorder`)
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioStation {
    pub id: String,
    pub name: String,
    pub url: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub country: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub codec: String,
    #[serde(default)]
    pub notes: String,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct RadioStationStore {
    stations: Vec<RadioStation>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioWishlistItem {
    pub id: String,
    pub query: String,
    #[serde(default)]
    pub artist: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    pub created_utc: String,
    #[serde(default)]
    pub match_count: u64,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct RadioWishlistStore {
    items: Vec<RadioWishlistItem>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioSchedule {
    pub id: String,
    pub name: String,
    pub station_id: Option<String>,
    pub url: Option<String>,
    pub start_utc: String,
    pub next_run_utc: String,
    pub duration_seconds: u64,
    pub recurrence: String,
    #[serde(default)]
    pub days_of_week: Vec<String>,
    #[serde(default)]
    pub output_dir: Option<String>,
    #[serde(default)]
    pub output_format: String,
    #[serde(default = "default_true")]
    pub split_on_metadata: bool,
    #[serde(default = "default_true")]
    pub write_tags: bool,
    #[serde(default = "default_true")]
    pub enabled: bool,
    #[serde(default)]
    pub last_run_utc: Option<String>,
    #[serde(default)]
    pub last_status: Option<String>,
    #[serde(default)]
    pub run_count: u64,
}

fn default_true() -> bool {
    true
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct RadioScheduleStore {
    schedules: Vec<RadioSchedule>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct RadioHistoryEntry {
    pub recorded_utc: String,
    pub station_name: String,
    pub stream_url: String,
    pub title: String,
    #[serde(default)]
    pub artist: Option<String>,
    pub path: String,
    pub format: String,
    pub bytes: u64,
    pub wishlist_matched: bool,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct RadioHistoryStore {
    entries: Vec<RadioHistoryEntry>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct RadioRequest {
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    station_id: Option<String>,
    #[serde(default)]
    station_ids: Option<Vec<String>>,
    #[serde(default)]
    name: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    genre: Option<String>,
    #[serde(default)]
    country: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    bitrate_kbps: Option<u32>,
    #[serde(default)]
    codec: Option<String>,
    #[serde(default)]
    notes: Option<String>,
    #[serde(default)]
    query: Option<String>,
    #[serde(default)]
    artist: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    output_dir: Option<String>,
    #[serde(default)]
    output_format: Option<String>,
    #[serde(default)]
    duration_seconds: Option<u64>,
    #[serde(default)]
    max_bytes: Option<usize>,
    #[serde(default)]
    split_on_metadata: Option<bool>,
    #[serde(default)]
    split_on_silence: Option<bool>,
    #[serde(default)]
    write_tags: Option<bool>,
    #[serde(default)]
    max_parallel_stations: Option<usize>,
    #[serde(default)]
    start_utc: Option<String>,
    #[serde(default)]
    now_utc: Option<String>,
    #[serde(default)]
    recurrence: Option<String>,
    #[serde(default)]
    days_of_week: Option<Vec<String>>,
    #[serde(default)]
    enabled: Option<bool>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    resource_mode: Option<String>,
}

/// Public entry point for `radio_recorder` across CLI, MCP/ACP/A2A, and Operations UI.
pub fn radio_operation(input: &Value) -> R<Value> {
    let req: RadioRequest =
        serde_json::from_value(input.clone()).map_err(|e| format!("radio_recorder: {e}"))?;
    let action = req.action.as_deref().unwrap_or("status");
    match action {
        "status" => radio_status(&req),
        "stations_list" => radio_stations_list(&req),
        "station_add" => radio_station_add(&req),
        "station_remove" => radio_station_remove(&req),
        "record_station" => radio_record_station(&req),
        "record_multi" => radio_record_multi(&req),
        "wishlist_list" => radio_wishlist_list(),
        "wishlist_add" => radio_wishlist_add(&req),
        "wishlist_remove" => radio_wishlist_remove(&req),
        "schedule_list" => radio_schedule_list(),
        "schedule_add" => radio_schedule_add(&req),
        "schedule_remove" => radio_schedule_remove(&req),
        "schedule_run_due" => radio_schedule_run_due(&req),
        "history" => radio_history(&req),
        other => Err(format!(
            "radio_recorder: unknown action {other:?}; expected one of {}",
            RADIO_ALL_ACTIONS.join(", ")
        )),
    }
}

fn radio_status(req: &RadioRequest) -> R<Value> {
    let policy = resolve_resource_policy(req.resource_mode.as_deref())?;
    let effective_max_bytes = resolve_radio_byte_cap(
        req.max_bytes,
        &policy,
        STANDARD_RADIO_DEFAULT_BYTES,
        STANDARD_RADIO_MAX_BYTES,
    );
    let dir = state_dir();
    let stations: RadioStationStore = read_json_or_default(&dir, STATIONS_FILE)?;
    let schedules: RadioScheduleStore = read_json_or_default(&dir, SCHEDULES_FILE)?;
    let wishlist: RadioWishlistStore = read_json_or_default(&dir, WISHLIST_FILE)?;
    let history: RadioHistoryStore = read_json_or_default(&dir, HISTORY_FILE)?;
    let now = now_unix_secs();
    let active_schedules = schedules.schedules.iter().filter(|s| s.enabled).count();
    let due_schedules = schedules
        .schedules
        .iter()
        .filter(|s| s.enabled && parse_rfc3339_utc(&s.next_run_utc).is_ok_and(|t| t <= now))
        .count();
    let effective_output_dir = req
        .output_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| default_radio_output_dir().display().to_string());
    let effective_format = req
        .output_format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("source");
    Ok(json!({
        "action": "status",
        "stations_count": stations.stations.len(),
        "schedules_count": schedules.schedules.len(),
        "active_schedules": active_schedules,
        "due_schedules": due_schedules,
        "wishlist_count": wishlist.items.len(),
        "history_count": history.entries.len(),
        "default_output_dir": effective_output_dir,
        "output_format": effective_format,
        "split_on_metadata": req.split_on_metadata.unwrap_or(true),
        "max_parallel_stations": resolve_multi_parallelism(req.max_parallel_stations, &policy),
        "write_tags": req.write_tags.unwrap_or(true),
        "resource_mode": policy.mode.key(),
        "effective_max_bytes": effective_max_bytes,
        "software_io_caps_lifted": policy.mode.is_yolo(),
        "scheduler": scheduler_status(),
        "supported_formats": AUDIO_OUTPUT_FORMATS,
        "supported_recurrences": SCHEDULE_RECURRENCES,
    }))
}

fn radio_stations_list(req: &RadioRequest) -> R<Value> {
    let store: RadioStationStore = read_json_or_default(&state_dir(), STATIONS_FILE)?;
    let q = req.query.as_deref().map(|s| s.trim().to_ascii_lowercase());
    let genre = req.genre.as_deref().map(|s| s.trim().to_ascii_lowercase());
    let country = req.country.as_deref().map(|s| s.trim().to_ascii_lowercase());
    let filtered: Vec<&RadioStation> = store
        .stations
        .iter()
        .filter(|st| {
            if let Some(ref g) = genre {
                if !g.is_empty() && !st.genre.to_ascii_lowercase().contains(g) {
                    return false;
                }
            }
            if let Some(ref c) = country {
                if !c.is_empty() && !st.country.to_ascii_lowercase().contains(c) {
                    return false;
                }
            }
            if let Some(ref term) = q {
                if !term.is_empty() {
                    let hay = format!("{} {} {} {}", st.name, st.genre, st.country, st.url)
                        .to_ascii_lowercase();
                    if !hay.contains(term) {
                        return false;
                    }
                }
            }
            true
        })
        .collect();
    Ok(json!({
        "action": "stations_list",
        "count": filtered.len(),
        "stations": filtered,
    }))
}

fn radio_station_add(req: &RadioRequest) -> R<Value> {
    let name = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("radio_recorder: station_add requires non-empty `name`")?;
    let url = req
        .url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("radio_recorder: station_add requires non-empty `url`")?;
    let parsed = ParsedUrl::parse(url)?;
    if parsed.scheme != "http" && parsed.scheme != "https" {
        return Err(format!(
            "radio_recorder: station URL must use http:// or https://, got {url:?}"
        ));
    }
    let id = req
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(slug_id)
        .unwrap_or_else(|| slug_id(name));
    let station = RadioStation {
        id: id.clone(),
        name: name.to_owned(),
        url: url.to_owned(),
        genre: req.genre.clone().unwrap_or_default().trim().to_owned(),
        country: req.country.clone().unwrap_or_default().trim().to_owned(),
        language: req.language.clone().unwrap_or_default().trim().to_owned(),
        bitrate_kbps: req.bitrate_kbps.unwrap_or(0),
        codec: req.codec.clone().unwrap_or_default().trim().to_owned(),
        notes: req.notes.clone().unwrap_or_default().trim().to_owned(),
    };
    let dir = state_dir();
    let mut store: RadioStationStore = read_json_or_default(&dir, STATIONS_FILE)?;
    if let Some(existing) = store.stations.iter_mut().find(|s| s.id == id) {
        *existing = station.clone();
    } else {
        store.stations.push(station.clone());
    }
    write_json_atomic(&dir, STATIONS_FILE, &store)?;
    Ok(json!({
        "action": "station_add",
        "station": station,
        "stations_count": store.stations.len(),
    }))
}

fn radio_station_remove(req: &RadioRequest) -> R<Value> {
    let id = req
        .id
        .as_deref()
        .or(req.station_id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("radio_recorder: station_remove requires `id` or `station_id`")?;
    let dir = state_dir();
    let mut store: RadioStationStore = read_json_or_default(&dir, STATIONS_FILE)?;
    let before = store.stations.len();
    store.stations.retain(|s| s.id != id);
    if store.stations.len() == before {
        return Err(format!("radio_recorder: station {id:?} not found"));
    }
    write_json_atomic(&dir, STATIONS_FILE, &store)?;
    Ok(json!({
        "action": "station_remove",
        "removed_id": id,
        "stations_count": store.stations.len(),
    }))
}

fn resolve_station_target_in(
    state_root: &Path,
    station_id: Option<&str>,
    url: Option<&str>,
    name: Option<&str>,
) -> R<(String, String, String)> {
    let store: RadioStationStore = read_json_or_default(state_root, STATIONS_FILE)?;
    if let Some(sid) = station_id.map(str::trim).filter(|s| !s.is_empty()) {
        let st = store
            .stations
            .iter()
            .find(|s| s.id == sid || s.name.eq_ignore_ascii_case(sid))
            .ok_or_else(|| format!("radio_recorder: station {sid:?} not found"))?;
        return Ok((st.name.clone(), st.url.clone(), st.genre.clone()));
    }
    let stream_url = url
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("radio_recorder: provide `station_id` or `url`")?;
    let station_name = name
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("Radio Stream")
        .to_owned();
    Ok((station_name, stream_url.to_owned(), String::new()))
}

fn resolve_station_target(
    station_id: Option<&str>,
    url: Option<&str>,
    name: Option<&str>,
) -> R<(String, String, String)> {
    resolve_station_target_in(&state_dir(), station_id, url, name)
}

fn validate_output_format(fmt: &str) -> R<String> {
    let lower = fmt.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return Ok("source".to_owned());
    }
    if !AUDIO_OUTPUT_FORMATS.contains(&lower.as_str()) {
        return Err(format!(
            "Unsupported audio output format {fmt:?}; expected one of {}",
            AUDIO_OUTPUT_FORMATS.join(", ")
        ));
    }
    Ok(lower)
}

fn wishlist_matches(items: &mut [RadioWishlistItem], artist: Option<&str>, title: &str) -> Vec<String> {
    let title_lc = title.to_ascii_lowercase();
    let artist_lc = artist.unwrap_or("").to_ascii_lowercase();
    let combined = format!("{artist_lc} {title_lc}");
    let mut matched = Vec::new();
    for item in items.iter_mut() {
        let mut hit = false;
        if let (Some(wa), Some(wt)) = (&item.artist, &item.title) {
            hit = artist_lc.contains(&wa.to_ascii_lowercase())
                && title_lc.contains(&wt.to_ascii_lowercase());
        } else if let Some(wa) = &item.artist {
            hit = artist_lc.contains(&wa.to_ascii_lowercase())
                || combined.contains(&wa.to_ascii_lowercase());
        } else if let Some(wt) = &item.title {
            hit = title_lc.contains(&wt.to_ascii_lowercase());
        } else if !item.query.trim().is_empty() {
            hit = combined.contains(&item.query.trim().to_ascii_lowercase());
        }
        if hit {
            item.match_count += 1;
            matched.push(item.id.clone());
        }
    }
    matched
}

#[allow(clippy::too_many_arguments)]
fn record_single_station_impl(
    state_root: &Path,
    station_name: &str,
    stream_url: &str,
    station_genre: &str,
    output_dir: &Path,
    output_format: &str,
    duration_seconds: u64,
    max_bytes: Option<usize>,
    policy: &BudgetPolicy,
    split_on_metadata: bool,
    split_on_silence: bool,
    write_tags: bool,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    let capture = capture_radio_stream(
        stream_url,
        Duration::from_secs(duration_seconds.max(1)),
        max_bytes.map(|n| n.max(1024)),
        Duration::from_secs(15),
        cancel,
    )?;
    let resolved_name = capture
        .icy_name
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(station_name)
        .to_owned();
    let resolved_genre = capture
        .icy_genre
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(station_genre)
        .to_owned();
    let src_ext = extension_from_content_type(&capture.content_type, &capture.final_url);
    let station_dir = output_dir.join(sanitize_filename(&resolved_name, "Radio"));
    fs::create_dir_all(&station_dir).map_err(|e| format!("{}: {e}", station_dir.display()))?;

    let mut wishlist: RadioWishlistStore = read_json_or_default(state_root, WISHLIST_FILE)?;
    let mut history: RadioHistoryStore = read_json_or_default(state_root, HISTORY_FILE)?;
    let now_str = format_rfc3339_utc(now_unix_secs());

    let mut written_tracks = Vec::new();
    let mut wishlist_hits = 0usize;

    let segments_to_write: Vec<IcyTrackSegment> = if split_on_metadata {
        capture.segments.clone()
    } else {
        let mut combined = Vec::new();
        try_reserve_capture_bytes(
            &mut combined,
            capture.total_audio_bytes,
            "Radio track assembly",
        )?;
        for seg in &capture.segments {
            try_extend_bytes(&mut combined, &seg.audio_bytes, "Radio track assembly")?;
        }
        let first_title = capture
            .segments
            .iter()
            .find_map(|s| s.stream_title.clone());
        vec![IcyTrackSegment {
            stream_title: first_title.clone(),
            artist: capture.segments.iter().find_map(|s| s.artist.clone()),
            title: first_title,
            audio_bytes: combined,
        }]
    };

    for (idx, seg) in segments_to_write.iter().enumerate() {
        if seg.audio_bytes.is_empty() {
            continue;
        }
        let track_title = seg
            .title
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| format!("{resolved_name} Track {:02}", idx + 1));
        let stem = match seg.artist.as_deref() {
            Some(a) if !a.is_empty() => format!("{:02} - {a} - {track_title}", idx + 1),
            _ => format!("{:02} - {track_title}", idx + 1),
        };
        let (path, fmt_written, bytes_written) = write_captured_audio_file(
            &seg.audio_bytes,
            src_ext,
            &station_dir,
            &stem,
            output_format,
            write_tags,
            &track_title,
            seg.artist.as_deref(),
            Some(&resolved_name),
            (!resolved_genre.is_empty()).then_some(resolved_genre.as_str()),
        )?;

        let matched_ids = wishlist_matches(&mut wishlist.items, seg.artist.as_deref(), &track_title);
        let mut wishlist_copy = None;
        if !matched_ids.is_empty() {
            wishlist_hits += 1;
            let wl_dir = output_dir.join("Wishlist");
            fs::create_dir_all(&wl_dir).map_err(|e| format!("{}: {e}", wl_dir.display()))?;
            let wl_path = unique_output_path(&wl_dir, &sanitize_filename(&stem, "track"), &fmt_written);
            fs::copy(&path, &wl_path).map_err(|e| format!("{}: {e}", wl_path.display()))?;
            wishlist_copy = Some(wl_path.display().to_string());
        }

        // Optional silence/fade splitting on continuous non-metadata segments via audio_track_splitter.
        let mut silence_split_files = Vec::new();
        if split_on_silence && segments_to_write.len() == 1 {
            let split_req = json!({
                "action": "split",
                "input": path.display().to_string(),
                "output_dir": station_dir.join("splits").display().to_string(),
                "output_format": output_format,
                "write_tags": write_tags,
            });
            if let Ok(split_res) = audio_track_splitter::operation(&split_req) {
                if let Some(arr) = split_res["tracks"].as_array() {
                    for t in arr {
                        if let Some(tp) = t["path"].as_str() {
                            silence_split_files.push(tp.to_owned());
                        }
                    }
                }
            }
        }

        history.entries.push(RadioHistoryEntry {
            recorded_utc: now_str.clone(),
            station_name: resolved_name.clone(),
            stream_url: capture.final_url.clone(),
            title: track_title.clone(),
            artist: seg.artist.clone(),
            path: path.display().to_string(),
            format: fmt_written.clone(),
            bytes: bytes_written,
            wishlist_matched: !matched_ids.is_empty(),
        });

        written_tracks.push(json!({
            "index": idx + 1,
            "stream_title": seg.stream_title,
            "artist": seg.artist,
            "title": track_title,
            "path": path.display().to_string(),
            "format": fmt_written,
            "bytes": bytes_written,
            "wishlist_matched": !matched_ids.is_empty(),
            "wishlist_ids": matched_ids,
            "wishlist_copy": wishlist_copy,
            "silence_split_files": silence_split_files,
        }));
    }

    if history.entries.len() > 2000 {
        let drop_n = history.entries.len() - 2000;
        history.entries.drain(0..drop_n);
    }
    write_json_atomic(state_root, WISHLIST_FILE, &wishlist)?;
    write_json_atomic(state_root, HISTORY_FILE, &history)?;

    Ok(json!({
        "action": "record_station",
        "station_name": resolved_name,
        "stream_url": capture.final_url,
        "content_type": capture.content_type,
        "icy_genre": resolved_genre,
        "icy_bitrate_kbps": capture.icy_bitrate_kbps,
        "icy_metaint": capture.icy_metaint,
        "total_audio_bytes": capture.total_audio_bytes,
        "tracks_written": written_tracks.len(),
        "wishlist_matches": wishlist_hits,
        "output_dir": station_dir.display().to_string(),
        "resource_mode": policy.mode.key(),
        "effective_max_bytes": max_bytes,
        "software_io_caps_lifted": policy.mode.is_yolo(),
        "tracks": written_tracks,
    }))
}

fn radio_record_station(req: &RadioRequest) -> R<Value> {
    let policy = resolve_resource_policy(req.resource_mode.as_deref())?;
    let (station_name, stream_url, station_genre) = resolve_station_target(
        req.station_id.as_deref().or(req.id.as_deref()),
        req.url.as_deref(),
        req.name.as_deref(),
    )?;
    let out_dir = match req.output_dir.as_deref() {
        Some(raw) if !raw.trim().is_empty() => validate_safe_dir(raw)?,
        _ => default_radio_output_dir(),
    };
    let out_fmt = validate_output_format(req.output_format.as_deref().unwrap_or("source"))?;
    let duration = req.duration_seconds.unwrap_or(10).clamp(1, 86_400);
    let max_bytes = resolve_radio_byte_cap(
        req.max_bytes,
        &policy,
        STANDARD_RADIO_DEFAULT_BYTES,
        STANDARD_RADIO_MAX_BYTES,
    );
    let split_meta = req.split_on_metadata.unwrap_or(true);
    let split_silence = req.split_on_silence.unwrap_or(false);
    let write_tags = req.write_tags.unwrap_or(true);

    record_single_station_impl(
        &state_dir(),
        &station_name,
        &stream_url,
        &station_genre,
        &out_dir,
        &out_fmt,
        duration,
        max_bytes,
        &policy,
        split_meta,
        split_silence,
        write_tags,
        None,
    )
}

fn radio_record_multi(req: &RadioRequest) -> R<Value> {
    let policy = resolve_resource_policy(req.resource_mode.as_deref())?;
    let ids = req
        .station_ids
        .as_ref()
        .filter(|v| !v.is_empty())
        .ok_or("radio_recorder: record_multi requires non-empty `station_ids`")?;
    let out_dir = match req.output_dir.as_deref() {
        Some(raw) if !raw.trim().is_empty() => validate_safe_dir(raw)?,
        _ => default_radio_output_dir(),
    };
    let out_fmt = validate_output_format(req.output_format.as_deref().unwrap_or("source"))?;
    let duration = req.duration_seconds.unwrap_or(10).clamp(1, 86_400);
    let max_bytes = resolve_radio_byte_cap(
        req.max_bytes,
        &policy,
        STANDARD_MULTI_RADIO_DEFAULT_BYTES,
        STANDARD_MULTI_RADIO_MAX_BYTES,
    );
    let split_meta = req.split_on_metadata.unwrap_or(true);
    let split_silence = req.split_on_silence.unwrap_or(false);
    let write_tags = req.write_tags.unwrap_or(true);
    let state_root = state_dir();

    let mut targets = Vec::with_capacity(ids.len());
    for sid in ids {
        let (name, url, genre) = resolve_station_target_in(&state_root, Some(sid), None, None)?;
        targets.push((sid.clone(), name, url, genre));
    }

    let max_parallel = resolve_multi_parallelism(req.max_parallel_stations, &policy);

    let mut ordered_results: Vec<Value> = Vec::with_capacity(targets.len());
    let mut succeeded = 0usize;
    let mut failed = 0usize;

    for chunk in targets.chunks(max_parallel) {
        let batch_out: Vec<Value> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunk.len());
            for (sid, name, url, genre) in chunk {
                let out_dir = out_dir.clone();
                let out_fmt = out_fmt.clone();
                let state_root = state_root.clone();
                handles.push(scope.spawn(move || {
                    match record_single_station_impl(
                        &state_root,
                        name,
                        url,
                        genre,
                        &out_dir,
                        &out_fmt,
                        duration,
                        max_bytes,
                        &policy,
                        split_meta,
                        split_silence,
                        write_tags,
                        None,
                    ) {
                        Ok(receipt) => json!({
                            "station_id": sid,
                            "ok": true,
                            "receipt": receipt,
                        }),
                        Err(err) => json!({
                            "station_id": sid,
                            "ok": false,
                            "error": err,
                        }),
                    }
                }));
            }
            handles
                .into_iter()
                .map(|h| {
                    h.join().unwrap_or_else(|_| {
                        json!({"ok": false, "error": "Radio capture worker panicked"})
                    })
                })
                .collect()
        });
        for item in batch_out {
            if item["ok"].as_bool().unwrap_or(false) {
                succeeded += 1;
            } else {
                failed += 1;
            }
            ordered_results.push(item);
        }
    }

    Ok(json!({
        "action": "record_multi",
        "requested": targets.len(),
        "succeeded": succeeded,
        "failed": failed,
        "parallel_limit": max_parallel,
        "resource_mode": policy.mode.key(),
        "effective_max_bytes": max_bytes,
        "software_io_caps_lifted": policy.mode.is_yolo(),
        "results": ordered_results,
    }))
}

fn radio_wishlist_list() -> R<Value> {
    let store: RadioWishlistStore = read_json_or_default(&state_dir(), WISHLIST_FILE)?;
    Ok(json!({
        "action": "wishlist_list",
        "count": store.items.len(),
        "items": store.items,
    }))
}

fn radio_wishlist_add(req: &RadioRequest) -> R<Value> {
    let query = req.query.as_deref().map(str::trim).unwrap_or("");
    let artist = req.artist.as_deref().map(str::trim).filter(|s| !s.is_empty());
    let title = req.title.as_deref().map(str::trim).filter(|s| !s.is_empty());
    if query.is_empty() && artist.is_none() && title.is_none() {
        return Err("radio_recorder: wishlist_add requires `query`, `artist`, or `title`".into());
    }
    let label = if !query.is_empty() {
        query.to_owned()
    } else {
        format!("{} {}", artist.unwrap_or(""), title.unwrap_or(""))
            .trim()
            .to_owned()
    };
    let id = req
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(slug_id)
        .unwrap_or_else(|| slug_id(&label));
    let item = RadioWishlistItem {
        id: id.clone(),
        query: label,
        artist: artist.map(ToOwned::to_owned),
        title: title.map(ToOwned::to_owned),
        created_utc: format_rfc3339_utc(now_unix_secs()),
        match_count: 0,
    };
    let dir = state_dir();
    let mut store: RadioWishlistStore = read_json_or_default(&dir, WISHLIST_FILE)?;
    if let Some(existing) = store.items.iter_mut().find(|i| i.id == id) {
        *existing = item.clone();
    } else {
        store.items.push(item.clone());
    }
    write_json_atomic(&dir, WISHLIST_FILE, &store)?;
    Ok(json!({
        "action": "wishlist_add",
        "item": item,
        "count": store.items.len(),
    }))
}

fn radio_wishlist_remove(req: &RadioRequest) -> R<Value> {
    let id = req
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("radio_recorder: wishlist_remove requires `id`")?;
    let dir = state_dir();
    let mut store: RadioWishlistStore = read_json_or_default(&dir, WISHLIST_FILE)?;
    let before = store.items.len();
    store.items.retain(|i| i.id != id);
    if store.items.len() == before {
        return Err(format!("radio_recorder: wishlist item {id:?} not found"));
    }
    write_json_atomic(&dir, WISHLIST_FILE, &store)?;
    Ok(json!({
        "action": "wishlist_remove",
        "removed_id": id,
        "count": store.items.len(),
    }))
}

fn radio_schedule_list() -> R<Value> {
    let store: RadioScheduleStore = read_json_or_default(&state_dir(), SCHEDULES_FILE)?;
    Ok(json!({
        "action": "schedule_list",
        "count": store.schedules.len(),
        "schedules": store.schedules,
    }))
}

fn radio_schedule_add(req: &RadioRequest) -> R<Value> {
    let name = req
        .name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("radio_recorder: schedule_add requires non-empty `name`")?;
    let start_raw = req
        .start_utc
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("radio_recorder: schedule_add requires `start_utc` (RFC 3339 UTC)")?;
    let start_unix = parse_rfc3339_utc(start_raw)?;
    let normalized_start = format_rfc3339_utc(start_unix);

    // Verify target station or stream URL exists and is valid.
    let (_sname, _surl, _sgenre) = resolve_station_target(
        req.station_id.as_deref(),
        req.url.as_deref(),
        Some(name),
    )?;
    let recurrence = req
        .recurrence
        .as_deref()
        .unwrap_or("once")
        .trim()
        .to_ascii_lowercase();
    if !SCHEDULE_RECURRENCES.contains(&recurrence.as_str()) {
        return Err(format!(
            "radio_recorder: invalid recurrence {recurrence:?}; expected one of {}",
            SCHEDULE_RECURRENCES.join(", ")
        ));
    }
    let mut normalized_days = Vec::new();
    if let Some(days) = &req.days_of_week {
        for d in days {
            let _ = parse_weekday_name(d)?;
            normalized_days.push(d.trim().to_ascii_lowercase());
        }
    }
    let duration_seconds = req.duration_seconds.unwrap_or(1800);
    if duration_seconds == 0 || duration_seconds > 86_400 {
        return Err("radio_recorder: duration_seconds must be between 1 and 86400".into());
    }
    let out_dir = match req.output_dir.as_deref() {
        Some(raw) if !raw.trim().is_empty() => {
            validate_safe_dir(raw)?;
            Some(raw.trim().to_owned())
        }
        _ => None,
    };
    let out_fmt = validate_output_format(req.output_format.as_deref().unwrap_or("source"))?;
    let id = req
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(slug_id)
        .unwrap_or_else(|| slug_id(name));

    let sched = RadioSchedule {
        id: id.clone(),
        name: name.to_owned(),
        station_id: req.station_id.clone(),
        url: req.url.clone(),
        start_utc: normalized_start.clone(),
        next_run_utc: normalized_start,
        duration_seconds,
        recurrence,
        days_of_week: normalized_days,
        output_dir: out_dir,
        output_format: out_fmt,
        split_on_metadata: req.split_on_metadata.unwrap_or(true),
        write_tags: req.write_tags.unwrap_or(true),
        enabled: req.enabled.unwrap_or(true),
        last_run_utc: None,
        last_status: None,
        run_count: 0,
    };

    let dir = state_dir();
    let mut store: RadioScheduleStore = read_json_or_default(&dir, SCHEDULES_FILE)?;
    if let Some(existing) = store.schedules.iter_mut().find(|s| s.id == id) {
        *existing = sched.clone();
    } else {
        store.schedules.push(sched.clone());
    }
    write_json_atomic(&dir, SCHEDULES_FILE, &store)?;
    Ok(json!({
        "action": "schedule_add",
        "schedule": sched,
        "count": store.schedules.len(),
    }))
}

fn radio_schedule_remove(req: &RadioRequest) -> R<Value> {
    let id = req
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("radio_recorder: schedule_remove requires `id`")?;
    let dir = state_dir();
    let mut store: RadioScheduleStore = read_json_or_default(&dir, SCHEDULES_FILE)?;
    let before = store.schedules.len();
    store.schedules.retain(|s| s.id != id);
    if store.schedules.len() == before {
        return Err(format!("radio_recorder: schedule {id:?} not found"));
    }
    write_json_atomic(&dir, SCHEDULES_FILE, &store)?;
    Ok(json!({
        "action": "schedule_remove",
        "removed_id": id,
        "count": store.schedules.len(),
    }))
}

#[derive(Clone, Debug, Serialize, Deserialize)]
struct SchedulerLeaseRecord {
    owner_pid: u32,
    acquired_utc: String,
    expires_unix: i64,
}

struct SchedulerLeaseGuard {
    path: PathBuf,
}

impl Drop for SchedulerLeaseGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

/// Acquire a bounded, expiring cross-process ownership lease for schedule
/// claim/update steps. Returns `Ok(None)` when another live process currently
/// holds an unexpired lease so overlapping workers back off cleanly and retry.
fn try_acquire_scheduler_lease(
    dir: &Path,
    lease_file: &str,
    ttl_secs: i64,
) -> R<Option<SchedulerLeaseGuard>> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(lease_file);
    let now = now_unix_secs();
    let rec = SchedulerLeaseRecord {
        owner_pid: std::process::id(),
        acquired_utc: format_rfc3339_utc(now),
        expires_unix: now.saturating_add(ttl_secs.max(5)),
    };
    let body = serde_json::to_vec(&rec).map_err(|e| e.to_string())?;
    for _attempt in 0..3 {
        match File::options().write(true).create_new(true).open(&path) {
            Ok(mut f) => {
                let _ = f.write_all(&body);
                let _ = f.sync_all();
                return Ok(Some(SchedulerLeaseGuard { path }));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let expired = match fs::read_to_string(&path) {
                    Ok(text) => serde_json::from_str::<SchedulerLeaseRecord>(&text)
                        .map(|existing| existing.expires_unix <= now)
                        .unwrap_or(true),
                    Err(_) => true,
                };
                if expired {
                    let _ = fs::remove_file(&path);
                    continue;
                }
                return Ok(None);
            }
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    Ok(None)
}

fn radio_schedule_run_due_in(
    base_data_dir: &Path,
    now_unix: i64,
    override_duration: Option<u64>,
    requested_max_bytes: Option<usize>,
    policy: &BudgetPolicy,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    let now_str = format_rfc3339_utc(now_unix);
    let max_bytes = resolve_radio_byte_cap(
        requested_max_bytes,
        policy,
        STANDARD_RADIO_DEFAULT_BYTES,
        STANDARD_RADIO_MAX_BYTES,
    );
    let dir = state_dir_for(base_data_dir);

    // Fast path: if no schedules file exists yet, avoid creating any files or
    // lease markers during idle background scans.
    if !dir.join(SCHEDULES_FILE).is_file() {
        return Ok(json!({
            "action": "schedule_run_due",
            "now_utc": now_str,
            "executed_count": 0,
            "succeeded": 0,
            "failed": 0,
            "resource_mode": policy.mode.key(),
            "effective_max_bytes": max_bytes,
            "software_io_caps_lifted": policy.mode.is_yolo(),
            "runs": [],
        }));
    }

    // Phase 1: Atomically claim due schedules under a short bounded lease so
    // concurrent manual runs, background ticks, or parallel processes never
    // double-fire the same schedule.
    let claimed: Vec<RadioSchedule> = {
        let _proc_lock = RADIO_SCHED_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let store_peek: RadioScheduleStore = read_json_or_default(&dir, SCHEDULES_FILE)?;
        let any_due = store_peek.schedules.iter().any(|s| {
            s.enabled && parse_rfc3339_utc(&s.next_run_utc).is_ok_and(|t| t <= now_unix)
        });
        if !any_due {
            return Ok(json!({
                "action": "schedule_run_due",
                "now_utc": now_str,
                "executed_count": 0,
                "succeeded": 0,
                "failed": 0,
                "resource_mode": policy.mode.key(),
                "effective_max_bytes": max_bytes,
                "software_io_caps_lifted": policy.mode.is_yolo(),
                "runs": [],
            }));
        }
        let Some(_lease) =
            try_acquire_scheduler_lease(&dir, RADIO_LEASE_FILE, DEFAULT_LEASE_TTL_SECS)?
        else {
            return Ok(json!({
                "action": "schedule_run_due",
                "now_utc": now_str,
                "executed_count": 0,
                "succeeded": 0,
                "failed": 0,
                "skipped_active_lease": true,
                "resource_mode": policy.mode.key(),
                "effective_max_bytes": max_bytes,
                "software_io_caps_lifted": policy.mode.is_yolo(),
                "runs": [],
            }));
        };
        let mut store: RadioScheduleStore = read_json_or_default(&dir, SCHEDULES_FILE)?;
        let mut due_list = Vec::new();
        for sched in &mut store.schedules {
            if !sched.enabled {
                continue;
            }
            let next_unix = match parse_rfc3339_utc(&sched.next_run_utc) {
                Ok(t) => t,
                Err(_) => continue,
            };
            if next_unix > now_unix {
                continue;
            }
            sched.last_run_utc = Some(now_str.clone());
            sched.last_status = Some("running".to_owned());
            sched.run_count += 1;
            let parsed_days: Vec<u8> = sched
                .days_of_week
                .iter()
                .filter_map(|d| parse_weekday_name(d).ok())
                .collect();
            match advance_schedule_utc(next_unix, now_unix, &sched.recurrence, &parsed_days) {
                Some(next_t) => sched.next_run_utc = format_rfc3339_utc(next_t),
                None => sched.enabled = false,
            }
            due_list.push(sched.clone());
        }
        if !due_list.is_empty() {
            write_json_atomic(&dir, SCHEDULES_FILE, &store)?;
        }
        due_list
    };

    if claimed.is_empty() {
        return Ok(json!({
            "action": "schedule_run_due",
            "now_utc": now_str,
            "executed_count": 0,
            "succeeded": 0,
            "failed": 0,
            "resource_mode": policy.mode.key(),
            "effective_max_bytes": max_bytes,
            "software_io_caps_lifted": policy.mode.is_yolo(),
            "runs": [],
        }));
    }

    // Phase 2: Execute each claimed recording outside the lease so UI/API
    // mutations and long captures never contend on the schedule file.
    let mut executed = Vec::new();
    let mut statuses: Vec<(String, String)> = Vec::with_capacity(claimed.len());
    let mut succeeded = 0usize;
    let mut failed = 0usize;

    for sched in &claimed {
        let target_res = resolve_station_target_in(
            &dir,
            sched.station_id.as_deref(),
            sched.url.as_deref(),
            Some(&sched.name),
        );
        let out_dir = match sched.output_dir.as_deref() {
            Some(raw) => PathBuf::from(raw),
            None => default_radio_output_dir_for(base_data_dir),
        };
        let duration = override_duration
            .unwrap_or(sched.duration_seconds)
            .clamp(1, 86_400);

        let run_res = target_res.and_then(|(sname, surl, sgenre)| {
            record_single_station_impl(
                &dir,
                &sname,
                &surl,
                &sgenre,
                &out_dir,
                if sched.output_format.is_empty() {
                    "source"
                } else {
                    &sched.output_format
                },
                duration,
                max_bytes,
                policy,
                sched.split_on_metadata,
                false,
                sched.write_tags,
                cancel,
            )
        });

        match run_res {
            Ok(receipt) => {
                statuses.push((sched.id.clone(), "completed".to_owned()));
                succeeded += 1;
                executed.push(json!({
                    "schedule_id": sched.id,
                    "name": sched.name,
                    "ok": true,
                    "next_run_utc": sched.next_run_utc,
                    "enabled": sched.enabled,
                    "receipt": receipt,
                }));
            }
            Err(err) => {
                statuses.push((sched.id.clone(), format!("failed: {err}")));
                failed += 1;
                executed.push(json!({
                    "schedule_id": sched.id,
                    "name": sched.name,
                    "ok": false,
                    "error": err,
                    "next_run_utc": sched.next_run_utc,
                    "enabled": sched.enabled,
                }));
            }
        }
    }

    // Phase 3: Re-load the latest schedules file and record final run statuses
    // without clobbering schedules added or removed while recording was active.
    {
        let _proc_lock = RADIO_SCHED_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let _lease = try_acquire_scheduler_lease(&dir, RADIO_LEASE_FILE, DEFAULT_LEASE_TTL_SECS)?;
        let mut store: RadioScheduleStore = read_json_or_default(&dir, SCHEDULES_FILE)?;
        for (sid, status_text) in statuses {
            if let Some(entry) = store.schedules.iter_mut().find(|s| s.id == sid) {
                entry.last_status = Some(status_text);
            }
        }
        write_json_atomic(&dir, SCHEDULES_FILE, &store)?;
    }

    Ok(json!({
        "action": "schedule_run_due",
        "now_utc": now_str,
        "executed_count": executed.len(),
        "succeeded": succeeded,
        "failed": failed,
        "resource_mode": policy.mode.key(),
        "effective_max_bytes": max_bytes,
        "software_io_caps_lifted": policy.mode.is_yolo(),
        "runs": executed,
    }))
}

fn radio_schedule_run_due(req: &RadioRequest) -> R<Value> {
    let policy = resolve_resource_policy(req.resource_mode.as_deref())?;
    let now_unix = match req.now_utc.as_deref() {
        Some(raw) if !raw.trim().is_empty() => parse_rfc3339_utc(raw)?,
        _ => now_unix_secs(),
    };
    radio_schedule_run_due_in(
        &data_home(),
        now_unix,
        req.duration_seconds,
        req.max_bytes,
        &policy,
        None,
    )
}

fn radio_history(req: &RadioRequest) -> R<Value> {
    let store: RadioHistoryStore = read_json_or_default(&state_dir(), HISTORY_FILE)?;
    let limit = req.limit.unwrap_or(100).clamp(1, 2000);
    let entries: Vec<&RadioHistoryEntry> = store.entries.iter().rev().take(limit).collect();
    Ok(json!({
        "action": "history",
        "count": entries.len(),
        "total": store.entries.len(),
        "entries": entries,
    }))
}

// ===========================================================================
// 2. Podcast Subscription & Scheduled Recording Manager (`podcast_manager`)
// ===========================================================================

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PodcastEpisode {
    pub guid: String,
    pub title: String,
    #[serde(default)]
    pub published_raw: String,
    #[serde(default)]
    pub duration: String,
    #[serde(default)]
    pub description: String,
    pub enclosure_url: String,
    #[serde(default)]
    pub enclosure_type: String,
    #[serde(default)]
    pub enclosure_length: u64,
    #[serde(default)]
    pub downloaded_path: Option<String>,
    #[serde(default)]
    pub downloaded_bytes: Option<u64>,
    #[serde(default)]
    pub downloaded_format: Option<String>,
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub downloaded_utc: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PodcastSubscription {
    pub id: String,
    pub feed_url: String,
    pub title: String,
    #[serde(default)]
    pub author: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub language: String,
    #[serde(default)]
    pub image_url: String,
    #[serde(default)]
    pub output_dir: Option<String>,
    #[serde(default)]
    pub output_format: String,
    #[serde(default = "default_poll_minutes")]
    pub poll_interval_minutes: u64,
    #[serde(default = "default_true")]
    pub auto_download: bool,
    #[serde(default = "default_auto_download_limit")]
    pub auto_download_limit: usize,
    #[serde(default = "default_max_retained")]
    pub max_episodes_retained: usize,
    #[serde(default = "default_true")]
    pub schedule_enabled: bool,
    #[serde(default)]
    pub subscribed_utc: String,
    #[serde(default)]
    pub last_refreshed_utc: Option<String>,
    #[serde(default)]
    pub next_refresh_utc: String,
    #[serde(default)]
    pub episodes: Vec<PodcastEpisode>,
}

fn default_poll_minutes() -> u64 {
    60
}

fn default_auto_download_limit() -> usize {
    3
}

fn default_max_retained() -> usize {
    20
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct PodcastStore {
    subscriptions: Vec<PodcastSubscription>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct PodcastRequest {
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    id: Option<String>,
    #[serde(default)]
    subscription_id: Option<String>,
    #[serde(default)]
    feed_url: Option<String>,
    #[serde(default)]
    url: Option<String>,
    #[serde(default)]
    guid: Option<String>,
    #[serde(default)]
    episode_index: Option<usize>,
    #[serde(default)]
    output_dir: Option<String>,
    #[serde(default)]
    output_format: Option<String>,
    #[serde(default)]
    write_tags: Option<bool>,
    #[serde(default)]
    poll_interval_minutes: Option<u64>,
    #[serde(default)]
    auto_download: Option<bool>,
    #[serde(default)]
    auto_download_limit: Option<usize>,
    #[serde(default)]
    max_episodes_retained: Option<usize>,
    #[serde(default)]
    schedule_enabled: Option<bool>,
    #[serde(default)]
    now_utc: Option<String>,
    #[serde(default)]
    downloaded_only: Option<bool>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    resource_mode: Option<String>,
}

// ---------------------------------------------------------------------------
// Pure-Rust RSS 2.0 & Atom XML Feed Parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct ParsedPodcastFeed {
    pub title: String,
    pub author: String,
    pub description: String,
    pub language: String,
    pub image_url: String,
    pub episodes: Vec<PodcastEpisode>,
}

fn decode_xml_entities(raw: &str) -> String {
    let mut s = raw.trim().to_owned();
    if let Some(inner) = s.strip_prefix("<![CDATA[").and_then(|x| x.strip_suffix("]]>")) {
        return inner.trim().to_owned();
    }
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(semi) = bytes[i..].iter().position(|&b| b == b';') {
                let ent = &s[i + 1..i + semi];
                let decoded = match ent {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    _ if ent.starts_with("#x") || ent.starts_with("#X") => {
                        u32::from_str_radix(&ent[2..], 16).ok().and_then(char::from_u32)
                    }
                    _ if ent.starts_with('#') => {
                        ent[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(ch) = decoded {
                    out.push(ch);
                    i += semi + 1;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    s = out;
    s.trim().to_owned()
}

fn xml_attr(tag: &str, name: &str) -> Option<String> {
    let lower = tag.to_ascii_lowercase();
    let pat_dq = format!("{}=", name.to_ascii_lowercase());
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(&pat_dq) {
        let idx = search_from + rel;
        let prev_ok = idx == 0 || tag.as_bytes()[idx - 1].is_ascii_whitespace();
        let val_start = idx + pat_dq.len();
        if prev_ok && val_start < tag.len() {
            let quote = tag.as_bytes()[val_start];
            if quote == b'"' || quote == b'\'' {
                if let Some(end_rel) = tag[val_start + 1..].find(quote as char) {
                    return Some(decode_xml_entities(
                        &tag[val_start + 1..val_start + 1 + end_rel],
                    ));
                }
            }
        }
        search_from = val_start;
    }
    None
}

fn xml_first_tag_text(xml: &str, tag_names: &[&str]) -> Option<String> {
    let lower = xml.to_ascii_lowercase();
    for &tag in tag_names {
        let open_prefix = format!("<{}", tag.to_ascii_lowercase());
        let close_tag = format!("</{}>", tag.to_ascii_lowercase());
        let mut cursor = 0usize;
        while let Some(rel) = lower[cursor..].find(&open_prefix) {
            let start = cursor + rel;
            let after_name = start + open_prefix.len();
            let next_byte = lower.as_bytes().get(after_name).copied();
            if !matches!(next_byte, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n' | b'/')) {
                cursor = after_name;
                continue;
            }
            let Some(gt_rel) = xml[start..].find('>') else {
                break;
            };
            let gt = start + gt_rel;
            if xml.as_bytes()[gt.saturating_sub(1)] == b'/' {
                cursor = gt + 1;
                continue;
            }
            if let Some(close_rel) = lower[gt + 1..].find(&close_tag) {
                let inner = &xml[gt + 1..gt + 1 + close_rel];
                return Some(decode_xml_entities(inner));
            }
            break;
        }
    }
    None
}

fn xml_blocks<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let lower = xml.to_ascii_lowercase();
    let open = format!("<{}", tag.to_ascii_lowercase());
    let close = format!("</{}>", tag.to_ascii_lowercase());
    let mut blocks = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = lower[cursor..].find(&open) {
        let start = cursor + rel;
        let after = start + open.len();
        let next = lower.as_bytes().get(after).copied();
        if !matches!(next, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n')) {
            cursor = after;
            continue;
        }
        let Some(gt_rel) = xml[start..].find('>') else {
            break;
        };
        let body_start = start + gt_rel + 1;
        let Some(close_rel) = lower[body_start..].find(&close) else {
            break;
        };
        let body_end = body_start + close_rel;
        blocks.push(&xml[body_start..body_end]);
        cursor = body_end + close.len();
    }
    blocks
}

fn xml_open_tags<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let lower = xml.to_ascii_lowercase();
    let open = format!("<{}", tag.to_ascii_lowercase());
    let mut tags = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = lower[cursor..].find(&open) {
        let start = cursor + rel;
        let after = start + open.len();
        let next = lower.as_bytes().get(after).copied();
        if !matches!(next, Some(b'>' | b' ' | b'\t' | b'\r' | b'\n' | b'/')) {
            cursor = after;
            continue;
        }
        let Some(gt_rel) = xml[start..].find('>') else {
            break;
        };
        tags.push(&xml[start..=start + gt_rel]);
        cursor = start + gt_rel + 1;
    }
    tags
}

/// Parse an RSS 2.0 or Atom podcast feed XML document into structured metadata and episodes.
pub fn parse_podcast_feed_xml(xml: &str, base_url: &str) -> R<ParsedPodcastFeed> {
    let trimmed = xml.trim();
    if !trimmed.contains('<') {
        return Err("Podcast feed is not valid XML".into());
    }
    let lower = trimmed.to_ascii_lowercase();
    let is_atom = lower.contains("<feed") && !lower.contains("<channel");

    let (header_slice, item_blocks) = if is_atom {
        let entries = xml_blocks(trimmed, "entry");
        let first_entry = lower.find("<entry").unwrap_or(trimmed.len());
        (&trimmed[..first_entry], entries)
    } else {
        let channels = xml_blocks(trimmed, "channel");
        let channel = channels.first().copied().unwrap_or(trimmed);
        let items = xml_blocks(channel, "item");
        let first_item = channel
            .to_ascii_lowercase()
            .find("<item")
            .unwrap_or(channel.len());
        (&channel[..first_item], items)
    };

    let title = xml_first_tag_text(header_slice, &["title"])
        .filter(|s| !s.is_empty())
        .ok_or("Podcast feed missing <title>")?;
    let author = xml_first_tag_text(
        header_slice,
        &["itunes:author", "author", "dc:creator", "managingEditor"],
    )
    .and_then(|raw| {
        if raw.contains("<name>") {
            xml_first_tag_text(&raw, &["name"])
        } else {
            Some(raw)
        }
    })
    .unwrap_or_default();
    let description =
        xml_first_tag_text(header_slice, &["description", "subtitle", "itunes:summary"])
            .unwrap_or_default();
    let language = xml_first_tag_text(header_slice, &["language"]).unwrap_or_default();
    let image_url = xml_open_tags(header_slice, "itunes:image")
        .first()
        .and_then(|t| xml_attr(t, "href"))
        .or_else(|| {
            xml_blocks(header_slice, "image")
                .first()
                .and_then(|b| xml_first_tag_text(b, &["url"]))
        })
        .unwrap_or_default();

    let mut episodes = Vec::new();
    for (idx, block) in item_blocks.iter().enumerate() {
        let ep_title = xml_first_tag_text(block, &["title"])
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| format!("Episode {}", idx + 1));
        let published =
            xml_first_tag_text(block, &["pubdate", "published", "updated"]).unwrap_or_default();
        let duration = xml_first_tag_text(block, &["itunes:duration", "duration"])
            .unwrap_or_default();
        let ep_desc =
            xml_first_tag_text(block, &["description", "summary", "itunes:summary"])
                .unwrap_or_default();

        // Find media enclosure (RSS <enclosure url=.../> or Atom <link rel="enclosure" href=.../>).
        let mut enc_url = None;
        let mut enc_type = String::new();
        let mut enc_len = 0u64;
        for tag in xml_open_tags(block, "enclosure") {
            if let Some(u) = xml_attr(tag, "url") {
                enc_url = Some(u);
                enc_type = xml_attr(tag, "type").unwrap_or_default();
                enc_len = xml_attr(tag, "length")
                    .and_then(|l| l.parse::<u64>().ok())
                    .unwrap_or(0);
                break;
            }
        }
        if enc_url.is_none() {
            for tag in xml_open_tags(block, "link") {
                let rel = xml_attr(tag, "rel").unwrap_or_default();
                if rel.eq_ignore_ascii_case("enclosure") {
                    if let Some(h) = xml_attr(tag, "href") {
                        enc_url = Some(h);
                        enc_type = xml_attr(tag, "type").unwrap_or_default();
                        enc_len = xml_attr(tag, "length")
                            .and_then(|l| l.parse::<u64>().ok())
                            .unwrap_or(0);
                        break;
                    }
                }
            }
        }
        let Some(raw_enc) = enc_url.filter(|u| !u.trim().is_empty()) else {
            continue;
        };
        let resolved_enc = if base_url.starts_with("http://") || base_url.starts_with("https://") {
            crate::stream_ingest::resolve_url(base_url, &raw_enc).unwrap_or(raw_enc)
        } else {
            raw_enc
        };
        let guid = xml_first_tag_text(block, &["guid", "id"])
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| resolved_enc.clone());

        episodes.push(PodcastEpisode {
            guid,
            title: ep_title,
            published_raw: published,
            duration,
            description: ep_desc,
            enclosure_url: resolved_enc,
            enclosure_type: enc_type,
            enclosure_length: enc_len,
            downloaded_path: None,
            downloaded_bytes: None,
            downloaded_format: None,
            sha256: None,
            downloaded_utc: None,
        });
    }

    Ok(ParsedPodcastFeed {
        title,
        author,
        description,
        language,
        image_url,
        episodes,
    })
}

/// Public entry point for `podcast_manager` across CLI, MCP/ACP/A2A, and Operations UI.
pub fn podcast_operation(input: &Value) -> R<Value> {
    let req: PodcastRequest =
        serde_json::from_value(input.clone()).map_err(|e| format!("podcast_manager: {e}"))?;
    let action = req.action.as_deref().unwrap_or("status");
    match action {
        "status" => podcast_status(&req),
        "list_subscriptions" => podcast_list_subscriptions(),
        "subscribe" => podcast_subscribe(&req),
        "unsubscribe" => podcast_unsubscribe(&req),
        "refresh" => podcast_refresh(&req),
        "episodes" => podcast_episodes(&req),
        "download_episode" => podcast_download_episode(&req),
        "schedule_set" => podcast_schedule_set(&req),
        "schedule_run_due" => podcast_schedule_run_due(&req),
        other => Err(format!(
            "podcast_manager: unknown action {other:?}; expected one of {}",
            PODCAST_ACTIONS.join(", ")
        )),
    }
}

fn podcast_status(req: &PodcastRequest) -> R<Value> {
    let policy = resolve_resource_policy(req.resource_mode.as_deref())?;
    let store: PodcastStore = read_json_or_default(&state_dir(), PODCASTS_FILE)?;
    let now = now_unix_secs();
    let total_episodes: usize = store.subscriptions.iter().map(|s| s.episodes.len()).sum();
    let downloaded_episodes: usize = store
        .subscriptions
        .iter()
        .flat_map(|s| s.episodes.iter())
        .filter(|e| e.downloaded_path.is_some())
        .count();
    let due_refreshes = store
        .subscriptions
        .iter()
        .filter(|s| s.schedule_enabled && parse_rfc3339_utc(&s.next_refresh_utc).is_ok_and(|t| t <= now))
        .count();
    let effective_output_dir = req
        .output_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| default_podcast_output_dir().display().to_string());
    let effective_format = req
        .output_format
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("source");
    Ok(json!({
        "action": "status",
        "subscriptions_count": store.subscriptions.len(),
        "total_episodes": total_episodes,
        "downloaded_episodes": downloaded_episodes,
        "due_refreshes": due_refreshes,
        "default_output_dir": effective_output_dir,
        "output_format": effective_format,
        "poll_interval_minutes": req.poll_interval_minutes.unwrap_or(60),
        "auto_download": req.auto_download.unwrap_or(true),
        "max_episodes_retained": req.max_episodes_retained.unwrap_or(20),
        "resource_mode": policy.mode.key(),
        "software_io_caps_lifted": policy.mode.is_yolo(),
        "scheduler": scheduler_status(),
        "supported_formats": AUDIO_OUTPUT_FORMATS,
    }))
}

fn podcast_list_subscriptions() -> R<Value> {
    let store: PodcastStore = read_json_or_default(&state_dir(), PODCASTS_FILE)?;
    let summaries: Vec<Value> = store
        .subscriptions
        .iter()
        .map(|s| {
            let downloaded = s
                .episodes
                .iter()
                .filter(|e| e.downloaded_path.is_some())
                .count();
            json!({
                "id": s.id,
                "title": s.title,
                "author": s.author,
                "feed_url": s.feed_url,
                "language": s.language,
                "output_format": s.output_format,
                "episodes_count": s.episodes.len(),
                "downloaded_count": downloaded,
                "poll_interval_minutes": s.poll_interval_minutes,
                "auto_download": s.auto_download,
                "schedule_enabled": s.schedule_enabled,
                "last_refreshed_utc": s.last_refreshed_utc,
                "next_refresh_utc": s.next_refresh_utc,
            })
        })
        .collect();
    Ok(json!({
        "action": "list_subscriptions",
        "count": summaries.len(),
        "subscriptions": summaries,
    }))
}

fn podcast_subscribe(req: &PodcastRequest) -> R<Value> {
    let feed_url = req
        .feed_url
        .as_deref()
        .or(req.url.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("podcast_manager: subscribe requires `feed_url` (or `url`)")?;
    let (bytes, _) = fetch_resource(feed_url, Duration::from_secs(20), Some(16 * 1024 * 1024))?;
    let xml = String::from_utf8_lossy(&bytes);
    let parsed = parse_podcast_feed_xml(&xml, feed_url)?;
    let id = req
        .id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(slug_id)
        .unwrap_or_else(|| slug_id(&parsed.title));
    let poll_mins = req.poll_interval_minutes.unwrap_or(60).clamp(5, 43_200);
    let out_fmt = validate_output_format(req.output_format.as_deref().unwrap_or("source"))?;
    let out_dir = match req.output_dir.as_deref() {
        Some(raw) if !raw.trim().is_empty() => {
            validate_safe_dir(raw)?;
            Some(raw.trim().to_owned())
        }
        _ => None,
    };
    let now_unix = now_unix_secs();
    let now_str = format_rfc3339_utc(now_unix);
    let next_str = format_rfc3339_utc(now_unix + (poll_mins as i64) * 60);

    let sub = PodcastSubscription {
        id: id.clone(),
        feed_url: feed_url.to_owned(),
        title: parsed.title,
        author: parsed.author,
        description: parsed.description,
        language: parsed.language,
        image_url: parsed.image_url,
        output_dir: out_dir,
        output_format: out_fmt,
        poll_interval_minutes: poll_mins,
        auto_download: req.auto_download.unwrap_or(true),
        auto_download_limit: req.auto_download_limit.unwrap_or(3).clamp(1, 50),
        max_episodes_retained: req.max_episodes_retained.unwrap_or(20).clamp(1, 1000),
        schedule_enabled: req.schedule_enabled.unwrap_or(true),
        subscribed_utc: now_str.clone(),
        last_refreshed_utc: Some(now_str),
        next_refresh_utc: next_str,
        episodes: parsed.episodes,
    };

    let dir = state_dir();
    let mut store: PodcastStore = read_json_or_default(&dir, PODCASTS_FILE)?;
    if let Some(existing) = store.subscriptions.iter_mut().find(|s| s.id == id) {
        // Preserve already-downloaded episode records on re-subscribe.
        let mut prev_by_guid: BTreeMap<String, PodcastEpisode> = existing
            .episodes
            .iter()
            .cloned()
            .map(|e| (e.guid.clone(), e))
            .collect();
        let mut merged = sub.clone();
        for ep in &mut merged.episodes {
            if let Some(prev) = prev_by_guid.remove(&ep.guid) {
                ep.downloaded_path = prev.downloaded_path;
                ep.downloaded_bytes = prev.downloaded_bytes;
                ep.downloaded_format = prev.downloaded_format;
                ep.sha256 = prev.sha256;
                ep.downloaded_utc = prev.downloaded_utc;
            }
        }
        *existing = merged.clone();
        write_json_atomic(&dir, PODCASTS_FILE, &store)?;
        return Ok(json!({
            "action": "subscribe",
            "subscription_id": merged.id,
            "output_format": merged.output_format,
            "title": merged.title,
            "author": merged.author,
            "episodes_count": merged.episodes.len(),
            "episodes": merged.episodes,
        }));
    }

    store.subscriptions.push(sub.clone());
    write_json_atomic(&dir, PODCASTS_FILE, &store)?;
    Ok(json!({
        "action": "subscribe",
        "subscription_id": sub.id,
        "output_format": sub.output_format,
        "title": sub.title,
        "author": sub.author,
        "episodes_count": sub.episodes.len(),
        "episodes": sub.episodes,
    }))
}

fn podcast_unsubscribe(req: &PodcastRequest) -> R<Value> {
    let id = req
        .subscription_id
        .as_deref()
        .or(req.id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("podcast_manager: unsubscribe requires `subscription_id` or `id`")?;
    let dir = state_dir();
    let mut store: PodcastStore = read_json_or_default(&dir, PODCASTS_FILE)?;
    let before = store.subscriptions.len();
    store.subscriptions.retain(|s| s.id != id);
    if store.subscriptions.len() == before {
        return Err(format!("podcast_manager: subscription {id:?} not found"));
    }
    write_json_atomic(&dir, PODCASTS_FILE, &store)?;
    Ok(json!({
        "action": "unsubscribe",
        "removed_id": id,
        "files_preserved": true,
        "subscriptions_count": store.subscriptions.len(),
    }))
}

fn refresh_subscription_in_place(sub: &mut PodcastSubscription, now_unix: i64) -> R<Vec<PodcastEpisode>> {
    let (bytes, _) = fetch_resource(&sub.feed_url, Duration::from_secs(20), Some(16 * 1024 * 1024))?;
    let xml = String::from_utf8_lossy(&bytes);
    let parsed = parse_podcast_feed_xml(&xml, &sub.feed_url)?;
    sub.title = parsed.title;
    if !parsed.author.is_empty() {
        sub.author = parsed.author;
    }
    let known: HashSet<String> = sub.episodes.iter().map(|e| e.guid.clone()).collect();
    let mut added = Vec::new();
    for ep in parsed.episodes {
        if !known.contains(&ep.guid) {
            added.push(ep);
        }
    }
    // Prepend newest discovered episodes so index 0 stays the newest episode.
    if !added.is_empty() {
        let mut combined = added.clone();
        combined.append(&mut sub.episodes);
        sub.episodes = combined;
    }
    sub.last_refreshed_utc = Some(format_rfc3339_utc(now_unix));
    sub.next_refresh_utc = format_rfc3339_utc(now_unix + (sub.poll_interval_minutes as i64) * 60);
    Ok(added)
}

fn podcast_refresh(req: &PodcastRequest) -> R<Value> {
    let target_id = req
        .subscription_id
        .as_deref()
        .or(req.id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let now_unix = match req.now_utc.as_deref() {
        Some(raw) if !raw.trim().is_empty() => parse_rfc3339_utc(raw)?,
        _ => now_unix_secs(),
    };
    let dir = state_dir();
    let mut store: PodcastStore = read_json_or_default(&dir, PODCASTS_FILE)?;
    let mut refreshed = Vec::new();
    let mut total_new = 0usize;
    let mut found_target = target_id.is_none();

    for sub in &mut store.subscriptions {
        if let Some(tid) = target_id {
            if sub.id != tid {
                continue;
            }
            found_target = true;
        }
        let added = refresh_subscription_in_place(sub, now_unix)?;
        total_new += added.len();
        refreshed.push(json!({
            "subscription_id": sub.id,
            "title": sub.title,
            "new_episodes_count": added.len(),
            "total_episodes": sub.episodes.len(),
            "new_episodes": added,
            "next_refresh_utc": sub.next_refresh_utc,
        }));
    }
    if !found_target {
        return Err(format!(
            "podcast_manager: subscription {:?} not found",
            target_id.unwrap_or("")
        ));
    }
    write_json_atomic(&dir, PODCASTS_FILE, &store)?;
    Ok(json!({
        "action": "refresh",
        "refreshed_count": refreshed.len(),
        "new_episodes_total": total_new,
        "subscriptions": refreshed,
    }))
}

fn podcast_episodes(req: &PodcastRequest) -> R<Value> {
    let id = req
        .subscription_id
        .as_deref()
        .or(req.id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("podcast_manager: episodes requires `subscription_id` or `id`")?;
    let store: PodcastStore = read_json_or_default(&state_dir(), PODCASTS_FILE)?;
    let sub = store
        .subscriptions
        .iter()
        .find(|s| s.id == id)
        .ok_or_else(|| format!("podcast_manager: subscription {id:?} not found"))?;
    let downloaded_only = req.downloaded_only.unwrap_or(false);
    let limit = req.limit.unwrap_or(100).clamp(1, 1000);
    let list: Vec<&PodcastEpisode> = sub
        .episodes
        .iter()
        .filter(|e| !downloaded_only || e.downloaded_path.is_some())
        .take(limit)
        .collect();
    Ok(json!({
        "action": "episodes",
        "subscription_id": sub.id,
        "title": sub.title,
        "count": list.len(),
        "total": sub.episodes.len(),
        "episodes": list,
    }))
}

fn download_episode_in_place(
    base_data_dir: &Path,
    sub: &mut PodcastSubscription,
    ep_idx: usize,
    override_dir: Option<&Path>,
    override_fmt: Option<&str>,
    write_tags: bool,
    policy: &BudgetPolicy,
) -> R<Value> {
    let ep = sub
        .episodes
        .get(ep_idx)
        .ok_or_else(|| format!("podcast_manager: episode index {ep_idx} out of range"))?
        .clone();
    let max_enclosure_bytes = resolve_radio_byte_cap(
        None,
        policy,
        STANDARD_PODCAST_MAX_BYTES,
        STANDARD_PODCAST_MAX_BYTES,
    );
    let (bytes, ct) = fetch_resource(&ep.enclosure_url, Duration::from_secs(60), max_enclosure_bytes)?;
    if bytes.is_empty() {
        return Err(format!(
            "podcast_manager: enclosure {} returned zero bytes",
            ep.enclosure_url
        ));
    }
    let src_ext = extension_from_content_type(
        if !ct.is_empty() { &ct } else { &ep.enclosure_type },
        &ep.enclosure_url,
    );
    let base_dir = override_dir
        .map(Path::to_path_buf)
        .or_else(|| sub.output_dir.as_deref().map(PathBuf::from))
        .unwrap_or_else(|| default_podcast_output_dir_for(base_data_dir));
    let pod_dir = base_dir.join(sanitize_filename(&sub.title, "Podcast"));
    let out_fmt = override_fmt
        .filter(|s| !s.is_empty())
        .unwrap_or(if sub.output_format.is_empty() {
            "source"
        } else {
            &sub.output_format
        });
    let (path, fmt_written, written_bytes) = write_captured_audio_file(
        &bytes,
        src_ext,
        &pod_dir,
        &ep.title,
        out_fmt,
        write_tags,
        &ep.title,
        (!sub.author.is_empty()).then_some(sub.author.as_str()),
        Some(&sub.title),
        Some("Podcast"),
    )?;
    let final_bytes = fs::read(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let digest = sha256_hex(&final_bytes);
    let now_str = format_rfc3339_utc(now_unix_secs());

    let slot = &mut sub.episodes[ep_idx];
    slot.downloaded_path = Some(path.display().to_string());
    slot.downloaded_bytes = Some(written_bytes);
    slot.downloaded_format = Some(fmt_written.clone());
    slot.sha256 = Some(digest.clone());
    slot.downloaded_utc = Some(now_str.clone());

    Ok(json!({
        "subscription_id": sub.id,
        "podcast_title": sub.title,
        "guid": slot.guid,
        "episode_title": slot.title,
        "enclosure_url": slot.enclosure_url,
        "path": path.display().to_string(),
        "format": fmt_written,
        "bytes": written_bytes,
        "sha256": digest,
        "downloaded_utc": now_str,
    }))
}

fn podcast_download_episode(req: &PodcastRequest) -> R<Value> {
    let policy = resolve_resource_policy(req.resource_mode.as_deref())?;
    let id = req
        .subscription_id
        .as_deref()
        .or(req.id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("podcast_manager: download_episode requires `subscription_id` or `id`")?;
    let override_dir = match req.output_dir.as_deref() {
        Some(raw) if !raw.trim().is_empty() => Some(validate_safe_dir(raw)?),
        _ => None,
    };
    let override_fmt = match req.output_format.as_deref() {
        Some(raw) if !raw.trim().is_empty() => Some(validate_output_format(raw)?),
        _ => None,
    };
    let write_tags = req.write_tags.unwrap_or(true);

    let base_data = data_home();
    let dir = state_dir_for(&base_data);
    let mut store: PodcastStore = read_json_or_default(&dir, PODCASTS_FILE)?;
    let sub = store
        .subscriptions
        .iter_mut()
        .find(|s| s.id == id)
        .ok_or_else(|| format!("podcast_manager: subscription {id:?} not found"))?;
    let ep_idx = if let Some(guid) = req.guid.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        sub.episodes
            .iter()
            .position(|e| e.guid == guid)
            .ok_or_else(|| format!("podcast_manager: episode guid {guid:?} not found"))?
    } else {
        req.episode_index.unwrap_or(0)
    };
    let mut receipt = download_episode_in_place(
        &base_data,
        sub,
        ep_idx,
        override_dir.as_deref(),
        override_fmt.as_deref(),
        write_tags,
        &policy,
    )?;
    if let Some(obj) = receipt.as_object_mut() {
        obj.insert("action".into(), json!("download_episode"));
    }
    write_json_atomic(&dir, PODCASTS_FILE, &store)?;
    Ok(receipt)
}

fn podcast_schedule_set(req: &PodcastRequest) -> R<Value> {
    let id = req
        .subscription_id
        .as_deref()
        .or(req.id.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or("podcast_manager: schedule_set requires `subscription_id` or `id`")?;
    let dir = state_dir();
    let mut store: PodcastStore = read_json_or_default(&dir, PODCASTS_FILE)?;
    let sub = store
        .subscriptions
        .iter_mut()
        .find(|s| s.id == id)
        .ok_or_else(|| format!("podcast_manager: subscription {id:?} not found"))?;
    if let Some(mins) = req.poll_interval_minutes {
        if !(5..=43_200).contains(&mins) {
            return Err("podcast_manager: poll_interval_minutes must be between 5 and 43200".into());
        }
        sub.poll_interval_minutes = mins;
    }
    if let Some(ad) = req.auto_download {
        sub.auto_download = ad;
    }
    if let Some(lim) = req.auto_download_limit {
        sub.auto_download_limit = lim.clamp(1, 50);
    }
    if let Some(ret) = req.max_episodes_retained {
        sub.max_episodes_retained = ret.clamp(1, 1000);
    }
    if let Some(en) = req.schedule_enabled {
        sub.schedule_enabled = en;
    }
    if let Some(raw_fmt) = req.output_format.as_deref() {
        sub.output_format = validate_output_format(raw_fmt)?;
    }
    if let Some(raw_dir) = req.output_dir.as_deref() {
        if !raw_dir.trim().is_empty() {
            validate_safe_dir(raw_dir)?;
            sub.output_dir = Some(raw_dir.trim().to_owned());
        }
    }
    let now_unix = match req.now_utc.as_deref() {
        Some(raw) if !raw.trim().is_empty() => parse_rfc3339_utc(raw)?,
        _ => now_unix_secs(),
    };
    sub.next_refresh_utc = format_rfc3339_utc(now_unix + (sub.poll_interval_minutes as i64) * 60);
    let summary = json!({
        "action": "schedule_set",
        "subscription_id": sub.id,
        "title": sub.title,
        "poll_interval_minutes": sub.poll_interval_minutes,
        "auto_download": sub.auto_download,
        "auto_download_limit": sub.auto_download_limit,
        "max_episodes_retained": sub.max_episodes_retained,
        "output_format": sub.output_format,
        "schedule_enabled": sub.schedule_enabled,
        "next_refresh_utc": sub.next_refresh_utc,
    });
    write_json_atomic(&dir, PODCASTS_FILE, &store)?;
    Ok(summary)
}

fn podcast_schedule_run_due_in(
    base_data_dir: &Path,
    now_unix: i64,
    write_tags: bool,
    policy: &BudgetPolicy,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    let now_str = format_rfc3339_utc(now_unix);
    let dir = state_dir_for(base_data_dir);

    // Fast path: leave filesystem untouched when no subscriptions exist yet.
    if !dir.join(PODCASTS_FILE).is_file() {
        return Ok(json!({
            "action": "schedule_run_due",
            "now_utc": now_str,
            "executed_count": 0,
            "total_downloaded": 0,
            "runs": [],
        }));
    }

    // Phase 1: Atomically claim due podcast refreshes under a short bounded lease.
    let mut claimed: Vec<PodcastSubscription> = {
        let _proc_lock = PODCAST_SCHED_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let peek: PodcastStore = read_json_or_default(&dir, PODCASTS_FILE)?;
        let any_due = peek.subscriptions.iter().any(|s| {
            s.schedule_enabled && parse_rfc3339_utc(&s.next_refresh_utc).is_ok_and(|t| t <= now_unix)
        });
        if !any_due {
            return Ok(json!({
                "action": "schedule_run_due",
                "now_utc": now_str,
                "executed_count": 0,
                "total_downloaded": 0,
                "runs": [],
            }));
        }
        let Some(_lease) =
            try_acquire_scheduler_lease(&dir, PODCAST_LEASE_FILE, DEFAULT_LEASE_TTL_SECS)?
        else {
            return Ok(json!({
                "action": "schedule_run_due",
                "now_utc": now_str,
                "executed_count": 0,
                "total_downloaded": 0,
                "skipped_active_lease": true,
                "runs": [],
            }));
        };
        let mut store: PodcastStore = read_json_or_default(&dir, PODCASTS_FILE)?;
        let mut due_subs = Vec::new();
        for sub in &mut store.subscriptions {
            if !sub.schedule_enabled {
                continue;
            }
            let next_unix = match parse_rfc3339_utc(&sub.next_refresh_utc) {
                Ok(t) => t,
                Err(_) => continue,
            };
            if next_unix > now_unix {
                continue;
            }
            sub.next_refresh_utc =
                format_rfc3339_utc(now_unix + (sub.poll_interval_minutes as i64) * 60);
            due_subs.push(sub.clone());
        }
        if !due_subs.is_empty() {
            write_json_atomic(&dir, PODCASTS_FILE, &store)?;
        }
        due_subs
    };

    if claimed.is_empty() {
        return Ok(json!({
            "action": "schedule_run_due",
            "now_utc": now_str,
            "executed_count": 0,
            "total_downloaded": 0,
            "runs": [],
        }));
    }

    // Phase 2: Refresh feeds & download new episodes outside the lease.
    let mut runs = Vec::new();
    let mut total_downloaded = 0usize;
    let mut updated_subs: Vec<PodcastSubscription> = Vec::new();

    for sub in &mut claimed {
        if is_cancelled(cancel) {
            break;
        }
        let refresh_res = refresh_subscription_in_place(sub, now_unix);
        match refresh_res {
            Ok(added) => {
                let mut downloaded = Vec::new();
                if sub.auto_download {
                    let indices: Vec<usize> = sub
                        .episodes
                        .iter()
                        .enumerate()
                        .filter(|(_, e)| e.downloaded_path.is_none())
                        .take(sub.auto_download_limit)
                        .map(|(i, _)| i)
                        .collect();
                    for idx in indices {
                        if is_cancelled(cancel) {
                            break;
                        }
                        match download_episode_in_place(
                            base_data_dir,
                            sub,
                            idx,
                            None,
                            None,
                            write_tags,
                            policy,
                        ) {
                            Ok(rec) => {
                                total_downloaded += 1;
                                downloaded.push(rec);
                            }
                            Err(err) => downloaded.push(json!({"ok": false, "error": err})),
                        }
                    }
                }
                runs.push(json!({
                    "subscription_id": sub.id,
                    "title": sub.title,
                    "ok": true,
                    "new_episodes_discovered": added.len(),
                    "episodes_downloaded": downloaded.len(),
                    "downloads": downloaded,
                    "next_refresh_utc": sub.next_refresh_utc,
                }));
                updated_subs.push(sub.clone());
            }
            Err(err) => {
                runs.push(json!({
                    "subscription_id": sub.id,
                    "title": sub.title,
                    "ok": false,
                    "error": err,
                }));
            }
        }
    }

    // Phase 3: Merge refreshed episode metadata/downloads back into latest store.
    if !updated_subs.is_empty() {
        let _proc_lock = PODCAST_SCHED_MUTEX.lock().unwrap_or_else(|e| e.into_inner());
        let _lease = try_acquire_scheduler_lease(&dir, PODCAST_LEASE_FILE, DEFAULT_LEASE_TTL_SECS)?;
        let mut store: PodcastStore = read_json_or_default(&dir, PODCASTS_FILE)?;
        for updated in updated_subs {
            if let Some(slot) = store.subscriptions.iter_mut().find(|s| s.id == updated.id) {
                slot.title = updated.title;
                slot.author = updated.author;
                slot.last_refreshed_utc = updated.last_refreshed_utc;
                slot.next_refresh_utc = updated.next_refresh_utc;
                slot.episodes = updated.episodes;
            }
        }
        write_json_atomic(&dir, PODCASTS_FILE, &store)?;
    }

    Ok(json!({
        "action": "schedule_run_due",
        "now_utc": now_str,
        "executed_count": runs.len(),
        "total_downloaded": total_downloaded,
        "runs": runs,
    }))
}

fn podcast_schedule_run_due(req: &PodcastRequest) -> R<Value> {
    let policy = resolve_resource_policy(req.resource_mode.as_deref())?;
    let now_unix = match req.now_utc.as_deref() {
        Some(raw) if !raw.trim().is_empty() => parse_rfc3339_utc(raw)?,
        _ => now_unix_secs(),
    };
    let write_tags = req.write_tags.unwrap_or(true);
    podcast_schedule_run_due_in(&data_home(), now_unix, write_tags, &policy, None)
}

// ===========================================================================
// 3. App-Owned Unattended Schedule Worker & Truthful Telemetry (F-04 / R21)
// ===========================================================================

#[derive(Clone, Debug, Default)]
struct SchedulerRuntimeState {
    active_workers: usize,
    owner: String,
    poll_interval_ms: u64,
    startup_scan_completed: bool,
    ticks: u64,
    last_tick_utc: Option<String>,
    radio_runs_executed: u64,
    podcast_runs_executed: u64,
    last_error: Option<String>,
}

fn scheduler_state_cell() -> &'static Mutex<SchedulerRuntimeState> {
    static STATE: OnceLock<Mutex<SchedulerRuntimeState>> = OnceLock::new();
    STATE.get_or_init(|| Mutex::new(SchedulerRuntimeState::default()))
}

/// Truthful snapshot of the in-process app-owned unattended schedule worker.
/// Reports `active: true` ONLY while a real [`ScheduleWorker`] thread is alive.
pub fn scheduler_status() -> Value {
    let st = scheduler_state_cell()
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let active = st.active_workers > 0;
    json!({
        "active": active,
        "owner": if active { st.owner.as_str() } else { "none" },
        "poll_interval_ms": if active { st.poll_interval_ms } else { 0 },
        "startup_scan_completed": st.startup_scan_completed,
        "ticks": st.ticks,
        "last_tick_utc": st.last_tick_utc,
        "radio_runs_executed": st.radio_runs_executed,
        "podcast_runs_executed": st.podcast_runs_executed,
        "last_error": st.last_error,
    })
}

/// Execute one bounded unattended scan of due radio & podcast schedules for
/// `base_data_dir`, isolating errors per domain so one failed schedule never
/// stalls the other domain or kills the worker.
pub fn run_due_schedules_in_dir(
    base_data_dir: &Path,
    cancel: Option<&AtomicBool>,
) -> Value {
    let now_unix = now_unix_secs();
    let policy = memory_budget::shared_policy();

    let radio_res = radio_schedule_run_due_in(base_data_dir, now_unix, None, None, &policy, cancel);
    let podcast_res = podcast_schedule_run_due_in(base_data_dir, now_unix, true, &policy, cancel);

    let radio_count = radio_res
        .as_ref()
        .ok()
        .and_then(|v| v["executed_count"].as_u64())
        .unwrap_or(0);
    let podcast_count = podcast_res
        .as_ref()
        .ok()
        .and_then(|v| v["executed_count"].as_u64())
        .unwrap_or(0);

    let mut errors = Vec::new();
    if let Err(ref e) = radio_res {
        errors.push(format!("radio: {e}"));
    }
    if let Err(ref e) = podcast_res {
        errors.push(format!("podcast: {e}"));
    }

    json!({
        "now_utc": format_rfc3339_utc(now_unix),
        "radio_executed": radio_count,
        "podcast_executed": podcast_count,
        "radio": radio_res.unwrap_or_else(|e| json!({"ok": false, "error": e})),
        "podcast": podcast_res.unwrap_or_else(|e| json!({"ok": false, "error": e})),
        "error": if errors.is_empty() { Value::Null } else { json!(errors.join("; ")) },
    })
}

/// Execute one unattended due-schedule scan against the active `data_home()`.
pub fn run_due_schedules_once(cancel: Option<&AtomicBool>) -> Value {
    run_due_schedules_in_dir(&data_home(), cancel)
}

/// Default polling cadence for the app-owned unattended schedule worker
/// (5 seconds, optionally tuned via `DISC_LIBRARY_SCHEDULE_POLL_MS` within
/// 100 ms ..= 300 s).
pub fn default_schedule_poll_interval() -> Duration {
    let ms = std::env::var("DISC_LIBRARY_SCHEDULE_POLL_MS")
        .ok()
        .and_then(|raw| raw.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_SCHEDULE_POLL_MS)
        .clamp(100, 300_000);
    Duration::from_millis(ms)
}

/// App-owned background schedule worker running unattended startup scans and
/// periodic timer ticks for due radio recordings and scheduled podcast polls.
///
/// Stopping or dropping the worker cancels any in-flight background capture
/// promptly, wakes the timer condvar immediately, and joins the worker thread.
pub struct ScheduleWorker {
    stop_flag: Arc<AtomicBool>,
    wake: Arc<(Mutex<bool>, Condvar)>,
    handle: Option<JoinHandle<()>>,
}

impl ScheduleWorker {
    /// Start an unattended schedule worker bound to the current `data_home()`.
    pub fn start(owner: &str, poll_interval: Duration) -> Self {
        Self::start_in_dir(owner, poll_interval, data_home())
    }

    /// Start an unattended schedule worker bound to an explicit `base_data_dir`.
    pub fn start_in_dir(owner: &str, poll_interval: Duration, base_data_dir: PathBuf) -> Self {
        let interval = poll_interval.clamp(Duration::from_millis(50), Duration::from_secs(300));
        let stop_flag = Arc::new(AtomicBool::new(false));
        let wake = Arc::new((Mutex::new(false), Condvar::new()));
        let owner_name = owner.to_owned();

        {
            let mut st = scheduler_state_cell()
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            st.active_workers = st.active_workers.saturating_add(1);
            st.owner = owner_name.clone();
            st.poll_interval_ms = interval.as_millis() as u64;
            st.startup_scan_completed = false;
        }

        let stop_bg = Arc::clone(&stop_flag);
        let wake_bg = Arc::clone(&wake);
        let handle = thread::Builder::new()
            .name(format!("disc-schedule-worker-{owner_name}"))
            .spawn(move || {
                let mut first_tick = true;
                while !stop_bg.load(Ordering::Acquire) {
                    let report = run_due_schedules_in_dir(&base_data_dir, Some(&stop_bg));
                    let radio_n = report["radio_executed"].as_u64().unwrap_or(0);
                    let podcast_n = report["podcast_executed"].as_u64().unwrap_or(0);
                    let err_text = report["error"].as_str().map(ToOwned::to_owned);
                    let tick_ts = report["now_utc"]
                        .as_str()
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| format_rfc3339_utc(now_unix_secs()));
                    {
                        let mut st = scheduler_state_cell()
                            .lock()
                            .unwrap_or_else(|e| e.into_inner());
                        st.ticks = st.ticks.saturating_add(1);
                        st.last_tick_utc = Some(tick_ts);
                        st.radio_runs_executed = st.radio_runs_executed.saturating_add(radio_n);
                        st.podcast_runs_executed = st.podcast_runs_executed.saturating_add(podcast_n);
                        if first_tick {
                            st.startup_scan_completed = true;
                            first_tick = false;
                        }
                        st.last_error = err_text;
                    }
                    if stop_bg.load(Ordering::Acquire) {
                        break;
                    }
                    let (lock, cvar) = &*wake_bg;
                    let guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    if *guard {
                        break;
                    }
                    let _ = cvar.wait_timeout(guard, interval);
                }
                let mut st = scheduler_state_cell()
                    .lock()
                    .unwrap_or_else(|e| e.into_inner());
                st.active_workers = st.active_workers.saturating_sub(1);
                if st.active_workers == 0 {
                    st.owner.clear();
                    st.poll_interval_ms = 0;
                }
            })
            .ok();

        Self {
            stop_flag,
            wake,
            handle,
        }
    }

    /// Stop the worker cleanly and wait for its thread to finish.
    pub fn stop(mut self) {
        self.shutdown_inner();
    }

    fn shutdown_inner(&mut self) {
        self.stop_flag.store(true, Ordering::Release);
        {
            let (lock, cvar) = &*self.wake;
            let mut flag = lock.lock().unwrap_or_else(|e| e.into_inner());
            *flag = true;
            cvar.notify_all();
        }
        if let Some(handle) = self.handle.take() {
            let _ = handle.join();
        }
    }
}

impl Drop for ScheduleWorker {
    fn drop(&mut self) {
        self.shutdown_inner();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3339_calendar_and_schedule_recurrence_math_is_exact() {
        // 2026-12-26 is Saturday (weekday 6).
        let sat = parse_rfc3339_utc("2026-12-26T14:30:00Z").unwrap();
        assert_eq!(format_rfc3339_utc(sat), "2026-12-26T14:30:00Z");
        assert_eq!(weekday_from_days(sat.div_euclid(86_400)), 6);

        // Leap day 2028-02-29 valid, 2026-02-29 rejected.
        let leap = parse_rfc3339_utc("2028-02-29T00:00:00Z").unwrap();
        assert_eq!(format_rfc3339_utc(leap), "2028-02-29T00:00:00Z");
        assert!(parse_rfc3339_utc("2026-02-29T00:00:00Z").is_err());

        // Daily recurrence advances to Sunday 2026-12-27.
        let next_daily = advance_schedule_utc(sat, sat, "daily", &[]).unwrap();
        assert_eq!(format_rfc3339_utc(next_daily), "2026-12-27T14:30:00Z");

        // Weekdays recurrence skips Sunday and lands on Monday 2026-12-28.
        let next_wd = advance_schedule_utc(sat, sat, "weekdays", &[]).unwrap();
        assert_eq!(format_rfc3339_utc(next_wd), "2026-12-28T14:30:00Z");

        // Weekly Wednesday lands on 2026-12-30.
        let next_wed = advance_schedule_utc(sat, sat, "weekly", &[3]).unwrap();
        assert_eq!(format_rfc3339_utc(next_wed), "2026-12-30T14:30:00Z");

        // Once returns None.
        assert_eq!(advance_schedule_utc(sat, sat, "once", &[]), None);
    }

    #[test]
    fn icy_metadata_demuxer_splits_tracks_and_strips_metadata_cleanly() {
        let mut payload = Vec::new();
        let metaint = 16usize;
        // Track 1: 16 audio bytes + metadata header "Artist One - Song Alpha"
        payload.extend_from_slice(&[0xAA; 16]);
        let m1 = b"StreamTitle='Artist One - Song Alpha';\0\0\0\0\0\0\0\0\0\0";
        assert_eq!(m1.len(), 48);
        payload.push((m1.len() / 16) as u8);
        payload.extend_from_slice(m1);
        // More Track 1 audio (same title -> no new split)
        payload.extend_from_slice(&[0xBB; 16]);
        payload.push(0); // zero-length metadata block
        // Track 2 transition: 16 bytes audio + new StreamTitle
        payload.extend_from_slice(&[0xCC; 16]);
        let m2 = b"StreamTitle='Artist Two - Song Beta';\0\0\0\0\0\0\0\0\0\0\0";
        assert_eq!(m2.len(), 48);
        payload.push((m2.len() / 16) as u8);
        payload.extend_from_slice(m2);
        payload.extend_from_slice(&[0xDD; 12]);

        let segs = demux_icy_payload(&payload, Some(metaint));
        assert_eq!(segs.len(), 2);
        assert_eq!(segs[0].artist.as_deref(), Some("Artist One"));
        assert_eq!(segs[0].title.as_deref(), Some("Song Alpha"));
        assert_eq!(segs[0].audio_bytes.len(), 48); // 16 + 16 + 16 before m2
        assert_eq!(segs[1].artist.as_deref(), Some("Artist Two"));
        assert_eq!(segs[1].title.as_deref(), Some("Song Beta"));
        assert_eq!(segs[1].audio_bytes.len(), 12);
    }

    #[test]
    fn rss_and_atom_podcast_parsers_extract_metadata_and_enclosures() {
        let rss = r#"<?xml version="1.0" encoding="UTF-8"?>
<rss version="2.0" xmlns:itunes="http://www.itunes.com/dtds/podcast-1.0.dtd">
  <channel>
    <title>Audio Engineering Weekly</title>
    <itunes:author>Studio Desk</itunes:author>
    <language>en-us</language>
    <description><![CDATA[Deep dives into lossless audio &amp; broadcast capture.]]></description>
    <item>
      <guid>ep-002</guid>
      <title>Episode 2: Mastering &amp; Loudness</title>
      <pubDate>Sat, 26 Dec 2026 10:00:00 GMT</pubDate>
      <itunes:duration>42:15</itunes:duration>
      <enclosure url="/media/ep2.wav" length="12345" type="audio/wav"/>
    </item>
    <item>
      <guid>ep-001</guid>
      <title>Episode 1: Broadcast Chains</title>
      <enclosure url="https://example.invalid/ep1.flac" length="54321" type="audio/flac"/>
    </item>
  </channel>
</rss>"#;
        let feed = parse_podcast_feed_xml(rss, "http://127.0.0.1:8080/feeds/show.xml").unwrap();
        assert_eq!(feed.title, "Audio Engineering Weekly");
        assert_eq!(feed.author, "Studio Desk");
        assert_eq!(feed.episodes.len(), 2);
        assert_eq!(feed.episodes[0].guid, "ep-002");
        assert_eq!(feed.episodes[0].title, "Episode 2: Mastering & Loudness");
        assert_eq!(feed.episodes[0].enclosure_url, "http://127.0.0.1:8080/media/ep2.wav");
        assert_eq!(feed.episodes[1].enclosure_url, "https://example.invalid/ep1.flac");

        let atom = r#"<?xml version="1.0" encoding="utf-8"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <title>Signal Lab Podcast</title>
  <author><name>Signal Lab</name></author>
  <entry>
    <id>urn:episode:1</id>
    <title>Atom Episode 1</title>
    <published>2026-12-26T08:00:00Z</published>
    <link rel="enclosure" type="audio/wav" length="4096" href="ep1.wav"/>
  </entry>
</feed>"#;
        let afeed = parse_podcast_feed_xml(atom, "http://127.0.0.1:9000/atom/feed.xml").unwrap();
        assert_eq!(afeed.title, "Signal Lab Podcast");
        assert_eq!(afeed.author, "Signal Lab");
        assert_eq!(afeed.episodes.len(), 1);
        assert_eq!(
            afeed.episodes[0].enclosure_url,
            "http://127.0.0.1:9000/atom/ep1.wav"
        );
    }

    struct MockTimedStream {
        response_headers: Vec<u8>,
        hdr_sent: bool,
        chunk: Vec<u8>,
        chunks_remaining: Option<usize>,
        chunk_delay: Duration,
        hold_open_after_eof: bool,
        timeout: Mutex<Option<Duration>>,
        shutdown_called: bool,
    }

    impl Read for MockTimedStream {
        fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
            if !self.hdr_sent {
                self.hdr_sent = true;
                let n = self.response_headers.len().min(buf.len());
                buf[..n].copy_from_slice(&self.response_headers[..n]);
                return Ok(n);
            }
            if let Some(rem) = self.chunks_remaining {
                if rem == 0 {
                    if self.hold_open_after_eof {
                        let wait = self
                            .timeout
                            .lock()
                            .unwrap()
                            .unwrap_or(Duration::from_millis(50));
                        thread::sleep(wait);
                        return Err(std::io::Error::new(
                            std::io::ErrorKind::TimedOut,
                            "simulated keep-alive idle",
                        ));
                    }
                    return Ok(0);
                }
                self.chunks_remaining = Some(rem - 1);
            }
            if !self.chunk_delay.is_zero() {
                thread::sleep(self.chunk_delay);
            }
            let n = self.chunk.len().min(buf.len());
            buf[..n].copy_from_slice(&self.chunk[..n]);
            Ok(n)
        }
    }

    impl Write for MockTimedStream {
        fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
            Ok(buf.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }

    impl RadioStreamTransport for MockTimedStream {
        fn set_stream_read_timeout(&self, timeout: Option<Duration>) -> std::io::Result<()> {
            *self.timeout.lock().unwrap() = timeout;
            Ok(())
        }
        fn shutdown_stream(&mut self) {
            self.shutdown_called = true;
        }
    }

    #[test]
    fn https_stream_capture_honors_max_duration_separately_from_timeout_and_preserves_short_captures() {
        let parsed = ParsedUrl::parse("https://radio.example/live.wav").unwrap();

        // 1. Live infinite HTTPS stream with 15s connect/idle timeout and 350ms max_duration
        //    must stop promptly near 350ms (NOT block for 15s!).
        let mut live = MockTimedStream {
            response_headers: b"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nicy-name: TLS Live FM\r\n\r\n".to_vec(),
            hdr_sent: false,
            chunk: vec![0x55; 512],
            chunks_remaining: None,
            chunk_delay: Duration::from_millis(25),
            hold_open_after_eof: false,
            timeout: Mutex::new(None),
            shutdown_called: false,
        };
        let t0 = Instant::now();
        let outcome = capture_radio_over_stream(
            &mut live,
            &parsed,
            "https://radio.example/live.wav",
            Duration::from_millis(350),
            None,
            Duration::from_secs(15),
            None,
        )
        .expect("live HTTPS capture must succeed");
        let elapsed = t0.elapsed();
        assert!(live.shutdown_called, "TLS stream must be shut down cleanly");
        assert!(
            elapsed >= Duration::from_millis(300) && elapsed < Duration::from_secs(2),
            "HTTPS max_duration=350ms must stop near 350ms, took {elapsed:?}"
        );
        match outcome {
            CaptureHopOutcome::Captured(cap) => {
                assert_eq!(cap.icy_name.as_deref(), Some("TLS Live FM"));
                assert!(cap.total_audio_bytes >= 512 * 5, "got {} bytes", cap.total_audio_bytes);
            }
            CaptureHopOutcome::Redirect(_) => panic!("unexpected redirect"),
        }

        // 2. Shorter finite HTTPS capture (4 chunks = 2048 bytes, EOF) with 5s max_duration
        //    must finish immediately without truncating any audio bytes.
        let mut short = MockTimedStream {
            response_headers: b"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\n\r\n".to_vec(),
            hdr_sent: false,
            chunk: vec![0x77; 512],
            chunks_remaining: Some(4),
            chunk_delay: Duration::ZERO,
            hold_open_after_eof: false,
            timeout: Mutex::new(None),
            shutdown_called: false,
        };
        let t1 = Instant::now();
        let short_out = capture_radio_over_stream(
            &mut short,
            &parsed,
            "https://radio.example/live.wav",
            Duration::from_secs(5),
            None,
            Duration::from_secs(15),
            None,
        )
        .expect("short HTTPS capture must succeed");
        assert!(t1.elapsed() < Duration::from_secs(1));
        match short_out {
            CaptureHopOutcome::Captured(cap) => {
                assert_eq!(cap.total_audio_bytes, 2048, "short stream must not be truncated");
            }
            CaptureHopOutcome::Redirect(_) => panic!("unexpected redirect"),
        }

        // 3. Finite Content-Length HTTPS response where peer holds connection open
        //    must return immediately upon receiving exact Content-Length bytes.
        let mut cl_stream = MockTimedStream {
            response_headers: b"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\nContent-Length: 1024\r\n\r\n".to_vec(),
            hdr_sent: false,
            chunk: vec![0x33; 512],
            chunks_remaining: Some(2),
            chunk_delay: Duration::ZERO,
            hold_open_after_eof: true,
            timeout: Mutex::new(None),
            shutdown_called: false,
        };
        let t2 = Instant::now();
        let cl_out = capture_radio_over_stream(
            &mut cl_stream,
            &parsed,
            "https://radio.example/live.wav",
            Duration::from_secs(5),
            None,
            Duration::from_secs(15),
            None,
        )
        .expect("Content-Length HTTPS capture must complete cleanly");
        assert!(t2.elapsed() < Duration::from_secs(1));
        match cl_out {
            CaptureHopOutcome::Captured(cap) => assert_eq!(cap.total_audio_bytes, 1024),
            CaptureHopOutcome::Redirect(_) => panic!("unexpected redirect"),
        }

        // 4. Live HTTPS capture whose duration (450ms) exceeds the connect/idle timeout (150ms)
        //    must continue receiving active chunks for the full 450ms without premature timeout.
        let mut long_over_timeout = MockTimedStream {
            response_headers: b"HTTP/1.1 200 OK\r\nContent-Type: audio/wav\r\n\r\n".to_vec(),
            hdr_sent: false,
            chunk: vec![0x99; 256],
            chunks_remaining: None,
            chunk_delay: Duration::from_millis(25),
            hold_open_after_eof: false,
            timeout: Mutex::new(None),
            shutdown_called: false,
        };
        let t3 = Instant::now();
        let long_out = capture_radio_over_stream(
            &mut long_over_timeout,
            &parsed,
            "https://radio.example/live.wav",
            Duration::from_millis(450),
            None,
            Duration::from_millis(150),
            None,
        )
        .expect("active live HTTPS stream must not abort at connect/idle timeout");
        assert!(t3.elapsed() >= Duration::from_millis(400));
        match long_out {
            CaptureHopOutcome::Captured(cap) => {
                assert!(cap.total_audio_bytes >= 256 * 8, "got {} bytes", cap.total_audio_bytes);
            }
            CaptureHopOutcome::Redirect(_) => panic!("unexpected redirect"),
        }
    }

    #[test]
    fn radio_byte_caps_follow_standard_performance_and_yolo_modes_with_truthful_oom_handling() {
        const GIB: u64 = 1 << 30;
        let cap32 = memory_budget::MemoryCapacity::new(32 * GIB, 24 * GIB, 0, 0, false);

        // Standard mode: bounded defaults & 512 MiB / 256 MiB ceilings.
        let std_pol = BudgetPolicy::new(ResourceMode::Standard, cap32);
        assert_eq!(
            resolve_radio_byte_cap(None, &std_pol, STANDARD_RADIO_DEFAULT_BYTES, STANDARD_RADIO_MAX_BYTES),
            Some(STANDARD_RADIO_DEFAULT_BYTES)
        );
        assert_eq!(
            resolve_radio_byte_cap(
                Some(1024 * 1024 * 1024),
                &std_pol,
                STANDARD_RADIO_DEFAULT_BYTES,
                STANDARD_RADIO_MAX_BYTES,
            ),
            Some(STANDARD_RADIO_MAX_BYTES)
        );
        assert_eq!(
            resolve_radio_byte_cap(
                Some(1024 * 1024 * 1024),
                &std_pol,
                STANDARD_MULTI_RADIO_DEFAULT_BYTES,
                STANDARD_MULTI_RADIO_MAX_BYTES,
            ),
            Some(STANDARD_MULTI_RADIO_MAX_BYTES)
        );

        // Performance mode: lifts ceiling above 512 MiB / 256 MiB toward usable system memory.
        let perf_pol = BudgetPolicy::new(ResourceMode::Performance, cap32);
        assert_eq!(
            resolve_radio_byte_cap(
                Some(1024 * 1024 * 1024),
                &perf_pol,
                STANDARD_RADIO_DEFAULT_BYTES,
                STANDARD_RADIO_MAX_BYTES,
            ),
            Some(1024 * 1024 * 1024)
        );

        // YOLO mode: lifts software I/O caps completely (None when omitted; exact request without clamp).
        let yolo_pol = BudgetPolicy::new(ResourceMode::Yolo, cap32);
        assert_eq!(
            resolve_radio_byte_cap(None, &yolo_pol, STANDARD_RADIO_DEFAULT_BYTES, STANDARD_RADIO_MAX_BYTES),
            None
        );
        let two_gib = 2usize * 1024 * 1024 * 1024;
        assert_eq!(
            resolve_radio_byte_cap(
                Some(two_gib),
                &yolo_pol,
                STANDARD_MULTI_RADIO_DEFAULT_BYTES,
                STANDARD_MULTI_RADIO_MAX_BYTES,
            ),
            Some(two_gib)
        );

        // Truthful allocation-failure handling (R16): impossible allocation fails cleanly with Err, no abort.
        let mut buf = Vec::new();
        let oom_err = try_reserve_capture_bytes(&mut buf, usize::MAX / 2, "Radio YOLO buffer")
            .expect_err("impossibly large allocation must return truthful Err");
        assert!(oom_err.contains("memory allocation failed"), "{oom_err}");
    }

    #[test]
    fn unique_output_path_uses_non_sequence_names_on_collision() {
        let dir = std::env::temp_dir().join(format!(
            "disc-radio-unique-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();

        let mut seen = HashSet::new();
        for idx in 0..5 {
            let p = unique_output_path(&dir, "Jazz Track", "wav");
            assert!(seen.insert(p.clone()), "collision path reused: {}", p.display());
            let fname = p.file_name().unwrap().to_string_lossy();
            assert!(!fname.contains("(2)"), "R22 violation in {fname}");
            assert!(!fname.contains("(3)"), "R22 violation in {fname}");
            assert!(!fname.contains("(4)"), "R22 violation in {fname}");
            if idx == 0 {
                assert_eq!(fname, "Jazz Track.wav");
            } else {
                assert!(
                    fname.starts_with("Jazz Track__") && fname.ends_with(".wav"),
                    "expected UTC-stamped non-sequence name, got {fname}"
                );
                let suffix = fname
                    .strip_prefix("Jazz Track__")
                    .unwrap()
                    .strip_suffix(".wav")
                    .unwrap();
                // Same-second disambiguator (after timestamp `YYYY-MM-DD__HH-MM-SSZ__`) must contain no digits.
                if let Some((_, tag)) = suffix.split_once("Z__") {
                    assert!(
                        tag.bytes().all(|b| UNIQUE_TAG_ALPHABET.contains(&b)),
                        "same-second tag must be non-digit alphabetic, got {tag:?}"
                    );
                }
            }
            fs::write(&p, b"audio").unwrap();
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn unattended_schedule_worker_runs_startup_scan_timer_and_enforces_expiring_leases() {
        let base_dir = std::env::temp_dir().join(format!(
            "disc-radio-sched-worker-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = fs::remove_dir_all(&base_dir);
        let sdir = state_dir_for(&base_dir);
        fs::create_dir_all(&sdir).unwrap();

        // 1. Verify bounded expiring lease blocks overlapping active lease and reclaims expired lease.
        {
            let lease1 = try_acquire_scheduler_lease(&sdir, RADIO_LEASE_FILE, 60)
                .unwrap()
                .expect("initial lease must succeed");
            assert!(
                try_acquire_scheduler_lease(&sdir, RADIO_LEASE_FILE, 60)
                    .unwrap()
                    .is_none(),
                "active unexpired lease must block overlapping owner"
            );
            drop(lease1);
        }
        // Write an already-expired stale lease and verify automatic reclamation.
        let expired = SchedulerLeaseRecord {
            owner_pid: 999_999,
            acquired_utc: "2020-01-01T00:00:00Z".to_owned(),
            expires_unix: 1_577_836_800,
        };
        fs::write(
            sdir.join(RADIO_LEASE_FILE),
            serde_json::to_vec(&expired).unwrap(),
        )
        .unwrap();
        {
            let reclaimed = try_acquire_scheduler_lease(&sdir, RADIO_LEASE_FILE, 60)
                .unwrap()
                .expect("expired stale lease must be reclaimed cleanly");
            drop(reclaimed);
        }

        // 2. Start a lightweight loopback HTTP radio stream and persist a due schedule.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv_stop = Arc::new(AtomicBool::new(false));
        let srv_stop_c = Arc::clone(&srv_stop);
        let srv_handle = thread::spawn(move || {
            let audio_bytes = vec![0x42u8; 4096];
            while !srv_stop_c.load(Ordering::Relaxed) {
                match listener.accept() {
                    Ok((mut sock, _)) => {
                        let mut req = [0u8; 512];
                        let _ = sock.read(&mut req);
                        let hdr = format!(
                            "HTTP/1.1 200 OK\r\nContent-Type: audio/mpeg\r\nContent-Length: {}\r\nicy-name: Auto Test FM\r\nConnection: close\r\n\r\n",
                            audio_bytes.len()
                        );
                        let _ = sock.write_all(hdr.as_bytes());
                        let _ = sock.write_all(&audio_bytes);
                    }
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(5));
                    }
                    Err(_) => break,
                }
            }
        });

        let out_dir = base_dir.join("auto_out");
        let past_ts = format_rfc3339_utc(now_unix_secs() - 30);
        let sched_store = RadioScheduleStore {
            schedules: vec![RadioSchedule {
                id: "auto-startup".to_owned(),
                name: "Auto Startup Recording".to_owned(),
                station_id: None,
                url: Some(format!("http://127.0.0.1:{port}/stream")),
                start_utc: past_ts.clone(),
                next_run_utc: past_ts,
                duration_seconds: 1,
                recurrence: "once".to_owned(),
                days_of_week: Vec::new(),
                output_dir: Some(out_dir.display().to_string()),
                output_format: "source".to_owned(),
                split_on_metadata: false,
                write_tags: false,
                enabled: true,
                last_run_utc: None,
                last_status: None,
                run_count: 0,
            }],
        };
        write_json_atomic(&sdir, SCHEDULES_FILE, &sched_store).unwrap();

        let worker = ScheduleWorker::start_in_dir(
            "unit_test",
            Duration::from_millis(80),
            base_dir.clone(),
        );

        // Wait for startup scan to execute the due schedule automatically.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            let store: RadioScheduleStore = read_json_or_default(&sdir, SCHEDULES_FILE).unwrap();
            if store.schedules[0].last_status.as_deref() == Some("completed") {
                assert_eq!(store.schedules[0].run_count, 1);
                assert!(!store.schedules[0].enabled);
                break;
            }
            assert!(
                Instant::now() < deadline,
                "startup scan did not run due schedule in time: {:?}",
                store.schedules[0]
            );
            thread::sleep(Duration::from_millis(25));
        }

        // Now add a second due schedule AFTER startup scan to prove the periodic timer runs it too.
        {
            let mut store: RadioScheduleStore = read_json_or_default(&sdir, SCHEDULES_FILE).unwrap();
            let now_due = format_rfc3339_utc(now_unix_secs() - 1);
            store.schedules.push(RadioSchedule {
                id: "auto-timer".to_owned(),
                name: "Auto Timer Recording".to_owned(),
                station_id: None,
                url: Some(format!("http://127.0.0.1:{port}/stream")),
                start_utc: now_due.clone(),
                next_run_utc: now_due,
                duration_seconds: 1,
                recurrence: "once".to_owned(),
                days_of_week: Vec::new(),
                output_dir: Some(out_dir.display().to_string()),
                output_format: "source".to_owned(),
                split_on_metadata: false,
                write_tags: false,
                enabled: true,
                last_run_utc: None,
                last_status: None,
                run_count: 0,
            });
            write_json_atomic(&sdir, SCHEDULES_FILE, &store).unwrap();
        }
        let deadline2 = Instant::now() + Duration::from_secs(5);
        loop {
            let store: RadioScheduleStore = read_json_or_default(&sdir, SCHEDULES_FILE).unwrap();
            if store.schedules[1].last_status.as_deref() == Some("completed") {
                assert_eq!(store.schedules[1].run_count, 1);
                break;
            }
            assert!(
                Instant::now() < deadline2,
                "periodic timer did not run newly due schedule in time: {:?}",
                store.schedules[1]
            );
            thread::sleep(Duration::from_millis(25));
        }

        let live_status = scheduler_status();
        assert_eq!(live_status["active"], true);
        assert_eq!(live_status["startup_scan_completed"], true);
        assert!(live_status["ticks"].as_u64().unwrap_or(0) >= 2);

        worker.stop();
        srv_stop.store(true, Ordering::Relaxed);
        let _ = srv_handle.join();
        let _ = fs::remove_dir_all(&base_dir);
    }
}
