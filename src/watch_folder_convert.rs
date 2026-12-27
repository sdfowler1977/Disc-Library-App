//! Automated watch-folder conversion: the watch settings, the durable
//! conversion queue and the settle / duplicate / rename state machine.
//!
//! One or more folders are watched for files that have finished being
//! written. Each finished, supported file is classified — video, audio or
//! disc image — and queued for conversion to the chosen delivery profile.
//! The queue is a checkpointed JSON document that survives restarts: it
//! de-duplicates identical content so a file is converted once, re-points a
//! queued job when its file is renamed, skips partial and hidden files a
//! writer has not released yet, and moves or keeps each original according
//! to the settings.
//!
//! A watched file counts as *finished* when its modification time has stood
//! still for the whole settle window, which is the one-shot expression of
//! "wait for the file to finish writing before starting". Files under a
//! partial suffix (`.part`, `.crdownload`, …) or hidden files are ignored
//! until the writer releases them.
//!
//! The conversion engines themselves — the video transcode, the audio
//! transcode and the DVD/ISO playback — are wired by the binary crate in
//! [`watch_folder_convert_live`], because those engines are bin-only modules.
//! This module is the engine-independent state machine they drive, so the
//! CLI, the `--serve` RPC surface and the operations panel all queue and
//! track the same durable work.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::render_queue;

pub type R<T> = Result<T, String>;

/// Current checkpoint document version.
const CHECKPOINT_VERSION: u32 = 1;
/// Default attempts a job gets before it is recorded as failed.
pub const DEFAULT_MAX_ATTEMPTS: u32 = 3;
/// Default backoff floor, ceiling (milliseconds) and growth multiplier for a
/// retried job. Every value is runtime-configurable through settings, CLI,
/// RPC/MCP and the operations panel.
pub const DEFAULT_BACKOFF_FLOOR_MS: u64 = 250;
pub const DEFAULT_BACKOFF_CEILING_MS: u64 = 30_000;
pub const DEFAULT_BACKOFF_GROWTH: f64 = 2.0;

/// Runtime retry backoff policy for failed watch-folder conversion attempts.
#[derive(Clone, Copy, Debug, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct RetryBackoff {
    /// Initial retry delay floor in milliseconds (zero allows immediate retry).
    pub floor_ms: u64,
    /// Maximum retry delay ceiling in milliseconds.
    pub ceiling_ms: u64,
    /// Exponential growth multiplier per attempt (1.0 for constant backoff).
    pub growth: f64,
}

impl Default for RetryBackoff {
    fn default() -> Self {
        Self {
            floor_ms: DEFAULT_BACKOFF_FLOOR_MS,
            ceiling_ms: DEFAULT_BACKOFF_CEILING_MS,
            growth: DEFAULT_BACKOFF_GROWTH,
        }
    }
}

impl RetryBackoff {
    /// Validate and construct a retry backoff policy.
    pub fn new(floor_ms: u64, ceiling_ms: u64, growth: f64) -> R<Self> {
        if !growth.is_finite() || growth < 1.0 {
            return Err(
                "watch_folder_auto_convert backoff_growth must be a finite number of at least 1.0"
                    .into(),
            );
        }
        if ceiling_ms < floor_ms {
            return Err(format!(
                "watch_folder_auto_convert backoff_ceiling_ms ({ceiling_ms}) must be at least backoff_floor_ms ({floor_ms})"
            ));
        }
        Ok(Self {
            floor_ms,
            ceiling_ms,
            growth,
        })
    }

    /// Compute the retry delay in milliseconds after `attempts` failed runs.
    ///
    /// With the defaults (`floor_ms = 250`, `ceiling_ms = 30_000`,
    /// `growth = 2.0`), attempt 1 waits 500 ms, attempt 2 waits 1000 ms, ...,
    /// up to 30,000 ms.
    pub fn delay_ms(&self, attempts: u32) -> u64 {
        if self.floor_ms == 0 || self.ceiling_ms == 0 {
            return 0;
        }
        let ceiling = self.ceiling_ms.max(self.floor_ms);
        if self.growth <= 1.0 || attempts == 0 {
            return self.floor_ms.min(ceiling);
        }
        if self.growth == 2.0 {
            let factor = 1u64.checked_shl(attempts).unwrap_or(u64::MAX);
            return self.floor_ms.saturating_mul(factor).min(ceiling);
        }
        let scaled = (self.floor_ms as f64) * self.growth.powf(f64::from(attempts));
        if !scaled.is_finite() || scaled >= ceiling as f64 {
            ceiling
        } else {
            (scaled.round() as u64).clamp(self.floor_ms, ceiling)
        }
    }
}
// ---------------------------------------------------------------------------
// Classification
// ---------------------------------------------------------------------------

/// The conversion a watched file needs.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvertKind {
    /// A picture file, converted with the delivery profile to a new MP4.
    Video,
    /// A sound file, converted to the delivery profile's audio codec.
    Audio,
    /// A disc image or a VIDEO_TS folder, played out to a new MP4.
    DiscImage,
}

impl ConvertKind {
    /// The lower-case word a report names this kind with.
    pub fn label(self) -> &'static str {
        match self {
            Self::Video => "video",
            Self::Audio => "audio",
            Self::DiscImage => "disc image",
        }
    }

    /// The output container extension the delivery produces for this kind.
    /// Video and disc images land in MP4; audio lands in the AAC container
    /// every built-in delivery profile encodes to.
    pub fn output_extension(self) -> &'static str {
        match self {
            Self::Video => "mp4",
            Self::Audio => "m4a",
            Self::DiscImage => "mp4",
        }
    }
}

/// Container extensions treated as video.
const VIDEO_EXTS: &[&str] = &[
    "mp4", "m4v", "mov", "mkv", "mts", "m2ts", "ts", "tp", "vob", "evo", "m2v", "m2p", "mpg",
    "mpeg", "mpv", "avi", "wmv", "asf", "flv", "f4v", "webm", "ogv", "ogm", "3gp", "3g2", "mxf",
    "dv", "divx", "rm", "rmvb", "rec", "trp",
];
/// Audio extensions treated as sound-only files.
const AUDIO_EXTS: &[&str] = &[
    "wav", "flac", "m4a", "m4b", "aac", "ac3", "eac3", "mp3", "mp2", "mpa", "ogg", "oga", "opus",
    "wma", "aiff", "aif", "aifc", "aac", "mka", "amr", "awb", "caf", "w64", "caff", "mid", "midi",
    "kar", "rmi", "voc", "au", "snd",
];
/// Single-file disc image extensions. A VIDEO_TS folder is a directory and
/// is recognised by name, not by extension.
const DISC_IMAGE_EXTS: &[&str] = &["iso", "img", "mdf", "nrg", "udf", "iso9660"];
/// Suffixes a writer uses while a file is still incomplete. A file under one
/// of these is skipped until the writer releases it.
const PARTIAL_EXTS: &[&str] = &[
    "part", "partial", "tmp", "temp", "crdownload", "download", "opdownload", "!ut", "!qB",
    "swp", "swx", "aof", "sam", "tmd", "afd",
];

/// The kind of conversion a file needs, decided by its extension.
///
/// Returns `None` for an extension the watch folder does not convert, so the
/// scanner leaves it where it is rather than queueing work it cannot do.
pub fn classify_file(path: &Path) -> Option<ConvertKind> {
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if VIDEO_EXTS.contains(&ext.as_str()) {
        Some(ConvertKind::Video)
    } else if AUDIO_EXTS.contains(&ext.as_str()) {
        Some(ConvertKind::Audio)
    } else if DISC_IMAGE_EXTS.contains(&ext.as_str()) {
        Some(ConvertKind::DiscImage)
    } else {
        None
    }
}

/// True when `path` carries a known partial-writer suffix (`.part`, `.tmp`, …).
fn has_partial_suffix(path: &Path) -> bool {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let ext = path
        .extension()
        .map(|e| e.to_string_lossy().to_ascii_lowercase())
        .unwrap_or_default();
    if PARTIAL_EXTS.contains(&ext.as_str()) {
        return true;
    }
    // Download managers and rsync leave recognisable tails behind.
    name.contains(".part-")
        || name.ends_with(".tmp")
        || name.ends_with(".temp")
        || name.ends_with(".!ut")
        || name.ends_with(".!qB")
}

/// True when a writer is still producing this file: a partial suffix or a
/// hidden (dot) name. Such files are never queued until released.
pub fn is_partial(path: &Path) -> bool {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    if name.starts_with('.') {
        return true;
    }
    has_partial_suffix(path)
}

/// True when `path` is a VIDEO_TS folder, or a folder that carries one as a
/// direct child — either way it is a disc image to play out.
pub fn is_video_ts_dir(path: &Path) -> bool {
    if !local_metadata(path).is_ok_and(|m| m.is_dir()) {
        return false;
    }
    let named_video_ts = path
        .file_name()
        .map(|n| n.to_string_lossy().eq_ignore_ascii_case("VIDEO_TS"))
        .unwrap_or(false);
    if named_video_ts {
        return true;
    }
    ["VIDEO_TS", "video_ts"].iter()
        .any(|name| local_metadata(&path.join(name)).is_ok_and(|m| m.is_dir()))
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

/// The resolved watch-folder conversion settings for one run.
#[derive(Clone, Debug)]
pub struct WatchSettings {
    /// The folders watched for finished files.
    pub folders: Vec<PathBuf>,
    /// Where conversions are written.
    pub output_dir: PathBuf,
    /// The delivery profile id every conversion targets.
    pub delivery_profile: String,
    /// Whether a finished original is moved aside after a successful run.
    pub move_originals: bool,
    /// How long a file must stand still before it counts as finished.
    pub settle_ms: u64,
    /// Whether sub-folders are walked as well as the folder roots.
    pub include_subfolders: bool,
    /// Maximum directory depth for loose media, or zero for the entire tree.
    pub scan_depth: u32,
    /// Runtime retry backoff floor, ceiling and growth factor.
    pub backoff: RetryBackoff,
}

impl WatchSettings {
    /// Read and validate the settings from a merged operation request.
    ///
    /// `folders` accepts a JSON array of paths or a single delimited string
    /// (the same `std::env::split_paths` spelling the mount-root setting
    /// uses). `output_dir`, `delivery_profile`, `move_originals`, `settle_ms`
    /// and `include_subfolders` are read with the same names the settings
    /// registry registers, so a saved configuration and a one-shot request
    /// feed one validator.
    pub fn resolve(input: &Value) -> R<WatchSettings> {
        let folders = read_folders(input)?;
        if folders.is_empty() {
            return Err(
                "watch_folder_auto_convert needs at least one watch folder; set \
                 watch_folder_auto_convert.folders or disc.watch_folder"
                    .into(),
            );
        }
        for folder in &folders {
            if !folder.is_dir() {
                return Err(format!("watch folder {} is not a directory", folder.display()));
            }
        }
        let output_dir = input
            .get("output_dir")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("watch_folder_auto_convert needs an output_dir")?;
        let output_dir = PathBuf::from(output_dir);
        if output_dir == Path::new("") {
            return Err("watch_folder_auto_convert needs an output_dir".into());
        }
        let delivery_profile = input
            .get("delivery_profile")
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or("watch_folder_auto_convert needs a delivery_profile")?
            .to_owned();
        let move_originals = input
            .get("move_originals")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let settle_ms = match input.get("settle_ms") {
            Some(Value::Number(n)) => n
                .as_u64()
                .ok_or("watch_folder_auto_convert settle_ms must be a whole number")?,
            Some(Value::String(s)) => s
                .trim()
                .parse::<u64>()
                .map_err(|_| "watch_folder_auto_convert settle_ms must be a whole number")?,
            _ => 500,
        };
        let include_subfolders = input
            .get("include_subfolders")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let scan_depth = count_setting(input, "scan_depth", 0)?;
        let backoff_floor_ms = u64_setting(input, "backoff_floor_ms", DEFAULT_BACKOFF_FLOOR_MS)?;
        let backoff_ceiling_ms =
            u64_setting(input, "backoff_ceiling_ms", DEFAULT_BACKOFF_CEILING_MS)?;
        let backoff_growth = f64_setting(input, "backoff_growth", DEFAULT_BACKOFF_GROWTH)?;
        let backoff = RetryBackoff::new(backoff_floor_ms, backoff_ceiling_ms, backoff_growth)?;
        Ok(WatchSettings {
            folders,
            output_dir,
            delivery_profile,
            move_originals,
            settle_ms,
            include_subfolders,
            scan_depth,
            backoff,
        })
    }

    /// The folder a finished original is moved into.
    pub fn originals_dir(&self) -> PathBuf {
        self.output_dir.join("_originals")
    }
}

/// Validate numeric limits even when a caller bypasses the settings UI.
pub fn count_setting(input: &Value, key: &str, default: u32) -> R<u32> {
    match input.get(key) {
        None => Ok(default),
        Some(value) => value.as_u64().and_then(|n| u32::try_from(n).ok())
            .ok_or_else(|| format!("{key} must be an unsigned 32-bit integer")),
    }
}

fn u64_setting(input: &Value, key: &str, default: u64) -> R<u64> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => n
            .as_u64()
            .ok_or_else(|| format!("watch_folder_auto_convert {key} must be a non-negative whole number")),
        Some(Value::String(s)) => s
            .trim()
            .parse::<u64>()
            .map_err(|_| format!("watch_folder_auto_convert {key} must be a non-negative whole number")),
        Some(_) => Err(format!(
            "watch_folder_auto_convert {key} must be a non-negative whole number"
        )),
    }
}

fn f64_setting(input: &Value, key: &str, default: f64) -> R<f64> {
    let parsed = match input.get(key) {
        None | Some(Value::Null) => default,
        Some(Value::Number(n)) => n
            .as_f64()
            .ok_or_else(|| format!("watch_folder_auto_convert {key} must be a finite number"))?,
        Some(Value::String(s)) => s
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("watch_folder_auto_convert {key} must be a finite number"))?,
        Some(_) => {
            return Err(format!(
                "watch_folder_auto_convert {key} must be a finite number"
            ))
        }
    };
    if !parsed.is_finite() {
        return Err(format!(
            "watch_folder_auto_convert {key} must be a finite number"
        ));
    }
    Ok(parsed)
}

/// Read the `folders` field as a list of paths, accepting a JSON array or a
/// single `std::env::split_paths`-delimited string.
fn read_folders(input: &Value) -> R<Vec<PathBuf>> {
    let mut out = Vec::new();
    match input.get("folders") {
        Some(Value::Array(items)) => {
            for item in items {
                let text = item
                    .as_str()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .ok_or("a watch folder entry must be a non-empty path")?;
                out.push(PathBuf::from(text));
            }
        }
        Some(Value::String(text)) => {
            for part in std::env::split_paths(text) {
                let text = part.to_string_lossy().trim().to_owned();
                if !text.is_empty() {
                    out.push(PathBuf::from(text));
                }
            }
        }
        Some(Value::Null) | None => {}
        Some(other) => {
            return Err(format!(
                "watch_folder_auto_convert folders must be a list of paths, got {other}"
            ))
        }
    }
    // De-duplicate while keeping order, so one folder listed twice is watched once.
    let mut seen = Vec::new();
    out.retain(|path| {
        let canonical = fs::canonicalize(path).unwrap_or_else(|_| path.clone());
        if seen.contains(&canonical) {
            return false;
        }
        seen.push(canonical);
        true
    });
    Ok(out)
}

// ---------------------------------------------------------------------------
// Content fingerprint
// ---------------------------------------------------------------------------

/// Reject links, including directory junctions, before examining any media.
fn local_metadata(path: &Path) -> R<fs::Metadata> {
    let metadata = fs::symlink_metadata(path)
        .map_err(|e| format!("stat {}: {e}", path.display()))?;
    #[cfg(windows)]
    let link = {
        use std::os::windows::fs::MetadataExt;
        metadata.file_attributes() & 0x400 != 0
    };
    #[cfg(not(windows))]
    let link = metadata.is_symlink();
    if link {
        return Err(format!("symbolic link in watched media: {}", path.display()));
    }
    Ok(metadata)
}

/// Hash every byte with bounded memory. A partial read or a changed file
/// cannot become the durable identity of a finished input.
pub fn content_fingerprint(path: &Path) -> R<String> {
    if !local_metadata(path)?.is_file() {
        return Err(format!("{} is not a regular file", path.display()));
    }
    let mut options = fs::OpenOptions::new();
    options.read(true);
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        options.custom_flags(0o400000); // O_NOFOLLOW
    }
    let mut file = options.open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
    let before = file.metadata().map_err(|e| e.to_string())?;
    let len = before.len();
    let mut hash = Sha256::new();
    hash.update(len.to_be_bytes());
    let mut buffer = vec![0; 256 * 1024];
    let mut remaining = len;
    while remaining != 0 {
        let n = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..n]).map_err(|e| format!("read {}: {e}", path.display()))?;
        hash.update(&buffer[..n]);
        remaining -= n as u64;
    }
    let after = file.metadata().map_err(|e| e.to_string())?;
    if after.len() != len || after.modified().ok() != before.modified().ok() {
        return Err(format!("{} changed while being read", path.display()));
    }
    Ok(format!("{len}:{:x}", hash.finalize()))
}

/// A stable content identity for a directory candidate — a VIDEO_TS disc
/// image — folded from every file in its tree.
///
/// Each entry contributes its path relative to the directory and the content
/// fingerprint of its bytes, sorted into one order and hashed together. Two
/// copies of the same disc folder carry the same fingerprint however they
/// are named or placed, while two rips of the same film with differing
/// bytes are told apart, because every file's content is folded in.
pub fn directory_fingerprint(dir: &Path) -> R<String> {
    let mut entries: Vec<(String, String)> = Vec::new();
    let mut pending = vec![dir.to_owned()];
    while let Some(folder) = pending.pop() {
        if !local_metadata(&folder)?.is_dir() {
            return Err(format!("{} is not a disc directory", folder.display()));
        }
        let children = fs::read_dir(&folder).map_err(|e| format!("read {}: {e}", folder.display()))?;
        for child in children {
            let path = child.map_err(|e| e.to_string())?.path();
            let metadata = local_metadata(&path)?;
            if metadata.is_dir() {
                pending.push(path);
            } else if metadata.is_file() {
                let rel = path.strip_prefix(dir).map_err(|e| e.to_string())?
                    .to_str().ok_or_else(|| format!("invalid disc filename: {}", path.display()))?;
                entries.push((rel.to_owned(), content_fingerprint(&path)?));
            } else {
                return Err(format!("non-regular disc entry: {}", path.display()));
            }
        }
    }
    entries.sort();
    let mut hash = Sha256::new();
    hash.update(b"watch-folder-tree-v1");
    for (rel, fingerprint) in &entries {
        hash.update(rel.as_bytes());
        hash.update(&[0xff]);
        hash.update(fingerprint.as_bytes());
        hash.update(&[0xff]);
    }
    let digest = hash.finalize();
    let mut text = String::with_capacity(4 + 64);
    text.push_str("dir:");
    for byte in digest {
        use std::fmt::Write as _;
        let _ = write!(text, "{byte:02x}");
    }
    Ok(text)
}

/// The content identity of one watch candidate: a file is fingerprinted by
/// its bytes, a directory (a VIDEO_TS disc image) by the fold of its tree.
pub fn fingerprint_path(path: &Path) -> R<String> {
    if local_metadata(path)?.is_dir() {
        directory_fingerprint(path)
    } else {
        content_fingerprint(path)
    }
}

// ---------------------------------------------------------------------------
// Time helpers
// ---------------------------------------------------------------------------

/// The current wall-clock time in milliseconds since the Unix epoch.
pub fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn ms_of(time: SystemTime) -> u64 {
    time.duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

enum CandidateActivity {
    Partial,
    Modified(Option<u64>),
}

/// Latest modification timestamp in milliseconds across a candidate file or
/// an entire disc directory tree (including nested `VIDEO_TS` files and
/// subdirectories). Refuses symbolic links and non-regular entries identically
/// to [`directory_fingerprint`], and flags any nested partial writer file.
fn candidate_latest_mtime_ms(path: &Path) -> R<CandidateActivity> {
    let root_meta = local_metadata(path)?;
    let mut latest = root_meta.modified().ok().map(ms_of);
    if !root_meta.is_dir() {
        return Ok(CandidateActivity::Modified(latest));
    }
    let mut pending = vec![path.to_path_buf()];
    while let Some(folder) = pending.pop() {
        let entries = fs::read_dir(&folder)
            .map_err(|e| format!("read {}: {e}", folder.display()))?;
        for child in entries {
            let child_path = child.map_err(|e| e.to_string())?.path();
            let meta = local_metadata(&child_path)?;
            if has_partial_suffix(&child_path) {
                return Ok(CandidateActivity::Partial);
            }
            if let Ok(modified) = meta.modified() {
                let ms = ms_of(modified);
                latest = Some(latest.map_or(ms, |prev| prev.max(ms)));
            }
            if meta.is_dir() {
                pending.push(child_path);
            } else if !meta.is_file() {
                return Err(format!("non-regular disc entry: {}", child_path.display()));
            }
        }
    }
    Ok(CandidateActivity::Modified(latest))
}

// ---------------------------------------------------------------------------
// Jobs and the durable queue
// ---------------------------------------------------------------------------

/// Where one queued conversion stands.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConvertState {
    /// Waiting for a worker.
    Queued,
    /// A worker is converting it.
    Running,
    /// Converted successfully.
    Completed,
    /// Every attempt failed.
    Failed,
    /// Cancelled before it finished.
    Cancelled,
}

impl ConvertState {
    /// The lower-case word a report names this state with.
    pub fn label(self) -> &'static str {
        match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One queued conversion, durable across restarts.
#[derive(Clone, Debug, serde::Serialize, serde::Deserialize)]
pub struct ConvertJob {
    pub id: u64,
    pub source: PathBuf,
    pub output: PathBuf,
    pub kind: ConvertKind,
    pub profile: String,
    pub content_key: String,
    pub state: ConvertState,
    pub attempts: u32,
    pub submitted_ms: u64,
    pub started_ms: Option<u64>,
    pub finished_ms: Option<u64>,
    pub retry_after_ms: Option<u64>,
    pub last_error: Option<String>,
    pub moved_original: Option<PathBuf>,
}

impl ConvertJob {
    /// A one-line human-readable summary naming the file it came from (R18).
    pub fn summary(&self) -> String {
        let state = self.state.label();
        let moved = self
            .moved_original
            .as_ref()
            .map(|p| format!(", original moved to {}", p.display()))
            .unwrap_or_default();
        let error = self
            .last_error
            .as_ref()
            .map(|e| format!(": {e}"))
            .unwrap_or_default();
        format!(
            "#{} {} {} -> {}{}{}",
            self.id,
            state,
            self.source.display(),
            self.output.display(),
            moved,
            error
        )
    }
}

/// The durable watch-folder conversion queue.
///
/// The queue is a checkpointed JSON document written atomically after every
/// state change, so a restart resumes the work: jobs caught mid-conversion
/// are returned to the queue rather than lost. Identical content is converted
/// once, a renamed file re-points its queued job, and a failed job is retried
/// with a capped backoff before it is recorded as failed.
pub struct ConvertQueue {
    path: PathBuf,
    jobs: BTreeMap<u64, ConvertJob>,
    next_id: u64,
    max_attempts: u32,
    backoff: RetryBackoff,
}

impl ConvertQueue {
    /// Open the queue at `path`, resuming any checkpoint found there.
    ///
    /// A checkpoint written by an older version is refused by name rather
    /// than guessed at. Jobs left `Running` by a process that did not exit
    /// cleanly are returned to `Queued` so the work is redone.
    pub fn open(path: PathBuf, max_attempts: u32) -> Result<ConvertQueue, String> {
        let mut queue = Self::load(path, max_attempts)?;
        queue.recover_interrupted();
        Ok(queue)
    }

    /// Read a checkpoint without reclaiming jobs from an active runner.
    pub fn load(path: PathBuf, max_attempts: u32) -> R<Self> {
        match fs::read_to_string(&path) {
            Ok(text) => {
                let document: Value = serde_json::from_str(&text)
                    .map_err(|e| format!("{}: {e}", path.display()))?;
                ConvertQueue::from_value(&document, path, max_attempts)
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => Ok(ConvertQueue {
                path,
                jobs: BTreeMap::new(),
                next_id: 1,
                max_attempts: if max_attempts == 0 { DEFAULT_MAX_ATTEMPTS } else { max_attempts },
                backoff: RetryBackoff::default(),
            }),
            Err(err) => Err(format!("{}: {err}", path.display())),
        }
    }

    fn from_value(
        document: &Value,
        path: PathBuf,
        max_attempts: u32,
    ) -> Result<ConvertQueue, String> {
        let version = document
            .get("version")
            .and_then(Value::as_u64)
            .unwrap_or(CHECKPOINT_VERSION as u64);
        if version != CHECKPOINT_VERSION as u64 {
            return Err(format!(
                "{} carries queue version {version}, this build reads version {CHECKPOINT_VERSION}",
                path.display()
            ));
        }
        let next_id = document
            .get("next_id")
            .and_then(Value::as_u64)
            .filter(|n| *n >= 1)
            .ok_or_else(|| format!("{}: next_id must be at least 1", path.display()))?;
        let stored_attempts = document
            .get("max_attempts")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .unwrap_or(DEFAULT_MAX_ATTEMPTS);
        let mut jobs = BTreeMap::new();
        let rows = document
            .get("jobs")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("{}: jobs must be a list", path.display()))?;
        for row in rows {
            let job: ConvertJob =
                serde_json::from_value(row.clone()).map_err(|e| format!("{}: {e}", path.display()))?;
            jobs.insert(job.id, job);
        }
        Ok(ConvertQueue {
            path,
            jobs,
            next_id,
            max_attempts: if max_attempts == 0 { stored_attempts.max(1) } else { max_attempts },
            backoff: RetryBackoff::default(),
        })
    }

    /// Return jobs left `Running` by a process that did not exit cleanly to
    /// the queue so their work is redone.
    fn recover_interrupted(&mut self) {
        for job in self.jobs.values_mut() {
            if job.state == ConvertState::Running {
                job.state = ConvertState::Queued;
                job.started_ms = None;
            }
        }
    }

    /// The checkpoint path.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// The attempt ceiling in force.
    pub fn max_attempts(&self) -> u32 {
        self.max_attempts
    }

    /// The retry backoff policy in force.
    pub fn backoff(&self) -> RetryBackoff {
        self.backoff
    }

    /// Update the runtime retry backoff policy for subsequent failures.
    pub fn set_backoff(&mut self, backoff: RetryBackoff) {
        self.backoff = backoff;
    }

    /// Write the checkpoint atomically.
    pub fn checkpoint(&self) -> Result<(), String> {
        let document = self.to_value();
        let text = serde_json::to_string_pretty(&document)
            .map_err(|e| format!("serialize the watch queue: {e}"))?;
        render_queue::write_atomic(&self.path, &text)
    }

    /// The whole queue as a JSON document.
    pub fn to_value(&self) -> Value {
        let jobs: Vec<Value> = self
            .jobs
            .values()
            .map(|job| serde_json::to_value(job).unwrap_or(Value::Null))
            .collect();
        json!({
            "version": CHECKPOINT_VERSION,
            "next_id": self.next_id,
            "max_attempts": self.max_attempts,
            "jobs": jobs,
        })
    }

    /// Every job, ordered by id.
    pub fn jobs(&self) -> impl Iterator<Item = &ConvertJob> {
        self.jobs.values()
    }

    /// The job with this id.
    pub fn get(&self, id: u64) -> Option<&ConvertJob> {
        self.jobs.get(&id)
    }

    /// The job carrying this content fingerprint, if any.
    pub fn find_by_content(&self, content_key: &str) -> Option<&ConvertJob> {
        self.jobs.values().rev().find(|job| job.content_key == content_key)
    }

    /// The job whose source is this path, if any.
    pub fn find_by_source(&self, source: &Path) -> Option<&ConvertJob> {
        self.jobs
            .values()
            .find(|job| job.source == source)
    }

    /// How many jobs stand in each state.
    pub fn counts(&self) -> BTreeMap<&'static str, usize> {
        let mut counts: BTreeMap<&'static str, usize> = [
            ("queued", 0),
            ("running", 0),
            ("completed", 0),
            ("failed", 0),
            ("cancelled", 0),
        ]
        .into_iter()
        .collect();
        for job in self.jobs.values() {
            *counts.entry(job.state.label()).or_insert(0) += 1;
        }
        counts
    }

    /// Add a new queued job and return its id.
    pub fn add_job(
        &mut self,
        source: PathBuf,
        output: PathBuf,
        kind: ConvertKind,
        profile: String,
        content_key: String,
        now: u64,
    ) -> u64 {
        let id = self.next_id;
        self.next_id += 1;
        self.jobs.insert(
            id,
            ConvertJob {
                id,
                source,
                output,
                kind,
                profile,
                content_key,
                state: ConvertState::Queued,
                attempts: 0,
                submitted_ms: now,
                started_ms: None,
                finished_ms: None,
                retry_after_ms: None,
                last_error: None,
                moved_original: None,
            },
        );
        id
    }

    /// Re-point a queued job at a renamed file.
    pub fn repoint_source(&mut self, id: u64, source: PathBuf) {
        if let Some(job) = self.jobs.get_mut(&id) {
            job.source = source;
        }
    }

    /// Move up to `limit` due queued jobs into `Running`, bumping their
    /// attempt count. A job whose backoff has not elapsed is left behind.
    pub fn dispatch(&mut self, limit: usize, now: u64) -> Vec<ConvertJob> {
        let mut dispatched = Vec::new();
        for job in self.jobs.values_mut() {
            if dispatched.len() >= limit {
                break;
            }
            if job.state != ConvertState::Queued {
                continue;
            }
            if job
                .retry_after_ms
                .is_some_and(|ready| ready > now)
            {
                continue;
            }
            job.state = ConvertState::Running;
            job.attempts += 1;
            job.started_ms = Some(now);
            job.retry_after_ms = None;
            dispatched.push(job.clone());
        }
        dispatched
    }

    /// Record a successful conversion.
    pub fn complete(
        &mut self,
        id: u64,
        output: PathBuf,
        moved_original: Option<PathBuf>,
        now: u64,
    ) {
        if let Some(job) = self.jobs.get_mut(&id) {
            job.state = ConvertState::Completed;
            job.output = output;
            job.moved_original = moved_original;
            job.finished_ms = Some(now);
            job.last_error = None;
            job.retry_after_ms = None;
        }
    }

    /// Record a failed attempt. The job is retried with a capped backoff
    /// until its attempt ceiling, then recorded as failed. Returns whether
    /// the job will be retried.
    pub fn fail(&mut self, id: u64, error: String, now: u64) -> bool {
        let Some(job) = self.jobs.get_mut(&id) else {
            return false;
        };
        job.last_error = Some(error);
        job.finished_ms = None;
        if job.attempts >= self.max_attempts {
            job.state = ConvertState::Failed;
            job.retry_after_ms = None;
            return false;
        }
        let backoff = self.backoff.delay_ms(job.attempts);
        job.state = ConvertState::Queued;
        job.retry_after_ms = Some(now.saturating_add(backoff));
        true
    }

    /// Cancel a queued or running job. Returns whether it was cancelled.
    pub fn cancel(&mut self, id: u64) -> bool {
        let Some(job) = self.jobs.get_mut(&id) else {
            return false;
        };
        if job.state == ConvertState::Queued || job.state == ConvertState::Running {
            job.state = ConvertState::Cancelled;
            job.finished_ms = Some(now_ms());
            true
        } else {
            false
        }
    }

    /// Return a failed or cancelled job to the queue for a fresh attempt.
    pub fn retry(&mut self, id: u64) -> bool {
        let Some(job) = self.jobs.get_mut(&id) else {
            return false;
        };
        if job.state == ConvertState::Failed || job.state == ConvertState::Cancelled {
            job.state = ConvertState::Queued;
            job.attempts = 0;
            job.started_ms = None;
            job.finished_ms = None;
            job.retry_after_ms = None;
            job.last_error = None;
            true
        } else {
            false
        }
    }

    /// Claim a free output path under `output_dir` for `source` of `kind`:
    /// the natural `<stem>.<ext>` while it is free on disk and unclaimed by
    /// another job, else `<stem>_2.<ext>` and onward.
    pub fn claim_output_path(
        &self,
        output_dir: &Path,
        source: &Path,
        kind: ConvertKind,
    ) -> PathBuf {
        let stem = source
            .file_stem()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|| "output".to_owned());
        let ext = kind.output_extension();
        let taken = |path: &Path| {
            fs::symlink_metadata(path).is_ok()
                || self
                    .jobs
                    .values()
                    .any(|job| job.output == path)
        };
        let first = output_dir.join(format!("{stem}.{ext}"));
        if !taken(&first) {
            return first;
        }
        let mut suffix = 2u32;
        loop {
            let candidate = output_dir.join(format!("{stem}_{suffix}.{ext}"));
            if !taken(&candidate) {
                return candidate;
            }
            suffix = suffix.saturating_add(1);
        }
    }
}

// ---------------------------------------------------------------------------
// The scanner
// ---------------------------------------------------------------------------

/// What one watch scan did, naming the files it acted on (R18).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct WatchScanReport {
    /// Candidate files seen across the watched folders.
    pub seen: usize,
    /// Finished files that are ready to convert.
    pub finished: usize,
    /// New jobs added to the queue.
    pub enqueued: Vec<u64>,
    /// Finished files already in the queue (a duplicate or in flight).
    pub duplicates: Vec<PathBuf>,
    /// Queued jobs re-pointed at a renamed file.
    pub renamed: Vec<(u64, PathBuf)>,
    /// Files a writer has not released yet (partial or hidden).
    pub partial: Vec<PathBuf>,
    /// Finished files whose extension is not converted.
    pub unsupported: Vec<PathBuf>,
    /// Finished files still inside the settle window.
    pub settling: Vec<PathBuf>,
    /// Folders that could not be read, named with the reason.
    pub unreadable: Vec<(PathBuf, String)>,
}

impl WatchScanReport {
    /// A one-line human-readable summary (R18).
    pub fn summary(&self) -> String {
        format!(
            "watch scan: {} file(s) seen, {} finished, {} enqueued, {} duplicate(s), \
             {} rename(s), {} partial, {} unsupported, {} still settling",
            self.seen,
            self.finished,
            self.enqueued.len(),
            self.duplicates.len(),
            self.renamed.len(),
            self.partial.len(),
            self.unsupported.len(),
            self.settling.len()
        )
    }
}

/// The watch-folder scanner: walks the configured folders, decides which
/// finished files are ready, and queues them into the durable queue while
/// de-duplicating identical content and re-pointing renamed files.
pub struct WatchScanner {
    settings: WatchSettings,
}

/// Scanning and hashing may take minutes on disc images. Keep this work
/// outside the checkpoint lock so cancellation and status stay responsive.
pub struct PreparedScan {
    report: WatchScanReport,
    ready: Vec<(PathBuf, ConvertKind, String)>,
}

impl WatchScanner {
    /// A scanner for one resolved settings set.
    pub fn new(settings: WatchSettings) -> Self {
        WatchScanner { settings }
    }

    /// The settings in force.
    pub fn settings(&self) -> &WatchSettings {
        &self.settings
    }

    /// One scan of every watched folder.
    ///
    /// Each finished, supported file is fingerprinted and queued unless a job
    /// already carries its content: a file already queued is left alone, a
    /// queued job whose file moved is re-pointed at the new path (a rename),
    /// and a duplicate of finished work is reported and skipped.
    pub fn scan(&self, queue: &mut ConvertQueue) -> R<WatchScanReport> {
        Ok(self.enqueue(queue, self.prepare_scan()?))
    }

    pub fn prepare_scan(&self) -> R<PreparedScan> {
        let mut report = WatchScanReport::default();
        let mut ready = Vec::new();
        let mut candidates = Vec::new();
        // Resolve aliases on each pass: the delivery folder may have been
        // created (or redirected through a link) since the previous scan.
        let output = match fs::canonicalize(&self.settings.output_dir) {
            Ok(path) => Some(path),
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => None,
            Err(err) => return Err(format!("resolve output directory: {err}")),
        };
        for folder in &self.settings.folders {
            let root = match fs::canonicalize(folder) {
                Ok(root) => root,
                Err(error) => {
                    report.unreadable.push((folder.clone(), error.to_string()));
                    continue;
                }
            };
            if output.as_ref().is_some_and(|dir| root.starts_with(dir)) {
                return Err(format!("watch folder {} must be outside the output directory", folder.display()));
            }
            self.collect(root, output.as_deref(), &mut candidates, &mut report);
        }
        candidates.sort();
        candidates.dedup();
        report.seen = candidates.len();

        for path in candidates {
            if is_partial(&path) {
                report.partial.push(path);
                continue;
            }
            let kind = if path.is_dir() {
                // A directory candidate is a disc image; collect() only ever
                // pushes VIDEO_TS folders, but a directory that lost its
                // structure is left alone rather than queued for work it
                // cannot do.
                if is_video_ts_dir(&path) {
                    ConvertKind::DiscImage
                } else {
                    report.unsupported.push(path);
                    continue;
                }
            } else {
                match classify_file(&path) {
                    Some(kind) => kind,
                    None => {
                        report.unsupported.push(path);
                        continue;
                    }
                }
            };
            // A file counts as finished when its modification time has stood
            // still for the whole settle window. A disc directory counts as
            // finished only when the latest modification across the entire
            // directory tree (including nested VIDEO_TS files) has stood still
            // for the whole settle window and no nested partial file remains.
            let check_now = now_ms();
            let latest_before = match candidate_latest_mtime_ms(&path) {
                Ok(CandidateActivity::Partial) => {
                    report.partial.push(path);
                    continue;
                }
                Ok(CandidateActivity::Modified(Some(mtime)))
                    if check_now.saturating_sub(mtime) >= self.settings.settle_ms =>
                {
                    mtime
                }
                Ok(CandidateActivity::Modified(_)) => {
                    report.settling.push(path);
                    continue;
                }
                Err(error) => {
                    report.unreadable.push((path, error));
                    continue;
                }
            };
            let content_key = match fingerprint_path(&path) {
                Ok(key) => key,
                Err(error) => {
                    if self.settings.settle_ms > 0 && error.contains("changed while being read") {
                        report.settling.push(path);
                    } else {
                        report.unreadable.push((path, error));
                    }
                    continue;
                }
            };
            if kind == ConvertKind::DiscImage && path.is_dir() && self.settings.settle_ms > 0 {
                match candidate_latest_mtime_ms(&path) {
                    Ok(CandidateActivity::Partial) => {
                        report.partial.push(path);
                        continue;
                    }
                    Ok(CandidateActivity::Modified(Some(latest_after)))
                        if latest_after == latest_before
                            && now_ms().saturating_sub(latest_after) >= self.settings.settle_ms => {}
                    Ok(CandidateActivity::Modified(_)) => {
                        report.settling.push(path);
                        continue;
                    }
                    Err(error) => {
                        report.unreadable.push((path, error));
                        continue;
                    }
                }
            }
            report.finished += 1;
            ready.push((path, kind, content_key));
        }
        Ok(PreparedScan { report, ready })
    }

    /// Reconcile observations with the *current* queue under its write lock.
    pub fn enqueue(&self, queue: &mut ConvertQueue, scan: PreparedScan) -> WatchScanReport {
        let PreparedScan { mut report, ready } = scan;
        let now = now_ms();
        for (path, kind, content_key) in ready {
            if queue.jobs().any(|job| job.output == path || job.moved_original.as_ref() == Some(&path)) {
                continue;
            }
            if let Some(existing) = queue.find_by_content(&content_key).cloned() {
                match existing.state {
                    ConvertState::Queued
                        if existing.source != path && !existing.source.exists() =>
                    {
                        // The file was renamed or moved: re-point the queued
                        // job instead of converting the same bytes twice. The
                        // original path is gone, so this path is the rename.
                        queue.repoint_source(existing.id, path.clone());
                        report.renamed.push((existing.id, path));
                    }
                    _ => {
                        // Terminal failures and cancellations stay terminal
                        // until retry. A polling watch must not undo them.
                        report.duplicates.push(path);
                    }
                }
                continue;
            }
            let output = queue.claim_output_path(&self.settings.output_dir, &path, kind);
            let id = queue.add_job(
                path.clone(),
                output,
                kind,
                self.settings.delivery_profile.clone(),
                content_key,
                now,
            );
            report.enqueued.push(id);
        }
        report
    }

    /// Walk without recursion. A configured depth limit is reported for
    /// every pruned folder. Disc trees are always fingerprinted in full.
    fn collect(
        &self,
        root: PathBuf,
        output: Option<&Path>,
        out: &mut Vec<PathBuf>,
        report: &mut WatchScanReport,
    ) {
        let mut pending = vec![(root, 0u32)];
        while let Some((folder, depth)) = pending.pop() {
            if let Err(error) = local_metadata(&folder) {
                report.unreadable.push((folder, error));
                continue;
            }
            if is_video_ts_dir(&folder) {
                if output.is_some_and(|dir| dir.starts_with(&folder)) {
                    report.unreadable.push((folder, "output directory inside disc source".into()));
                } else {
                    out.push(folder);
                }
                continue;
            }
            let entries = match fs::read_dir(&folder) {
                Ok(entries) => entries,
                Err(e) => {
                    report.unreadable.push((folder, e.to_string()));
                    continue;
                }
            };
            for child in entries {
                let path = match child {
                    Ok(child) => child.path(),
                    Err(e) => {
                        report.unreadable.push((folder.clone(), e.to_string()));
                        continue;
                    }
                };
                if Some(path.as_path()) == output {
                    continue;
                }
                match local_metadata(&path) {
                    Err(error) => report.unreadable.push((path, error)),
                    Ok(meta) if meta.is_file() => out.push(path),
                    Ok(meta) if meta.is_dir() => {
                        if is_video_ts_dir(&path) || self.settings.include_subfolders {
                            if self.settings.scan_depth != 0 && depth >= self.settings.scan_depth {
                                report.unreadable.push((path, format!("scan_depth limit at {depth}")));
                            } else {
                                pending.push((path, depth + 1));
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    /// Move a finished original aside after a successful conversion, when the
    /// settings ask for it. Returns where the original now stands.
    pub fn move_original(&self, job: &ConvertJob) -> R<PathBuf> {
        let dir = self.settings.originals_dir();
        fs::create_dir_all(&dir).map_err(|e| format!("create {}: {e}", dir.display()))?;
        let name = job
            .source
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_else(|| format!("job-{}", job.id));
        let mut target = dir.join(&name);
        if target.exists() {
            let stem = job
                .source
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| format!("job-{}", job.id));
            let ext = job
                .source
                .extension()
                .map(|e| format!(".{}", e.to_string_lossy()))
                .unwrap_or_default();
            for suffix in 2u32.. {
                let candidate = dir.join(format!("{stem}_{suffix}{ext}"));
                if !candidate.exists() {
                    target = candidate;
                    break;
                }
            }
        }
        fs::rename(&job.source, &target)
            .map_err(|e| format!("move {} aside: {e}", job.source.display()))?;
        Ok(target)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classification_follows_the_extension() {
        assert_eq!(classify_file(Path::new("a/movie.mkv")), Some(ConvertKind::Video));
        assert_eq!(classify_file(Path::new("a/song.wav")), Some(ConvertKind::Audio));
        assert_eq!(classify_file(Path::new("a/movie.iso")), Some(ConvertKind::DiscImage));
        assert_eq!(classify_file(Path::new("a/notes.txt")), None);
    }

    #[test]
    fn partial_and_hidden_files_are_skipped() {
        assert!(is_partial(Path::new("a/movie.mkv.part")));
        assert!(is_partial(Path::new("a/.movie.mkv")));
        assert!(is_partial(Path::new("a/download.crdownload")));
        assert!(!is_partial(Path::new("a/movie.mkv")));
    }

    #[test]
    fn a_video_ts_folder_is_a_disc_image() {
        let dir = std::env::temp_dir().join("watch_folder_convert_video_ts_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(dir.join("VIDEO_TS")).unwrap();
        assert!(is_video_ts_dir(&dir.join("VIDEO_TS")));
        assert!(is_video_ts_dir(&dir));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn identical_content_shares_one_fingerprint() {
        let dir = std::env::temp_dir().join("watch_folder_convert_fingerprint_test");
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let bytes: Vec<u8> = (0..5000u32).map(|i| (i % 251) as u8).collect();
        let first = dir.join("first.bin");
        let second = dir.join("second.bin");
        fs::write(&first, &bytes).unwrap();
        fs::write(&second, &bytes).unwrap();
        assert_eq!(content_fingerprint(&first).unwrap(), content_fingerprint(&second).unwrap());
        fs::write(&second, b"different").unwrap();
        assert_ne!(content_fingerprint(&first).unwrap(), content_fingerprint(&second).unwrap());
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_disc_folder_tree_fingerprints_by_its_contents() {
        let dir = std::env::temp_dir().join("watch_folder_convert_tree_fingerprint_test");
        let _ = fs::remove_dir_all(&dir);
        let first = dir.join("first");
        let second = dir.join("second");
        for root in [&first, &second] {
            fs::create_dir_all(root.join("VIDEO_TS")).unwrap();
            fs::write(root.join("VIDEO_TS/VTS_01_1.VOB"), b"movie bytes").unwrap();
            fs::write(root.join("VIDEO_TS/VIDEO_TS.IFO"), b"ifo bytes").unwrap();
        }
        // A renamed copy of the same disc folder fingerprints the same.
        assert_eq!(
            directory_fingerprint(&first).unwrap(),
            directory_fingerprint(&second).unwrap()
        );
        // Differing bytes are told apart even with the same names and sizes.
        fs::write(first.join("VIDEO_TS/VTS_01_1.VOB"), b"other bytes").unwrap();
        assert_ne!(
            directory_fingerprint(&first).unwrap(),
            directory_fingerprint(&second).unwrap()
        );
        // fingerprint_path dispatches a directory to the tree fold.
        assert_eq!(
            fingerprint_path(&first).unwrap(),
            directory_fingerprint(&first).unwrap()
        );
        let _ = fs::remove_dir_all(&dir);
    }

    fn test_settings(watched: PathBuf, output_dir: PathBuf) -> WatchSettings {
        WatchSettings {
            folders: vec![watched],
            output_dir,
            delivery_profile: "living-room-1080p".to_owned(),
            move_originals: false,
            settle_ms: 0,
            include_subfolders: true,
            scan_depth: 0,
            backoff: RetryBackoff::default(),
        }
    }

    #[test]
    fn a_scan_queues_a_disc_folder_as_one_disc_image_job() {
        let dir = std::env::temp_dir().join("watch_folder_convert_scan_disc_test");
        let _ = fs::remove_dir_all(&dir);
        let watched = dir.join("incoming");
        let movie = watched.join("MOVIE");
        fs::create_dir_all(movie.join("VIDEO_TS")).unwrap();
        fs::write(movie.join("VIDEO_TS/VTS_01_1.VOB"), b"movie bytes").unwrap();
        fs::write(movie.join("VIDEO_TS/VIDEO_TS.IFO"), b"ifo bytes").unwrap();
        // A loose video file beside the disc folder is queued as video.
        fs::write(watched.join("trailer.mp4"), b"trailer").unwrap();
        let output_dir = dir.join("converted");
        fs::create_dir_all(&output_dir).unwrap();
        let queue_path = dir.join("queue.json");
        let mut queue = ConvertQueue::open(queue_path.clone(), DEFAULT_MAX_ATTEMPTS).unwrap();
        let scanner = WatchScanner::new(test_settings(watched.clone(), output_dir));
        let report = scanner.scan(&mut queue).unwrap();
        assert_eq!(report.seen, 2);
        assert_eq!(report.finished, 2);
        assert_eq!(report.enqueued.len(), 2);
        // The disc folder is one job, not two: its VIDEO_TS children are
        // not walked for loose media.
        let disc_jobs: Vec<&ConvertJob> = queue
            .jobs()
            .filter(|job| job.kind == ConvertKind::DiscImage)
            .collect();
        assert_eq!(disc_jobs.len(), 1);
        assert_eq!(
            disc_jobs[0].source,
            fs::canonicalize(&movie).unwrap_or_else(|_| movie.clone())
        );
        let video_jobs: Vec<&ConvertJob> = queue
            .jobs()
            .filter(|job| job.kind == ConvertKind::Video)
            .collect();
        assert_eq!(video_jobs.len(), 1);
        assert_eq!(
            video_jobs[0].source,
            fs::canonicalize(watched.join("trailer.mp4"))
                .unwrap_or_else(|_| watched.join("trailer.mp4"))
        );
        // The queue survives a restart through its checkpoint.
        queue.checkpoint().unwrap();
        let reopened = ConvertQueue::open(queue_path, DEFAULT_MAX_ATTEMPTS).unwrap();
        assert_eq!(reopened.counts()["queued"], 2);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_rename_re_points_the_queued_job() {
        let dir = std::env::temp_dir().join("watch_folder_convert_rename_test");
        let _ = fs::remove_dir_all(&dir);
        let watched = dir.join("incoming");
        fs::create_dir_all(&watched).unwrap();
        let movie = watched.join("movie.mkv");
        fs::write(&movie, b"movie bytes").unwrap();
        let output_dir = dir.join("converted");
        fs::create_dir_all(&output_dir).unwrap();
        let queue_path = dir.join("queue.json");
        let mut queue = ConvertQueue::open(queue_path, DEFAULT_MAX_ATTEMPTS).unwrap();
        let scanner = WatchScanner::new(test_settings(watched.clone(), output_dir));
        let first = scanner.scan(&mut queue).unwrap();
        assert_eq!(first.enqueued.len(), 1);
        let job_id = first.enqueued[0];
        let renamed = watched.join("clip.mkv");
        fs::rename(&movie, &renamed).unwrap();
        let renamed_canon = fs::canonicalize(&renamed).unwrap_or_else(|_| renamed.clone());
        let second = scanner.scan(&mut queue).unwrap();
        assert_eq!(second.renamed, vec![(job_id, renamed_canon.clone())]);
        assert!(second.enqueued.is_empty());
        let job = queue.get(job_id).unwrap();
        assert_eq!(job.source, renamed_canon);
        assert_eq!(queue.jobs().count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_duplicate_copy_is_converted_once() {
        let dir = std::env::temp_dir().join("watch_folder_convert_duplicate_test");
        let _ = fs::remove_dir_all(&dir);
        let watched = dir.join("incoming");
        fs::create_dir_all(&watched).unwrap();
        let movie = watched.join("movie.mkv");
        fs::write(&movie, b"movie bytes").unwrap();
        let output_dir = dir.join("converted");
        fs::create_dir_all(&output_dir).unwrap();
        let mut queue =
            ConvertQueue::open(dir.join("queue.json"), DEFAULT_MAX_ATTEMPTS).unwrap();
        let scanner = WatchScanner::new(test_settings(watched.clone(), output_dir));
        let first = scanner.scan(&mut queue).unwrap();
        assert_eq!(first.enqueued.len(), 1);
        let copy = watched.join("movie-copy.mkv");
        fs::copy(&movie, &copy).unwrap();
        let movie_canon = fs::canonicalize(&movie).unwrap_or_else(|_| movie.clone());
        let copy_canon = fs::canonicalize(&copy).unwrap_or_else(|_| copy.clone());
        let second = scanner.scan(&mut queue).unwrap();
        // Both the original and its copy are duplicates of the one queued
        // job; neither is queued a second time nor re-pointed away.
        assert!(second.enqueued.is_empty());
        assert!(second.renamed.is_empty());
        assert_eq!(second.duplicates.len(), 2);
        assert!(second.duplicates.contains(&movie_canon));
        assert!(second.duplicates.contains(&copy_canon));
        assert_eq!(queue.jobs().count(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nested_disc_file_writes_hold_the_settle_window() {
        let dir = std::env::temp_dir().join(format!(
            "watch_folder_convert_nested_disc_settle_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let watched = dir.join("incoming");
        let movie = watched.join("MOVIE");
        let video_ts = movie.join("VIDEO_TS");
        fs::create_dir_all(&video_ts).unwrap();
        let vob = video_ts.join("VTS_01_1.VOB");
        fs::write(video_ts.join("VIDEO_TS.IFO"), b"ifo bytes").unwrap();
        fs::write(&vob, b"initial chunk").unwrap();
        let output_dir = dir.join("converted");
        fs::create_dir_all(&output_dir).unwrap();

        // Let the outer MOVIE directory age past the settle window, then write
        // to the nested VOB file. On Linux/POSIX, modifying a nested file does
        // not update the outer MOVIE directory's modification time.
        let settle_ms = 400;
        std::thread::sleep(std::time::Duration::from_millis(settle_ms + 100));
        fs::write(&vob, b"initial chunk + newly written vob payload").unwrap();

        let mut settings = test_settings(watched.clone(), output_dir);
        settings.settle_ms = settle_ms;
        let scanner = WatchScanner::new(settings);
        let mut queue = ConvertQueue::open(dir.join("queue.json"), DEFAULT_MAX_ATTEMPTS).unwrap();

        let held = scanner.scan(&mut queue).unwrap();
        let movie_canon = fs::canonicalize(&movie).unwrap_or_else(|_| movie.clone());
        assert_eq!(held.settling, vec![movie_canon], "nested write must hold settle: {held:?}");
        assert!(held.enqueued.is_empty(), "growing DVD folder must not enqueue: {held:?}");
        assert_eq!(held.finished, 0, "growing DVD folder is not finished: {held:?}");

        std::thread::sleep(std::time::Duration::from_millis(settle_ms + 100));
        let ready = scanner.scan(&mut queue).unwrap();
        assert!(ready.settling.is_empty(), "settled DVD folder should release: {ready:?}");
        assert_eq!(ready.enqueued.len(), 1, "settled DVD folder should enqueue: {ready:?}");
        assert_eq!(ready.finished, 1, "settled DVD folder should count finished: {ready:?}");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn nested_partial_file_inside_video_ts_holds_disc_as_partial() {
        let dir = std::env::temp_dir().join(format!(
            "watch_folder_convert_nested_disc_partial_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        let watched = dir.join("incoming");
        let movie = watched.join("MOVIE");
        let video_ts = movie.join("VIDEO_TS");
        fs::create_dir_all(&video_ts).unwrap();
        fs::write(video_ts.join("VIDEO_TS.IFO"), b"ifo bytes").unwrap();
        let partial_vob = video_ts.join("VTS_01_1.VOB.part");
        fs::write(&partial_vob, b"partial vob bytes").unwrap();
        let output_dir = dir.join("converted");
        fs::create_dir_all(&output_dir).unwrap();

        let scanner = WatchScanner::new(test_settings(watched.clone(), output_dir));
        let mut queue = ConvertQueue::open(dir.join("queue.json"), DEFAULT_MAX_ATTEMPTS).unwrap();

        let held = scanner.scan(&mut queue).unwrap();
        let movie_canon = fs::canonicalize(&movie).unwrap_or_else(|_| movie.clone());
        assert_eq!(held.partial, vec![movie_canon], "nested .part must hold disc: {held:?}");
        assert!(held.enqueued.is_empty());

        fs::rename(&partial_vob, video_ts.join("VTS_01_1.VOB")).unwrap();
        let ready = scanner.scan(&mut queue).unwrap();
        assert!(ready.partial.is_empty(), "released VOB should scan clean: {ready:?}");
        assert_eq!(ready.enqueued.len(), 1);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn retry_backoff_preserves_defaults_and_supports_runtime_configuration() {
        let default = RetryBackoff::default();
        assert_eq!(default.floor_ms, 250);
        assert_eq!(default.ceiling_ms, 30_000);
        assert_eq!(default.growth, 2.0);
        assert_eq!(default.delay_ms(1), 500);
        assert_eq!(default.delay_ms(2), 1_000);
        assert_eq!(default.delay_ms(3), 2_000);
        assert_eq!(default.delay_ms(6), 16_000);
        assert_eq!(default.delay_ms(7), 30_000);
        assert_eq!(default.delay_ms(64), 30_000);

        let custom = RetryBackoff::new(100, 1_000, 1.5).unwrap();
        assert_eq!(custom.delay_ms(1), 150);
        assert_eq!(custom.delay_ms(2), 225);
        assert_eq!(custom.delay_ms(3), 338);
        assert_eq!(custom.delay_ms(10), 1_000);

        let constant = RetryBackoff::new(400, 400, 1.0).unwrap();
        assert_eq!(constant.delay_ms(1), 400);
        assert_eq!(constant.delay_ms(5), 400);

        let immediate = RetryBackoff::new(0, 0, 2.0).unwrap();
        assert_eq!(immediate.delay_ms(1), 0);

        assert!(RetryBackoff::new(500, 100, 2.0).is_err());
        assert!(RetryBackoff::new(100, 1_000, 0.5).is_err());
        assert!(RetryBackoff::new(100, 1_000, f64::NAN).is_err());
        assert!(RetryBackoff::new(100, 1_000, f64::INFINITY).is_err());

        let dir = std::env::temp_dir().join(format!(
            "watch_folder_convert_backoff_queue_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let mut queue = ConvertQueue::open(dir.join("queue.json"), 4).unwrap();
        queue.set_backoff(RetryBackoff::new(100, 300, 1.5).unwrap());
        let id = queue.add_job(
            dir.join("in.wav"),
            dir.join("out.m4a"),
            ConvertKind::Audio,
            "archival-master".into(),
            "k1".into(),
            1_000,
        );
        assert_eq!(queue.dispatch(1, 1_000).len(), 1);
        assert!(queue.fail(id, "attempt 1".into(), 1_000));
        assert_eq!(queue.get(id).unwrap().retry_after_ms, Some(1_150));
        assert!(queue.dispatch(1, 1_149).is_empty());
        assert_eq!(queue.dispatch(1, 1_150).len(), 1);
        assert!(queue.fail(id, "attempt 2".into(), 1_150));
        assert_eq!(queue.get(id).unwrap().retry_after_ms, Some(1_375));
        assert_eq!(queue.dispatch(1, 1_375).len(), 1);
        assert!(queue.fail(id, "attempt 3".into(), 1_375));
        assert_eq!(queue.get(id).unwrap().retry_after_ms, Some(1_675));
        let _ = fs::remove_dir_all(&dir);
    }
}