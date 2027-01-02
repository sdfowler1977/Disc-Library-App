//! The crash recovery prompt.
//!
//! A recording writes its first bytes before the capture can fail. This module
//! keeps a journal of every recording that is still open, scans that journal
//! together with the configured recording directories for the recordings a
//! crash, a kill or a power loss left unfinished, and carries out the
//! decisions a recording offers: recover finalizes it into a genuinely
//! playable file of its own container, keep_partial leaves the partial file
//! exactly as it is, and discard moves it into the review area where it can
//! be restored.
//!
//! Every journal write is atomic: the new content goes to a uniquely named
//! temporary file beside the journal, is synchronized, and is renamed over the
//! journal, so an interruption leaves either the old journal or the new one,
//! never a mixture. The scan itself changes nothing.

use std::fs;
use std::io::{ErrorKind, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::crash_safe_mp4;
use crate::mp4_mux;

/// The product state folder the journal, the reviewed markers and the move
/// records live in, beside the replay and capture state.
const STATE_DIR: &str = "recording-recovery";
const JOURNAL_FILE: &str = "journal.json";
const REVIEWED_FILE: &str = "reviewed.json";
const MOVES_FILE: &str = "moves.json";
const REVIEW_DIR: &str = "review";

/// The decisions a recording offers, in the order the interface presents them.
pub(crate) const ACTIONS: [&str; 5] = ["list", "recover", "keep_partial", "discard", "restore"];

/// The fields one call to this operation carries.
const INPUT_FIELDS: [&str; 2] = ["action", "path"];

static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);
static SESSION_COUNTER: AtomicU64 = AtomicU64::new(0);

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn modified_unix_ms(path: &Path) -> u64 {
    fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// The folder the journal, the reviewed markers and the move records live in.
fn state_dir() -> PathBuf {
    crate::queue::home().join(STATE_DIR)
}

/// A session identifier: process, clock and counter, unique enough that two
/// recordings never share one and a reused file name is still traceable.
fn new_session() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let counter = SESSION_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!(
        "{:08x}{:013x}{:04x}",
        std::process::id() & 0xffff_ffff,
        nanos & 0x1f_ffff_ffff_ffff,
        counter & 0xffff
    )
}

/// Write one JSON document atomically: a uniquely named temporary file beside
/// the target, synchronized, then renamed over it. The directory is synced so
/// the rename itself survives a power loss.
fn write_json_atomic(dir: &Path, name: &str, value: &Value) -> Result<(), String> {
    fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let text = serde_json::to_string(value).map_err(|e| e.to_string())?;
    let counter = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
    let temporary = dir.join(format!(".{name}.{}.{}.tmp", std::process::id(), counter));
    let target = dir.join(name);
    {
        let mut file =
            fs::File::create(&temporary).map_err(|e| format!("{}: {e}", temporary.display()))?;
        file.write_all(text.as_bytes())
            .map_err(|e| format!("{}: {e}", temporary.display()))?;
        file.sync_all()
            .map_err(|e| format!("{}: {e}", temporary.display()))?;
    }
    fs::rename(&temporary, &target).map_err(|e| format!("{}: {e}", target.display()))?;
    if let Ok(directory) = fs::File::open(dir) {
        let _ = directory.sync_all();
    }
    Ok(())
}

/// One recording the journal still names as open.
#[derive(Debug, Clone, PartialEq, Eq)]
struct JournalEntry {
    session: String,
    path: String,
    container: String,
    started_unix_ms: u64,
}

impl JournalEntry {
    fn to_json(&self) -> Value {
        json!({
            "session": self.session,
            "path": self.path,
            "container": self.container,
            "started_unix_ms": self.started_unix_ms,
        })
    }

    fn from_json(value: &Value) -> Option<Self> {
        let obj = value.as_object()?;
        if obj.len() != 4 {
            return None;
        }
        let session = obj.get("session")?.as_str()?;
        let path = obj.get("path")?.as_str()?;
        let container = obj.get("container")?.as_str()?;
        if session.is_empty() || path.is_empty() || container.is_empty() {
            return None;
        }
        Some(Self {
            session: session.to_owned(),
            path: path.to_owned(),
            container: container.to_owned(),
            started_unix_ms: obj.get("started_unix_ms")?.as_u64()?,
        })
    }
}

/// A keep_partial decision: the partial file stays exactly as it is, and the
/// size and modification time name the state that was reviewed, so a file
/// that changes afterwards is prompted about again.
#[derive(Debug, Clone, PartialEq, Eq)]
struct ReviewedEntry {
    path: String,
    size_bytes: u64,
    modified_unix_ms: u64,
}

impl ReviewedEntry {
    fn to_json(&self) -> Value {
        json!({
            "path": self.path,
            "size_bytes": self.size_bytes,
            "modified_unix_ms": self.modified_unix_ms,
        })
    }

    fn from_json(value: &Value) -> Option<Self> {
        let obj = value.as_object()?;
        if obj.len() != 3 {
            return None;
        }
        let path = obj.get("path")?.as_str()?;
        if path.is_empty() {
            return None;
        }
        Some(Self {
            path: path.to_owned(),
            size_bytes: obj.get("size_bytes")?.as_u64()?,
            modified_unix_ms: obj.get("modified_unix_ms")?.as_u64()?,
        })
    }
}

/// A discard decision: the review area path the file was moved to and the
/// original path it came from, so the move can be undone.
#[derive(Debug, Clone, PartialEq, Eq)]
struct MoveEntry {
    path: String,
    review_path: String,
    moved_unix_ms: u64,
}

impl MoveEntry {
    fn to_json(&self) -> Value {
        json!({
            "path": self.path,
            "review_path": self.review_path,
            "moved_unix_ms": self.moved_unix_ms,
        })
    }

    fn from_json(value: &Value) -> Option<Self> {
        let obj = value.as_object()?;
        if obj.len() != 3 {
            return None;
        }
        let path = obj.get("path")?.as_str()?;
        let review_path = obj.get("review_path")?.as_str()?;
        if path.is_empty() || review_path.is_empty() {
            return None;
        }
        Some(Self {
            path: path.to_owned(),
            review_path: review_path.to_owned(),
            moved_unix_ms: obj.get("moved_unix_ms")?.as_u64()?,
        })
    }
}

/// Read one of the three state documents. A missing file is an empty list; a
/// document that fails to parse or carries an invalid shape is refused and
/// preserved untouched on disk rather than guessed at or silently overwritten.
fn read_entries<T>(name: &str, parse: fn(&Value) -> Option<T>) -> Result<Vec<T>, String> {
    let path = state_dir().join(name);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let document: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let Some(object) = document.as_object() else {
        return Err(format!(
            "{}: invalid state document shape (expected a JSON object with an \"entries\" array)",
            path.display()
        ));
    };
    if object.len() != 1 || !object.contains_key("entries") {
        return Err(format!(
            "{}: invalid state document shape (expected only an \"entries\" array)",
            path.display()
        ));
    }
    let Some(entries) = object.get("entries").and_then(Value::as_array) else {
        return Err(format!(
            "{}: invalid state document shape (\"entries\" must be a JSON array)",
            path.display()
        ));
    };
    let mut out = Vec::with_capacity(entries.len());
    for entry in entries {
        match parse(entry) {
            Some(entry) => out.push(entry),
            None => return Err(format!("{}: a malformed entry", path.display())),
        }
    }
    Ok(out)
}

fn write_entries<T>(name: &str, entries: &[T], to_json: fn(&T) -> Value) -> Result<(), String> {
    let value = json!({"entries": entries.iter().map(to_json).collect::<Vec<_>>()});
    write_json_atomic(&state_dir(), name, &value)
}

// Serialize read-modify-write across capture, CLI, and served processes.
// Kernel locks expire on process exit. Stale files alone never signal ownership.
fn state_lock(name: &str) -> Result<fs::File, String> {
    let dir = state_dir();
    fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join(name))
        .map_err(|e| format!("{name}: {e}"))?;
    let start = std::time::Instant::now();
    loop {
        match file.try_lock() {
            Ok(()) => return Ok(file),
            Err(fs::TryLockError::WouldBlock) if start.elapsed().as_secs() < 3 => {
                std::thread::sleep(std::time::Duration::from_millis(5))
            }
            Err(e) => return Err(format!("{name}: {e}")),
        }
    }
}

fn absolute_path(path: &Path) -> String {
    std::path::absolute(path)
        .unwrap_or_else(|_| path.to_owned())
        .to_string_lossy()
        .into_owned()
}

fn active(entry: &JournalEntry) -> bool {
    if !entry.session.bytes().all(|b| b.is_ascii_hexdigit()) {
        return false;
    }
    let path = state_dir().join(format!("{}.active", entry.session));
    fs::File::open(path)
        .is_ok_and(|file| matches!(file.try_lock(), Err(fs::TryLockError::WouldBlock)))
}

// A writer must still be protected when a damaged journal cannot accept
// new entries. Shared locks let readers see the owner path on Windows.
// Only a *live* lock counts, never the presence of a file after a crash.
fn live_paths() -> std::collections::BTreeSet<PathBuf> {
    use std::io::Read;
    let mut paths = std::collections::BTreeSet::new();
    let Ok(files) = fs::read_dir(state_dir()) else {
        return paths;
    };
    for file in files.flatten() {
        let path = file.path();
        if path.extension().is_none_or(|ext| ext != "active")
            || !file.file_type().is_ok_and(|kind| kind.is_file())
        {
            continue;
        }
        let Ok(mut lock) = fs::File::open(path) else {
            continue;
        };
        if matches!(lock.try_lock(), Err(fs::TryLockError::WouldBlock)) {
            let mut recorded = String::new();
            if lock.read_to_string(&mut recorded).is_ok() && !recorded.is_empty() {
                paths.insert(identity(Path::new(&recorded)));
            }
        }
    }
    paths
}

fn warn(error: String) {
    eprintln!("Recording recovery: {error}");
}

/// The owner keeps its session lock until the writer closes or the process
/// exits. Dropping without finishing leaves the current segment recoverable.
pub(crate) struct Recording {
    entry: JournalEntry,
    ownership: Option<fs::File>,
}

impl Recording {
    pub(crate) fn start(path: &Path, container: &str) -> Self {
        let entry = JournalEntry {
            session: new_session(),
            path: absolute_path(path),
            container: container.to_owned(),
            started_unix_ms: now_unix_ms(),
        };
        let mut recording = Self {
            entry,
            ownership: None,
        };
        recording.track_segment();
        recording
    }

    fn track_segment(&mut self) {
        self.ownership.take();
        let dir = state_dir();
        let path = dir.join(format!("{}.active", self.entry.session));
        self.ownership = fs::create_dir_all(dir)
            .and_then(|_| fs::write(&path, &self.entry.path))
            .and_then(|_| fs::File::open(&path))
            .and_then(|file| {
                file.try_lock_shared()?;
                Ok(file)
            })
            .map_err(|e| warn(format!("{}: {e}", path.display())))
            .ok();
        if let Err(error) = self.publish() {
            warn(error);
        }
    }

    fn publish(&self) -> Result<(), String> {
        let _lock = state_lock("journal.lock")?;
        let mut entries = read_entries(JOURNAL_FILE, JournalEntry::from_json)?;
        entries.retain(|e| e.path != self.entry.path && e.session != self.entry.session);
        entries.push(self.entry.clone());
        write_entries(JOURNAL_FILE, &entries, JournalEntry::to_json)
    }

    fn rotate(&mut self, next: &Path) {
        self.mark_clean_segment();
        self.entry.path = absolute_path(next);
        self.track_segment();
    }

    pub(crate) fn finish(&mut self) {
        self.mark_clean_segment();
        if let Err(error) = clear_journal(|e| e.session == self.entry.session) {
            warn(error);
        }
        self.release();
    }

    // A clean transport stream has no footer. A finished fragmented movie
    // intentionally retains its fragments. Remember the exact file state
    // so the directory scan does not undo the clean stop.
    fn mark_clean_segment(&self) {
        if matches!(self.entry.container.as_str(), "ts" | "fmp4") {
            let path = Path::new(&self.entry.path);
            let result = state_lock("decisions.lock").and_then(|_lock| mark_reviewed(path));
            if let Err(error) = result {
                warn(error);
            }
        }
    }

    fn release(&mut self) {
        if let Some(file) = self.ownership.take() {
            drop(file);
            let _ = fs::remove_file(state_dir().join(format!("{}.active", self.entry.session)));
        }
    }
}

impl Drop for Recording {
    fn drop(&mut self) {
        self.release();
    }
}

pub(crate) fn open_container(
    path: &Path,
    options: crate::container_recording::ContainerEncodeOptions,
) -> Result<crate::container_recording::ContainerMediaSink, String> {
    let container = options.container.key();
    let mut sink = crate::container_recording::ContainerMediaSink::create(path, options)?;
    let mut recording = Recording::start(path, container);
    sink.observe_segments(Box::new(move |next| match next {
        Some(path) => recording.rotate(path),
        None => recording.finish(),
    }));
    Ok(sink)
}

fn clear_journal(remove: impl Fn(&JournalEntry) -> bool) -> Result<bool, String> {
    let _lock = state_lock("journal.lock")?;
    let mut entries = read_entries(JOURNAL_FILE, JournalEntry::from_json)?;
    let before = entries.len();
    entries.retain(|entry| !remove(entry));
    if entries.len() == before {
        return Ok(false);
    }
    write_entries(JOURNAL_FILE, &entries, JournalEntry::to_json)?;
    Ok(true)
}

fn note_recording_stop(path: &Path) -> bool {
    let recorded = absolute_path(path);
    let target_id = identity(path);
    clear_journal(|entry| {
        let entry_path = Path::new(&entry.path);
        (identity(entry_path) == target_id || absolute_path(entry_path) == recorded)
            && !active(entry)
    })
    .map_err(warn)
    .unwrap_or(false)
}

pub(crate) fn is_active_recording(path: &Path) -> bool {
    let requested = identity(path);
    live_paths().contains(&requested)
        || read_entries(JOURNAL_FILE, JournalEntry::from_json)
            .unwrap_or_default()
            .iter()
            .any(|entry| active(entry) && identity(Path::new(&entry.path)) == requested)
}

/// Verify that an ISO BMFF (`mp4`/`mov`) recording recovered through any
/// product path (`crash_safe_recover`, MCP `recover_recording`,
/// `live_chapter_markers`, or `recording_recovery_prompt`) is a genuinely
/// finalized playable container, and reconcile its inactive journal entry
/// only when verification succeeds.
pub(crate) fn verify_and_reconcile_iso_recovery(path: &Path) -> Result<(bool, bool), String> {
    let _decision = state_lock("decisions.lock")?;
    let state = match inspect_iso(path) {
        Ok(state) => state,
        Err(_) => return Ok((false, false)),
    };
    if !state.finalized {
        return Ok((false, false));
    }
    if verify_recovered(path, &state.container).is_err() {
        return Ok((false, false));
    }
    let cleared = note_recording_stop(path);
    Ok((true, cleared))
}

/// Whether the launch prompt is enabled. The setting is read at every use;
/// a missing registry or a missing key leaves the prompt on, the built-in
/// default.
pub fn prompt_enabled() -> bool {
    crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|registry| registry.get_bool("recording.recovery_prompt_enabled").ok())
        .unwrap_or(true)
}

/// The directories the scan looks in for recordings the journal does not
/// name. The setting is a `;`-separated list of paths; an empty setting scans
/// the product's own recordings folder.
fn scan_dirs() -> Vec<PathBuf> {
    let configured = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|registry| registry.get_text("recording.recovery_scan_dirs").ok())
        .unwrap_or_default();
    let entries: Vec<PathBuf> = configured
        .split(';')
        .map(str::trim)
        .filter(|entry| !entry.is_empty())
        .map(PathBuf::from)
        .collect();
    if entries.is_empty() {
        vec![crate::queue::home()]
    } else {
        entries
    }
}

/// The review area discarded recordings are moved into. The setting names it;
/// an empty setting uses the product state folder's review directory.
fn review_dir() -> PathBuf {
    let configured = crate::engine_cli::runtime_settings()
        .ok()
        .and_then(|registry| registry.get_text("recording.recovery_review_dir").ok())
        .unwrap_or_default();
    let trimmed = configured.trim();
    if trimmed.is_empty() {
        state_dir().join(REVIEW_DIR)
    } else {
        PathBuf::from(trimmed)
    }
}

/// One track a recording carries.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrackListing {
    /// "video", "audio" or "other" for a track that is neither.
    pub kind: String,
    /// The codec the track is held in, named the way the container names it.
    pub codec: String,
    /// The track language, in the container's own form.
    pub language: String,
    /// How many samples the track holds.
    pub samples: u64,
    /// How long the track runs, in milliseconds.
    pub duration_ms: u64,
}

impl TrackListing {
    fn to_json(&self) -> Value {
        json!({
            "kind": self.kind,
            "codec": self.codec,
            "language": self.language,
            "samples": self.samples,
            "duration_ms": self.duration_ms,
        })
    }
}

/// What the scan found about one unfinished recording.
#[derive(Debug, Clone)]
pub struct UnfinishedRecording {
    /// Where the recording is.
    pub path: String,
    /// The container the recording is held in.
    pub container: String,
    /// "partial" while media is still missing, "uncertain_completion" when
    /// the file is complete but the stop was never recorded.
    pub state: String,
    pub size_bytes: u64,
    pub modified_unix_ms: u64,
    /// How much of the recording can be recovered, in milliseconds.
    pub duration_ms: u64,
    /// Whether a video track is present.
    pub video_track: bool,
    /// How many audio tracks the recording carries.
    pub audio_tracks: usize,
    /// Every track the recording carries.
    pub tracks: Vec<TrackListing>,
    /// The journal session, when the journal still names this recording.
    pub session: Option<String>,
    /// Whether the journal does not name this recording at all.
    pub orphan: bool,
}

impl UnfinishedRecording {
    fn to_json(&self) -> Value {
        json!({
            "path": self.path,
            "container": self.container,
            "state": self.state,
            "size_bytes": self.size_bytes,
            "modified_unix_ms": self.modified_unix_ms,
            "duration_ms": self.duration_ms,
            "video_track": self.video_track,
            "audio_tracks": self.audio_tracks,
            "tracks": self.tracks.iter().map(TrackListing::to_json).collect::<Vec<_>>(),
            "session": self.session,
            "orphan": self.orphan,
        })
    }
}

/// The container family and completion state of one file, read without
/// changing anything.
struct FileState {
    container: String,
    finalized: bool,
    duration_ms: u64,
    tracks: Vec<TrackListing>,
}

fn read_head(path: &Path, length: usize) -> Result<Vec<u8>, String> {
    use std::io::Read;
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut head = Vec::with_capacity(length);
    file.take(length as u64)
        .read_to_end(&mut head)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(head)
}

/// Whether the first bytes look like an ISO base media file: a first box with
/// a plausible size and a known box type at offset four.
fn iso_bmff_head(head: &[u8]) -> bool {
    if head.len() < 12 {
        return false;
    }
    let size = u32::from_be_bytes([head[0], head[1], head[2], head[3]]) as usize;
    if size < 8 || size > head.len() + 8 {
        return false;
    }
    matches!(
        &head[4..8],
        b"ftyp" | b"moov" | b"mdat" | b"free" | b"wide" | b"pnot" | b"skip"
    )
}

/// The MPEG-TS packet stride of a file: 188 bytes, or 192 with a sync byte
/// every 192. A file whose first packets do not line up is not a transport
/// stream.
fn ts_packet_stride(head: &[u8]) -> Option<usize> {
    [188, 192].into_iter().find(|&stride| {
        let offset = if stride == 192 && head.first() != Some(&0x47) {
            4
        } else {
            0
        };
        head.get(offset) == Some(&0x47) && head.get(offset + stride) == Some(&0x47)
    })
}

/// Name the container family of a file from its first bytes.
fn sniff_container(head: &[u8]) -> &'static str {
    if iso_bmff_head(head) {
        return "mp4";
    }
    if head.len() >= 4 && head[..4] == [0x1a, 0x45, 0xdf, 0xa3] {
        return "mkv";
    }
    if head.len() >= 4 && head[..4] == *b"FLV\x01" {
        return "flv";
    }
    if head.len() >= 12 && head[..4] == *b"RIFF" && head[8..12] == *b"AVI " {
        return "avi";
    }
    if head.len() >= 16
        && head[..16]
            == [
                0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0x00, 0xaa, 0x00, 0x62,
                0xce, 0x6c,
            ]
    {
        return "asf";
    }
    if ts_packet_stride(head).is_some() {
        return "ts";
    }
    "unknown"
}

/// Read the tracks and the completion state of an ISO base media file. The
/// crash-safe writer puts the movie header at the front, so an interrupted
/// recording and a finished one both parse; the fragment count tells them
/// apart.
fn inspect_iso(path: &Path) -> Result<FileState, String> {
    let probe = mp4_mux::probe_mp4(path)?;
    let summary = crash_safe_mp4::inspect(path).ok();
    let fragments = summary.as_ref().map_or(0, |summary| summary.fragments);
    let mut tracks = Vec::with_capacity(probe.tracks.len());
    for (index, info) in probe.tracks.iter().enumerate() {
        let kind = if info.handler == *b"vide" {
            "video"
        } else if info.handler == *b"soun" {
            "audio"
        } else {
            "other"
        };
        let (samples, duration_ms) = match summary.as_ref().and_then(|s| s.tracks.get(index)) {
            Some(track) => (u64::from(track.samples as u32), track.duration_ms),
            None => (0, info.duration_ms),
        };
        tracks.push(TrackListing {
            kind: kind.to_owned(),
            codec: if info.codec.is_empty() {
                "unknown".to_owned()
            } else {
                info.codec.clone()
            },
            language: info.language.clone(),
            samples,
            duration_ms,
        });
    }
    let duration_ms = if fragments > 0 {
        tracks
            .iter()
            .map(|track| track.duration_ms)
            .max()
            .unwrap_or(0)
    } else {
        probe.duration_ms.max(
            tracks
                .iter()
                .map(|track| track.duration_ms)
                .max()
                .unwrap_or(0),
        )
    };
    let total_samples: u64 = tracks.iter().map(|track| track.samples).sum();
    let finalized =
        fragments == 0 && probe.has_moov && (probe.duration_ms > 0 || total_samples > 0);
    let container = if probe.major_brand == "qt" {
        "mov"
    } else {
        "mp4"
    };
    Ok(FileState {
        container: container.to_owned(),
        finalized,
        duration_ms,
        tracks,
    })
}

/// Decode one EBML variable-size integer at `pos`. Returns the value, the
/// number of bytes the integer occupies, and whether the value is the "unknown
/// length" marker with every data bit set.
#[cfg_attr(not(test), allow(dead_code))]
fn ebml_vint(buf: &[u8], pos: usize, keep_marker: bool) -> Option<(u64, usize, bool)> {
    let first = *buf.get(pos)?;
    let mut width = 1usize;
    let mut marker = 0x80u8;
    while width < 8 && first & marker == 0 {
        marker >>= 1;
        width += 1;
    }
    if first == 0 || pos + width > buf.len() {
        return None;
    }
    let mut value = if keep_marker {
        u64::from(first)
    } else {
        u64::from(first) & !marker as u64
    };
    for index in 1..width {
        value = (value << 8) | u64::from(buf[pos + index]);
    }
    let unknown = value == (1u64 << (7 * width)) - 1;
    Some((value, width, unknown))
}

/// Read the tracks and the completion state of a Matroska file by streaming
/// EBML headers directly from disk through the active R16 memory budget.
/// The writer leaves the segment length unknown until a clean stop patches it,
/// so an unknown length names an interrupted recording.
fn inspect_mkv_with_cancel(path: &Path, cancel: &AtomicBool) -> Result<FileState, String> {
    let summary =
        disc_library::audio_track_splitter::mkv_audio::inspect_mkv_container_streaming(
            path, cancel,
        )?;
    let tracks = summary
        .tracks
        .into_iter()
        .map(|track| TrackListing {
            kind: track.kind,
            codec: track.codec,
            language: track.language,
            samples: 0,
            duration_ms: 0,
        })
        .collect();
    Ok(FileState {
        container: "mkv".to_owned(),
        finalized: summary.finalized,
        duration_ms: 0,
        tracks,
    })
}

fn inspect_mkv(path: &Path) -> Result<FileState, String> {
    inspect_mkv_with_cancel(path, &AtomicBool::new(false))
}

/// Return the first complete PSI section for this PID. The adaptation field,
/// pointer field, section length and trailing CRC belong to the same packet.
fn ts_section(buf: &[u8], stride: usize, pid: u16, table: u8) -> Option<&[u8]> {
    let prefix = if stride == 192 && buf.first() != Some(&0x47) {
        4
    } else {
        0
    };
    buf.chunks_exact(stride).find_map(|chunk| {
        let packet = &chunk[prefix..prefix + 188];
        if packet[0] != 0x47
            || packet[1] & 0xc0 != 0x40
            || packet[3] & 0x10 == 0
            || u16::from_be_bytes([packet[1] & 0x1f, packet[2]]) != pid
        {
            return None;
        }
        let start = if packet[3] & 0x20 == 0 {
            4
        } else {
            5 + usize::from(packet[4])
        };
        let pos = start + 1 + usize::from(*packet.get(start)?);
        let section = packet.get(pos..)?;
        if section.first() != Some(&table) || section.len() < 3 {
            return None;
        }
        let size = usize::from(u16::from_be_bytes([section[1] & 0x0f, section[2]]));
        section.get(..3 + size)?.get(..size.checked_sub(1)?)
    })
}

fn ts_tracks(buf: &[u8], stride: usize) -> Vec<TrackListing> {
    let mut tracks = Vec::new();
    let Some(pmt_pid) = ts_section(buf, stride, 0, 0)
        .and_then(|pat| pat.get(8..))
        .and_then(|programs| programs.chunks_exact(4).find(|p| p[..2] != [0, 0]))
        .map(|p| u16::from_be_bytes([p[2] & 0x1f, p[3]]))
    else {
        return tracks;
    };
    let Some(buf) = ts_section(buf, stride, pmt_pid, 2).filter(|p| p.len() >= 12) else {
        return tracks;
    };
    let mut cursor = 12 + usize::from(u16::from_be_bytes([buf[10] & 0x0f, buf[11]]));
    while cursor + 5 <= buf.len() {
        let stream_type = buf[cursor];
        let elementary_pid = (u16::from(buf[cursor + 1] & 0x1f) << 8) | u16::from(buf[cursor + 2]);
        let es_info_length =
            (u16::from(buf[cursor + 3] & 0x0f) << 8 | u16::from(buf[cursor + 4])) as usize;
        let Some(descriptors) = buf.get(cursor + 5..cursor + 5 + es_info_length) else {
            break;
        };
        let language = ts_stream_descriptor_language(descriptors);
        cursor += 5 + es_info_length;
        if elementary_pid == 0x1fff || elementary_pid == pmt_pid {
            continue;
        }
        let (kind, codec) = match stream_type {
            0x01 => ("video", "mpeg1".to_owned()),
            0x02 => ("video", "mpeg2".to_owned()),
            0x03 => ("audio", "mp1".to_owned()),
            0x04 => ("audio", "mp2".to_owned()),
            0x0f => ("audio", "mp4a".to_owned()),
            0x1b => ("video", "avc1".to_owned()),
            0x24 => ("video", "hevc".to_owned()),
            0x81 => ("audio", "ac3".to_owned()),
            0x00 | 0x05 | 0x06 => continue,
            other => ("other", format!("stream-0x{other:02x}")),
        };
        tracks.push(TrackListing {
            kind: kind.to_owned(),
            codec,
            language,
            samples: 0,
            duration_ms: 0,
        });
    }
    tracks
}

/// The ISO 639 language of a PMT stream descriptor, when one is present.
fn ts_stream_descriptor_language(descriptors: &[u8]) -> String {
    let mut pos = 0usize;
    while pos + 2 <= descriptors.len() {
        let tag = descriptors[pos];
        let length = usize::from(descriptors[pos + 1]);
        if pos + 2 + length > descriptors.len() {
            break;
        }
        if tag == 0x0a && length >= 3 {
            return String::from_utf8_lossy(&descriptors[pos + 2..pos + 5]).into_owned();
        }
        pos += 2 + length;
    }
    String::new()
}

/// Read the tracks and the completion state of a transport stream. A
/// transport stream carries no end marker, so the journal is the only signal
/// of a clean stop and an interrupted stream is reported partial.
fn inspect_ts(path: &Path) -> Result<FileState, String> {
    let head = read_head(path, 4 * 1024 * 1024)?;
    let stride = ts_packet_stride(&head).ok_or_else(|| {
        format!(
            "{}: the transport stream does not start on a packet boundary",
            path.display()
        )
    })?;
    let tracks = ts_tracks(&head, stride);
    Ok(FileState {
        container: "ts".to_owned(),
        finalized: false,
        duration_ms: 0,
        tracks,
    })
}

/// Read tag headers and only the payload needed to identify each track.
/// The initial previous-tag size follows DataOffset, and every tag has a
/// four-byte trailer. The high byte of the timestamp follows the low 24 bits.
fn flv_scan(path: &Path, full: bool) -> Result<(FileState, Option<u64>), String> {
    use std::io::{Read, Seek, SeekFrom};
    let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
    let length = file.metadata().map_err(|e| e.to_string())?.len();
    let mut header = [0; 9];
    file.read_exact(&mut header).map_err(|e| e.to_string())?;
    let offset = u32::from_be_bytes(header[5..9].try_into().unwrap());
    let mut pos = u64::from(offset)
        .checked_add(4)
        .ok_or_else(|| "FLV header offset overflow".to_owned())?;
    if &header[..4] != b"FLV\x01" || offset < 9 || pos > length {
        return Err("Invalid FLV header".into());
    }
    let mut tracks = Vec::<TrackListing>::new();
    let mut duration = None;
    let mut last_ms = 0;
    while pos + 15 <= length && (full || pos < 4 * 1024 * 1024) {
        file.seek(SeekFrom::Start(pos)).map_err(|e| e.to_string())?;
        let mut tag = [0; 11];
        file.read_exact(&mut tag).map_err(|e| e.to_string())?;
        let size = u32::from_be_bytes([0, tag[1], tag[2], tag[3]]) as u64;
        let stamp = u32::from_be_bytes([tag[7], tag[4], tag[5], tag[6]]) as u64;
        let payload = pos
            .checked_add(11)
            .ok_or_else(|| "FLV tag offset overflow".to_owned())?;
        let Some(next_pos) = payload.checked_add(size).and_then(|end| end.checked_add(4)) else {
            break;
        };
        pos = next_pos;
        if pos > length {
            break;
        }
        if size == 0 {
            continue;
        }
        if tag[0] == 0x12 && duration.is_none() {
            let size_usize = usize::try_from(size)
                .map_err(|_| "FLV script tag exceeds addressable memory".to_owned())?;
            let mut script_lease =
                disc_library::memory_budget::BudgetLease::reserve("flv-script-tag", size, false)?;
            let mut script = Vec::new();
            script
                .try_reserve_exact(size_usize)
                .map_err(|e| format!("Could not allocate FLV script tag ({size} bytes): {e}"))?;
            script.resize(size_usize, 0);
            let live_bytes = u64::try_from(script.capacity())
                .map_err(|_| "FLV script tag capacity overflow".to_owned())?;
            script_lease.resize("flv-script-tag", live_bytes, false)?;
            file.read_exact(&mut script).map_err(|e| e.to_string())?;
            duration =
                flv_duration_field(&script).map(|(at, seconds)| (payload + at as u64, seconds));
            drop(script);
            script_lease.release();
        } else if matches!(tag[0], 8 | 9) {
            last_ms = last_ms.max(stamp);
            let mut bytes = [0; 7];
            let count = size.min(7) as usize;
            file.read_exact(&mut bytes[..count])
                .map_err(|e| e.to_string())?;
            if tag[0] == 8
                && (bytes[0] >> 4) == disc_library::media_pipeline::flv_audio::SOUND_FORMAT_EX_HEADER
            {
                let size_usize = usize::try_from(size)
                    .map_err(|_| "FLV audio tag exceeds addressable memory".to_owned())?;
                let mut audio_lease = disc_library::memory_budget::BudgetLease::reserve(
                    "flv-audio-tag",
                    size,
                    false,
                )?;
                let mut audio_buf = Vec::new();
                audio_buf
                    .try_reserve_exact(size_usize)
                    .map_err(|e| format!("Could not allocate FLV audio tag ({size} bytes): {e}"))?;
                audio_buf.resize(size_usize, 0);
                let live_bytes = u64::try_from(audio_buf.capacity())
                    .map_err(|_| "FLV audio tag capacity overflow".to_owned())?;
                audio_lease.resize("flv-audio-tag", live_bytes, false)?;
                audio_buf[..count].copy_from_slice(&bytes[..count]);
                if size_usize > count {
                    file.read_exact(&mut audio_buf[count..])
                        .map_err(|e| e.to_string())?;
                }
                let parsed =
                    disc_library::media_pipeline::flv_audio::parse_enhanced_audio_tag_scoped(
                        &audio_buf,
                    );
                drop(audio_buf);
                audio_lease.release();
                match parsed? {
                    disc_library::media_pipeline::flv_audio::EnhancedAudioTagOutcome::Segments(
                        segments,
                    ) => {
                        for seg in segments {
                            let fourcc_label = match &seg.fourcc {
                                b"mp4a" => "mp4a",
                                b"Opus" => "opus",
                                b"fLaC" => "flac",
                                b".mp3" => "mp3",
                                b"ac-3" => "ac3",
                                _ => "unknown",
                            };
                            let track_tag = if seg.track_id > 0 {
                                format!("track-{}", seg.track_id)
                            } else {
                                String::new()
                            };
                            if !tracks.iter().any(|track| {
                                track.kind == "audio"
                                    && track.codec == fourcc_label
                                    && track.language == track_tag
                            }) {
                                tracks.push(TrackListing {
                                    kind: "audio".into(),
                                    codec: fourcc_label.into(),
                                    language: track_tag,
                                    samples: 0,
                                    duration_ms: 0,
                                });
                            }
                        }
                    }
                    disc_library::media_pipeline::flv_audio::EnhancedAudioTagOutcome::MalformedSequenceEnd(
                        _,
                    ) => {}
                }
                continue;
            }
            let (kind, codec, track_key) = if tag[0] == 8 {
                let sound_format = bytes[0] >> 4;
                (
                    "audio",
                    match sound_format {
                        0 => "pcm",
                        1 => "adpcm",
                        2 => "mp3",
                        3 => "pcmle",
                        4 => "ac3",
                        10 => "mp4a",
                        14 => "opus",
                        _ => "unknown",
                    },
                    Some(0u8),
                )
            } else if bytes[0] & 0x80 != 0 && count >= 5 && &bytes[1..5] == b"hvc1" {
                ("video", "hevc", None)
            } else if bytes[0] & 0x80 != 0 && count >= 5 && &bytes[1..5] == b"av01" {
                ("video", "av01", None)
            } else {
                (
                    "video",
                    match bytes[0] & 15 {
                        2 => "h263",
                        3 | 6 => "screen",
                        4 | 5 => "vp6",
                        7 => "avc1",
                        12 => "hevc",
                        _ => "unknown",
                    },
                    None,
                )
            };
            let track_tag = track_key
                .filter(|&id| id > 0)
                .map(|id| format!("track-{id}"))
                .unwrap_or_default();
            if !tracks.iter().any(|track| {
                track.kind == kind && track.codec == codec && track.language == track_tag
            }) {
                tracks.push(TrackListing {
                    kind: kind.into(),
                    codec: codec.into(),
                    language: track_tag,
                    samples: 0,
                    duration_ms: 0,
                });
            }
        }
    }
    let seconds = duration.map_or(0.0, |(_, value)| value);
    let finalized = seconds.is_finite() && seconds > 0.0;
    Ok((
        FileState {
            container: "flv".into(),
            tracks,
            finalized,
            duration_ms: if finalized {
                (seconds * 1000.0).round() as u64
            } else {
                last_ms
            },
        },
        duration.map(|(offset, _)| offset),
    ))
}

fn inspect_flv(path: &Path) -> Result<FileState, String> {
    flv_scan(path, false).map(|(state, _)| state)
}

/// Read the container family and the completion state of one file.
fn inspect_file(path: &Path) -> Result<FileState, String> {
    // Two sync bytes including the four-byte timestamp prefix of M2TS.
    let head = read_head(path, 384)?;
    match sniff_container(&head) {
        "mp4" => inspect_iso(path),
        "mkv" => inspect_mkv(path),
        "ts" => inspect_ts(path),
        "flv" => inspect_flv(path),
        other => Ok(FileState {
            container: other.to_owned(),
            finalized: false,
            duration_ms: 0,
            tracks: Vec::new(),
        }),
    }
}

fn identity(path: &Path) -> PathBuf {
    path.canonicalize().unwrap_or_else(|_| path.to_owned())
}

fn scan_entries<T>(
    name: &str,
    parse: fn(&Value) -> Option<T>,
    warnings: &mut Vec<String>,
) -> Vec<T> {
    read_entries(name, parse).unwrap_or_else(|error| {
        warnings.push(error);
        Vec::new()
    })
}

/// Inspect each file once, even when roots overlap. A broken entry must
/// neither hide other recordings nor turn an unreadable file into a success.
pub(crate) fn list() -> Result<Value, String> {
    use std::collections::{BTreeMap, BTreeSet};
    let mut warnings = Vec::new();
    let dirs = scan_dirs();
    let journal = scan_entries(JOURNAL_FILE, JournalEntry::from_json, &mut warnings);
    let reviewed = scan_entries(REVIEWED_FILE, ReviewedEntry::from_json, &mut warnings);
    let moves = scan_entries(MOVES_FILE, MoveEntry::from_json, &mut warnings);
    let mut excluded: BTreeSet<_> = moves
        .iter()
        .map(|m| identity(Path::new(&m.review_path)))
        .collect();
    excluded.extend(live_paths());
    let mut candidates = BTreeMap::new();
    for entry in journal {
        let path = PathBuf::from(&entry.path);
        let id = identity(&path);
        if active(&entry) {
            excluded.insert(id);
        } else if path.is_file() {
            candidates.insert(id, (path, Some(entry)));
        }
    }
    for directory in &dirs {
        let files = match fs::read_dir(directory) {
            Ok(files) => files,
            Err(e) if e.kind() == ErrorKind::NotFound => continue,
            Err(e) => {
                warnings.push(format!("{}: {e}", directory.display()));
                continue;
            }
        };
        for item in files {
            match item {
                Ok(file) if file.file_type().is_ok_and(|kind| kind.is_file()) => {
                    let path = file.path();
                    candidates.entry(identity(&path)).or_insert((path, None));
                }
                Err(e) => warnings.push(format!("{}: {e}", directory.display())),
                _ => {}
            }
        }
    }

    let mut recordings = Vec::new();
    for (id, (path, entry)) in candidates {
        if excluded.contains(&id) {
            continue;
        }
        let recorded = absolute_path(&path);
        let metadata = match fs::metadata(&path) {
            Ok(metadata) => metadata,
            Err(e) => {
                warnings.push(format!("{recorded}: {e}"));
                continue;
            }
        };
        let modified = modified_unix_ms(&path);
        if reviewed.iter().any(|mark| {
            mark.size_bytes == metadata.len()
                && mark.modified_unix_ms == modified
                && identity(Path::new(&mark.path)) == id
        }) {
            continue;
        }
        let state = match inspect_file(&path) {
            Ok(state) => state,
            Err(error) => {
                warnings.push(format!("{recorded}: {error}"));
                let Some(ref owner) = entry else { continue };
                FileState {
                    container: owner.container.clone(),
                    finalized: false,
                    duration_ms: 0,
                    tracks: vec![],
                }
            }
        };
        if entry.is_none()
            && (state.finalized
                || !matches!(
                    state.container.as_str(),
                    "mp4" | "mov" | "flv" | "ts" | "mkv"
                ))
        {
            continue;
        }
        let uncertain = state.finalized || (entry.is_none() && state.container == "ts");
        recordings.push(UnfinishedRecording {
            path: recorded,
            container: if state.container == "unknown" {
                entry
                    .as_ref()
                    .map(|e| e.container.clone())
                    .unwrap_or(state.container)
            } else {
                state.container
            },
            state: if uncertain {
                "uncertain_completion"
            } else {
                "partial"
            }
            .to_owned(),
            size_bytes: metadata.len(),
            modified_unix_ms: modified,
            duration_ms: state.duration_ms,
            video_track: state.tracks.iter().any(|track| track.kind == "video"),
            audio_tracks: state
                .tracks
                .iter()
                .filter(|track| track.kind == "audio")
                .count(),
            tracks: state.tracks,
            orphan: entry.is_none(),
            session: entry.map(|e| e.session),
        });
    }
    recordings.sort_by(|a, b| a.path.cmp(&b.path));
    warnings.sort();
    Ok(json!({
        "action": "list",
        "prompt_enabled": prompt_enabled(),
        "scan_dirs": dirs,
        "review_dir": review_dir(),
        "recordings": recordings.iter().map(UnfinishedRecording::to_json).collect::<Vec<_>>(),
        "count": recordings.len(),
        "warnings": warnings,
    }))
}

struct MediaPlayability {
    duration_ms: u64,
    video_frames: u64,
    audio_frames: u64,
}

/// Reusable R16-budgeted packet buffer for streaming FLV tag payloads directly
/// from disk with fallible allocations and cooperative cancellation.
struct FlvPacketBuffer {
    buf: Vec<u8>,
    lease: disc_library::memory_budget::BudgetLease,
}

impl FlvPacketBuffer {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            lease: disc_library::memory_budget::BudgetLease::empty(),
        }
    }

    fn read_tag(
        &mut self,
        reader: &mut std::io::BufReader<fs::File>,
        offset: u64,
        len: u64,
        cancel: &AtomicBool,
    ) -> Result<&[u8], String> {
        use std::io::{Read, Seek, SeekFrom};
        if cancel.load(Ordering::Acquire) {
            return Err("FLV playability check cancelled".into());
        }
        let len_usize = usize::try_from(len)
            .map_err(|_| format!("FLV tag payload ({len} bytes) exceeds addressable memory"))?;
        if self.buf.capacity() > len_usize.saturating_mul(4).max(65_536) {
            self.buf = Vec::new();
            self.lease.release();
        }
        if len_usize > self.buf.capacity() {
            let needed = u64::try_from(len_usize)
                .map_err(|_| "FLV tag payload byte count overflow".to_owned())?;
            self.lease.resize("flv-tag-payload", needed, false)?;
            self.buf.clear();
            self.buf
                .try_reserve_exact(len_usize)
                .map_err(|e| format!("Could not allocate FLV tag payload ({len} bytes): {e}"))?;
            let live = u64::try_from(self.buf.capacity())
                .map_err(|_| "FLV tag payload capacity overflow".to_owned())?;
            self.lease.resize("flv-tag-payload", live, false)?;
        }
        self.buf.resize(len_usize, 0);
        reader
            .seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Seek FLV tag payload at {offset}: {e}"))?;
        reader
            .read_exact(&mut self.buf)
            .map_err(|e| format!("Read FLV tag payload at {offset}: {e}"))?;
        Ok(&self.buf)
    }
}

/// Verify that an FLV file parses cleanly end-to-end and that its video and
/// audio streams decode through the product's own pure-Rust decoders under the
/// active R16 memory budget with cooperative cancellation.
///
/// Header-only files, truncated tags, unsupported/undecodable codecs, samples
/// preceding decoder configuration, corrupt bitstreams, and zero-frame streams
/// are refused so recovery never certifies an unplayable FLV.
fn verify_flv_playable_with_cancel(
    path: &Path,
    cancel: &AtomicBool,
) -> Result<MediaPlayability, String> {
    use std::io::{BufReader, Read, Seek, SeekFrom};
    if cancel.load(Ordering::Acquire) {
        return Err(format!("{}: FLV playability check cancelled", path.display()));
    }
    let file = fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let mut reader = BufReader::new(file);
    let mut header = [0u8; 9];
    reader
        .read_exact(&mut header)
        .map_err(|_| format!("{}: truncated FLV header", path.display()))?;
    if &header[..4] != b"FLV\x01" {
        return Err(format!(
            "{}: the file does not start with an FLV header",
            path.display()
        ));
    }
    let data_offset = u32::from_be_bytes([header[5], header[6], header[7], header[8]]);
    let mut pos = u64::from(data_offset)
        .checked_add(4)
        .ok_or_else(|| format!("{}: FLV header offset overflow", path.display()))?;
    if data_offset < 9 || pos > file_len {
        return Err(format!("{}: invalid FLV header data offset", path.display()));
    }

    let mut packet_buf = FlvPacketBuffer::new();
    let mut avc_decoder: Option<disc_library::media_pipeline::h264::BaselineH264Decoder> = None;
    let mut flv1_decoder: Option<disc_library::media_pipeline::flv1::Flv1Decoder> = None;
    let mut av1_decoder: Option<disc_library::media_pipeline::av1::SoftwareAv1Decoder> = None;
    let mut hvcc: Option<Vec<u8>> = None;
    let mut hvcc_lease = disc_library::memory_budget::BudgetLease::empty();
    let mut hevc_gop: Vec<Vec<u8>> = Vec::new();
    let mut hevc_gop_bytes: u64 = 0;
    let mut hevc_gop_lease = disc_library::memory_budget::BudgetLease::empty();
    let mut aac_decoder: Option<(
        disc_library::media_pipeline::aac_lc::AacLcStreamDecoder,
        usize,
        Vec<f32>,
        disc_library::memory_budget::BudgetLease,
    )> = None;
    let mut ex_aac_decoders: std::collections::BTreeMap<
        u8,
        (
            disc_library::media_pipeline::aac_lc::AacLcStreamDecoder,
            usize,
            Vec<f32>,
            disc_library::memory_budget::BudgetLease,
        ),
    > = std::collections::BTreeMap::new();
    let mut pcm_descriptor: Option<(u8, usize, usize, u32)> = None;
    let mut video_dims: Option<(usize, usize)> = None;
    let mut saw_video_tag = false;
    let mut video_frames: u64 = 0;
    let mut audio_frames: u64 = 0;
    let mut first_video_ts_ms: Option<u64> = None;
    let mut last_video_ts_ms: u64 = 0;
    let mut last_media_ts_ms: u64 = 0;

    let check_dims = |video_dims: &mut Option<(usize, usize)>, w: usize, h: usize| -> Result<(), String> {
        if w == 0 || h == 0 {
            return Err("FLV video sample decoded to an empty picture".into());
        }
        if video_dims.is_some_and(|prev| prev != (w, h)) {
            return Err("FLV picture dimensions change within source".into());
        }
        *video_dims = Some((w, h));
        Ok(())
    };

    let flush_hevc_gop = |hvcc: &Option<Vec<u8>>,
                          hevc_gop: &mut Vec<Vec<u8>>,
                          hevc_gop_bytes: &mut u64,
                          hevc_gop_lease: &mut disc_library::memory_budget::BudgetLease,
                          video_dims: &mut Option<(usize, usize)>,
                          video_frames: &mut u64|
     -> Result<(), String> {
        if hevc_gop.is_empty() {
            return Ok(());
        }
        let cfg = hvcc
            .as_deref()
            .ok_or_else(|| "FLV HEVC sample precedes decoder configuration".to_owned())?;
        let (w, h, pics) = disc_library::media_pipeline::hevc::decode_hvcc_samples(cfg, hevc_gop)?;
        if pics.is_empty() || pics.iter().any(|pic| pic.is_empty()) {
            return Err("FLV HEVC sample decoded to an empty picture".into());
        }
        check_dims(video_dims, w, h)?;
        *video_frames = video_frames
            .checked_add(pics.len() as u64)
            .ok_or_else(|| "FLV video frame count overflow".to_owned())?;
        hevc_gop.clear();
        *hevc_gop_bytes = 0;
        hevc_gop_lease.release();
        Ok(())
    };

    let push_hevc_sample = |sample: &[u8],
                            keyframe: bool,
                            hvcc: &Option<Vec<u8>>,
                            hevc_gop: &mut Vec<Vec<u8>>,
                            hevc_gop_bytes: &mut u64,
                            hevc_gop_lease: &mut disc_library::memory_budget::BudgetLease,
                            video_dims: &mut Option<(usize, usize)>,
                            video_frames: &mut u64|
     -> Result<(), String> {
        if hvcc.is_none() {
            return Err("FLV HEVC sample precedes decoder configuration".into());
        }
        if sample.is_empty() {
            return Err("Empty FLV HEVC video sample".into());
        }
        if keyframe && !hevc_gop.is_empty() {
            flush_hevc_gop(
                hvcc,
                hevc_gop,
                hevc_gop_bytes,
                hevc_gop_lease,
                video_dims,
                video_frames,
            )?;
        }
        let sample_len = u64::try_from(sample.len())
            .map_err(|_| "FLV HEVC sample byte count overflow".to_owned())?;
        let next_bytes = hevc_gop_bytes
            .checked_add(sample_len)
            .ok_or_else(|| "FLV HEVC GOP byte count overflow".to_owned())?;
        hevc_gop_lease.resize("flv-hevc-gop", next_bytes, false)?;
        let mut owned = Vec::new();
        owned
            .try_reserve_exact(sample.len())
            .map_err(|e| format!("Could not allocate FLV HEVC sample ({} bytes): {e}", sample.len()))?;
        owned.extend_from_slice(sample);
        hevc_gop.push(owned);
        *hevc_gop_bytes = next_bytes;
        Ok(())
    };

    let mut tag_hdr = [0u8; 11];
    while pos < file_len {
        if cancel.load(Ordering::Acquire) {
            return Err(format!("{}: FLV playability check cancelled", path.display()));
        }
        let body_off = pos
            .checked_add(11)
            .ok_or_else(|| "FLV tag offset overflow".to_owned())?;
        if body_off > file_len {
            return Err("Truncated FLV tag header".into());
        }
        reader
            .seek(SeekFrom::Start(pos))
            .map_err(|e| format!("Seek FLV tag at {pos}: {e}"))?;
        reader
            .read_exact(&mut tag_hdr)
            .map_err(|_| "Truncated FLV tag header".to_owned())?;
        let tag_type = tag_hdr[0];
        if !matches!(tag_type, 8 | 9 | 18) {
            return Err(format!("Unsupported or invalid FLV tag type 0x{tag_type:02x}"));
        }
        let body_len = u64::from(u32::from_be_bytes([0, tag_hdr[1], tag_hdr[2], tag_hdr[3]]));
        let ts_ms = u64::from(u32::from_be_bytes([
            tag_hdr[7],
            tag_hdr[4],
            tag_hdr[5],
            tag_hdr[6],
        ]));
        let body_end = body_off
            .checked_add(body_len)
            .ok_or_else(|| "FLV tag size overflow".to_owned())?;
        let next_pos = body_end
            .checked_add(4)
            .ok_or_else(|| "FLV tag alignment overflow".to_owned())?;
        if body_end > file_len {
            return Err("Truncated FLV tag payload".into());
        }
        if next_pos > file_len {
            return Err("Truncated FLV previous-tag size".into());
        }

        if tag_type == 9 {
            saw_video_tag = true;
            if body_len == 0 {
                return Err("Empty FLV video tag".into());
            }
            let payload = packet_buf.read_tag(&mut reader, body_off, body_len, cancel)?;
            let flags = payload[0];
            let is_ex = (flags & 0x80) != 0;
            if !is_ex {
                let frame_type = (flags >> 4) & 0x07;
                let codec_id = flags & 0x0f;
                if frame_type != 5 {
                    match codec_id {
                        7 => {
                            if payload.len() < 5 {
                                return Err("Truncated FLV AVC video tag".into());
                            }
                            match payload[1] {
                                0 => {
                                    avc_decoder = Some(
                                        disc_library::media_pipeline::h264::BaselineH264Decoder::from_avcc(
                                            &payload[5..],
                                        )?,
                                    );
                                }
                                1 => {
                                    let dec = avc_decoder
                                        .as_mut()
                                        .ok_or("FLV AVC sample precedes decoder configuration")?;
                                    let pic = dec.decode_avcc_sample(&payload[5..])?;
                                    if pic.y.is_empty() {
                                        return Err("FLV AVC sample decoded to an empty picture".into());
                                    }
                                    check_dims(&mut video_dims, pic.width, pic.height)?;
                                    video_frames = video_frames
                                        .checked_add(1)
                                        .ok_or("FLV video frame count overflow")?;
                                    if first_video_ts_ms.is_none() {
                                        first_video_ts_ms = Some(ts_ms);
                                    }
                                    last_video_ts_ms = ts_ms;
                                    last_media_ts_ms = last_media_ts_ms.max(ts_ms);
                                }
                                2 => {}
                                _ => return Err("Unsupported FLV AVC packet type".into()),
                            }
                        }
                        2 => {
                            if payload.len() < 2 {
                                return Err("Truncated FLV1 video tag".into());
                            }
                            let dec = flv1_decoder.get_or_insert_with(
                                disc_library::media_pipeline::flv1::Flv1Decoder::new,
                            );
                            let pic = dec.decode_frame(&payload[1..])?;
                            if pic.y.is_empty() {
                                return Err("FLV1 sample decoded to an empty picture".into());
                            }
                            check_dims(&mut video_dims, pic.width, pic.height)?;
                            video_frames = video_frames
                                .checked_add(1)
                                .ok_or("FLV video frame count overflow")?;
                            if first_video_ts_ms.is_none() {
                                first_video_ts_ms = Some(ts_ms);
                            }
                            last_video_ts_ms = ts_ms;
                            last_media_ts_ms = last_media_ts_ms.max(ts_ms);
                        }
                        12 => {
                            if payload.len() < 5 {
                                return Err("Truncated FLV HEVC video tag".into());
                            }
                            match payload[1] {
                                0 => {
                                    flush_hevc_gop(
                                        &hvcc,
                                        &mut hevc_gop,
                                        &mut hevc_gop_bytes,
                                        &mut hevc_gop_lease,
                                        &mut video_dims,
                                        &mut video_frames,
                                    )?;
                                    let cfg = &payload[5..];
                                    if cfg.is_empty() {
                                        return Err("Empty FLV HEVC decoder configuration".into());
                                    }
                                    let cfg_len = u64::try_from(cfg.len())
                                        .map_err(|_| "FLV HEVC config size overflow".to_owned())?;
                                    hvcc_lease.resize("flv-hevc-config", cfg_len, false)?;
                                    let mut owned = Vec::new();
                                    owned
                                        .try_reserve_exact(cfg.len())
                                        .map_err(|e| format!("Could not allocate FLV HEVC config: {e}"))?;
                                    owned.extend_from_slice(cfg);
                                    hvcc = Some(owned);
                                }
                                1 => {
                                    push_hevc_sample(
                                        &payload[5..],
                                        frame_type == 1,
                                        &hvcc,
                                        &mut hevc_gop,
                                        &mut hevc_gop_bytes,
                                        &mut hevc_gop_lease,
                                        &mut video_dims,
                                        &mut video_frames,
                                    )?;
                                    if first_video_ts_ms.is_none() {
                                        first_video_ts_ms = Some(ts_ms);
                                    }
                                    last_video_ts_ms = ts_ms;
                                    last_media_ts_ms = last_media_ts_ms.max(ts_ms);
                                }
                                2 => {
                                    flush_hevc_gop(
                                        &hvcc,
                                        &mut hevc_gop,
                                        &mut hevc_gop_bytes,
                                        &mut hevc_gop_lease,
                                        &mut video_dims,
                                        &mut video_frames,
                                    )?;
                                }
                                _ => return Err("Unsupported FLV HEVC packet type".into()),
                            }
                        }
                        other => return Err(format!("Unsupported FLV video codec {other}")),
                    }
                }
            } else {
                if payload.len() < 5 {
                    return Err("Truncated Enhanced FLV video tag".into());
                }
                let frame_type = (flags >> 4) & 0x07;
                let pkt_type = flags & 0x0f;
                let fourcc = &payload[1..5];
                if fourcc == b"hvc1" {
                    match pkt_type {
                        0 => {
                            flush_hevc_gop(
                                &hvcc,
                                &mut hevc_gop,
                                &mut hevc_gop_bytes,
                                &mut hevc_gop_lease,
                                &mut video_dims,
                                &mut video_frames,
                            )?;
                            let cfg = &payload[5..];
                            if cfg.is_empty() {
                                return Err("Empty Enhanced FLV HEVC decoder configuration".into());
                            }
                            let cfg_len = u64::try_from(cfg.len())
                                .map_err(|_| "Enhanced FLV HEVC config size overflow".to_owned())?;
                            hvcc_lease.resize("flv-hevc-config", cfg_len, false)?;
                            let mut owned = Vec::new();
                            owned
                                .try_reserve_exact(cfg.len())
                                .map_err(|e| format!("Could not allocate FLV HEVC config: {e}"))?;
                            owned.extend_from_slice(cfg);
                            hvcc = Some(owned);
                        }
                        1 => {
                            if payload.len() <= 8 {
                                return Err("Truncated Enhanced FLV HEVC coded frame".into());
                            }
                            push_hevc_sample(
                                &payload[8..],
                                frame_type == 1,
                                &hvcc,
                                &mut hevc_gop,
                                &mut hevc_gop_bytes,
                                &mut hevc_gop_lease,
                                &mut video_dims,
                                &mut video_frames,
                            )?;
                            if first_video_ts_ms.is_none() {
                                first_video_ts_ms = Some(ts_ms);
                            }
                            last_video_ts_ms = ts_ms;
                            last_media_ts_ms = last_media_ts_ms.max(ts_ms);
                        }
                        3 => {
                            if payload.len() <= 5 {
                                return Err("Truncated Enhanced FLV HEVC coded frame".into());
                            }
                            push_hevc_sample(
                                &payload[5..],
                                frame_type == 1,
                                &hvcc,
                                &mut hevc_gop,
                                &mut hevc_gop_bytes,
                                &mut hevc_gop_lease,
                                &mut video_dims,
                                &mut video_frames,
                            )?;
                            if first_video_ts_ms.is_none() {
                                first_video_ts_ms = Some(ts_ms);
                            }
                            last_video_ts_ms = ts_ms;
                            last_media_ts_ms = last_media_ts_ms.max(ts_ms);
                        }
                        2 => {
                            flush_hevc_gop(
                                &hvcc,
                                &mut hevc_gop,
                                &mut hevc_gop_bytes,
                                &mut hevc_gop_lease,
                                &mut video_dims,
                                &mut video_frames,
                            )?;
                        }
                        4 => {}
                        _ => {
                            return Err(format!(
                                "Unsupported Enhanced FLV HEVC packet type {pkt_type}"
                            ))
                        }
                    }
                } else if fourcc == b"av01" {
                    match pkt_type {
                        0 => {
                            let cfg = &payload[5..];
                            let dec =
                                disc_library::media_pipeline::av1::SoftwareAv1Decoder::from_av1c(
                                    cfg,
                                )
                                .or_else(|_| {
                                    disc_library::media_pipeline::av1::SoftwareAv1Decoder::from_sequence_obu(
                                        cfg,
                                    )
                                })?;
                            av1_decoder = Some(dec);
                        }
                        1 | 3 => {
                            let sample = &payload[5..];
                            if sample.is_empty() {
                                return Err("Empty Enhanced FLV AV1 coded frame".into());
                            }
                            if av1_decoder.is_none() {
                                av1_decoder = Some(
                                    disc_library::media_pipeline::av1::SoftwareAv1Decoder::from_sequence_obu(
                                        sample,
                                    )
                                    .map_err(|_| {
                                        "FLV AV1 sample precedes decoder configuration".to_owned()
                                    })?,
                                );
                            }
                            let pics = av1_decoder
                                .as_mut()
                                .unwrap()
                                .decode_temporal_unit(sample)?;
                            if pics.is_empty() {
                                return Err("FLV AV1 sample decoded to no pictures".into());
                            }
                            for pic in &pics {
                                if pic.y.is_empty() {
                                    return Err("FLV AV1 sample decoded to an empty picture".into());
                                }
                                check_dims(&mut video_dims, pic.width, pic.height)?;
                            }
                            video_frames = video_frames
                                .checked_add(pics.len() as u64)
                                .ok_or("FLV video frame count overflow")?;
                            if first_video_ts_ms.is_none() {
                                first_video_ts_ms = Some(ts_ms);
                            }
                            last_video_ts_ms = ts_ms;
                            last_media_ts_ms = last_media_ts_ms.max(ts_ms);
                        }
                        2 | 4 => {}
                        _ => {
                            return Err(format!(
                                "Unsupported Enhanced FLV AV1 packet type {pkt_type}"
                            ))
                        }
                    }
                } else {
                    return Err("Unsupported Enhanced FLV video codec".into());
                }
            }
        } else if tag_type == 8 {
            if body_len == 0 {
                return Err("Empty FLV audio tag".into());
            }
            let payload = packet_buf.read_tag(&mut reader, body_off, body_len, cancel)?;
            let flags = payload[0];
            let format = flags >> 4;
            let bits = if flags & 2 != 0 { 16usize } else { 8usize };
            let channels = if flags & 1 != 0 { 2usize } else { 1usize };
            let rate = [5512u32, 11025, 22050, 44100][usize::from((flags >> 2) & 3)];
            match format {
                10 => {
                    if payload.len() < 2 {
                        return Err("Truncated FLV AAC audio tag".into());
                    }
                    if pcm_descriptor.is_some() {
                        return Err("FLV mixes incompatible audio tracks".into());
                    }
                    match payload[1] {
                        0 => {
                            let (aac_rate, aac_ch) =
                                disc_library::media_pipeline::aac_lc::validate_aac_lc_config(
                                    &payload[2..],
                                )?;
                            let ch = usize::from(aac_ch);
                            let dec =
                                disc_library::media_pipeline::aac_lc::AacLcStreamDecoder::new(
                                    ch, aac_rate,
                                )?;
                            let state_bytes = dec.state_bytes();
                            let scratch_samples = 1024usize
                                .checked_mul(ch)
                                .ok_or("FLV AAC scratch size overflow")?;
                            let scratch_bytes = u64::try_from(
                                scratch_samples
                                    .checked_mul(std::mem::size_of::<f32>())
                                    .ok_or("FLV AAC scratch byte count overflow")?,
                            )
                            .map_err(|_| "FLV AAC scratch byte count overflow".to_owned())?;
                            let total_bytes = state_bytes
                                .checked_add(scratch_bytes)
                                .ok_or("FLV AAC decoder byte count overflow")?;
                            let lease = disc_library::memory_budget::BudgetLease::reserve(
                                "flv-aac-decoder",
                                total_bytes,
                                false,
                            )?;
                            let mut scratch = Vec::new();
                            scratch
                                .try_reserve_exact(scratch_samples)
                                .map_err(|e| format!("Could not allocate FLV AAC scratch: {e}"))?;
                            aac_decoder = Some((dec, ch, scratch, lease));
                        }
                        1 => {
                            let (dec, ch, scratch, _) = aac_decoder
                                .as_mut()
                                .ok_or("FLV AAC sample precedes decoder configuration")?;
                            scratch.clear();
                            dec.decode_frame(&payload[2..], scratch)?;
                            if scratch.is_empty() || scratch.len() % *ch != 0 {
                                return Err("FLV AAC sample decoded to empty audio".into());
                            }
                            audio_frames = audio_frames
                                .checked_add((scratch.len() / *ch) as u64)
                                .ok_or("FLV audio frame count overflow")?;
                            last_media_ts_ms = last_media_ts_ms.max(ts_ms);
                        }
                        _ => return Err("Invalid FLV AAC packet type".into()),
                    }
                }
                0 | 3 => {
                    if aac_decoder.is_some() {
                        return Err("FLV mixes incompatible audio tracks".into());
                    }
                    let desc = (format, bits, channels, rate);
                    if pcm_descriptor.is_some_and(|prior| prior != desc) {
                        return Err("FLV audio format changes within source".into());
                    }
                    pcm_descriptor = Some(desc);
                    let pcm_bytes = &payload[1..];
                    let frame_bytes = (bits / 8) * channels;
                    if pcm_bytes.is_empty() || pcm_bytes.len() % frame_bytes != 0 {
                        return Err("FLV sound channel alignment mismatch".into());
                    }
                    audio_frames = audio_frames
                        .checked_add((pcm_bytes.len() / frame_bytes) as u64)
                        .ok_or("FLV audio frame count overflow")?;
                    last_media_ts_ms = last_media_ts_ms.max(ts_ms);
                }
                2 => {
                    if payload.len() <= 1 {
                        return Err("Empty FLV MP3 audio tag".into());
                    }
                    let pcm =
                        disc_library::audio_codecs::mpeg_audio::decode_mpeg_audio(&payload[1..])?;
                    if pcm.frames() == 0 {
                        return Err("FLV MP3 audio tag decoded to zero frames".into());
                    }
                    audio_frames = audio_frames
                        .checked_add(pcm.frames() as u64)
                        .ok_or("FLV audio frame count overflow")?;
                    last_media_ts_ms = last_media_ts_ms.max(ts_ms);
                }
                9 => {
                    use disc_library::media_pipeline::flv_audio::{
                        format_fourcc, parse_enhanced_audio_tag_scoped, EnhancedAudioTagOutcome,
                        AUDIO_PACKET_CODED_FRAMES, AUDIO_PACKET_MULTICHANNEL_CONFIG,
                        AUDIO_PACKET_SEQUENCE_END, AUDIO_PACKET_SEQUENCE_START,
                    };
                    let segments = match parse_enhanced_audio_tag_scoped(&payload)? {
                        EnhancedAudioTagOutcome::Segments(segments) => segments,
                        EnhancedAudioTagOutcome::MalformedSequenceEnd(_) => Vec::new(),
                    };
                    for seg in segments {
                        let body = &payload[seg.body_offset..seg.body_offset + seg.body_len];
                        if &seg.fourcc != b"mp4a" {
                            return Err(format!(
                                "Unsupported Enhanced FLV audio codec {}",
                                format_fourcc(seg.fourcc)
                            ));
                        }
                        match seg.packet_type {
                            AUDIO_PACKET_SEQUENCE_START => {
                                let (aac_rate, aac_ch) =
                                    disc_library::media_pipeline::aac_lc::validate_aac_lc_config(
                                        body,
                                    )?;
                                let ch = usize::from(aac_ch);
                                let dec =
                                    disc_library::media_pipeline::aac_lc::AacLcStreamDecoder::new(
                                        ch, aac_rate,
                                    )?;
                                let state_bytes = dec.state_bytes();
                                // ISO/IEC 14496-3 AAC-LC frame length is 1024 samples per channel.
                                let scratch_samples = 1024usize
                                    .checked_mul(ch)
                                    .ok_or("FLV AAC scratch size overflow")?;
                                let scratch_bytes = u64::try_from(
                                    scratch_samples
                                        .checked_mul(std::mem::size_of::<f32>())
                                        .ok_or("FLV AAC scratch byte count overflow")?,
                                )
                                .map_err(|_| "FLV AAC scratch byte count overflow".to_owned())?;
                                let total_bytes = state_bytes
                                    .checked_add(scratch_bytes)
                                    .ok_or("FLV AAC decoder byte count overflow")?;
                                let lease = disc_library::memory_budget::BudgetLease::reserve(
                                    "flv-ex-aac-decoder",
                                    total_bytes,
                                    false,
                                )?;
                                let mut scratch = Vec::new();
                                scratch
                                    .try_reserve_exact(scratch_samples)
                                    .map_err(|e| {
                                        format!("Could not allocate FLV AAC scratch: {e}")
                                    })?;
                                ex_aac_decoders.insert(seg.track_id, (dec, ch, scratch, lease));
                            }
                            AUDIO_PACKET_CODED_FRAMES => {
                                let (dec, ch, scratch, _) = ex_aac_decoders
                                    .get_mut(&seg.track_id)
                                    .ok_or("Enhanced FLV AAC sample precedes decoder configuration")?;
                                scratch.clear();
                                dec.decode_frame(body, scratch)?;
                                if scratch.is_empty() || scratch.len() % *ch != 0 {
                                    return Err(
                                        "Enhanced FLV AAC sample decoded to empty audio".into(),
                                    );
                                }
                                audio_frames = audio_frames
                                    .checked_add((scratch.len() / *ch) as u64)
                                    .ok_or("FLV audio frame count overflow")?;
                                last_media_ts_ms = last_media_ts_ms.max(ts_ms);
                            }
                            AUDIO_PACKET_SEQUENCE_END | AUDIO_PACKET_MULTICHANNEL_CONFIG => {}
                            other => {
                                return Err(format!(
                                    "Invalid Enhanced FLV AAC packet type {other}"
                                ));
                            }
                        }
                    }
                }
                other => return Err(format!("Unsupported FLV audio codec {other}")),
            }
        }
        pos = next_pos;
    }

    flush_hevc_gop(
        &hvcc,
        &mut hevc_gop,
        &mut hevc_gop_bytes,
        &mut hevc_gop_lease,
        &mut video_dims,
        &mut video_frames,
    )?;

    if saw_video_tag && video_frames == 0 {
        return Err("FLV video track contains no decodable frames".into());
    }
    if video_frames == 0 && audio_frames == 0 {
        return Err("FLV contains no decodable video or audio frames".into());
    }
    if video_frames > 1 && last_video_ts_ms <= first_video_ts_ms.unwrap_or(0) {
        return Err("FLV frame timestamps do not advance".into());
    }

    Ok(MediaPlayability {
        duration_ms: last_media_ts_ms,
        video_frames,
        audio_frames,
    })
}

/// Verify that a Matroska file holds genuinely playable, decodable media using
/// the product's own pure-Rust decoders:
/// - If a video track is declared, at least one video frame must demux and
///   decode to a non-empty picture.
/// - Otherwise, if an audio track is declared, audio packets stream through the
///   active R16 memory budget with fallible allocations and cooperative
///   cancellation, proving real decodable PCM samples without whole-file reads.
/// - Container headers, tracks without samples, unknown codecs, or corrupt
///   bitstreams are refused.
fn verify_mkv_playable_with_cancel(
    path: &Path,
    cancel: &AtomicBool,
) -> Result<MediaPlayability, String> {
    if cancel.load(Ordering::Acquire) {
        return Err(format!("{}: Matroska playability check cancelled", path.display()));
    }
    let head = read_head(path, 64)?;
    if head.len() < 4 || head[..4] != [0x1a, 0x45, 0xdf, 0xa3] {
        return Err(format!(
            "{}: the file does not start with an EBML header",
            path.display()
        ));
    }
    let state = inspect_mkv_with_cancel(path, cancel)?;
    let has_video = state.tracks.iter().any(|t| t.kind == "video");
    let has_audio = state.tracks.iter().any(|t| t.kind == "audio");
    if !has_video && !has_audio {
        return Err(format!(
            "{}: the Matroska file contains no video or audio tracks",
            path.display()
        ));
    }
    if has_video {
        let selector = disc_library::preview_media_io::FrameSelector {
            frame: Some(0),
            ..Default::default()
        };
        match disc_library::preview_media_io::read_source_frame(path, &selector, 0) {
            Ok(frame)
                if frame.width > 0
                    && frame.height > 0
                    && !frame.rgba16.is_empty()
                    && frame.media.frame_count > 0 =>
            {
                return Ok(MediaPlayability {
                    duration_ms: frame.media.duration_ms,
                    video_frames: frame.media.frame_count,
                    audio_frames: 0,
                });
            }
            Ok(_) => {
                return Err(format!(
                    "{}: the Matroska video track decoded to an empty picture",
                    path.display()
                ));
            }
            Err(video_err) => {
                // RFC 9043 v3 FFV1 intraframe streams written by `mezzanine_codecs`
                // carry their own verified pure-Rust decoder.
                let headroom = {
                    let policy = disc_library::memory_budget::shared_system_policy();
                    if policy.mode == disc_library::memory_budget::ResourceMode::Yolo {
                        None
                    } else {
                        Some(policy.system_ceiling())
                    }
                };
                if let Ok(Some(track)) =
                    disc_library::media_pipeline::mkv::index_mkv_video_streaming(path, headroom)
                {
                    if track.codec_id == "V_FFV1"
                        && !track.packets.is_empty()
                        && !track.codec_private.is_empty()
                    {
                        if let Ok(cfg) =
                            disc_library::mezzanine_codecs::validate_ffv1_config_record(
                                &track.codec_private,
                            )
                        {
                            if let Ok(mut f) = fs::File::open(path) {
                                if let Ok(pkt) =
                                    disc_library::media_pipeline::mkv::read_mkv_video_packet_budgeted(
                                        &mut f,
                                        &track,
                                        0,
                                        headroom,
                                    )
                                {
                                    if let Ok(dec) =
                                        disc_library::mezzanine_codecs::decode_ffv1_frame(
                                            &cfg,
                                            &pkt,
                                            track.width as usize,
                                            track.height as usize,
                                        )
                                    {
                                        if dec.width > 0 && dec.height > 0 && !dec.y.is_empty() {
                                            let duration_ms = track
                                                .packets
                                                .iter()
                                                .map(|p| {
                                                    p.timestamp_ms
                                                        .saturating_add(p.duration_ms.max(1))
                                                })
                                                .max()
                                                .unwrap_or(0);
                                            return Ok(MediaPlayability {
                                                duration_ms,
                                                video_frames: track.packets.len() as u64,
                                                audio_frames: 0,
                                            });
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                return Err(format!(
                    "{}: the Matroska video track is not playable: {video_err}",
                    path.display()
                ));
            }
        }
    }

    // Audio-only Matroska: stream packets directly from disk through the active
    // R16 memory budget with fallible allocations and cancellation.
    let audio =
        disc_library::audio_track_splitter::mkv_audio::verify_mkv_audio_playable_streaming(
            path, cancel,
        )
        .map_err(|e| format!("{}: the Matroska audio track is not playable: {e}", path.display()))?;
    Ok(MediaPlayability {
        duration_ms: audio.duration_ms,
        video_frames: 0,
        audio_frames: audio.audio_frames,
    })
}

/// Verify that a recovered file carries the magic bytes of its container and
/// parses as genuinely playable media.
fn verify_recovered_with_cancel(
    path: &Path,
    container: &str,
    cancel: &AtomicBool,
) -> Result<Option<MediaPlayability>, String> {
    // The head must be long enough to hold the whole first box: an ISO base
    // media file opens with an ftyp box that runs to two dozen bytes or more,
    // and a head cut to sixteen bytes leaves its size field reading as a box
    // too large to be plausible. Sixty-four bytes match every other sniff in
    // this module.
    let head = read_head(path, 64)?;
    let magic = match container {
        "mp4" | "mov" => iso_bmff_head(&head),
        "mkv" => head.len() >= 4 && head[..4] == [0x1a, 0x45, 0xdf, 0xa3],
        "ts" => ts_packet_stride(&head).is_some(),
        "flv" => head.len() >= 4 && head[..4] == *b"FLV\x01",
        _ => true,
    };
    if !magic {
        return Err(format!(
            "{}: the recovered file does not carry the magic bytes of a {container} recording",
            path.display()
        ));
    }
    if matches!(container, "mp4" | "mov") {
        let probe = mp4_mux::probe_mp4(path)?;
        if !probe.has_moov {
            return Err(format!(
                "{}: the recovered file holds no movie header",
                path.display()
            ));
        }
    }
    if container == "mkv" {
        let state = inspect_mkv_with_cancel(path, cancel)?;
        if !state.finalized {
            return Err(format!(
                "{}: the recovered Matroska file does not have a valid finalized segment size",
                path.display()
            ));
        }
        let play = verify_mkv_playable_with_cancel(path, cancel)?;
        return Ok(Some(play));
    }
    if container == "flv" {
        let (state, _) = flv_scan(path, true)?;
        if !state.finalized {
            return Err(format!(
                "{}: the recovered FLV file does not have a valid finalized metadata duration",
                path.display()
            ));
        }
        let play = verify_flv_playable_with_cancel(path, cancel)?;
        return Ok(Some(play));
    }
    Ok(None)
}

fn verify_recovered(path: &Path, container: &str) -> Result<(), String> {
    verify_recovered_with_cancel(path, container, &AtomicBool::new(false)).map(|_| ())
}

fn restore_mkv_segment_size(path: &Path, size_pos: u64, original: &[u8]) {
    use std::io::Seek;
    if let Ok(mut file) = fs::OpenOptions::new().write(true).open(path) {
        if file.seek(std::io::SeekFrom::Start(size_pos)).is_ok()
            && file.write_all(original).is_ok()
        {
            let _ = file.sync_all();
        }
    }
}

fn read_vint_at_file(
    file: &mut fs::File,
    pos: u64,
    file_length: u64,
    keep_marker: bool,
) -> Result<Option<(u64, usize, bool, [u8; 8])>, String> {
    use std::io::{Read, Seek, SeekFrom};
    if pos >= file_length {
        return Ok(None);
    }
    file.seek(SeekFrom::Start(pos))
        .map_err(|e| format!("Seek Matroska header at {pos}: {e}"))?;
    let mut buf = [0u8; 8];
    if file
        .read(&mut buf[..1])
        .map_err(|e| format!("Read Matroska header at {pos}: {e}"))?
        == 0
    {
        return Ok(None);
    }
    let first = buf[0];
    if first == 0 {
        return Ok(None);
    }
    let width = first.leading_zeros() as usize + 1;
    if width > 8 {
        return Ok(None);
    }
    let end = pos
        .checked_add(width as u64)
        .ok_or_else(|| "Matroska header offset overflow".to_owned())?;
    if end > file_length {
        return Ok(None);
    }
    if width > 1 {
        file.read_exact(&mut buf[1..width])
            .map_err(|e| format!("Read Matroska VINT at {pos}: {e}"))?;
    }
    let marker = 0x80u8 >> (width - 1);
    let mut value = if keep_marker {
        u64::from(first)
    } else {
        u64::from(first & !marker)
    };
    for &b in &buf[1..width] {
        value = (value << 8) | u64::from(b);
    }
    let unknown = value == (1u64 << (7 * width)) - 1;
    Ok(Some((value, width, unknown, buf)))
}

/// Patch the unknown-length Segment size of an interrupted Matroska file by
/// streaming top-level EBML headers directly from disk with checked arithmetic,
/// returning the original bytes and offset so the caller can roll back if
/// post-finalization playability verification fails.
fn finalize_mkv_with_backup(path: &Path) -> Result<Option<(u64, Vec<u8>)>, String> {
    use std::io::Seek;
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let file_length = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let mut pos = 0u64;
    loop {
        let Some((id, width, _, _)) = read_vint_at_file(&mut file, pos, file_length, true)? else {
            return Err(format!(
                "{}: the Matroska header does not reach a segment",
                path.display()
            ));
        };
        let size_pos = pos
            .checked_add(width as u64)
            .ok_or_else(|| "Matroska header offset overflow".to_owned())?;
        let Some((size, size_width, unknown, size_raw)) =
            read_vint_at_file(&mut file, size_pos, file_length, false)?
        else {
            return Err(format!(
                "{}: the segment size is not readable",
                path.display()
            ));
        };
        let segment_data = size_pos
            .checked_add(size_width as u64)
            .ok_or_else(|| "Matroska segment data offset overflow".to_owned())?;
        if id == 0x1853_8067 {
            if !unknown {
                return Ok(None);
            }
            if file_length < segment_data {
                return Err(format!(
                    "{}: the file is shorter than its own segment header",
                    path.display()
                ));
            }
            let length = file_length - segment_data;
            let marker = 1u64 << (7 * size_width);
            if length == 0 || length >= marker - 1 {
                return Err(
                    "The segment length cannot be represented in the existing header".into(),
                );
            }
            let original = size_raw[..size_width].to_vec();
            let bytes = (marker | length).to_be_bytes();
            file.seek(std::io::SeekFrom::Start(size_pos))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            file.write_all(&bytes[8 - size_width..])
                .map_err(|e| format!("{}: {e}", path.display()))?;
            file.sync_all()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            return Ok(Some((size_pos, original)));
        }
        if unknown {
            return Err(format!(
                "{}: the Matroska header does not reach a segment",
                path.display()
            ));
        }
        pos = segment_data
            .checked_add(size)
            .ok_or_else(|| "Matroska top-level element size overflow".to_owned())?;
    }
}

/// Back-patch the segment length of an interrupted Matroska recording so the
/// file is a self-terminating MKV of its own real format. The clusters are
/// already synchronized on disk; only the length the writer left unknown is
/// patched. Returns whether the file was unfinished and is now finalized.
#[cfg_attr(not(test), allow(dead_code))]
fn finalize_mkv(path: &Path) -> Result<bool, String> {
    Ok(finalize_mkv_with_backup(path)?.is_some())
}

fn restore_flv_duration(path: &Path, pos: u64, original: &[u8; 8]) {
    use std::io::Seek;
    if let Ok(mut file) = fs::OpenOptions::new().write(true).open(path) {
        if file.seek(std::io::SeekFrom::Start(pos)).is_ok() && file.write_all(original).is_ok() {
            let _ = file.sync_all();
        }
    }
}

fn finalize_flv_with_backup(path: &Path) -> Result<Option<(u64, [u8; 8])>, String> {
    use std::io::{Read, Seek, SeekFrom};
    let (state, position) = flv_scan(path, true)?;
    let position = position.ok_or("No FLV duration field to patch")?;
    if state.finalized {
        return Ok(None);
    }
    if state.duration_ms == 0 {
        return Err("No complete timestamped FLV media to recover".into());
    }
    let mut file = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(path)
        .map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(position))
        .map_err(|e| e.to_string())?;
    let mut original = [0u8; 8];
    file.read_exact(&mut original).map_err(|e| e.to_string())?;
    file.seek(SeekFrom::Start(position))
        .map_err(|e| e.to_string())?;
    file.write_all(&(state.duration_ms as f64 / 1000.0).to_be_bytes())
        .map_err(|e| e.to_string())?;
    file.sync_all().map_err(|e| e.to_string())?;
    Ok(Some((position, original)))
}

#[cfg_attr(not(test), allow(dead_code))]
fn finalize_flv(path: &Path) -> Result<bool, String> {
    Ok(finalize_flv_with_backup(path)?.is_some())
}

/// The position of the duration number inside an FLV script tag payload and
/// the duration it holds, when the tag carries an onMetaData object with one.
fn flv_duration_field(tag: &[u8]) -> Option<(usize, f64)> {
    let mut pos = 0usize;
    if tag.first() == Some(&0x02) {
        if pos + 3 > tag.len() {
            return None;
        }
        let length = (u16::from(tag[1]) << 8 | u16::from(tag[2])) as usize;
        pos += 3 + length;
    }
    if tag.get(pos) == Some(&0x08) {
        pos += 1;
        if pos + 4 > tag.len() {
            return None;
        }
        pos += 4;
    }
    while pos + 3 < tag.len() {
        let key_length = (u16::from(tag[pos]) << 8) | u16::from(tag[pos + 1]);
        pos += 2;
        if pos + key_length as usize + 9 > tag.len() {
            return None;
        }
        let key = &tag[pos..pos + key_length as usize];
        pos += key_length as usize;
        let value_marker = tag[pos];
        pos += 1;
        if key == b"duration" && value_marker == 0x00 && pos + 8 <= tag.len() {
            let duration = f64::from_be_bytes([
                tag[pos],
                tag[pos + 1],
                tag[pos + 2],
                tag[pos + 3],
                tag[pos + 4],
                tag[pos + 5],
                tag[pos + 6],
                tag[pos + 7],
            ]);
            return Some((pos, duration));
        }
        pos += match value_marker {
            0x00 => 8,
            0x01 => 1,
            0x02 => {
                if pos + 2 > tag.len() {
                    return None;
                }
                let length = (u16::from(tag[pos]) << 8) | u16::from(tag[pos + 1]);
                pos += 2;
                length as usize
            }
            0x05 | 0x08 | 0x09 | 0x0a | 0x0b | 0x10 => 0,
            _ => return None,
        };
    }
    None
}

/// Finalize one interrupted recording into a genuinely playable file of its
/// own container, preserving every audio track.
fn recover(path_str: &str) -> Result<Value, String> {
    recover_with_cancel(path_str, &AtomicBool::new(false))
}

fn recover_with_cancel(path_str: &str, cancel: &AtomicBool) -> Result<Value, String> {
    if cancel.load(Ordering::Acquire) {
        return Err(format!("recording_recovery_prompt: recovery cancelled for {path_str}"));
    }
    let path = Path::new(path_str);
    let metadata = fs::metadata(path)
        .map_err(|e| format!("recording_recovery_prompt: no recording at {path_str}: {e}"))?;
    if !metadata.is_file() {
        return Err(format!(
            "recording_recovery_prompt: no recording at {path_str}"
        ));
    }
    let before = inspect_file(path)?;
    let result = match before.container.as_str() {
        "mp4" | "mov" => {
            // The hybrid writer's own recovery remuxes the fragments into a
            // file with the complete sample tables; a recording that holds no
            // fragment or no surviving media samples is left untouched and is
            // never reported as a verified recovery.
            let held = crash_safe_mp4::inspect(path).ok();
            let had_fragments = held.as_ref().is_some_and(|summary| summary.fragments > 0);
            let had_samples = held
                .as_ref()
                .is_some_and(|summary| summary.tracks.iter().any(|track| track.samples > 0));
            let recovered = had_fragments && had_samples;
            if recovered {
                crash_safe_mp4::recover(path)?;
                verify_recovered(path, &before.container)?;
            }
            let after = inspect_iso(path)?;
            let verified = recovered && after.finalized;
            json!({
                "action": "recover",
                "path": path_str,
                "recovered": recovered,
                "verified": verified,
                "container": after.container,
                "state": if after.finalized { "finalized" } else { "partial" },
                "size_bytes": fs::metadata(path).map(|m| m.len()).unwrap_or(0),
                "duration_ms": after.duration_ms,
                "video_track": after.tracks.iter().any(|track| track.kind == "video"),
                "audio_tracks": after.tracks.iter().filter(|track| track.kind == "audio").count(),
                "tracks": after.tracks.iter().map(TrackListing::to_json).collect::<Vec<_>>(),
                "dropped_bytes": held.as_ref().map_or(0, |summary| summary.dropped_bytes),
            })
        }
        "mkv" => {
            // A real MKV keeps its own real format: only patch the unknown
            // segment length when the container holds genuinely playable,
            // decodable media, and roll back if post-patch verification fails.
            match verify_mkv_playable_with_cancel(path, cancel) {
                Err(reason) => {
                    if cancel.load(Ordering::Acquire) {
                        return Err(reason);
                    }
                    let after = inspect_mkv(path)?;
                    json!({
                        "action": "recover",
                        "path": path_str,
                        "recovered": false,
                        "verified": false,
                        "container": after.container,
                        "state": "partial",
                        "size_bytes": fs::metadata(path).map(|m| m.len()).unwrap_or(0),
                        "duration_ms": after.duration_ms,
                        "video_track": after.tracks.iter().any(|track| track.kind == "video"),
                        "audio_tracks": after.tracks.iter().filter(|track| track.kind == "audio").count(),
                        "tracks": after.tracks.iter().map(TrackListing::to_json).collect::<Vec<_>>(),
                        "dropped_bytes": 0,
                        "container_note": format!("mkv media is not playable: {reason}"),
                    })
                }
                Ok(pre_play) => {
                    if cancel.load(Ordering::Acquire) {
                        return Err(format!(
                            "recording_recovery_prompt: recovery cancelled for {path_str}"
                        ));
                    }
                    let backup = finalize_mkv_with_backup(path)?;
                    let (recovered, verified, duration_ms, note) = match backup {
                        Some((size_pos, original_bytes)) => {
                            match verify_recovered_with_cancel(path, "mkv", cancel) {
                                Ok(verified_play) => {
                                    let dur = verified_play
                                        .as_ref()
                                        .map_or(pre_play.duration_ms, |p| p.duration_ms);
                                    (true, true, dur, "mkv keeps its own real format".to_owned())
                                }
                                Err(reason) => {
                                    restore_mkv_segment_size(path, size_pos, &original_bytes);
                                    if cancel.load(Ordering::Acquire) {
                                        return Err(reason);
                                    }
                                    (
                                        false,
                                        false,
                                        0,
                                        format!("mkv verification failed: {reason}"),
                                    )
                                }
                            }
                        }
                        None => (
                            false,
                            false,
                            pre_play.duration_ms,
                            "mkv keeps its own real format".to_owned(),
                        ),
                    };
                    let after = inspect_mkv(path)?;
                    let verified = recovered && verified && after.finalized;
                    let mut tracks = after.tracks;
                    for track in &mut tracks {
                        if track.kind == "video" && track.samples == 0 && pre_play.video_frames > 0 {
                            track.samples = pre_play.video_frames;
                            track.duration_ms = duration_ms;
                        } else if track.kind == "audio"
                            && track.samples == 0
                            && pre_play.audio_frames > 0
                        {
                            track.samples = pre_play.audio_frames;
                            track.duration_ms = duration_ms;
                        }
                    }
                    json!({
                        "action": "recover",
                        "path": path_str,
                        "recovered": recovered,
                        "verified": verified,
                        "container": after.container,
                        "state": if after.finalized { "finalized" } else { "partial" },
                        "size_bytes": fs::metadata(path).map(|m| m.len()).unwrap_or(0),
                        "duration_ms": duration_ms,
                        "video_track": tracks.iter().any(|track| track.kind == "video"),
                        "audio_tracks": tracks.iter().filter(|track| track.kind == "audio").count(),
                        "tracks": tracks.iter().map(TrackListing::to_json).collect::<Vec<_>>(),
                        "dropped_bytes": 0,
                        "container_note": note,
                    })
                }
            }
        }
        "flv" => {
            // A real FLV keeps its own real format: only patch the metadata
            // duration when the tag stream parses and decodes cleanly through
            // the product's own pure-Rust decoders, and roll back if
            // post-patch verification fails.
            match verify_flv_playable_with_cancel(path, cancel) {
                Err(reason) => {
                    if cancel.load(Ordering::Acquire) {
                        return Err(reason);
                    }
                    let after = inspect_flv(path).unwrap_or(before);
                    json!({
                        "action": "recover",
                        "path": path_str,
                        "recovered": false,
                        "verified": false,
                        "container": after.container,
                        "state": if after.finalized { "finalized" } else { "partial" },
                        "size_bytes": fs::metadata(path).map(|m| m.len()).unwrap_or(0),
                        "duration_ms": after.duration_ms,
                        "video_track": after.tracks.iter().any(|track| track.kind == "video"),
                        "audio_tracks": after.tracks.iter().filter(|track| track.kind == "audio").count(),
                        "tracks": after.tracks.iter().map(TrackListing::to_json).collect::<Vec<_>>(),
                        "dropped_bytes": 0,
                        "container_note": format!("flv media is not playable: {reason}"),
                    })
                }
                Ok(pre_play) => {
                    if cancel.load(Ordering::Acquire) {
                        return Err(format!(
                            "recording_recovery_prompt: recovery cancelled for {path_str}"
                        ));
                    }
                    let backup = finalize_flv_with_backup(path)?;
                    let (recovered, verified, verified_play, note) = match backup {
                        Some((dur_pos, original_bytes)) => {
                            match verify_recovered_with_cancel(path, "flv", cancel) {
                                Ok(play) => (true, true, play, "flv keeps its own real format".to_owned()),
                                Err(reason) => {
                                    restore_flv_duration(path, dur_pos, &original_bytes);
                                    if cancel.load(Ordering::Acquire) {
                                        return Err(reason);
                                    }
                                    (
                                        false,
                                        false,
                                        None,
                                        format!("flv verification failed: {reason}"),
                                    )
                                }
                            }
                        }
                        None => (
                            false,
                            false,
                            Some(MediaPlayability {
                                duration_ms: pre_play.duration_ms,
                                video_frames: pre_play.video_frames,
                                audio_frames: pre_play.audio_frames,
                            }),
                            "flv keeps its own real format".to_owned(),
                        ),
                    };
                    let after = flv_scan(path, true).map(|(state, _)| state)?;
                    let verified = recovered && verified && after.finalized;
                    let play = verified_play.unwrap_or(pre_play);
                    let duration_ms = if after.duration_ms > 0 {
                        after.duration_ms
                    } else {
                        play.duration_ms
                    };
                    let mut tracks = after.tracks;
                    for track in &mut tracks {
                        if track.kind == "video" && track.samples == 0 && play.video_frames > 0 {
                            track.samples = play.video_frames;
                            track.duration_ms = duration_ms;
                        } else if track.kind == "audio"
                            && track.samples == 0
                            && play.audio_frames > 0
                        {
                            track.samples = play.audio_frames;
                            track.duration_ms = duration_ms;
                        }
                    }
                    json!({
                        "action": "recover",
                        "path": path_str,
                        "recovered": recovered,
                        "verified": verified,
                        "container": after.container,
                        "state": if after.finalized { "finalized" } else { "partial" },
                        "size_bytes": fs::metadata(path).map(|m| m.len()).unwrap_or(0),
                        "duration_ms": duration_ms,
                        "video_track": tracks.iter().any(|track| track.kind == "video"),
                        "audio_tracks": tracks.iter().filter(|track| track.kind == "audio").count(),
                        "tracks": tracks.iter().map(TrackListing::to_json).collect::<Vec<_>>(),
                        "dropped_bytes": 0,
                        "container_note": note,
                    })
                }
            }
        }
        other => {
            // A transport stream and every other container carry their media
            // append-only: the file is already the container it was recorded
            // in, and rewriting it would only risk the media.
            let after = inspect_file(path)?;
            json!({
                "action": "recover",
                "path": path_str,
                "recovered": false,
                "verified": false,
                "container": after.container,
                "state": if after.finalized { "finalized" } else { "partial" },
                "size_bytes": fs::metadata(path).map(|m| m.len()).unwrap_or(0),
                "duration_ms": after.duration_ms,
                "video_track": after.tracks.iter().any(|track| track.kind == "video"),
                "audio_tracks": after.tracks.iter().filter(|track| track.kind == "audio").count(),
                "tracks": after.tracks.iter().map(TrackListing::to_json).collect::<Vec<_>>(),
                "dropped_bytes": 0,
                "container_note": format!("{other} keeps its own real format"),
            })
        }
    };
    let mut value = result;
    let verified = value["recovered"].as_bool() == Some(true)
        && value["verified"].as_bool() == Some(true);
    value["journal_cleared"] = json!(verified && note_recording_stop(path));
    Ok(value)
}

/// Keep one partial file exactly as it is and mark it reviewed, so the prompt
/// does not ask about the same unchanged file again.
fn mark_reviewed(path: &Path) -> Result<(), String> {
    let recorded = absolute_path(path);
    let mut reviewed = read_entries(REVIEWED_FILE, ReviewedEntry::from_json)?;
    reviewed.retain(|mark| mark.path != recorded);
    reviewed.push(ReviewedEntry {
        path: recorded,
        size_bytes: fs::metadata(path).map_err(|e| e.to_string())?.len(),
        modified_unix_ms: modified_unix_ms(path),
    });
    write_entries(REVIEWED_FILE, &reviewed, ReviewedEntry::to_json)
}

fn keep_partial(path_str: &str) -> Result<Value, String> {
    let path = Path::new(path_str);
    let metadata = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!(
            "recording_recovery_prompt: no recording at {path_str}"
        ));
    }
    let finalized = inspect_file(path).is_ok_and(|state| state.finalized);
    mark_reviewed(path)?;
    note_recording_stop(path);
    Ok(json!({
        "action": "keep_partial",
        "path": path_str,
        "kept": true,
        "size_bytes": metadata.len(),
        "state": if finalized { "uncertain_completion" } else { "partial" },
    }))
}

/// Move one file into the review area, never deleting it, and record the move
/// so it can be restored.
fn discard(path_str: &str) -> Result<Value, String> {
    let path = Path::new(path_str);
    if !path.is_file() {
        return Err(format!(
            "recording_recovery_prompt: no recording at {path_str}"
        ));
    }
    let review = review_dir();
    fs::create_dir_all(&review).map_err(|e| format!("{}: {e}", review.display()))?;
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "recording".to_owned());
    let mut review_path = review.join(&file_name);
    let mut counter = 1u32;
    while review_path.exists() {
        let stem = path
            .file_stem()
            .map(|stem| stem.to_string_lossy().into_owned())
            .unwrap_or_else(|| "recording".to_owned());
        let extension = path
            .extension()
            .map(|extension| format!(".{}", extension.to_string_lossy()))
            .unwrap_or_default();
        review_path = review.join(format!("{stem}-{counter}{extension}"));
        counter += 1;
    }
    let mut moves = read_entries(MOVES_FILE, MoveEntry::from_json)?;
    // Persist the restore destination before the original name disappears.
    // Reusing a capture name must not orphan an earlier discarded recording.
    moves.retain(|m| m.review_path != absolute_path(&review_path));
    moves.push(MoveEntry {
        path: absolute_path(path),
        review_path: absolute_path(&review_path),
        moved_unix_ms: now_unix_ms(),
    });
    write_entries(MOVES_FILE, &moves, MoveEntry::to_json)?;
    if let Err(error) = move_file(path, &review_path) {
        if path.exists() {
            moves.pop();
            if let Err(err) = write_entries(MOVES_FILE, &moves, MoveEntry::to_json) {
                warn(err);
            }
        }
        return Err(error);
    }
    note_recording_stop(path);
    forget_review(path).unwrap_or_else(warn);
    Ok(json!({
        "action": "discard",
        "path": path_str,
        "review_path": review_path.to_string_lossy(),
        "moved": true,
    }))
}

/// Never replace an existing destination. Creating a hard link publishes
/// atomically on the same volume. On other filesystems copy exclusively,
/// sync the new file, and only then release the original name.
fn move_file(source: &Path, destination: &Path) -> Result<(), String> {
    if fs::symlink_metadata(source)
        .map_err(|e| e.to_string())?
        .file_type()
        .is_symlink()
    {
        return Err("Choose the recording itself instead of a symbolic link".into());
    }
    if destination.try_exists().map_err(|e| e.to_string())? {
        return Err(format!("{} already exists", destination.display()));
    }
    if let Err(e) = fs::hard_link(source, destination) {
        if e.kind() == ErrorKind::AlreadyExists {
            return Err(format!("{} already exists", destination.display()));
        }
        let mut input = fs::File::open(source).map_err(|e| format!("{}: {e}", source.display()))?;
        let mut output = fs::File::create_new(destination)
            .map_err(|e| format!("{}: {e}", destination.display()))?;
        let result = std::io::copy(&mut input, &mut output).and_then(|_| output.sync_all());
        if let Err(error) = result {
            drop(output);
            let _ = fs::remove_file(destination);
            return Err(format!("{}: {error}", destination.display()));
        }
    }
    if let Ok(directory) = fs::File::open(destination.parent().unwrap_or_else(|| Path::new("."))) {
        let _ = directory.sync_all();
    }
    fs::remove_file(source).map_err(|e| format!("{}: {e}", source.display()))
}

fn forget_review(path: &Path) -> Result<(), String> {
    let mut reviewed = read_entries(REVIEWED_FILE, ReviewedEntry::from_json)?;
    let count = reviewed.len();
    reviewed.retain(|mark| absolute_path(Path::new(&mark.path)) != absolute_path(path));
    if count != reviewed.len() {
        write_entries(REVIEWED_FILE, &reviewed, ReviewedEntry::to_json)?;
    }
    Ok(())
}

/// Move a discarded recording back from the review area to where it came
/// from, using the recorded move.
fn restore(path_str: &str) -> Result<Value, String> {
    let moves = read_entries(MOVES_FILE, MoveEntry::from_json)?;
    let requested = absolute_path(Path::new(path_str));
    let index = moves.iter()
        .rposition(|m| m.review_path == requested || m.path == requested
            || m.review_path == path_str || m.path == path_str)
        .ok_or_else(|| {
            format!(
                "recording_recovery_prompt: no recorded move for {path_str}; restore undoes a discard"
            )
        })?;
    let entry = moves[index].clone();
    let review_path = Path::new(&entry.review_path);
    let original = Path::new(&entry.path);
    if !review_path.is_file() {
        return Err(format!(
            "recording_recovery_prompt: {} is no longer in the review area",
            entry.review_path
        ));
    }
    if let Some(parent) = original.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    move_file(review_path, original)?;
    let mut remaining = moves;
    remaining.retain(|move_entry| move_entry.review_path != entry.review_path);
    write_entries(MOVES_FILE, &remaining, MoveEntry::to_json).unwrap_or_else(warn);
    forget_review(original).unwrap_or_else(warn);
    Ok(json!({
        "action": "restore",
        "path": entry.review_path,
        "restored_to": entry.path,
        "restored": true,
    }))
}

/// The product entry for the crash recovery prompt: one call that lists the
/// unfinished recordings and carries out the decision about one of them.
pub fn operation(input: &Value) -> Result<Value, String> {
    let map = input
        .as_object()
        .ok_or_else(|| "recording_recovery_prompt: expected a JSON object".to_owned())?;
    for key in map.keys() {
        if !INPUT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "recording_recovery_prompt: unknown field {key:?} (allowed: action, path)"
            ));
        }
    }
    let action = match map.get("action") {
        None => "list",
        Some(Value::String(action)) => {
            let trimmed = action.trim();
            if trimmed.is_empty() {
                return Err("recording_recovery_prompt: action must be text".to_owned());
            }
            trimmed
        }
        Some(_) => return Err("recording_recovery_prompt: action must be text".to_owned()),
    };
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "recording_recovery_prompt: unknown action {action:?} (expected list, recover, keep_partial, discard, or restore)"
        ));
    }
    if map.get("path").is_some_and(|v| !v.is_string()) {
        return Err("recording_recovery_prompt: path must be text".to_owned());
    }
    if action == "list" {
        return list();
    }
    let path = match map.get("path") {
        Some(Value::String(path)) => {
            let trimmed = path.trim();
            if trimmed.is_empty() {
                return Err(format!(
                    "recording_recovery_prompt: {action} requires a path"
                ));
            }
            trimmed
        }
        Some(_) => return Err("recording_recovery_prompt: path must be text".to_owned()),
        None => {
            return Err(format!(
                "recording_recovery_prompt: {action} requires a path"
            ))
        }
    };
    let _decision = state_lock("decisions.lock")?;
    if is_active_recording(Path::new(path)) {
        return Err(format!("{path}: recording is still active"));
    }
    match action {
        "recover" => recover(path),
        "keep_partial" => keep_partial(path),
        "discard" => discard(path),
        "restore" => restore(path),
        _ => list(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_iso_head_is_recognized_and_a_random_one_is_not() {
        let mut head = vec![0u8; 16];
        head[0..4].copy_from_slice(&12u32.to_be_bytes());
        head[4..8].copy_from_slice(b"ftyp");
        assert!(iso_bmff_head(&head));
        head[4..8].copy_from_slice(b"XXXX");
        assert!(!iso_bmff_head(&head));
    }

    #[test]
    fn a_transport_stream_head_is_recognized_by_its_packet_stride() {
        let mut head = vec![0u8; 188 * 2];
        head[0] = 0x47;
        head[188] = 0x47;
        assert_eq!(ts_packet_stride(&head), Some(188));
        let mut broken = head.clone();
        broken[188] = 0x00;
        assert_eq!(ts_packet_stride(&broken), None);
    }

    #[test]
    fn the_ebml_vint_decoder_reads_widths_and_the_unknown_marker() {
        assert_eq!(ebml_vint(&[0; 8], 0, false), None);
        // A one-byte size 0x83 is the marker plus 0x03.
        assert_eq!(ebml_vint(&[0x83], 0, false), Some((3, 1, false)));
        // An eight-byte all-ones size is the unknown marker.
        let unknown = vec![0x01, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff];
        assert_eq!(
            ebml_vint(&unknown, 0, false),
            Some((0x00ff_ffff_ffff_ffff, 8, true))
        );
        // An identifier keeps its marker bit.
        assert_eq!(
            ebml_vint(&[0x1a, 0x45, 0xdf, 0xa3], 0, true),
            Some((0x1a45_dfa3, 4, false))
        );
    }

    #[test]
    fn an_flv_metadata_duration_is_read_from_the_script_tag() {
        let mut tag = Vec::new();
        // AMF0: the "onMetaData" string, an ECMA array, and a duration pair.
        // The length prefix names the ten-byte string key, exactly as a
        // real FLV script tag carries it.
        tag.extend_from_slice(&[0x02, 0x00, 0x0a]);
        tag.extend_from_slice(b"onMetaData");
        tag.push(0x08);
        tag.extend_from_slice(&1u32.to_be_bytes());
        tag.extend_from_slice(&[0x00, 0x08]);
        tag.extend_from_slice(b"duration");
        tag.push(0x00);
        tag.extend_from_slice(&2.5f64.to_be_bytes());
        assert_eq!(flv_duration_field(&tag).map(|(_, value)| value), Some(2.5));
        // A zero duration names an interrupted recording.
        let mut zero = tag.clone();
        let at = zero.len() - 8;
        zero[at..].copy_from_slice(&0.0f64.to_be_bytes());
        assert_eq!(flv_duration_field(&zero).map(|(_, value)| value), Some(0.0));
    }

    #[test]
    fn live_capture_is_excluded_and_rotation_clears_the_last_segment() {
        use crate::container_recording::{ContainerEncodeOptions, RecordingContainer};
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("segment-recovery");
        let path = data.path.join("capture.mp4");
        let mut options = ContainerEncodeOptions::basic_default(
            RecordingContainer::HybridMp4,
            64,
            48,
            (30, 1),
            800,
            None,
        );
        options.split_mode = "manual".into();
        let mut writer = open_container(&path, options).unwrap();
        let session = crate::live_chapter_markers::LiveMarkerSession::start(
            path.clone(),
            crate::live_chapter_markers::LiveSettings {
                split_mode: "manual".into(),
                ..Default::default()
            },
        )
        .unwrap();
        writer.attach_markers(session.clone()).unwrap();
        let pixels = vec![100; 64 * 48 * 4];
        for _ in 0..8 {
            writer.push_bgra(&pixels).unwrap();
        }
        assert_eq!(list().unwrap()["count"], 0);
        for action in ["discard", "keep_partial", "recover"] {
            assert!(operation(&json!({"action":action, "path":path}))
                .unwrap_err()
                .contains("still active"));
        }
        session.lock().unwrap().request_split();
        for _ in 0..8 {
            writer.push_bgra(&pixels).unwrap();
        }
        let entries = read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap();
        assert_eq!(entries.len(), 1);
        assert!(entries[0].path.ends_with("capture_part2.mp4"));
        writer.finish().unwrap();
        assert!(read_entries(JOURNAL_FILE, JournalEntry::from_json)
            .unwrap()
            .is_empty());
        assert_eq!(list().unwrap()["count"], 0);
    }

    #[test]
    fn recording_recovery_reads_ebml_tag_timing_and_packet_tables() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("recovery-containers");
        let mkv = data.path.join("clip.mkv");
        let mut bytes = vec![0x1a, 0x45, 0xdf, 0xa3, 0x80, 0x18, 0x53, 0x80, 0x67, 0xff];
        bytes.extend_from_slice(&[
            0x16, 0x54, 0xae, 0x6b, 0x8c, 0xae, 0x8a, 0x83, 0x81, 2, 0x22, 0xb5, 0x9c, 0x83, b'e',
            b'n', b'g',
        ]);
        bytes.extend_from_slice(&[
            0x1f, 0x43, 0xb6, 0x75, 0x87, 0xa3, 0x85, 0x81, 0, 0, 0x80, 1,
        ]);
        fs::write(&mkv, &bytes).unwrap();
        let before = inspect_mkv(&mkv).unwrap();
        assert!(!before.finalized);
        assert_eq!(before.tracks[0].language, "eng");
        assert!(finalize_mkv(&mkv).unwrap());
        assert!(inspect_mkv(&mkv).unwrap().finalized);
        assert_eq!(fs::read(&mkv).unwrap()[10..], bytes[10..]);

        let flv = data.path.join("clip.flv");
        let mut bytes = b"FLV\x01\x01\0\0\0\x09\0\0\0\0".to_vec();
        let mut tag = |kind: u8, timestamp: u32, payload: &[u8]| {
            let [ext, high, mid, low] = timestamp.to_be_bytes();
            bytes.extend_from_slice(&[
                kind,
                0,
                0,
                payload.len() as u8,
                high,
                mid,
                low,
                ext,
                0,
                0,
                0,
            ]);
            bytes.extend_from_slice(payload);
            bytes.extend_from_slice(&(11 + payload.len() as u32).to_be_bytes());
        };
        tag(
            18,
            0,
            b"\x02\0\nonMetaData\x08\0\0\0\x01\0\x08duration\0\0\0\0\0\0\0\0\0",
        );
        tag(9, 0x01020304, &[0x17, 1, 0, 0, 0, 1]);
        fs::write(&flv, &bytes).unwrap();
        assert!(finalize_flv(&flv).unwrap());
        assert!(!finalize_flv(&flv).unwrap());
        let after = inspect_flv(&flv).unwrap();
        assert_eq!(after.tracks[0].codec, "avc1");
        assert_eq!(after.duration_ms, 0x01020304);

        let mut ts = vec![0xff; 376];
        ts[..21].copy_from_slice(&[
            0x47, 0x40, 0, 0x10, 0, 0, 0xb0, 13, 0, 1, 0xc1, 0, 0, 0, 1, 0xe1, 0, 0, 0, 0, 0,
        ]);
        let pmt = [
            0x47, 0x41, 0, 0x10, 0, 2, 0xb0, 24, 0, 1, 0xc1, 0, 0, 0xe1, 1, 0xf0, 0, 0x0f, 0xe1, 1,
            0xf0, 6, 10, 4, b'f', b'r', b'a', 0, 0, 0, 0, 0,
        ];
        ts[188..188 + pmt.len()].copy_from_slice(&pmt);
        let tracks = ts_tracks(&ts, 188);
        assert_eq!(tracks[0].language, "fra");
        assert_eq!(tracks[0].codec, "mp4a");
        let prefixed: Vec<u8> = ts
            .chunks(188)
            .flat_map(|p| [0; 4].into_iter().chain(p.iter().copied()))
            .collect();
        assert_eq!(ts_packet_stride(&prefixed), Some(192));
        assert_eq!(ts_tracks(&prefixed, 192), tracks);
    }

    #[test]
    fn clean_append_only_segments_and_journal_errors_do_not_block_output() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("clean-segment");
        let path = data.path.join("camera.ts");
        let mut packets = vec![0; 376];
        packets[0] = 0x47;
        packets[188] = 0x47;
        fs::write(&path, &packets).unwrap();
        let mut writer = Recording::start(&path, "ts");
        writer.finish();
        assert_eq!(list().unwrap()["count"], 0);
        packets.extend_from_slice(&[0; 188]);
        fs::write(&path, &packets).unwrap();
        assert_eq!(list().unwrap()["count"], 1);

        // A separate recording must still reach a real finalization when
        // the journal cannot be read or replaced.
        fs::write(state_dir().join(JOURNAL_FILE), b"malformed").unwrap();
        let owner = Recording::start(&path, "ts");
        assert_eq!(list().unwrap()["count"], 0);
        assert!(operation(&json!({"action":"discard","path":path}))
            .unwrap_err()
            .contains("still active"));
        assert_eq!(fs::read(&path).unwrap(), packets);
        drop(owner);
        fs::write(state_dir().join("dead.active"), absolute_path(&path)).unwrap();
        assert_eq!(list().unwrap()["count"], 1);
        let output = data.path.join("movie.mp4");
        let options = crate::container_recording::ContainerEncodeOptions::basic_default(
            crate::container_recording::RecordingContainer::Mp4,
            64,
            48,
            (30, 1),
            800,
            None,
        );
        let mut sink = open_container(&output, options).unwrap();
        for _ in 0..5 {
            sink.push_bgra(&vec![64; 64 * 48 * 4]).unwrap();
        }
        sink.finish().unwrap();
        assert!(mp4_mux::probe_mp4(&output).unwrap().has_moov);
        let report = list().unwrap();
        assert_eq!(report["count"], 1, "{report}");
        assert!(!report["warnings"].as_array().unwrap().is_empty());
    }

    #[test]
    fn journal_rotation_and_restart_follow_the_current_session() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("recording-journal");
        let path = data.path.join("recording.mp4");
        let part = data.path.join("recording-part.mp4");
        let mut old = Recording::start(&path, "hybrid_mp4");
        let mut current = Recording::start(&path, "hybrid_mp4");
        old.finish();
        current.rotate(&part);
        let entries = read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap();
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0], current.entry);
        assert!(active(&entries[0]));
        assert!(!note_recording_stop(&path));
        current.finish();
        assert!(read_entries(JOURNAL_FILE, JournalEntry::from_json)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn unverified_recovery_retains_journal_and_default_mp4_recovers_video_and_audio() {
        use crate::container_recording::{ContainerEncodeOptions, RecordingContainer};
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("default-mp4-journal");

        // 1. An unrecoverable ftyp-only MP4 must not clear the journal on recover.
        let unrecoverable = data.path.join("ftyp_only.mp4");
        let mut ftyp = Vec::new();
        ftyp.extend_from_slice(&24u32.to_be_bytes());
        ftyp.extend_from_slice(b"ftyp");
        ftyp.extend_from_slice(b"isom");
        ftyp.extend_from_slice(&0x200u32.to_be_bytes());
        ftyp.extend_from_slice(b"isommp41");
        fs::write(&unrecoverable, &ftyp).unwrap();
        let unrec_owner = Recording::start(&unrecoverable, "mp4");
        drop(unrec_owner);

        let unrec_resp = operation(&json!({"action": "recover", "path": unrecoverable})).unwrap();
        assert_eq!(unrec_resp["recovered"], false, "{unrec_resp}");
        assert_eq!(unrec_resp["verified"], false, "{unrec_resp}");
        assert_eq!(unrec_resp["journal_cleared"], false, "{unrec_resp}");
        let entries = read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap();
        assert_eq!(entries.len(), 1, "journal must keep unrecovered entry: {entries:?}");
        assert_eq!(list().unwrap()["count"], 1);
        operation(&json!({"action": "keep_partial", "path": unrecoverable})).unwrap();
        assert!(read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().is_empty());

        // 2. An append-only TS recording where recover makes no verified change must also keep its journal entry.
        let ts = data.path.join("clip.ts");
        let mut packets = vec![0u8; 376];
        packets[0] = 0x47;
        packets[188] = 0x47;
        fs::write(&ts, &packets).unwrap();
        let ts_owner = Recording::start(&ts, "ts");
        drop(ts_owner);
        let ts_resp = operation(&json!({"action": "recover", "path": ts})).unwrap();
        assert_eq!(ts_resp["recovered"], false, "{ts_resp}");
        assert_eq!(ts_resp["verified"], false, "{ts_resp}");
        assert_eq!(ts_resp["journal_cleared"], false, "{ts_resp}");
        assert_eq!(read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().len(), 1);
        operation(&json!({"action": "keep_partial", "path": ts})).unwrap();

        // 3. Default RecordingContainer::Mp4 retains video and audio samples on interruption and recovers cleanly.
        let default_mp4 = data.path.join("basic_default.mp4");
        {
            let mut opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Mp4,
                64,
                48,
                (30, 1),
                800,
                Some((48_000, 2)),
            );
            opts.fragment_frames = 3;
            let mut sink = open_container(&default_mp4, opts).unwrap();
            let pixels = vec![110u8; 64 * 48 * 4];
            let tone: Vec<f32> = (0..1600 * 2)
                .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.4)
                .collect();
            for _ in 0..8 {
                sink.push_bgra(&pixels).unwrap();
                sink.push_audio(&tone).unwrap();
            }
            // Drop without finish() to simulate an abrupt interruption.
        }
        let listed = list().unwrap();
        assert_eq!(listed["count"], 1, "{listed}");
        assert_eq!(listed["recordings"][0]["container"], "mp4", "{listed}");
        assert_eq!(listed["recordings"][0]["state"], "partial", "{listed}");
        assert_eq!(listed["recordings"][0]["video_track"], true, "{listed}");
        assert_eq!(listed["recordings"][0]["audio_tracks"], 1, "{listed}");

        let rec = operation(&json!({"action": "recover", "path": default_mp4})).unwrap();
        assert_eq!(rec["recovered"], true, "{rec}");
        assert_eq!(rec["verified"], true, "{rec}");
        assert_eq!(rec["journal_cleared"], true, "{rec}");
        assert_eq!(rec["state"], "finalized", "{rec}");
        assert!(read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().is_empty());
        assert_eq!(list().unwrap()["count"], 0);
        let bytes = fs::read(&default_mp4).unwrap();
        assert!(!bytes.windows(4).any(|w| w == b"moof"));
        let tracks = crate::media_pipeline::mp4::read_tracks(&default_mp4).unwrap();
        assert!(tracks.iter().any(|t| t.is_video() && t.sizes.len() >= 6));
        assert!(tracks.iter().any(|t| t.is_audio() && !t.sizes.is_empty()));
    }

    #[test]
    fn mkv_recovery_refuses_unplayable_media_retains_journal_and_verifies_real_playable_mkv() {
        use crate::container_recording::{ContainerEncodeOptions, RecordingContainer};
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("mkv-playability-recovery");

        // 1. Header-only MKV (EBML + unknown-size Segment + Tracks, zero clusters/frames).
        let header_only = data.path.join("header_only.mkv");
        let mut header_bytes = vec![0x1a, 0x45, 0xdf, 0xa3, 0x80, 0x18, 0x53, 0x80, 0x67, 0xff];
        header_bytes.extend_from_slice(&[
            0x16, 0x54, 0xae, 0x6b, 0x8c, 0xae, 0x8a, 0x83, 0x81, 1, 0x86, 0x85, b'V', b'_', b'V',
            b'P', b'8',
        ]);
        fs::write(&header_only, &header_bytes).unwrap();
        let owner = Recording::start(&header_only, "mkv");
        drop(owner);

        let resp = operation(&json!({"action": "recover", "path": header_only})).unwrap();
        assert_eq!(resp["recovered"], false, "{resp}");
        assert_eq!(resp["verified"], false, "{resp}");
        assert_eq!(resp["journal_cleared"], false, "{resp}");
        assert_eq!(resp["state"], "partial", "{resp}");
        assert_eq!(
            fs::read(&header_only).unwrap(),
            header_bytes,
            "unplayable MKV must not be mutated on disk"
        );
        assert_eq!(
            read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().len(),
            1,
            "journal must retain unplayable header-only MKV"
        );
        operation(&json!({"action": "keep_partial", "path": header_only})).unwrap();
        assert!(read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().is_empty());

        // 2. Corrupt MKV with unknown-size Segment, declared track, and garbage SimpleBlock payload.
        let corrupt = data.path.join("corrupt_block.mkv");
        let mut corrupt_bytes = vec![0x1a, 0x45, 0xdf, 0xa3, 0x80, 0x18, 0x53, 0x80, 0x67, 0xff];
        corrupt_bytes.extend_from_slice(&[
            0x16, 0x54, 0xae, 0x6b, 0x8c, 0xae, 0x8a, 0x83, 0x81, 2, 0x22, 0xb5, 0x9c, 0x83, b'e',
            b'n', b'g',
        ]);
        corrupt_bytes.extend_from_slice(&[
            0x1f, 0x43, 0xb6, 0x75, 0x87, 0xa3, 0x85, 0x81, 0, 0, 0x80, 1,
        ]);
        fs::write(&corrupt, &corrupt_bytes).unwrap();
        let owner = Recording::start(&corrupt, "mkv");
        drop(owner);

        let corrupt_resp = operation(&json!({"action": "recover", "path": corrupt})).unwrap();
        assert_eq!(corrupt_resp["recovered"], false, "{corrupt_resp}");
        assert_eq!(corrupt_resp["verified"], false, "{corrupt_resp}");
        assert_eq!(corrupt_resp["journal_cleared"], false, "{corrupt_resp}");
        assert_eq!(corrupt_resp["state"], "partial", "{corrupt_resp}");
        assert_eq!(
            fs::read(&corrupt).unwrap(),
            corrupt_bytes,
            "corrupt unplayable MKV must keep its original bytes"
        );
        assert_eq!(
            read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().len(),
            1,
            "journal must retain corrupt unplayable MKV"
        );
        operation(&json!({"action": "keep_partial", "path": corrupt})).unwrap();
        assert!(read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().is_empty());

        // 3. Real interrupted playable MKV recording (flushed cluster before abrupt drop) recovers,
        //    verifies decoded media, and clears journal.
        let real_mkv = data.path.join("real_interrupted.mkv");
        {
            let mut opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Matroska,
                64,
                48,
                (4, 1),
                800,
                Some((48_000, 2)),
            );
            opts.keyframe_interval_frames = 4;
            let mut sink = open_container(&real_mkv, opts).unwrap();
            let pixels = vec![120u8; 64 * 48 * 4];
            let tone: Vec<f32> = (0..12_000 * 2)
                .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.4)
                .collect();
            // 12 frames at 4 fps spans 3 seconds so clusters flush to disk before abrupt drop.
            for _ in 0..12 {
                sink.push_bgra(&pixels).unwrap();
                sink.push_audio(&tone).unwrap();
            }
            // Drop without finish() to simulate an abrupt crash leaving unknown Segment size.
        }
        assert!(!inspect_mkv(&real_mkv).unwrap().finalized);
        assert_eq!(list().unwrap()["count"], 1);

        let rec = operation(&json!({"action": "recover", "path": real_mkv})).unwrap();
        assert_eq!(rec["recovered"], true, "{rec}");
        assert_eq!(rec["verified"], true, "{rec}");
        assert_eq!(rec["journal_cleared"], true, "{rec}");
        assert_eq!(rec["state"], "finalized", "{rec}");
        assert!(inspect_mkv(&real_mkv).unwrap().finalized);
        assert!(read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().is_empty());
        assert_eq!(list().unwrap()["count"], 0);
        let decoded = disc_library::preview_media_io::read_source_frame(
            &real_mkv,
            &disc_library::preview_media_io::FrameSelector {
                frame: Some(0),
                ..Default::default()
            },
            0,
        )
        .expect("recovered MKV must decode a real video frame");
        assert_eq!(decoded.width, 64);
        assert_eq!(decoded.height, 48);
    }

    #[test]
    fn invalid_journal_and_state_shapes_are_rejected_and_preserved_without_overwriting() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("invalid-journal-shape");
        let dir = state_dir();
        fs::create_dir_all(&dir).unwrap();
        let journal_path = dir.join(JOURNAL_FILE);
        let clip = data.path.join("sample.ts");
        let mut packets = vec![0u8; 376];
        packets[0] = 0x47;
        packets[188] = 0x47;
        fs::write(&clip, &packets).unwrap();

        let invalid_shapes = [
            "{}",
            "[]",
            "null",
            "\"not-an-object\"",
            r#"{"entries":"not-an-array"}"#,
            r#"{"entries":null}"#,
            r#"{"entries":{}}"#,
            r#"{"entries":[],"unexpected":true}"#,
            r#"{"entries":[{"session":"","path":"a.mp4","container":"mp4","started_unix_ms":1}]}"#,
        ];

        for raw in invalid_shapes {
            fs::write(&journal_path, raw).unwrap();
            assert!(
                read_entries(JOURNAL_FILE, JournalEntry::from_json).is_err(),
                "invalid journal shape must be rejected: {raw}"
            );
            let listed = list().unwrap();
            assert!(
                !listed["warnings"].as_array().unwrap().is_empty(),
                "list must report a warning for invalid journal shape {raw}: {listed}"
            );
            assert_eq!(
                fs::read_to_string(&journal_path).unwrap(),
                raw,
                "list must preserve invalid journal shape {raw}"
            );
            let mut recording = Recording::start(&clip, "ts");
            assert_eq!(
                fs::read_to_string(&journal_path).unwrap(),
                raw,
                "Recording::start must not silently overwrite invalid journal shape {raw}"
            );
            recording.finish();
            assert_eq!(
                fs::read_to_string(&journal_path).unwrap(),
                raw,
                "Recording::finish must not silently overwrite invalid journal shape {raw}"
            );
            assert!(
                clear_journal(|_| true).is_err(),
                "clear_journal must reject invalid journal shape {raw}"
            );
            assert_eq!(
                fs::read_to_string(&journal_path).unwrap(),
                raw,
                "clear_journal must preserve invalid journal shape {raw}"
            );
        }

        // Invalid reviewed.json and moves.json shapes must also be rejected and preserved.
        fs::write(&journal_path, r#"{"entries":[]}"#).unwrap();
        let reviewed_path = dir.join(REVIEWED_FILE);
        fs::write(&reviewed_path, "{}").unwrap();
        assert!(operation(&json!({"action": "keep_partial", "path": clip})).is_err());
        assert_eq!(fs::read_to_string(&reviewed_path).unwrap(), "{}");

        let moves_path = dir.join(MOVES_FILE);
        fs::write(&moves_path, "[]").unwrap();
        assert!(operation(&json!({"action": "discard", "path": clip})).is_err());
        assert_eq!(fs::read_to_string(&moves_path).unwrap(), "[]");
        assert!(operation(&json!({"action": "restore", "path": clip})).is_err());
        assert_eq!(fs::read_to_string(&moves_path).unwrap(), "[]");
    }

    // Decoder leases belong to the whole process. Other tests can be decoding
    // while we change the ceiling or check that the last lease was released.
    fn with_private_budget(check: fn()) {
        let thread = std::thread::current();
        let name = thread.name().expect("recovery test name");
        if std::env::args_os().skip(1).eq(["--exact", name]) {
            return check();
        }
        let result = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", name])
            .output()
            .expect("run recovery test in its own process");
        let stdout = String::from_utf8_lossy(&result.stdout);
        assert!(
            result.status.success() && stdout.contains("1 passed"),
            "{name}: {stdout}\n{}",
            String::from_utf8_lossy(&result.stderr)
        );
    }

    #[test]
    fn audio_only_mkv_recovery_streams_under_tight_budget_honors_yolo_and_cancellation() {
        with_private_budget(check_audio_only_mkv_recovery);
    }

    fn check_audio_only_mkv_recovery() {
        use disc_library::audio_track_splitter::mkv_audio;
        use disc_library::media_pipeline::aac_lc;
        use disc_library::media_pipeline::mkv::{MkvTrackKind, MkvTrackSpec, MkvWriter};
        use disc_library::memory_budget::{
            apply_shared_config, shared_config, shared_ledger, BudgetConfig, Ceiling, ResourceMode,
        };

        struct BudgetRestore(BudgetConfig);
        impl Drop for BudgetRestore {
            fn drop(&mut self) {
                let _ = apply_shared_config(self.0);
            }
        }

        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let _restore = BudgetRestore(shared_config());
        let data = crate::overrides::TestDataDir::new("audio-only-mkv-streaming-budget");

        // 1. Real multi-megabyte (> 2.4 MiB) audio-only PCM MKV written by MkvWriter and left
        //    unfinalized (unknown Segment size), spanning multiple clusters.
        let pcm_mkv = data.path.join("long_pcm_audio.mkv");
        let sample_rate = 48_000u32;
        let channels = 2usize;
        let block_frames = 4_800usize; // 100 ms per block = 19,200 bytes
        let block_count = 130usize; // 13.0 seconds = ~2.5 MiB raw PCM
        let expected_pcm_frames = (block_frames * block_count) as u64;
        {
            let spec = MkvTrackSpec {
                track_number: 1,
                codec_id: "A_PCM/INT/LIT".to_owned(),
                codec_private: Vec::new(),
                language: *b"eng",
                name: "PCM Audio".to_owned(),
                default_track: true,
                kind: MkvTrackKind::Audio {
                    sample_rate,
                    channels: channels as u16,
                },
            };
            let mut writer = MkvWriter::create(&pcm_mkv, "", &[spec]).unwrap();
            let mut raw = vec![0u8; block_frames * channels * 2];
            for b in 0..block_count {
                for f in 0..block_frames {
                    let t = (b * block_frames + f) as f64 / f64::from(sample_rate);
                    let l = (14_000.0 * (2.0 * std::f64::consts::PI * 440.0 * t).sin()) as i16;
                    let r = (12_000.0 * (2.0 * std::f64::consts::PI * 660.0 * t).sin()) as i16;
                    let off = f * 4;
                    raw[off..off + 2].copy_from_slice(&l.to_le_bytes());
                    raw[off + 2..off + 4].copy_from_slice(&r.to_le_bytes());
                }
                writer
                    .write_block(1, (b as u64) * 100, true, &raw)
                    .unwrap();
            }
            // Drop without finish() so the Segment length remains unknown.
        }
        let pcm_size = fs::metadata(&pcm_mkv).unwrap().len();
        assert!(
            pcm_size > 2 * 1024 * 1024,
            "PCM MKV fixture should exceed 2 MiB (got {pcm_size} bytes)"
        );
        assert!(!inspect_mkv(&pcm_mkv).unwrap().finalized);

        // Enforce a tight 512 KiB R16 Standard memory ceiling — far smaller than the > 2.4 MiB file.
        let tight_ceiling = 512 * 1024u64;
        let _ = apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(tight_ceiling),
            reserve: Some(0),
        });

        let pcm_res = recover(pcm_mkv.to_str().unwrap()).unwrap();
        assert_eq!(pcm_res["recovered"], true, "{pcm_res}");
        assert_eq!(pcm_res["verified"], true, "{pcm_res}");
        assert_eq!(pcm_res["state"], "finalized", "{pcm_res}");
        assert_eq!(pcm_res["video_track"], false, "{pcm_res}");
        assert_eq!(pcm_res["audio_tracks"], 1, "{pcm_res}");
        assert!(inspect_mkv(&pcm_mkv).unwrap().finalized);
        let pcm_samples = pcm_res["tracks"][0]["samples"].as_u64().unwrap_or(0);
        assert!(
            pcm_samples >= 100 * (block_frames as u64) && pcm_samples <= expected_pcm_frames,
            "streaming PCM recovery must report surviving flushed frames: {pcm_res}"
        );
        let resident_after_pcm = shared_ledger().lock().unwrap().resident_system();
        assert_eq!(
            resident_after_pcm, 0,
            "streaming PCM recovery must release every BudgetLease before returning"
        );
        // Independently decode the recovered PCM MKV and verify exact frame count agreement.
        let _ = apply_shared_config(BudgetConfig::default());
        let decoded_pcm = mkv_audio::read_mkv_audio(&fs::read(&pcm_mkv).unwrap())
            .expect("recovered PCM MKV must decode cleanly");
        assert_eq!(decoded_pcm.track.sample_rate, sample_rate);
        assert_eq!(decoded_pcm.track.channels, channels);
        assert_eq!(decoded_pcm.track.frames() as u64, pcm_samples);

        // Re-apply tight 512 KiB Standard budget for AAC streaming + cancellation test.
        let _ = apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(tight_ceiling),
            reserve: Some(0),
        });

        // 2. Real encoded audio-only AAC-LC MKV written by MkvWriter and left unfinalized.
        let aac_mkv = data.path.join("real_aac_audio.mkv");
        let aac_packets = 140usize; // ~3.0 s across multiple clusters
        {
            let asc = vec![0x11, 0x90]; // AAC-LC 48 kHz stereo AudioSpecificConfig
            let spec = MkvTrackSpec {
                track_number: 1,
                codec_id: "A_AAC".to_owned(),
                codec_private: asc,
                language: *b"eng",
                name: "AAC Audio".to_owned(),
                default_track: true,
                kind: MkvTrackKind::Audio {
                    sample_rate: 48_000,
                    channels: 2,
                },
            };
            let mut writer = MkvWriter::create(&aac_mkv, "", &[spec]).unwrap();
            let mut history = vec![[0.0f64; 1024]; 2];
            let mut pcm_frame = vec![0i16; 1024 * 2];
            for p in 0..aac_packets {
                for n in 0..1024 {
                    let t = (p * 1024 + n) as f64 / 48_000.0;
                    let s = (10_000.0 * (2.0 * std::f64::consts::PI * 523.25 * t).sin()) as i16;
                    pcm_frame[n * 2] = s;
                    pcm_frame[n * 2 + 1] = s;
                }
                let pkt = aac_lc::encode_aac_lc_frame(&pcm_frame, &mut history, 2, 48_000, 128);
                let pts_ms = ((p as u64) * 1024 * 1_000) / 48_000;
                writer.write_block(1, pts_ms, true, &pkt).unwrap();
            }
        }
        let aac_before = fs::read(&aac_mkv).unwrap();

        // Cooperative cancellation must stop promptly, leave the file byte-for-byte untouched,
        // and leak zero memory leases.
        let cancel_now = AtomicBool::new(true);
        let cancelled = recover_with_cancel(aac_mkv.to_str().unwrap(), &cancel_now);
        assert!(
            cancelled.is_err(),
            "cancelled audio-only MKV recovery must return Err"
        );
        assert_eq!(
            fs::read(&aac_mkv).unwrap(),
            aac_before,
            "cancelled recovery must not modify the MKV on disk"
        );
        assert_eq!(shared_ledger().lock().unwrap().resident_system(), 0);

        // Uncancelled recovery under the same tight 512 KiB Standard budget succeeds.
        let aac_res = recover(aac_mkv.to_str().unwrap()).unwrap();
        assert_eq!(aac_res["recovered"], true, "{aac_res}");
        assert_eq!(aac_res["verified"], true, "{aac_res}");
        assert_eq!(aac_res["audio_tracks"], 1, "{aac_res}");
        let aac_samples = aac_res["tracks"][0]["samples"].as_u64().unwrap_or(0);
        assert!(
            aac_samples >= 80 * 1024 && aac_samples <= (aac_packets as u64) * 1024,
            "{aac_res}"
        );
        assert_eq!(shared_ledger().lock().unwrap().resident_system(), 0);

        // 3. Budget refusal in Standard mode vs uncapped recovery in YOLO mode (R16):
        //    Create a real audio-only AAC MKV whose single Tracks/CodecPrivate header (~96 KiB via
        //    padding or a real FLAC/PCM track with a > 64 KiB element) exceeds an ultra-tight
        //    48 KiB Standard ceiling, then verify Standard refuses cleanly and YOLO succeeds!
        let large_header_mkv = data.path.join("budget_gated_audio.mkv");
        {
            let mut padded_asc = vec![0x11, 0x90];
            padded_asc.resize(96 * 1024, 0);
            let spec = MkvTrackSpec {
                track_number: 1,
                codec_id: "A_AAC".to_owned(),
                codec_private: padded_asc,
                language: *b"eng",
                name: "AAC Audio".to_owned(),
                default_track: true,
                kind: MkvTrackKind::Audio {
                    sample_rate: 48_000,
                    channels: 2,
                },
            };
            let mut writer = MkvWriter::create(&large_header_mkv, "", &[spec]).unwrap();
            let mut history = vec![[0.0f64; 1024]; 2];
            let pcm_frame = vec![4_000i16; 1024 * 2];
            for p in 0..8usize {
                let pkt = aac_lc::encode_aac_lc_frame(&pcm_frame, &mut history, 2, 48_000, 128);
                writer.write_block(1, (p as u64) * 400, true, &pkt).unwrap();
            }
        }
        let gated_before = fs::read(&large_header_mkv).unwrap();

        let _ = apply_shared_config(BudgetConfig {
            mode: ResourceMode::Standard,
            ceiling: Ceiling::Bytes(48 * 1024),
            reserve: Some(0),
        });
        let budget_refused = recover(large_header_mkv.to_str().unwrap());
        assert!(
            budget_refused.is_err()
                || budget_refused
                    .as_ref()
                    .is_ok_and(|v| v["recovered"] == false && v["verified"] == false),
            "Standard mode with 48 KiB ceiling must refuse a 96 KiB Tracks allocation: {budget_refused:?}"
        );
        assert_eq!(
            fs::read(&large_header_mkv).unwrap(),
            gated_before,
            "budget refusal must leave the MKV file untouched"
        );
        assert_eq!(shared_ledger().lock().unwrap().resident_system(), 0);

        // Switching to YOLO mode lifts software ceilings with no hard caps.
        let _ = apply_shared_config(BudgetConfig {
            mode: ResourceMode::Yolo,
            ceiling: Ceiling::Bytes(48 * 1024),
            reserve: Some(0),
        });
        let yolo_res = recover(large_header_mkv.to_str().unwrap()).unwrap();
        assert_eq!(yolo_res["recovered"], true, "{yolo_res}");
        assert_eq!(yolo_res["verified"], true, "{yolo_res}");
        assert!(inspect_mkv(&large_header_mkv).unwrap().finalized);

        // Independently decode the recovered AAC MKV to confirm genuine playable audio.
        let decoded_aac = mkv_audio::read_mkv_audio(&fs::read(&aac_mkv).unwrap())
            .expect("recovered AAC MKV must decode cleanly");
        assert_eq!(decoded_aac.track.sample_rate, 48_000);
        assert_eq!(decoded_aac.track.channels, 2);
        assert_eq!(decoded_aac.track.frames() as u64, aac_samples);
    }

    #[test]
    fn flv_recovery_refuses_undecodable_media_retains_journal_and_verifies_real_playable_flv() {
        with_private_budget(check_flv_recovery);
    }

    fn check_flv_recovery() {
        use crate::container_recording::{ContainerEncodeOptions, RecordingContainer};
        use disc_library::media_pipeline::compute::ComputeTopology;
        use disc_library::media_pipeline::h264::RealH264Encoder;
        use disc_library::media_pipeline::types::MemoryPolicy;
        use disc_library::memory_budget::shared_ledger;

        let _lock = crate::overrides::test_env_lock();
        let _budget_lock = disc_library::memory_budget::shared_budget_test_lock();
        let data = crate::overrides::TestDataDir::new("flv-playability-recovery");

        let push_tag = |buf: &mut Vec<u8>, kind: u8, timestamp: u32, payload: &[u8]| {
            let [ext, high, mid, low] = timestamp.to_be_bytes();
            let size = payload.len() as u32;
            buf.extend_from_slice(&[
                kind,
                ((size >> 16) & 0xff) as u8,
                ((size >> 8) & 0xff) as u8,
                (size & 0xff) as u8,
                high,
                mid,
                low,
                ext,
                0,
                0,
                0,
            ]);
            buf.extend_from_slice(payload);
            buf.extend_from_slice(&(11 + size).to_be_bytes());
        };
        let metadata_zero = b"\x02\0\nonMetaData\x08\0\0\0\x01\0\x08duration\0\0\0\0\0\0\0\0\0";

        // 1. Corrupt FLV without decoder configuration (exact 86-byte audit repro):
        //    onMetaData duration=0 + timestamped AVC NALU tag with no avcC sequence header.
        let missing_cfg = data.path.join("missing_avcc.flv");
        let mut missing_cfg_bytes = b"FLV\x01\x01\0\0\0\x09\0\0\0\0".to_vec();
        push_tag(&mut missing_cfg_bytes, 18, 0, metadata_zero);
        push_tag(&mut missing_cfg_bytes, 9, 0x01020304, &[0x17, 1, 0, 0, 0, 1]);
        fs::write(&missing_cfg, &missing_cfg_bytes).unwrap();
        let owner = Recording::start(&missing_cfg, "flv");
        drop(owner);

        let resp = operation(&json!({"action": "recover", "path": missing_cfg})).unwrap();
        assert_eq!(resp["recovered"], false, "{resp}");
        assert_eq!(resp["verified"], false, "{resp}");
        assert_eq!(resp["journal_cleared"], false, "{resp}");
        assert_eq!(resp["state"], "partial", "{resp}");
        assert!(
            resp["container_note"]
                .as_str()
                .is_some_and(|s| s.contains("not playable")),
            "{resp}"
        );
        assert_eq!(
            fs::read(&missing_cfg).unwrap(),
            missing_cfg_bytes,
            "undecodable FLV without decoder config must not be mutated on disk"
        );
        assert_eq!(
            read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().len(),
            1,
            "journal must retain undecodable FLV"
        );
        assert_eq!(shared_ledger().lock().unwrap().resident_system(), 0);
        operation(&json!({"action": "keep_partial", "path": missing_cfg})).unwrap();
        assert!(read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().is_empty());

        // 2. Corrupt FLV with valid avcC sequence header + garbage AVC payload.
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h, fps) = (64usize, 48usize, 30u32);
        let mut encoder = RealH264Encoder::new(w, h, fps, 600);
        let avcc = encoder.avcc_record().to_vec();
        let y = vec![110u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        let (good_sample, _) = encoder.encode_yuv420p(&topology, &y, &u, &v, 0, true);

        let corrupt_avc = data.path.join("corrupt_avc_payload.flv");
        let mut corrupt_avc_bytes = b"FLV\x01\x01\0\0\0\x09\0\0\0\0".to_vec();
        push_tag(&mut corrupt_avc_bytes, 18, 0, metadata_zero);
        let mut seq_tag = vec![0x17, 0x00, 0x00, 0x00, 0x00];
        seq_tag.extend_from_slice(&avcc);
        push_tag(&mut corrupt_avc_bytes, 9, 0, &seq_tag);
        push_tag(
            &mut corrupt_avc_bytes,
            9,
            100,
            &[0x17, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x65, 0xde, 0xad, 0xbe],
        );
        fs::write(&corrupt_avc, &corrupt_avc_bytes).unwrap();
        let owner = Recording::start(&corrupt_avc, "flv");
        drop(owner);

        let corrupt_resp = operation(&json!({"action": "recover", "path": corrupt_avc})).unwrap();
        assert_eq!(corrupt_resp["recovered"], false, "{corrupt_resp}");
        assert_eq!(corrupt_resp["verified"], false, "{corrupt_resp}");
        assert_eq!(corrupt_resp["journal_cleared"], false, "{corrupt_resp}");
        assert_eq!(corrupt_resp["state"], "partial", "{corrupt_resp}");
        assert_eq!(
            fs::read(&corrupt_avc).unwrap(),
            corrupt_avc_bytes,
            "corrupt AVC FLV must keep its original bytes"
        );
        operation(&json!({"action": "keep_partial", "path": corrupt_avc})).unwrap();

        // 3. Corrupt FLV with valid first keyframe + corrupt second frame (catches corruption past frame 0).
        let corrupt_second = data.path.join("corrupt_second_frame.flv");
        let mut corrupt_second_bytes = b"FLV\x01\x01\0\0\0\x09\0\0\0\0".to_vec();
        push_tag(&mut corrupt_second_bytes, 18, 0, metadata_zero);
        push_tag(&mut corrupt_second_bytes, 9, 0, &seq_tag);
        let mut good_tag = vec![0x17, 0x01, 0x00, 0x00, 0x00];
        good_tag.extend_from_slice(&good_sample.avcc_sample);
        push_tag(&mut corrupt_second_bytes, 9, 0, &good_tag);
        push_tag(
            &mut corrupt_second_bytes,
            9,
            40,
            &[0x27, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x41, 0xde, 0xad, 0xbe],
        );
        fs::write(&corrupt_second, &corrupt_second_bytes).unwrap();
        let owner = Recording::start(&corrupt_second, "flv");
        drop(owner);
        let second_resp = operation(&json!({"action": "recover", "path": corrupt_second})).unwrap();
        assert_eq!(second_resp["recovered"], false, "{second_resp}");
        assert_eq!(second_resp["verified"], false, "{second_resp}");
        assert_eq!(second_resp["journal_cleared"], false, "{second_resp}");
        assert_eq!(fs::read(&corrupt_second).unwrap(), corrupt_second_bytes);
        operation(&json!({"action": "keep_partial", "path": corrupt_second})).unwrap();

        // 4. Truncated trailing FLV tag appended after valid frames must also be refused.
        let truncated_tail = data.path.join("truncated_tail.flv");
        let mut truncated_bytes = b"FLV\x01\x01\0\0\0\x09\0\0\0\0".to_vec();
        push_tag(&mut truncated_bytes, 18, 0, metadata_zero);
        push_tag(&mut truncated_bytes, 9, 0, &seq_tag);
        push_tag(&mut truncated_bytes, 9, 0, &good_tag);
        push_tag(&mut truncated_bytes, 9, 40, &good_tag);
        truncated_bytes.extend_from_slice(&[0x09, 0x00, 0x00, 0x20, 0x00, 0x00, 0x50]);
        fs::write(&truncated_tail, &truncated_bytes).unwrap();
        let owner = Recording::start(&truncated_tail, "flv");
        drop(owner);
        let trunc_resp = operation(&json!({"action": "recover", "path": truncated_tail})).unwrap();
        assert_eq!(trunc_resp["recovered"], false, "{trunc_resp}");
        assert_eq!(trunc_resp["verified"], false, "{trunc_resp}");
        assert_eq!(trunc_resp["journal_cleared"], false, "{trunc_resp}");
        assert_eq!(fs::read(&truncated_tail).unwrap(), truncated_bytes);
        operation(&json!({"action": "keep_partial", "path": truncated_tail})).unwrap();
        assert!(read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().is_empty());

        // 5. Real interrupted playable FLV recording (real H.264 + AAC written by open_container
        //    and dropped without finish()) verifies cancellation, recovers cleanly, verifies full
        //    decode, clears journal, and decodes through preview_media_io.
        let real_flv = data.path.join("real_interrupted.flv");
        {
            let opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Flv,
                64,
                48,
                (30, 1),
                800,
                Some((48_000, 2)),
            );
            let mut sink = open_container(&real_flv, opts).unwrap();
            let pixels = vec![120u8; 64 * 48 * 4];
            let tone: Vec<f32> = (0..1600 * 2)
                .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.4)
                .collect();
            for _ in 0..8 {
                sink.push_bgra(&pixels).unwrap();
                sink.push_audio(&tone).unwrap();
            }
            // Drop without finish() so onMetaData duration remains 0.0 and journal remains open.
        }
        assert!(!inspect_flv(&real_flv).unwrap().finalized);
        assert_eq!(list().unwrap()["count"], 1);
        let real_before = fs::read(&real_flv).unwrap();

        // Cooperative cancellation must leave the file untouched and leak zero leases.
        let cancelled =
            recover_with_cancel(real_flv.to_str().unwrap(), &AtomicBool::new(true));
        assert!(cancelled.is_err(), "cancelled FLV recovery must return Err");
        assert_eq!(fs::read(&real_flv).unwrap(), real_before);
        assert_eq!(shared_ledger().lock().unwrap().resident_system(), 0);

        let rec = operation(&json!({"action": "recover", "path": real_flv})).unwrap();
        assert_eq!(rec["recovered"], true, "{rec}");
        assert_eq!(rec["verified"], true, "{rec}");
        assert_eq!(rec["journal_cleared"], true, "{rec}");
        assert_eq!(rec["state"], "finalized", "{rec}");
        assert!(rec["duration_ms"].as_u64().unwrap_or(0) > 0, "{rec}");
        assert_eq!(rec["video_track"], true, "{rec}");
        assert_eq!(rec["audio_tracks"], 1, "{rec}");
        assert!(inspect_flv(&real_flv).unwrap().finalized);
        assert!(read_entries(JOURNAL_FILE, JournalEntry::from_json).unwrap().is_empty());
        assert_eq!(list().unwrap()["count"], 0);
        assert_eq!(shared_ledger().lock().unwrap().resident_system(), 0);

        let decoded = disc_library::preview_media_io::read_source_frame(
            &real_flv,
            &disc_library::preview_media_io::FrameSelector {
                frame: Some(0),
                ..Default::default()
            },
            0,
        )
        .expect("recovered FLV must decode a real video frame");
        assert_eq!(decoded.width, 64);
        assert_eq!(decoded.height, 48);

        // Calling recover again on the already-finalized FLV does not falsely re-certify recovery.
        let again = operation(&json!({"action": "recover", "path": real_flv})).unwrap();
        assert_eq!(again["recovered"], false, "{again}");
        assert_eq!(again["verified"], false, "{again}");
        assert_eq!(again["state"], "finalized", "{again}");

        // 6. Real interrupted multitrack FLV recording with enabled speech boost recovers cleanly,
        //    verifies full AAC decode of both primary and Enhanced FLV multitrack tracks, and
        //    reports both audio tracks.
        let boost_flv = data.path.join("real_interrupted_speech_boost.flv");
        {
            let mut opts = ContainerEncodeOptions::basic_default(
                RecordingContainer::Flv,
                64,
                48,
                (30, 1),
                800,
                Some((48_000, 2)),
            );
            opts.speech_boost = Some(crate::speech_boost::SpeechBoostSettings::default());
            let mut sink = open_container(&boost_flv, opts).unwrap();
            let pixels = vec![120u8; 64 * 48 * 4];
            let tone: Vec<f32> = (0..1600 * 2)
                .map(|i| ((i / 2) as f32 * 1_200.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.35)
                .collect();
            for _ in 0..8 {
                sink.push_bgra(&pixels).unwrap();
                sink.push_audio(&tone).unwrap();
            }
        }
        let boost_rec = operation(&json!({"action": "recover", "path": boost_flv})).unwrap();
        assert_eq!(boost_rec["recovered"], true, "{boost_rec}");
        assert_eq!(boost_rec["verified"], true, "{boost_rec}");
        assert_eq!(boost_rec["audio_tracks"], 2, "{boost_rec}");
        assert_eq!(shared_ledger().lock().unwrap().resident_system(), 0);
    }
}
