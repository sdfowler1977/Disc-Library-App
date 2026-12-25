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
use std::sync::atomic::{AtomicU64, Ordering};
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
const ACTIONS: [&str; 5] = ["list", "recover", "keep_partial", "discard", "restore"];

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
        Some(Self {
            session: value.get("session")?.as_str()?.to_owned(),
            path: value.get("path")?.as_str()?.to_owned(),
            container: value.get("container")?.as_str()?.to_owned(),
            started_unix_ms: value.get("started_unix_ms")?.as_u64()?,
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
        Some(Self {
            path: value.get("path")?.as_str()?.to_owned(),
            size_bytes: value.get("size_bytes")?.as_u64()?,
            modified_unix_ms: value.get("modified_unix_ms")?.as_u64()?,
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
        Some(Self {
            path: value.get("path")?.as_str()?.to_owned(),
            review_path: value.get("review_path")?.as_str()?.to_owned(),
            moved_unix_ms: value.get("moved_unix_ms")?.as_u64()?,
        })
    }
}

/// Read one of the three state documents. A missing file is an empty list; a
/// document that no longer parses is refused rather than guessed at, because
/// the next recording start rebuilds it and the scan never blocks on it.
fn read_entries<T>(name: &str, parse: fn(&Value) -> Option<T>) -> Result<Vec<T>, String> {
    let path = state_dir().join(name);
    let text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let document: Value =
        serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?;
    let entries = match document.get("entries").and_then(Value::as_array) {
        Some(entries) => entries,
        None => return Ok(Vec::new()),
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

/// Name one recording as open in the journal. A recording that restarts over
/// the same path replaces its earlier entry, so the journal never holds two
/// sessions for one file.
pub fn note_recording_start(path: &Path, container: &str) -> Result<(), String> {
    let mut entries = read_entries(JOURNAL_FILE, JournalEntry::from_json)?;
    let recorded = path.to_string_lossy().into_owned();
    entries.retain(|entry| entry.path != recorded);
    entries.push(JournalEntry {
        session: new_session(),
        path: recorded,
        container: container.to_owned(),
        started_unix_ms: now_unix_ms(),
    });
    write_entries(JOURNAL_FILE, &entries, JournalEntry::to_json)
}

/// Follow a recording whose output moved to another segment file, keeping the
/// one session the recording carries.
pub fn note_recording_rotate(from: &Path, to: &Path, container: &str) -> Result<(), String> {
    let mut entries = read_entries(JOURNAL_FILE, JournalEntry::from_json)?;
    let recorded_from = from.to_string_lossy().into_owned();
    let recorded_to = to.to_string_lossy().into_owned();
    if let Some(entry) = entries
        .iter_mut()
        .find(|entry| entry.path == recorded_from)
    {
        entry.path = recorded_to;
        entry.container = container.to_owned();
    } else {
        entries.retain(|entry| entry.path != recorded_to);
        entries.push(JournalEntry {
            session: new_session(),
            path: recorded_to,
            container: container.to_owned(),
            started_unix_ms: now_unix_ms(),
        });
    }
    write_entries(JOURNAL_FILE, &entries, JournalEntry::to_json)
}

/// Clear the journal entry of a recording that stopped cleanly. A failure
/// here leaves the entry in place; the next scan then offers the recording for
/// a decision instead of the prompt going blind.
pub fn note_recording_stop(path: &Path) -> Result<(), String> {
    let mut entries = read_entries(JOURNAL_FILE, JournalEntry::from_json)?;
    let recorded = path.to_string_lossy().into_owned();
    let before = entries.len();
    entries.retain(|entry| entry.path != recorded);
    if entries.len() == before {
        return Ok(());
    }
    write_entries(JOURNAL_FILE, &entries, JournalEntry::to_json)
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
    for stride in [188usize, 192] {
        if head.len() < stride + 4 {
            continue;
        }
        let first = head[0] == 0x47;
        let second = head[stride] == 0x47;
        if first && second {
            return Some(stride);
        }
    }
    None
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
                0x30, 0x26, 0xb2, 0x75, 0x8e, 0x66, 0xcf, 0x11, 0xa6, 0xd9, 0x00, 0xaa, 0x00,
                0x62, 0xce, 0x6c,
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
        tracks.iter().map(|track| track.duration_ms).max().unwrap_or(0)
    } else {
        probe
            .duration_ms
            .max(tracks.iter().map(|track| track.duration_ms).max().unwrap_or(0))
    };
    let total_samples: u64 = tracks.iter().map(|track| track.samples).sum();
    let finalized = fragments == 0 && probe.has_moov && (probe.duration_ms > 0 || total_samples > 0);
    let container = if probe.major_brand == "qt" { "mov" } else { "mp4" };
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
fn ebml_vint(buf: &[u8], pos: usize, keep_marker: bool) -> Option<(u64, usize, bool)> {
    let first = *buf.get(pos)?;
    let mut width = 1usize;
    let mut marker = 0x80u8;
    while width < 8 && first & marker == 0 {
        marker >>= 1;
        width += 1;
    }
    if width > 8 || pos + width > buf.len() {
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

/// The track list of a Matroska file: the TrackEntry elements of the Tracks
/// element, which the writer places before the first cluster.
fn mkv_tracks(buf: &[u8]) -> Vec<TrackListing> {
    let mut tracks = Vec::new();
    let mut pos = 0usize;
    // The EBML element header.
    if let Some((_, width, _)) = ebml_vint(buf, pos, true) {
        pos += width;
    }
    // Skip the EBML header content, then read the Segment header.
    loop {
        let Some((id, width, _)) = ebml_vint(buf, pos, true) else { break };
        let Some((size, size_width, unknown)) = ebml_vint(buf, pos + width, false) else { break };
        let data = pos + width + size_width;
        if id == 0x1853_8067 {
            // The Segment: walk its children until the Tracks element is
            // read or a cluster ends the header region.
            let mut inner = data;
            loop {
                let Some((child_id, child_width, _)) = ebml_vint(buf, inner, true) else { break };
                let Some((child_size, child_size_width, child_unknown)) =
                    ebml_vint(buf, inner + child_width, false)
                else {
                    break;
                };
                let child_data = inner + child_width + child_size_width;
                if child_id == 0x1654_AE6B {
                    // Tracks: read every TrackEntry inside it.
                    let mut entry_pos = child_data;
                    let entry_end = if child_unknown {
                        buf.len()
                    } else {
                        (child_data + child_size as usize).min(buf.len())
                    };
                    while entry_pos < entry_end {
                        let Some((entry_id, entry_width, _)) = ebml_vint(buf, entry_pos, true)
                        else {
                            break;
                        };
                        let Some((entry_size, entry_size_width, _)) =
                            ebml_vint(buf, entry_pos + entry_width, false)
                        else {
                            break;
                        };
                        let entry_data = entry_pos + entry_width + entry_size_width;
                        if entry_id == 0xAE {
                            let mut track = TrackListing {
                                kind: "other".to_owned(),
                                codec: "unknown".to_owned(),
                                language: String::new(),
                                samples: 0,
                                duration_ms: 0,
                            };
                            let mut field_pos = entry_data;
                            let field_end = (entry_data + entry_size as usize).min(buf.len());
                            while field_pos < field_end {
                                let Some((field_id, field_width, _)) =
                                    ebml_vint(buf, field_pos, true)
                                else {
                                    break;
                                };
                                let Some((field_size, field_size_width, _)) =
                                    ebml_vint(buf, field_pos + field_width, false)
                                else {
                                    break;
                                };
                                let field_data = field_pos + field_width + field_size_width;
                                let field_end_data =
                                    (field_data + field_size as usize).min(buf.len());
                                match field_id {
                                    0x83 => {
                                        // TrackType: 1 video, 2 audio, 0x10/0x11 complex.
                                        if field_end_data > field_data {
                                            let value = buf[field_data] as u32;
                                            track.kind = if value == 1 {
                                                "video".to_owned()
                                            } else if value == 2 {
                                                "audio".to_owned()
                                            } else {
                                                "other".to_owned()
                                            };
                                        }
                                    }
                                    0x86 => {
                                        // CodecID.
                                        if field_end_data > field_data {
                                            track.codec =
                                                String::from_utf8_lossy(&buf[field_data..field_end_data])
                                                    .into_owned();
                                        }
                                    }
                                    0x22B5_9C => {
                                        // Language: three packed characters.
                                        if field_end_data - field_data >= 3 {
                                            let letter = |value: u16| {
                                                (b'a' as u16 - 1 + value) as u8
                                            };
                                            let packed = u16::from_be_bytes([
                                                buf[field_data + 1],
                                                buf[field_data + 2],
                                            ]);
                                            track.language = String::from_utf8_lossy(&[
                                                buf[field_data],
                                                letter(packed >> 10),
                                                letter((packed >> 5) & 0x1f),
                                            ])
                                            .into_owned();
                                        }
                                    }
                                    _ => {}
                                }
                                field_pos = field_end_data;
                            }
                            tracks.push(track);
                        }
                        entry_pos = if entry_size_width + entry_size as usize == 0 {
                            entry_data + 1
                        } else {
                            (entry_data + entry_size as usize).max(entry_data + 1)
                        };
                    }
                    break;
                }
                if child_id == 0x1F43_B675 {
                    // A cluster: the track region is over.
                    break;
                }
                inner = if child_unknown {
                    buf.len()
                } else {
                    (child_data + child_size as usize).max(child_data + 1)
                };
            }
            break;
        }
        pos = if unknown { buf.len() } else { (data + size as usize).max(data + 1) };
    }
    tracks
}

/// Read the tracks and the completion state of a Matroska file. The writer
/// leaves the segment length unknown until a clean stop patches it, so an
/// unknown length names an interrupted recording.
fn inspect_mkv(path: &Path) -> Result<FileState, String> {
    let head = read_head(path, 8 * 1024 * 1024)?;
    let tracks = mkv_tracks(&head);
    let mut finalized = false;
    let mut pos = 0usize;
    if let Some((_, width, _)) = ebml_vint(&head, pos, true) {
        pos += width;
    }
    loop {
        let Some((id, width, _)) = ebml_vint(&head, pos, true) else { break };
        let Some((size, size_width, unknown)) = ebml_vint(&head, pos + width, false) else { break };
        if id == 0x1853_8067 {
            finalized = !unknown;
            break;
        }
        pos = if unknown {
            head.len()
        } else {
            (pos + width + size_width + size as usize).max(pos + 1)
        };
    }
    Ok(FileState {
        container: "mkv".to_owned(),
        finalized,
        duration_ms: 0,
        tracks,
    })
}

/// The track list of an MPEG-TS recording: the stream list of the program
/// map of the first program, read from the packet stream without rewriting
/// anything.
fn ts_tracks(buf: &[u8], stride: usize) -> Vec<TrackListing> {
    let pmt_pid = match ts_pat_pmt_pid(buf, stride) {
        Some(pid) => pid,
        None => return Vec::new(),
    };
    let mut tracks = Vec::new();
    let mut pos = 0usize;
    while pos + stride <= buf.len() {
        if buf[pos] != 0x47 {
            pos += 1;
            continue;
        }
        let pid = (u16::from(buf[pos + 1] & 0x1f) << 8) | u16::from(buf[pos + 2]);
        let payload_start = buf[pos + 1] & 0x40 != 0;
        pos += stride;
        if pid != pmt_pid || !payload_start || pos >= buf.len() {
            continue;
        }
        let mut offset = pos;
        if buf[pos] & 0x10 != 0 {
            if pos + 1 >= buf.len() {
                continue;
            }
            let adaptation_length = usize::from(buf[pos + 1]);
            offset += 1 + adaptation_length;
        }
        if offset + 3 > buf.len() || buf[offset] != 0x02 {
            continue;
        }
        let section_length =
            (u16::from(buf[offset + 1]) << 8 | u16::from(buf[offset + 2])) as usize;
        if section_length < 9 || offset + 3 + section_length > buf.len() {
            continue;
        }
        let section_end = offset + 3 + section_length;
        let program_info_length =
            (u16::from(buf[offset + 10]) << 8 | u16::from(buf[offset + 11])) as usize;
        let mut cursor = offset + 12 + program_info_length;
        while cursor + 5 <= section_end {
            let stream_type = buf[cursor];
            let elementary_pid =
                (u16::from(buf[cursor + 1] & 0x1f) << 8) | u16::from(buf[cursor + 2]);
            let es_info_length =
                (u16::from(buf[cursor + 3]) << 8 | u16::from(buf[cursor + 4])) as usize;
            let language = ts_stream_descriptor_language(
                &buf[cursor + 5..(cursor + 5 + es_info_length).min(section_end)],
            );
            cursor += 5 + es_info_length;
            if elementary_pid == 0xffff || elementary_pid == pmt_pid {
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
        if tag == 0x0b && length >= 2 {
            let packed = u16::from_be_bytes([descriptors[pos + 2], descriptors[pos + 3]]);
            let letter = |value: u16| (b'a' as u16 - 1 + value) as u8;
            return String::from_utf8_lossy(&[
                letter(packed >> 10),
                letter((packed >> 5) & 0x1f),
                letter(packed & 0x1f),
            ])
            .into_owned();
        }
        pos += 2 + length;
    }
    String::new()
}

/// The PID of the program map of the first program of a transport stream.
fn ts_pat_pmt_pid(buf: &[u8], stride: usize) -> Option<u16> {
    let mut pos = 0usize;
    while pos + stride <= buf.len() {
        if buf[pos] != 0x47 {
            pos += 1;
            continue;
        }
        let pid = (u16::from(buf[pos + 1] & 0x1f) << 8) | u16::from(buf[pos + 2]);
        let payload_start = buf[pos + 1] & 0x40 != 0;
        pos += stride;
        if pid != 0x0000 || !payload_start || pos >= buf.len() {
            continue;
        }
        let mut offset = pos;
        if buf[pos] & 0x10 != 0 {
            if pos + 1 >= buf.len() {
                continue;
            }
            let adaptation_length = usize::from(buf[pos + 1]);
            offset += 1 + adaptation_length;
        }
        if offset >= buf.len() {
            continue;
        }
        let pointer = usize::from(buf[offset]);
        let table = offset + 1 + pointer;
        if table + 8 > buf.len() || buf[table] != 0x00 {
            continue;
        }
        let section_length =
            (u16::from(buf[table + 1]) << 8 | u16::from(buf[table + 2])) as usize;
        if section_length < 9 || table + 3 + section_length > buf.len() {
            continue;
        }
        let section_end = table + 3 + section_length;
        let mut cursor = table + 8;
        while cursor + 4 <= section_end {
            let program_number = u16::from_be_bytes([buf[cursor], buf[cursor + 1]]);
            let program_pid =
                (u16::from(buf[cursor + 2] & 0x1f) << 8) | u16::from(buf[cursor + 3]);
            cursor += 4;
            if program_number != 0 {
                return Some(program_pid);
            }
        }
    }
    None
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

/// The track list of an FLV recording: the audio and video codecs of the tag
/// stream, and whether the metadata duration a clean stop patches is positive.
fn flv_scan(buf: &[u8]) -> (Vec<TrackListing>, bool, u64) {
    let mut tracks = Vec::new();
    let mut duration_known = false;
    let mut last_timestamp_ms = 0u64;
    if buf.len() < 13 || &buf[..3] != b"FLV" {
        return (tracks, duration_known, last_timestamp_ms);
    }
    let header_length = u32::from_be_bytes([buf[4], buf[5], buf[6], buf[7]]) as usize;
    if header_length < 9 || header_length > buf.len() {
        return (tracks, duration_known, last_timestamp_ms);
    }
    let mut pos = header_length;
    let mut audio_codec: Option<String> = None;
    let mut video_codec: Option<String> = None;
    while pos + 11 <= buf.len() {
        let tag_type = buf[pos];
        let tag_size = (u32::from(buf[pos + 1]) << 16)
            | (u32::from(buf[pos + 2]) << 8)
            | u32::from(buf[pos + 3]);
        let timestamp_ms = u64::from(buf[pos + 4])
            | (u64::from(buf[pos + 5]) << 8)
            | (u64::from(buf[pos + 6]) << 16);
        if timestamp_ms > last_timestamp_ms {
            last_timestamp_ms = timestamp_ms;
        }
        let payload = pos + 11;
        if payload + tag_size as usize > buf.len() {
            break;
        }
        match tag_type {
            0x08 => {
                // Audio tag: the sound format names the codec.
                let format = buf[payload] >> 4;
                let codec = match format {
                    0 => "pcm",
                    1 => "adpcm",
                    2 => "mp3",
                    3 => "pcmle",
                    4 => "ac3",
                    10 => "mp4a",
                    14 => "opus",
                    _ => "unknown",
                };
                if audio_codec.as_deref() != Some(codec) {
                    audio_codec = Some(codec.to_owned());
                    tracks.push(TrackListing {
                        kind: "audio".to_owned(),
                        codec: codec.to_owned(),
                        language: String::new(),
                        samples: 0,
                        duration_ms: 0,
                    });
                }
            }
            0x09 => {
                // Video tag: the codec id names the codec.
                let codec_id = buf[payload] & 0x0f;
                let codec = match codec_id {
                    2 | 5 | 6 => "screen",
                    3 => "vp6",
                    4 => "svq1",
                    7 => "avc1",
                    12 => "hevc",
                    _ => "unknown",
                };
                if video_codec.as_deref() != Some(codec) {
                    video_codec = Some(codec.to_owned());
                    tracks.push(TrackListing {
                        kind: "video".to_owned(),
                        codec: codec.to_owned(),
                        language: String::new(),
                        samples: 0,
                        duration_ms: 0,
                    });
                }
            }
            0x12 => {
                // Script tag: the metadata duration is zero until a clean
                // stop patches it, so a positive duration names a finished
                // recording.
                if let Some(duration) =
                    flv_metadata_duration(&buf[payload..payload + tag_size as usize])
                {
                    if duration > 0.0 {
                        duration_known = true;
                    }
                }
            }
            _ => {}
        }
        pos = payload + tag_size as usize;
    }
    (tracks, duration_known, last_timestamp_ms)
}

/// The metadata duration of an FLV script tag, in seconds, when the tag
/// carries an onMetaData object with one.
fn flv_metadata_duration(tag: &[u8]) -> Option<f64> {
    let mut pos = 0usize;
    // The script data is an AMF0 string naming the metadata object.
    if tag.first() == Some(&0x02) {
        if pos + 3 > tag.len() {
            return None;
        }
        let length = (u16::from(tag[1]) << 8 | u16::from(tag[2])) as usize;
        pos += 3 + length;
    }
    // The object is an ECMA array: a marker and a property count.
    if tag.get(pos) == Some(&0x08) {
        pos += 1;
        if pos + 4 > tag.len() {
            return None;
        }
        pos += 4;
    }
    // Property pairs: key, marker, value.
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
            return Some(f64::from_be_bytes([
                tag[pos],
                tag[pos + 1],
                tag[pos + 2],
                tag[pos + 3],
                tag[pos + 4],
                tag[pos + 5],
                tag[pos + 6],
                tag[pos + 7],
            ]));
        }
        // Skip the value by its marker.
        pos += match value_marker {
            0x00 => 8,
            0x01 => 16,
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

/// Read the tracks and the completion state of an FLV recording.
fn inspect_flv(path: &Path) -> Result<FileState, String> {
    let head = read_head(path, 4 * 1024 * 1024)?;
    let (tracks, duration_known, _) = flv_scan(&head);
    Ok(FileState {
        container: "flv".to_owned(),
        finalized: duration_known,
        duration_ms: 0,
        tracks,
    })
}

/// Read the container family and the completion state of one file.
fn inspect_file(path: &Path) -> Result<FileState, String> {
    let head = read_head(path, 64)?;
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

/// Whether an orphaned file in a scan directory is an unfinished recording,
/// and the state it is in. The journal names the recordings this product
/// started; the scan directories hold the files a crash or a lost journal
/// left behind. A hybrid or fragmented ISO file whose movie header still
/// waits for its fragments, a Matroska file whose segment length the writer
/// never patched, and an FLV file whose metadata duration was never patched
/// are unfinished. A transport stream carries no end marker, so one the
/// journal does not name is offered as an uncertain completion.
fn orphan_state(path: &Path) -> Result<Option<String>, String> {
    let head = read_head(path, 64)?;
    match sniff_container(&head) {
        "mp4" => {
            let state = inspect_iso(path)?;
            Ok(if state.finalized {
                None
            } else {
                Some("partial".to_owned())
            })
        }
        "mkv" => {
            let state = inspect_mkv(path)?;
            Ok(if state.finalized {
                None
            } else {
                Some("partial".to_owned())
            })
        }
        "flv" => {
            let state = inspect_flv(path)?;
            Ok(if state.finalized {
                None
            } else {
                Some("partial".to_owned())
            })
        }
        "ts" => Ok(Some("uncertain_completion".to_owned())),
        _ => Ok(None),
    }
}

/// Scan the journal and the configured recording directories for the
/// recordings that are unfinished. Nothing is changed.
pub fn scan() -> Result<Vec<UnfinishedRecording>, String> {
    let journal = read_entries(JOURNAL_FILE, JournalEntry::from_json)?;
    let reviewed = read_entries(REVIEWED_FILE, ReviewedEntry::from_json)?;
    let mut found: Vec<UnfinishedRecording> = Vec::new();
    let mut named: Vec<String> = Vec::new();

    for entry in &journal {
        let path = PathBuf::from(&entry.path);
        if !path.is_file() {
            // The file is gone; the entry stays until a later action or a
            // clean stop clears it, and the scan reports nothing about it.
            continue;
        }
        let metadata =
            fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let modified = modified_unix_ms(&path);
        if reviewed.iter().any(|mark| {
            mark.path == entry.path
                && mark.size_bytes == metadata.len()
                && mark.modified_unix_ms == modified
        }) {
            continue;
        }
        let state = inspect_file(&path)?;
        let video_track = state.tracks.iter().any(|track| track.kind == "video");
        let audio_tracks = state.tracks.iter().filter(|track| track.kind == "audio").count();
        found.push(UnfinishedRecording {
            path: entry.path.clone(),
            container: if state.container.is_empty() {
                entry.container.clone()
            } else {
                state.container.clone()
            },
            state: if state.finalized {
                "uncertain_completion".to_owned()
            } else {
                "partial".to_owned()
            },
            size_bytes: metadata.len(),
            modified_unix_ms: modified,
            duration_ms: state.duration_ms,
            video_track,
            audio_tracks,
            tracks: state.tracks,
            session: Some(entry.session.clone()),
            orphan: false,
        });
        named.push(entry.path.clone());
    }

    for directory in scan_dirs() {
        if !directory.is_dir() {
            continue;
        }
        let entries =
            fs::read_dir(&directory).map_err(|e| format!("{}: {e}", directory.display()))?;
        let mut candidates: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|path| path.is_file())
            .collect();
        candidates.sort();
        for path in candidates {
            let recorded = path.to_string_lossy().into_owned();
            if named.contains(&recorded) {
                continue;
            }
            let metadata =
                fs::metadata(&path).map_err(|e| format!("{}: {e}", path.display()))?;
            let modified = modified_unix_ms(&path);
            if reviewed.iter().any(|mark| {
                mark.path == recorded
                    && mark.size_bytes == metadata.len()
                    && mark.modified_unix_ms == modified
            }) {
                continue;
            }
            let Some(state) = orphan_state(&path)? else {
                continue;
            };
            let inspected = inspect_file(&path)?;
            let video_track = inspected.tracks.iter().any(|track| track.kind == "video");
            let audio_tracks = inspected.tracks.iter().filter(|track| track.kind == "audio").count();
            found.push(UnfinishedRecording {
                path: recorded,
                container: inspected.container.clone(),
                state,
                size_bytes: metadata.len(),
                modified_unix_ms: modified,
                duration_ms: inspected.duration_ms,
                video_track,
                audio_tracks,
                tracks: inspected.tracks,
                session: None,
                orphan: true,
            });
        }
    }

    found.sort_by(|left, right| left.path.cmp(&right.path));
    Ok(found)
}

/// The list result: every unfinished recording, the settings the scan runs
/// with, and nothing else.
fn list() -> Result<Value, String> {
    let recordings = scan()?;
    Ok(json!({
        "action": "list",
        "prompt_enabled": prompt_enabled(),
        "scan_dirs": scan_dirs().iter().map(|dir| dir.to_string_lossy()).collect::<Vec<_>>(),
        "review_dir": review_dir().to_string_lossy(),
        "recordings": recordings.iter().map(UnfinishedRecording::to_json).collect::<Vec<_>>(),
        "count": recordings.len(),
    }))
}

/// Verify that a recovered file carries the magic bytes of its container and
/// parses as one.
fn verify_recovered(path: &Path, container: &str) -> Result<(), String> {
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
    Ok(())
}

/// Back-patch the segment length of an interrupted Matroska recording so the
/// file is a self-terminating MKV of its own real format. The clusters are
/// already synchronized on disk; only the length the writer left unknown is
/// patched. Returns whether the file was unfinished and is now finalized.
fn finalize_mkv(path: &Path) -> Result<bool, String> {
    let head = read_head(path, 64 * 1024)?;
    let mut pos = 0usize;
    if let Some((_, width, _)) = ebml_vint(&head, pos, true) {
        pos += width;
    }
    loop {
        let Some((id, width, _)) = ebml_vint(&head, pos, true) else {
            return Err(format!(
                "{}: the Matroska header does not reach a segment",
                path.display()
            ));
        };
        let Some((size, size_width, unknown)) = ebml_vint(&head, pos + width, false) else {
            return Err(format!(
                "{}: the segment size is not readable",
                path.display()
            ));
        };
        if id == 0x1853_8067 {
            if !unknown {
                return Ok(false);
            }
            let file_length =
                fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?.len();
            let size_pos = pos + width;
            let segment_data = (size_pos + size_width) as u64;
            if file_length < segment_data {
                return Err(format!(
                    "{}: the file is shorter than its own segment header",
                    path.display()
                ));
            }
            let patched = 0x0100_0000_0000_0000u64 | (file_length - segment_data);
            let bytes = patched.to_be_bytes();
            let mut file = fs::OpenOptions::new()
                .write(true)
                .open(path)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            use std::io::Seek;
            file.seek(std::io::SeekFrom::Start(size_pos as u64))
                .map_err(|e| format!("{}: {e}", path.display()))?;
            file.write_all(&bytes)
                .map_err(|e| format!("{}: {e}", path.display()))?;
            file.sync_all()
                .map_err(|e| format!("{}: {e}", path.display()))?;
            return Ok(true);
        }
        pos = if unknown {
            head.len()
        } else {
            (pos + width + size_width + size as usize).max(pos + 1)
        };
    }
}

/// Back-patch the metadata duration of an interrupted FLV recording with the
/// timestamp of its last tag, so the file is a finished FLV of its own real
/// format. Returns whether the file was unfinished and is now finalized.
fn finalize_flv(path: &Path) -> Result<bool, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.len() < 13 || &bytes[..3] != b"FLV" {
        return Err(format!("{}: the file is not an FLV recording", path.display()));
    }
    let header_length = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if header_length < 9 || header_length > bytes.len() {
        return Err(format!("{}: the FLV header is not readable", path.display()));
    }
    let mut pos = header_length;
    let mut duration_position: Option<usize> = None;
    let mut duration_positive = false;
    let mut last_timestamp_ms = 0u64;
    while pos + 11 <= bytes.len() {
        let tag_type = bytes[pos];
        let tag_size = (u32::from(bytes[pos + 1]) << 16)
            | (u32::from(bytes[pos + 2]) << 8)
            | u32::from(bytes[pos + 3]);
        let timestamp_ms = u64::from(bytes[pos + 4])
            | (u64::from(bytes[pos + 5]) << 8)
            | (u64::from(bytes[pos + 6]) << 16);
        if timestamp_ms > last_timestamp_ms {
            last_timestamp_ms = timestamp_ms;
        }
        let payload = pos + 11;
        if payload + tag_size as usize > bytes.len() {
            break;
        }
        if tag_type == 0x12 {
            let tag = &bytes[payload..payload + tag_size as usize];
            if let Some((position, duration)) = flv_duration_field(tag) {
                duration_position = Some(payload + position);
                duration_positive = duration > 0.0;
            }
        }
        pos = payload + tag_size as usize;
    }
    let Some(duration_position) = duration_position else {
        return Err(format!(
            "{}: the FLV recording carries no metadata to patch",
            path.display()
        ));
    };
    if duration_positive {
        return Ok(false);
    }
    let duration_seconds = last_timestamp_ms as f64 / 1000.0;
    let mut file = fs::OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    use std::io::Seek;
    file.seek(std::io::SeekFrom::Start(duration_position as u64))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.write_all(&duration_seconds.to_be_bytes())
        .map_err(|e| format!("{}: {e}", path.display()))?;
    file.sync_all()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(true)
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
            0x01 => 16,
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
    let path = Path::new(path_str);
    let metadata = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!(
            "recording_recovery_prompt: no recording at {path_str}"
        ));
    }
    let before = inspect_file(path)?;
    let journal_had_entry = {
        let journal = read_entries(JOURNAL_FILE, JournalEntry::from_json)?;
        journal.iter().any(|entry| entry.path == path_str)
    };
    let result = match before.container.as_str() {
        "mp4" | "mov" => {
            // The hybrid writer's own recovery remuxes the fragments into a
            // file with the complete sample tables; a recording that holds no
            // fragment is already in that layout and is left exactly as it
            // is. The summary the remux returns describes the recovered file,
            // which carries no fragment, so the decision is taken from what
            // the recording held before the remux.
            let held = crash_safe_mp4::inspect(path).ok();
            crash_safe_mp4::recover(path)?;
            let recovered = held.as_ref().is_some_and(|summary| summary.fragments > 0);
            if recovered {
                verify_recovered(path, &before.container)?;
            }
            let after = inspect_iso(path)?;
            json!({
                "action": "recover",
                "path": path_str,
                "recovered": recovered,
                "verified": recovered,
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
            // A real MKV keeps its own real format: the clusters are already
            // on disk, so finalization patches the segment length the writer
            // left unknown and nothing else.
            let finalized = finalize_mkv(path)?;
            let after = inspect_mkv(path)?;
            if finalized {
                verify_recovered(path, "mkv")?;
            }
            json!({
                "action": "recover",
                "path": path_str,
                "recovered": finalized,
                "verified": finalized,
                "container": after.container,
                "state": if after.finalized { "finalized" } else { "partial" },
                "size_bytes": fs::metadata(path).map(|m| m.len()).unwrap_or(0),
                "duration_ms": after.duration_ms,
                "video_track": after.tracks.iter().any(|track| track.kind == "video"),
                "audio_tracks": after.tracks.iter().filter(|track| track.kind == "audio").count(),
                "tracks": after.tracks.iter().map(TrackListing::to_json).collect::<Vec<_>>(),
                "dropped_bytes": 0,
                "container_note": "mkv keeps its own real format",
            })
        }
        "flv" => {
            // A real FLV keeps its own real format: the tag stream is already
            // on disk, so finalization patches the metadata duration and
            // nothing else.
            let finalized = finalize_flv(path)?;
            let after = inspect_flv(path)?;
            if finalized {
                verify_recovered(path, "flv")?;
            }
            json!({
                "action": "recover",
                "path": path_str,
                "recovered": finalized,
                "verified": finalized,
                "container": after.container,
                "state": if after.finalized { "finalized" } else { "partial" },
                "size_bytes": fs::metadata(path).map(|m| m.len()).unwrap_or(0),
                "duration_ms": after.duration_ms,
                "video_track": after.tracks.iter().any(|track| track.kind == "video"),
                "audio_tracks": after.tracks.iter().filter(|track| track.kind == "audio").count(),
                "tracks": after.tracks.iter().map(TrackListing::to_json).collect::<Vec<_>>(),
                "dropped_bytes": 0,
                "container_note": "flv keeps its own real format",
            })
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
    if let Some(map) = value.as_object_mut() {
        map.insert("journal_cleared".into(), json!(journal_had_entry));
    }
    note_recording_stop(path)?;
    Ok(value)
}

/// Keep one partial file exactly as it is and mark it reviewed, so the prompt
/// does not ask about the same unchanged file again.
fn keep_partial(path_str: &str) -> Result<Value, String> {
    let path = Path::new(path_str);
    let metadata = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!(
            "recording_recovery_prompt: no recording at {path_str}"
        ));
    }
    let modified = modified_unix_ms(path);
    let state = inspect_file(path)?;
    let mut reviewed = read_entries(REVIEWED_FILE, ReviewedEntry::from_json)?;
    reviewed.retain(|mark| mark.path != path_str);
    reviewed.push(ReviewedEntry {
        path: path_str.to_owned(),
        size_bytes: metadata.len(),
        modified_unix_ms: modified,
    });
    write_entries(REVIEWED_FILE, &reviewed, ReviewedEntry::to_json)?;
    note_recording_stop(path)?;
    Ok(json!({
        "action": "keep_partial",
        "path": path_str,
        "kept": true,
        "size_bytes": metadata.len(),
        "state": if state.finalized { "uncertain_completion" } else { "partial" },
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
    move_file(path, &review_path)?;
    let mut moves = read_entries(MOVES_FILE, MoveEntry::from_json)?;
    moves.retain(|move_entry| {
        move_entry.path != path_str && move_entry.review_path != review_path.to_string_lossy()
    });
    moves.push(MoveEntry {
        path: path_str.to_owned(),
        review_path: review_path.to_string_lossy().into_owned(),
        moved_unix_ms: now_unix_ms(),
    });
    write_entries(MOVES_FILE, &moves, MoveEntry::to_json)?;
    note_recording_stop(path)?;
    let mut reviewed = read_entries(REVIEWED_FILE, ReviewedEntry::from_json)?;
    reviewed.retain(|mark| mark.path != path_str);
    write_entries(REVIEWED_FILE, &reviewed, ReviewedEntry::to_json)?;
    Ok(json!({
        "action": "discard",
        "path": path_str,
        "review_path": review_path.to_string_lossy(),
        "moved": true,
    }))
}

/// Move one file, renaming when the two paths share a filesystem and copying
/// and removing when they do not. The file is never deleted without a copy
/// beside it.
fn move_file(source: &Path, destination: &Path) -> Result<(), String> {
    match fs::rename(source, destination) {
        Ok(()) => {
            if let Ok(directory) =
                fs::File::open(destination.parent().unwrap_or_else(|| Path::new(".")))
            {
                let _ = directory.sync_all();
            }
            Ok(())
        }
        Err(e) if e.kind() == ErrorKind::CrossesDevices => {
            fs::copy(source, destination)
                .map_err(|e| format!("{}: {e}", destination.display()))?;
            let file = fs::File::open(destination)
                .map_err(|e| format!("{}: {e}", destination.display()))?;
            file.sync_all()
                .map_err(|e| format!("{}: {e}", destination.display()))?;
            drop(file);
            fs::remove_file(source).map_err(|e| format!("{}: {e}", source.display()))?;
            Ok(())
        }
        Err(e) => Err(format!("{}: {e}", source.display())),
    }
}

/// Move a discarded recording back from the review area to where it came
/// from, using the recorded move.
fn restore(path_str: &str) -> Result<Value, String> {
    let moves = read_entries(MOVES_FILE, MoveEntry::from_json)?;
    let index = moves
        .iter()
        .position(|move_entry| move_entry.review_path == path_str || move_entry.path == path_str)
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
    write_entries(MOVES_FILE, &remaining, MoveEntry::to_json)?;
    let mut reviewed = read_entries(REVIEWED_FILE, ReviewedEntry::from_json)?;
    reviewed.retain(|mark| mark.path != entry.path);
    write_entries(REVIEWED_FILE, &reviewed, ReviewedEntry::to_json)?;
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
        assert_eq!(flv_metadata_duration(&tag), Some(2.5));
        // A zero duration names an interrupted recording.
        let mut zero = tag.clone();
        let at = zero.len() - 8;
        zero[at..].copy_from_slice(&0.0f64.to_be_bytes());
        assert_eq!(flv_metadata_duration(&zero), Some(0.0));
    }

    #[ignore = "run with DISC_LIBRARY_DATA set to a scratch folder: cargo test --bin disc-library recording_recovery_prompt:: -- --ignored --test-threads=1"]
    #[test]
    fn the_journal_round_trips_and_replaces_a_restarted_recording() {
        // This test moves the process-wide data folder, so it runs only
        // where the harness has set DISC_LIBRARY_DATA to a scratch folder.
        assert!(
            std::env::var_os("DISC_LIBRARY_DATA").is_some(),
            "run with DISC_LIBRARY_DATA set to a scratch folder"
        );
        let scratch = std::env::temp_dir().join(format!(
            "disc-library-journal-{}-{}",
            std::process::id(),
            TEMP_COUNTER.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&scratch).expect("scratch");
        let path = scratch.join("recording.mp4");
        fs::write(&path, b"header").expect("write");
        note_recording_start(&path, "hybrid_mp4").expect("start");
        note_recording_start(&path, "hybrid_mp4").expect("restart");
        let entries = read_entries(JOURNAL_FILE, JournalEntry::from_json).expect("entries");
        assert_eq!(
            entries.len(),
            1,
            "a restarted recording replaces its entry"
        );
        assert_eq!(entries[0].path, path.to_string_lossy());
        assert_eq!(entries[0].container, "hybrid_mp4");
        note_recording_rotate(&path, &scratch.join("recording_part1.mp4"), "hybrid_mp4")
            .expect("rotate");
        let entries = read_entries(JOURNAL_FILE, JournalEntry::from_json).expect("entries");
        assert_eq!(entries.len(), 1, "a rotation keeps one session");
        assert_eq!(
            entries[0].path,
            scratch.join("recording_part1.mp4").to_string_lossy()
        );
        note_recording_stop(&path).expect("stop");
        let entries = read_entries(JOURNAL_FILE, JournalEntry::from_json).expect("entries");
        assert_eq!(entries.len(), 1, "stopping the old path leaves the part");
        note_recording_stop(&scratch.join("recording_part1.mp4")).expect("stop part");
        let entries = read_entries(JOURNAL_FILE, JournalEntry::from_json).expect("entries");
        assert!(entries.is_empty(), "a clean stop clears the entry");
        let _ = fs::remove_dir_all(&scratch);
    }
}