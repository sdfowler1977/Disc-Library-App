//! The owned local media library catalog.
//!
//! The catalog answers what a machine holds: which movie files are
//! present, which episodes belong to which show and season, which files
//! carry identical content, and whether a rip that was saved to a
//! destination drive really landed there. Every claim is computed from
//! the files themselves; the module starts no external program and uses
//! no unsafe code.
//!
//! A save to a destination drive - a local folder or a network share -
//! is staged inside the destination root, re-read from the destination
//! drive and re-hashed against the source content, and only then moved
//! into place by an atomic rename on that filesystem. The file is read
//! once more after the rename. Every step is appended to a journal that
//! is flushed to the disk before the step it describes, so a crash
//! between two steps leaves a record that is either resumed, committed
//! or rolled back. A rip is never reported as saved when it did not
//! survive on the destination drive.

use crate::disc::{clean, Io, R};
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{ErrorKind, Read, Write},
    path::{Path, PathBuf},
    time::{SystemTime, UNIX_EPOCH},
};

/// Bytes read per digest chunk while a file is hashed.
const CHUNK: usize = 1024 * 1024;
/// The staging directory created inside a destination root.
pub const STAGING_DIR: &str = ".catalog-staging";
/// The name of the catalog state file inside the catalog directory.
const STATE_FILE: &str = "catalog.json";
/// The name of the save journal inside the catalog directory.
const JOURNAL_FILE: &str = "journal.jsonl";
/// The name of the quarantine file holding corrupt journal lines discovered
/// during recovery.
const QUARANTINE_FILE: &str = "journal.quarantine.jsonl";

// ---------------------------------------------------------------------------
// Titles
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

/// What a catalog scan reads from the configuration.
///
/// The module holds no setting of its own. Every value arrives from the
/// caller, which resolves it through the product's own precedence ladder,
/// so a catalog reads the same files and takes the same digests on the
/// command line, over the request surface and in the interface.
#[derive(Clone, Debug)]
pub struct ScanOptions {
    /// The file name suffixes a scan catalogues.
    pub extensions: Vec<String>,
    /// Whether a scan reads the head of a file to tell a real film from an
    /// empty container.
    pub probe_content: bool,
}

impl Default for ScanOptions {
    fn default() -> Self {
        Self {
            extensions: crate::media_organizer::DEFAULT_MEDIA_EXTENSIONS
                .iter()
                .map(|extension| (*extension).to_owned())
                .collect(),
            probe_content: true,
        }
    }
}

/// The configuration a catalog operation runs with: where the catalog keeps
/// its state and its journal, and what a scan reads.
#[derive(Clone, Debug)]
pub struct Config {
    /// The directory that holds the catalog state and the save journal.
    pub catalog_dir: PathBuf,
    /// What a scan reads from the configuration.
    pub scan: ScanOptions,
    /// Whether a scan takes the content digest of every file the catalog
    /// does not hold one for.
    pub digest_content: bool,
    /// Whether a library scan also writes standard collection metadata for
    /// confidently detected movie franchises.
    pub auto_group_franchises: bool,
}

/// Whether `path` is a media file: it carries one of the configured
/// suffixes or, when the prober is on, a recognized media signature.
pub fn is_media(path: &Path, options: &ScanOptions) -> bool {
    is_media_with(path, &options.extensions, options.probe_content)
}

/// Whether `path` matches an explicit extension list or, when enabled, a
/// recognized media signature on disk.
pub fn is_media_with<S: AsRef<str>>(
    path: &Path,
    extensions: &[S],
    probe_content: bool,
) -> bool {
    crate::media_organizer::is_media_or_probe_with(path, extensions, probe_content)
}

/// The title a file name states.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Title {
    /// A movie: the whole file is one title.
    Movie { name: String },
    /// One episode of a show: a season and an episode number.
    Episode {
        show: String,
        season: u32,
        episode: u32,
    },
}

impl Title {
    /// Whether the title names one episode of a show.
    pub fn is_episode(&self) -> bool {
        matches!(self, Self::Episode { .. })
    }
    fn to_json(&self) -> Value {
        match self {
            Self::Movie { name } => json!({"kind": "movie", "name": name}),
            Self::Episode {
                show,
                season,
                episode,
            } => json!({"kind": "episode", "show": show, "season": season, "episode": episode}),
        }
    }
    fn from_value(value: &Value) -> Option<Self> {
        match value.get("kind")?.as_str()? {
            "movie" => Some(Self::Movie {
                name: value.get("name")?.as_str()?.to_owned(),
            }),
            "episode" => Some(Self::Episode {
                show: value.get("show")?.as_str()?.to_owned(),
                season: u32::try_from(value.get("season")?.as_u64()?).ok()?,
                episode: u32::try_from(value.get("episode")?.as_u64()?).ok()?,
            }),
            _ => None,
        }
    }
}

/// The grouping key of a title: lowercased, with every non-alphanumeric
/// character removed. Two files whose titles normalize alike are held as
/// the same title by the catalog.
pub fn normalize_title(text: &str) -> String {
    text.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// The title a file name states. `folder_season` is the season read from
/// the enclosing folder, used only when the file name carries a bare
/// episode marker without a season.
pub fn parse_title(stem: &str, folder_season: Option<u32>) -> Title {
    if let Some((show, season, episode)) = scan_season_episode(stem) {
        return Title::Episode {
            show,
            season,
            episode,
        };
    }
    if let Some((show, season, episode)) = scan_x_episode(stem) {
        return Title::Episode {
            show,
            season,
            episode,
        };
    }
    if let Some(folder_season) = folder_season {
        if let Some((show, episode)) = scan_bare_episode(stem) {
            return Title::Episode {
                show,
                season: folder_season,
                episode,
            };
        }
    }
    Title::Movie {
        name: clean(&stem.replace(['.', '_'], " ")),
    }
}

/// Reads an `S01E02` style marker. The marker must stand at a word
/// boundary; the show name is everything before it.
fn scan_season_episode(stem: &str) -> Option<(String, u32, u32)> {
    let text = stem.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b's' || (index > 0 && bytes[index - 1].is_ascii_alphanumeric()) {
            index += 1;
            continue;
        }
        let season = digits(bytes, index + 1, 2);
        if season.is_empty() || bytes.get(index + 1 + season.len()) != Some(&b'e') {
            index += 1;
            continue;
        }
        let start = index + 2 + season.len();
        let episode = digits(bytes, start, 3);
        if episode.is_empty() || !boundary(bytes, start + episode.len()) {
            index += 1;
            continue;
        }
        let show = show_name(&stem[..index]);
        if show.is_empty() {
            index += 1;
            continue;
        }
        return Some((
            show,
            season.parse().ok()?,
            episode.parse().ok()?,
        ));
    }
    None
}

/// Reads a `1x02` style marker: the leading number is the season.
fn scan_x_episode(stem: &str) -> Option<(String, u32, u32)> {
    let text = stem.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if !bytes[index].is_ascii_digit()
            || (index > 0 && bytes[index - 1].is_ascii_alphanumeric())
        {
            index += 1;
            continue;
        }
        let season = digits(bytes, index, 2);
        if season.is_empty() || bytes.get(index + season.len()) != Some(&b'x') {
            index += 1;
            continue;
        }
        let start = index + season.len() + 1;
        let episode = digits(bytes, start, 3);
        if episode.is_empty() || !boundary(bytes, start + episode.len()) {
            index += 1;
            continue;
        }
        let show = show_name(&stem[..index]);
        if show.is_empty() {
            index += 1;
            continue;
        }
        return Some((show, season.parse().ok()?, episode.parse().ok()?));
    }
    None
}

/// Reads a bare `E02` marker, which needs the season from the folder.
fn scan_bare_episode(stem: &str) -> Option<(String, u32)> {
    let text = stem.to_ascii_lowercase();
    let bytes = text.as_bytes();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'e' || (index > 0 && bytes[index - 1].is_ascii_alphanumeric()) {
            index += 1;
            continue;
        }
        let episode = digits(bytes, index + 1, 3);
        if episode.is_empty() || !boundary(bytes, index + 1 + episode.len()) {
            index += 1;
            continue;
        }
        let show = show_name(&stem[..index]);
        if show.is_empty() {
            index += 1;
            continue;
        }
        return Some((show, episode.parse().ok()?));
    }
    None
}

/// Up to `max` ASCII digits starting at `index`.
fn digits(bytes: &[u8], index: usize, max: usize) -> String {
    let mut out = String::new();
    for &byte in bytes.get(index..).unwrap_or(&[]) {
        if out.len() == max || !byte.is_ascii_digit() {
            break;
        }
        out.push(byte as char);
    }
    out
}

/// True when the position is the end of the string or a non-alphanumeric
/// character follows, so a marker is not part of a longer word.
fn boundary(bytes: &[u8], index: usize) -> bool {
    match bytes.get(index) {
        None => true,
        Some(&byte) => !byte.is_ascii_alphanumeric(),
    }
}

/// The show name in front of a marker: separators become spaces and the
/// product's own name rules clean it.
fn show_name(prefix: &str) -> String {
    clean(&prefix
        .trim_end_matches([' ', '-', '.', '_'])
        .replace(['.', '_'], " "))
}

/// The season a folder name states: `Season 02`, `Season 2` or `S02`.
fn season_from_folder(name: &str) -> Option<u32> {
    let text = name.to_ascii_lowercase();
    for prefix in ["season ", "season", "s"] {
        let Some(tail) = text.strip_prefix(prefix) else {
            continue;
        };
        let tail = tail.trim_start();
        if matches!(tail.len(), 1..=2) && tail.bytes().all(|b| b.is_ascii_digit()) {
            return tail.parse().ok();
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Content hashes
// ---------------------------------------------------------------------------

/// The full content digest of a file.
///
/// The digest is computed by the shared hashing module, so the catalog and
/// the music-video ripper read the same bytes the same way.
pub use disc_library::content_fingerprint::content_digest;

/// The structural fingerprint of a file.
///
/// The fingerprint is computed by the shared hashing module, so the catalog
/// and the music-video ripper read the same bytes the same way.
pub use disc_library::content_fingerprint::fingerprint;

// ---------------------------------------------------------------------------
// Catalog state types
// ---------------------------------------------------------------------------

/// One catalogued media file.
#[derive(Clone, Debug, PartialEq)]
pub struct CatalogEntry {
    /// The path of the file, as it was found.
    pub path: String,
    /// The size of the file in bytes.
    pub size: u64,
    /// The modification time, in nanoseconds since the epoch.
    pub modified_ns: i64,
    /// The title the file name states.
    pub title: Title,
    /// The structural fingerprint, once it has been taken.
    pub fingerprint: Option<String>,
    /// The full content digest, once it has been taken.
    pub digest: Option<String>,
}

impl CatalogEntry {
    fn to_json(&self) -> Value {
        json!({
            "path": self.path,
            "size": self.size,
            "modified_ns": self.modified_ns,
            "title": self.title.to_json(),
            "fingerprint": self.fingerprint,
            "digest": self.digest,
        })
    }
    fn from_value(value: &Value) -> Option<Self> {
        Some(Self {
            path: value.get("path")?.as_str()?.to_owned(),
            size: value.get("size")?.as_u64()?,
            modified_ns: value.get("modified_ns")?.as_i64()?,
            title: Title::from_value(value.get("title")?)?,
            fingerprint: optional_string(value, "fingerprint")?,
            digest: optional_string(value, "digest")?,
        })
    }
}

/// An optional string field: absent or null reads as none, anything else
/// that is not a string makes the whole record damaged.
fn optional_string(value: &Value, key: &str) -> Option<Option<String>> {
    match value.get(key) {
        None | Some(Value::Null) => Some(None),
        Some(Value::String(text)) => Some(Some(text.clone())),
        _ => None,
    }
}

/// What one pass of a catalog scan changed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ScanReport {
    /// Files added to the catalog.
    pub added: usize,
    /// Files whose size, time, title or fingerprint changed.
    pub updated: usize,
    /// Files held exactly as they were.
    pub unchanged: usize,
    /// Entries removed because the file is gone from the scanned root.
    pub removed: usize,
    /// Folders and files that could not be read, each with its reason.
    pub errors: Vec<String>,
}

/// The files grouped under one title.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TitleGroup {
    /// The lowest stored name of the group.
    pub title: String,
    /// Whether the group holds episodes of a show.
    pub episode: bool,
    /// Every path in the group, sorted.
    pub paths: Vec<String>,
    /// The episode numbers held per season, in file order.
    pub seasons: BTreeMap<u32, Vec<u32>>,
    /// Episode numbers held by more than one file.
    pub repeated: Vec<u32>,
}

/// What one season holds.
#[derive(Clone, Debug, PartialEq)]
pub struct SeasonStatus {
    /// The episode numbers held, sorted.
    pub episodes: Vec<u32>,
    /// The numbers between the lowest and the highest held episode that
    /// no file states.
    pub missing: Vec<u32>,
    /// Episode numbers held by more than one file.
    pub repeated: Vec<u32>,
}

/// What the catalog holds for one show.
#[derive(Clone, Debug, PartialEq)]
pub struct SeriesStatus {
    /// The show name.
    pub show: String,
    /// The held episodes per season.
    pub seasons: BTreeMap<u32, SeasonStatus>,
}

/// A group of files that share content.
#[derive(Clone, Debug, PartialEq)]
pub struct DuplicateGroup {
    /// What the group shares: a `digest` or a `fingerprint`.
    pub basis: &'static str,
    /// The shared digest or fingerprint.
    pub value: String,
    /// The path kept: the lowest path of the group.
    pub keeper: String,
    /// Every path in the group, sorted.
    pub members: Vec<String>,
}

/// The result of a duplicate sweep over a catalog.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DuplicateReport {
    /// Groups whose content digests are identical: the same bytes.
    pub exact: Vec<DuplicateGroup>,
    /// Groups that share a structural fingerprint without a proven
    /// identical digest; they need a content digest to be called.
    pub probable: Vec<DuplicateGroup>,
}

/// What a finished save proved.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SaveReceipt {
    /// The source that was saved.
    pub source: String,
    /// The file now held on the destination drive.
    pub destination: String,
    /// The size of the file in bytes.
    pub size: u64,
    /// The content digest the destination was proven to hold.
    pub digest: String,
}

// ---------------------------------------------------------------------------
// The save journal
// ---------------------------------------------------------------------------

/// The state of one save job, as the journal records it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JobState {
    /// The intent was journaled; no byte has moved yet.
    Planned,
    /// The bytes are staged on the destination drive.
    Staged,
    /// The staged bytes were re-read and re-hashed on the destination
    /// drive and match the source.
    Verified,
    /// The file is in place on the destination drive.
    Committed,
    /// The job stopped with a reason recorded in the note.
    Failed,
}

impl JobState {
    fn label(self) -> &'static str {
        match self {
            Self::Planned => "planned",
            Self::Staged => "staged",
            Self::Verified => "verified",
            Self::Committed => "committed",
            Self::Failed => "failed",
        }
    }
    fn parse(label: &str) -> Option<Self> {
        match label {
            "planned" => Some(Self::Planned),
            "staged" => Some(Self::Staged),
            "verified" => Some(Self::Verified),
            "committed" => Some(Self::Committed),
            "failed" => Some(Self::Failed),
            _ => None,
        }
    }
}

/// One journal record: a save job at one step. Every record carries the
/// job's source, staging path, destination, size and the content digest
/// that was measured before the first byte moved, so a job that died
/// halfway can be verified against what it promised.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalRecord {
    /// The job identifier.
    pub job: String,
    /// The source that is being saved.
    pub source: String,
    /// The staging path inside the destination root.
    pub staging: String,
    /// The destination the file must reach.
    pub destination: String,
    /// The size of the source in bytes.
    pub size: u64,
    /// The content digest of the source.
    pub digest: String,
    /// The step the job reached.
    pub state: JobState,
    /// When the record was written, in nanoseconds since the epoch.
    pub at_ns: u64,
    /// The reason a job failed.
    pub note: Option<String>,
}

impl JournalRecord {
    fn to_json(&self) -> Value {
        json!({
            "job": self.job,
            "source": self.source,
            "staging": self.staging,
            "destination": self.destination,
            "size": self.size,
            "digest": self.digest,
            "state": self.state.label(),
            "at_ns": self.at_ns,
            "note": self.note,
        })
    }
    fn from_value(value: &Value) -> Option<Self> {
        Some(Self {
            job: value.get("job")?.as_str()?.to_owned(),
            source: value.get("source")?.as_str()?.to_owned(),
            staging: value.get("staging")?.as_str()?.to_owned(),
            destination: value.get("destination")?.as_str()?.to_owned(),
            size: value.get("size")?.as_u64()?,
            digest: value.get("digest")?.as_str()?.to_owned(),
            state: JobState::parse(value.get("state")?.as_str()?)?,
            at_ns: value.get("at_ns")?.as_u64()?,
            note: optional_string(value, "note")?,
        })
    }
}

/// What recovery found and did for one job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RecoveryAction {
    /// The job was already committed; the destination holds the file and
    /// it was proven to hold the recorded content.
    Confirmed,
    /// The staged bytes were verified and moved into place.
    Committed,
    /// The commit had happened but the journal lost its last record; the
    /// staging remnant was removed and the job re-marked committed.
    Cleared,
    /// The job never got past planning and left no staging file; a later
    /// save of the same source starts from the beginning.
    Resume,
    /// The job had already failed; the staging remnant was removed.
    Cleaned,
    /// The journal claims a commit, or a staged file, but the destination
    /// holds nothing that matches it.
    Lost,
    /// The staged bytes no longer match the recorded content; the
    /// remnant was removed and the job was marked failed.
    Failed,
}

/// The recovery report for one job.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RecoveryOutcome {
    /// The job identifier.
    pub job: String,
    /// The destination the job was saving to.
    pub destination: String,
    /// What recovery did.
    pub action: RecoveryAction,
    /// What recovery found, in words.
    pub detail: String,
}

/// One corrupt line discovered inside the save journal.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorruptJournalLine {
    /// 1-based line number inside the journal file.
    pub line: usize,
    /// Byte offset where the corrupt line begins.
    pub offset: u64,
    /// Why the line failed to parse.
    pub reason: String,
    /// Bounded printable preview of the corrupt line.
    pub preview: String,
}

/// The parsed view of a journal file, distinguishing a torn EOF tail
/// (incomplete final line with no trailing newline) from complete corrupt
/// lines in the middle or body of the journal.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct JournalScan {
    /// All valid records parsed from the journal in file order, including
    /// valid records appearing after a mid-file corrupt line.
    pub records: Vec<JournalRecord>,
    /// Byte length of the confirmed prefix when there are no mid-file corrupt
    /// lines (so a pure torn EOF tail can be trimmed to this length).
    pub clean_eof_len: u64,
    /// Number of non-newline-terminated trailing bytes at EOF.
    pub torn_tail_bytes: u64,
    /// Complete newline-terminated lines that failed to parse as valid records.
    pub corrupt_lines: Vec<CorruptJournalLine>,
}

/// Integrity summary for a save journal before or after recovery.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct JournalIntegrity {
    /// One of `"clean"`, `"torn_tail"`, `"torn_tail_trimmed"`,
    /// `"mid_file_corruption"`, or `"quarantined"`.
    pub state: &'static str,
    /// Number of torn EOF bytes detected.
    pub torn_tail_bytes: u64,
    /// Corrupt newline-terminated lines detected.
    pub corrupt_lines: Vec<CorruptJournalLine>,
    /// Path to the quarantine file when corrupt lines were quarantined.
    pub quarantined_file: Option<String>,
    /// Explicit human-readable warnings.
    pub warnings: Vec<String>,
}

/// Appends one record to a journal file and flushes it, so the record is
/// on the disk before the step it describes is claimed as done.
fn append_record(path: &Path, record: &JournalRecord) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).msg()?;
        }
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .msg()?;
    file.write_all(record.to_json().to_string().as_bytes())
        .msg()?;
    file.write_all(b"\n").msg()?;
    file.sync_all().msg()?;
    Ok(())
}

/// Sanitizes a raw corrupt line into a bounded printable preview.
fn corrupt_preview(slice: &[u8]) -> String {
    let text = String::from_utf8_lossy(slice);
    let cleaned: String = text
        .chars()
        .map(|ch| if ch.is_control() { ' ' } else { ch })
        .take(120)
        .collect();
    cleaned.trim().to_owned()
}

/// Parses every line of a journal file, preserving valid trailing records
/// that appear after mid-file corruption and distinguishing a torn EOF tail
/// (incomplete last line with no trailing newline) from complete corrupt lines.
fn scan_journal_file(path: &Path) -> R<JournalScan> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) if e.kind() == ErrorKind::NotFound => return Ok(JournalScan::default()),
        Err(e) => return Err(e.to_string()),
    };
    let mut scan = JournalScan::default();
    let mut start = 0usize;
    let mut line_no = 0usize;
    while start < bytes.len() {
        line_no += 1;
        let Some(offset) = bytes[start..].iter().position(|b| *b == b'\n') else {
            // Remaining bytes at EOF have no trailing newline: a torn EOF tail.
            scan.torn_tail_bytes = (bytes.len() - start) as u64;
            break;
        };
        let end = start + offset;
        let line_slice = &bytes[start..end];
        let trimmed_slice = if line_slice.ends_with(b"\r") {
            &line_slice[..line_slice.len() - 1]
        } else {
            line_slice
        };
        let parsed = match std::str::from_utf8(trimmed_slice) {
            Err(e) => Err(format!("invalid UTF-8: {e}")),
            Ok(line) => match serde_json::from_str::<Value>(line) {
                Err(e) => Err(format!("invalid JSON: {e}")),
                Ok(value) => JournalRecord::from_value(&value)
                    .ok_or_else(|| "missing or invalid journal record fields".to_owned()),
            },
        };
        match parsed {
            Ok(record) => {
                scan.records.push(record);
                if scan.corrupt_lines.is_empty() {
                    scan.clean_eof_len = (end + 1) as u64;
                }
            }
            Err(reason) => {
                scan.corrupt_lines.push(CorruptJournalLine {
                    line: line_no,
                    offset: start as u64,
                    reason,
                    preview: corrupt_preview(trimmed_slice),
                });
            }
        }
        start = end + 1;
    }
    Ok(scan)
}


/// Cuts a journal back to its confirmed prefix, dropping a torn EOF tail.
fn truncate_journal(path: &Path, length: u64) -> R<()> {
    let file = OpenOptions::new().write(true).open(path).msg()?;
    file.set_len(length).msg()?;
    file.sync_all().msg()?;
    Ok(())
}

/// Appends quarantined corrupt lines to the journal quarantine file.
fn quarantine_corrupt_lines(
    quarantine_path: &Path,
    corrupt_lines: &[CorruptJournalLine],
    torn_tail_bytes: u64,
) -> R<()> {
    if let Some(parent) = quarantine_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).msg()?;
        }
    }
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(quarantine_path)
        .msg()?;
    let stamp = now_ns();
    for entry in corrupt_lines {
        let row = json!({
            "quarantined_at_ns": stamp,
            "kind": "corrupt_line",
            "line": entry.line,
            "offset": entry.offset,
            "reason": entry.reason,
            "preview": entry.preview,
        });
        file.write_all(row.to_string().as_bytes()).msg()?;
        file.write_all(b"\n").msg()?;
    }
    if torn_tail_bytes > 0 {
        let row = json!({
            "quarantined_at_ns": stamp,
            "kind": "torn_tail",
            "bytes": torn_tail_bytes,
        });
        file.write_all(row.to_string().as_bytes()).msg()?;
        file.write_all(b"\n").msg()?;
    }
    file.sync_all().msg()?;
    Ok(())
}

/// Atomically rewrites the journal with the preserved valid records.
fn rewrite_journal(path: &Path, records: &[JournalRecord]) -> R<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).msg()?;
        }
    }
    let mut body = String::new();
    for record in records {
        body.push_str(&record.to_json().to_string());
        body.push('\n');
    }
    crate::queue::save(path, &body)
}

/// Builds a read-only integrity report from a journal scan.
fn read_only_integrity(scan: &JournalScan) -> JournalIntegrity {
    if !scan.corrupt_lines.is_empty() {
        let line_nums = scan
            .corrupt_lines
            .iter()
            .map(|c| c.line.to_string())
            .collect::<Vec<_>>()
            .join(", ");
        let mut warnings = vec![format!(
            "Mid-file journal corruption on {} line(s) ({line_nums}); {} valid record(s) preserved. Run recover to quarantine corrupt lines without truncating trailing records.",
            scan.corrupt_lines.len(),
            scan.records.len()
        )];
        if scan.torn_tail_bytes > 0 {
            warnings.push(format!(
                "Incomplete torn EOF tail ({} byte(s)) also detected.",
                scan.torn_tail_bytes
            ));
        }
        JournalIntegrity {
            state: "mid_file_corruption",
            torn_tail_bytes: scan.torn_tail_bytes,
            corrupt_lines: scan.corrupt_lines.clone(),
            quarantined_file: None,
            warnings,
        }
    } else if scan.torn_tail_bytes > 0 {
        JournalIntegrity {
            state: "torn_tail",
            torn_tail_bytes: scan.torn_tail_bytes,
            corrupt_lines: Vec::new(),
            quarantined_file: None,
            warnings: vec![format!(
                "Torn EOF tail ({} byte(s)) detected; run recover to trim the incomplete last record.",
                scan.torn_tail_bytes
            )],
        }
    } else {
        JournalIntegrity {
            state: "clean",
            torn_tail_bytes: 0,
            corrupt_lines: Vec::new(),
            quarantined_file: None,
            warnings: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// The catalog
// ---------------------------------------------------------------------------

/// The local media library catalog: one entry per media file, keyed by
/// its path, with the save journal beside it. The catalog state lives in
/// the directory it is opened with; a missing directory or state file is an
/// empty catalog without mutating the filesystem, while a damaged state file
/// is an error rather than a silent reset.
pub struct Catalog {
    dir: PathBuf,
    entries: BTreeMap<String, CatalogEntry>,
    missing: BTreeMap<String, CatalogEntry>,
}

impl Catalog {
    /// Opens the catalog in a directory without mutating the filesystem.
    /// A missing directory or state file opens as an empty catalog; directories
    /// are created only when state or journal records are actually written.
    pub fn open(dir: &Path) -> R<Self> {
        match fs::metadata(dir) {
            Ok(meta) if !meta.is_dir() => {
                return Err("The catalog directory path is not a folder.".into());
            }
            Err(e) if e.kind() == ErrorKind::NotFound => {
                return Ok(Self::empty(dir));
            }
            Err(e) => {
                return Err(format!("The catalog directory cannot be read: {e}"));
            }
            Ok(_) => {}
        }
        let state = dir.join(STATE_FILE);
        let (entries, missing) = match fs::read_to_string(&state) {
            Ok(text) => parse_catalog(&text)?,
            Err(e) if e.kind() == ErrorKind::NotFound => (BTreeMap::new(), BTreeMap::new()),
            Err(e) => return Err(format!("The catalog state cannot be read: {e}")),
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            entries,
            missing,
        })
    }

    /// An empty catalog bound to a directory whose state has not been
    /// written yet, so a reader reports the empty state honestly instead of
    /// failing on a directory the product has not created.
    pub fn empty(dir: &Path) -> Catalog {
        Catalog {
            dir: dir.to_path_buf(),
            entries: BTreeMap::new(),
            missing: BTreeMap::new(),
        }
    }

    /// The directory that holds the catalog state and the journal.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Every present catalogued entry, keyed by path.
    pub fn entries(&self) -> &BTreeMap<String, CatalogEntry> {
        &self.entries
    }

    /// Entries previously catalogued whose files disappeared on rescan,
    /// keyed by path.
    pub fn missing_entries(&self) -> &BTreeMap<String, CatalogEntry> {
        &self.missing
    }

    /// The journal file beside the catalog state.
    pub fn journal_path(&self) -> PathBuf {
        self.dir.join(JOURNAL_FILE)
    }

    /// The quarantine file beside the catalog state.
    pub fn quarantine_path(&self) -> PathBuf {
        self.dir.join(QUARANTINE_FILE)
    }

    /// Writes the catalog state atomically: a temporary file is written
    /// and flushed beside the state file, then renamed over it, so a
    /// crash mid-write leaves either the old state or the new one.
    pub fn persist(&self) -> R<()> {
        fs::create_dir_all(&self.dir).msg()?;
        crate::queue::save(
            &self.dir.join(STATE_FILE),
            &catalog_json(&self.entries, &self.missing),
        )
    }

    /// Scans a library root and reconciles the catalog with it. Hidden
    /// folders and the staging directory are left out; every folder and
    /// file that cannot be read is reported in the scan report rather
    /// than stopping the walk. A fingerprint is taken for every file
    /// found; the full content digest is taken by `digest_missing`.
    pub fn scan(&mut self, root: &Path, options: &ScanOptions) -> R<ScanReport> {
        if !root.is_dir() {
            return Err("The library root is not a folder.".into());
        }
        let mut report = ScanReport::default();
        let mut seen = BTreeSet::new();
        let folder_season = root
            .file_name()
            .and_then(|name| season_from_folder(&name.to_string_lossy()));
        walk(
            root,
            folder_season,
            options,
            &mut seen,
            &mut self.entries,
            &mut report,
        );
        for key in &seen {
            self.missing.remove(key);
        }
        let mut prefix = root.display().to_string();
        if !prefix.ends_with(std::path::MAIN_SEPARATOR) {
            prefix.push(std::path::MAIN_SEPARATOR);
        }
        let canon_root = fs::canonicalize(root).ok();
        let mut removed_keys = Vec::new();
        for key in self.entries.keys() {
            if seen.contains(key) {
                continue;
            }
            if path_belongs_to_root(key, root, &prefix, canon_root.as_deref()) {
                removed_keys.push(key.clone());
            }
        }
        for key in removed_keys {
            if let Some(entry) = self.entries.remove(&key) {
                self.missing.insert(key, entry);
                report.removed += 1;
            }
        }
        Ok(report)
    }

    /// Project the scanned catalog into a portable [`crate::media_organizer::MediaCatalog`]
    /// for identity normalization and quality-ranked duplicate grouping.
    pub fn to_media_catalog(&self) -> crate::media_organizer::MediaCatalog {
        let mut catalog = crate::media_organizer::MediaCatalog::new();
        for entry in self.entries.values() {
            let path = Path::new(&entry.path);
            let tags = crate::media_organizer::auto_tag(path);
            let facts = crate::media_organizer::QualityFacts {
                size_bytes: entry.size,
                height: tags.resolution,
                bitrate_kbps: None,
                video_codec: tags.video_codec,
                audio_channels: tags.audio_channels,
                hdr: tags.hdr,
            };
            let _ = catalog.add_path(path, tags, Some(facts));
        }
        catalog
    }

    /// Quality-ranked duplicate groups computed through [`crate::media_organizer::MediaCatalog`].
    pub fn organizer_duplicate_groups(&self) -> Vec<crate::media_organizer::DuplicateGroup> {
        self.to_media_catalog().duplicate_groups()
    }

    /// Takes the full content digest of every entry that does not hold
    /// one yet. Files that cannot be read keep their empty digest and
    /// are reported by a later scan; the count is how many digests were
    /// taken.
    pub fn digest_missing(&mut self) -> R<usize> {
        let mut taken = 0;
        for entry in self.entries.values_mut() {
            if entry.digest.is_none() {
                if let Ok(digest) = content_digest(Path::new(&entry.path)) {
                    entry.digest = Some(digest);
                    taken += 1;
                }
            }
        }
        Ok(taken)
    }

    /// The files grouped under one title. Movies group by their name and
    /// episodes by their show; a movie and a show whose names normalize
    /// alike land in one group.
    pub fn title_groups(&self) -> BTreeMap<String, TitleGroup> {
        let mut groups: BTreeMap<String, TitleGroup> = BTreeMap::new();
        for entry in self.entries.values() {
            let (key, name, episode) = match &entry.title {
                Title::Movie { name } => (normalize_title(name), name.clone(), false),
                Title::Episode { show, .. } => (normalize_title(show), show.clone(), true),
            };
            let group = groups.entry(key).or_insert_with(|| TitleGroup {
                title: name.clone(),
                episode,
                ..Default::default()
            });
            group.episode |= episode;
            if name < group.title {
                group.title = name;
            }
            group.paths.push(entry.path.clone());
            if let Title::Episode { season, episode, .. } = &entry.title {
                group.seasons.entry(*season).or_default().push(*episode);
            }
        }
        for group in groups.values_mut() {
            group.paths.sort();
            for episodes in group.seasons.values_mut() {
                episodes.sort();
            }
            let mut counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
            for (season, episodes) in &group.seasons {
                for episode in episodes {
                    *counts.entry((*season, *episode)).or_default() += 1;
                }
            }
            let mut repeated: Vec<u32> = counts
                .iter()
                .filter(|(_, count)| **count > 1)
                .map(|((_, episode), _)| *episode)
                .collect();
            repeated.sort_unstable();
            repeated.dedup();
            group.repeated = repeated;
        }
        groups
    }

    /// What the catalog holds for every show: the episodes held per
    /// season, the numbers missing (both gaps between present episodes and
    /// episodes whose files disappeared on rescan), and the numbers held
    /// more than once.
    pub fn series_report(&self) -> Vec<SeriesStatus> {
        series_report_from(&self.entries, &self.missing)
    }

    /// The duplicate sweep. Files with identical content digests are
    /// exact duplicates. Files that share a structural fingerprint
    /// without a proven identical digest are probable: the sampled
    /// regions match, and only a content digest can call them.
    pub fn find_duplicates(&self) -> DuplicateReport {
        let mut by_digest: BTreeMap<String, Vec<String>> = BTreeMap::new();
        let mut by_fingerprint: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for entry in self.entries.values() {
            if crate::media_organizer::is_reserved_disc_structure(Path::new(&entry.path)) {
                continue;
            }
            if let Some(digest) = &entry.digest {
                by_digest.entry(digest.clone()).or_default().push(entry.path.clone());
            }
            if let Some(fingerprint) = &entry.fingerprint {
                by_fingerprint
                    .entry(fingerprint.clone())
                    .or_default()
                    .push(entry.path.clone());
            }
        }
        let exact = by_digest
            .into_iter()
            .filter(|(_, members)| members.len() > 1)
            .map(|(value, mut members)| {
                members.sort();
                DuplicateGroup {
                    basis: "digest",
                    value,
                    keeper: members[0].clone(),
                    members,
                }
            })
            .collect();
        let probable = by_fingerprint
            .into_iter()
            .filter(|(_, members)| members.len() > 1)
            .filter_map(|(value, mut members)| {
                let digests: Vec<Option<&str>> = members
                    .iter()
                    .map(|path| self.entries.get(path).and_then(|e| e.digest.as_deref()))
                    .collect();
                let proven = digests[0].is_some() && digests.iter().all(|d| *d == digests[0]);
                if proven {
                    return None;
                }
                members.sort();
                Some(DuplicateGroup {
                    basis: "fingerprint",
                    value,
                    keeper: members[0].clone(),
                    members,
                })
            })
            .collect();
        DuplicateReport { exact, probable }
    }

    /// Saves one source file to a destination drive and proves the save.
    ///
    /// The destination folder must already be present - a drive that is
    /// not connected is an error, never a folder quietly created on the
    /// local disk. The bytes are copied into a staging directory inside
    /// the destination root, re-read from the destination drive and
    /// re-hashed against the source digest, and only then moved into
    /// place by an atomic rename on that filesystem. The file is read
    /// once more after the rename. A destination that already holds the
    /// identical bytes is proven and returned without copying; a
    /// different file of that name is refused rather than replaced in
    /// silence. Every step is journaled before it happens, so a crash
    /// between steps is recovered by `recover_saves`.
    pub fn save_to(&self, source: &Path, dest_dir: &Path, file_name: &str) -> R<SaveReceipt> {
        let name = clean(file_name);
        if name.is_empty() || name != file_name {
            return Err("The file name is not a plain file name.".into());
        }
        let meta = fs::metadata(source).msg()?;
        if !meta.is_file() {
            return Err("The source is not a file.".into());
        }
        let size = meta.len();
        let digest = content_digest(source)?;
        if !dest_dir.is_dir() {
            return Err("The destination folder is not present.".into());
        }
        let destination = dest_dir.join(&name);
        if destination.exists() && !destination.is_file() {
            return Err("The destination name is held by a folder.".into());
        }
        if destination.is_file() {
            let held = fs::metadata(&destination).msg()?;
            if held.len() == size && content_digest(&destination)? == digest {
                return Ok(SaveReceipt {
                    source: source.display().to_string(),
                    destination: destination.display().to_string(),
                    size,
                    digest,
                });
            }
            return Err(
                "The destination already holds a different file of that name.".into(),
            );
        }
        let staging_dir = dest_dir.join(STAGING_DIR);
        let job = job_id();
        let staging = staging_dir.join(format!("{job}.part"));
        fs::create_dir_all(&staging_dir).msg()?;
        if !same_filesystem(&staging_dir, dest_dir)? {
            return Err("The staging directory is not on the destination filesystem.".into());
        }
        let journal = self.journal_path();
        let record = |state: JobState, note: Option<&str>| JournalRecord {
            job: job.clone(),
            source: source.display().to_string(),
            staging: staging.display().to_string(),
            destination: destination.display().to_string(),
            size,
            digest: digest.clone(),
            state,
            at_ns: now_ns(),
            note: note.map(str::to_owned),
        };
        append_record(&journal, &record(JobState::Planned, None))?;
        if let Err(e) = copy_file(source, &staging) {
            let _ = append_record(&journal, &record(JobState::Failed, Some(&e)));
            return Err(e);
        }
        let staged = fs::metadata(&staging).msg()?;
        if staged.len() != size {
            let e = format!(
                "The staged file holds {} bytes, the source holds {}.",
                staged.len(),
                size
            );
            let _ = fs::remove_file(&staging);
            let _ = append_record(&journal, &record(JobState::Failed, Some(&e)));
            return Err(e);
        }
        append_record(&journal, &record(JobState::Staged, None))?;
        let staged_digest = content_digest(&staging)?;
        if staged_digest != digest {
            let e = "The staged bytes do not match the source.".to_string();
            let _ = fs::remove_file(&staging);
            let _ = append_record(&journal, &record(JobState::Failed, Some(&e)));
            return Err(e);
        }
        append_record(&journal, &record(JobState::Verified, None))?;
        if destination.exists() {
            // Something appeared at the destination between the first
            // check and the rename; refuse unless it holds the same file.
            let held = fs::metadata(&destination).msg()?;
            if held.len() == size && content_digest(&destination)? == digest {
                let _ = fs::remove_file(&staging);
                append_record(&journal, &record(JobState::Committed, None))?;
                return Ok(SaveReceipt {
                    source: source.display().to_string(),
                    destination: destination.display().to_string(),
                    size,
                    digest,
                });
            }
            let e = "The destination already holds a different file of that name.".to_string();
            let _ = fs::remove_file(&staging);
            let _ = append_record(&journal, &record(JobState::Failed, Some(&e)));
            return Err(e);
        }
        fs::rename(&staging, &destination).msg()?;
        let landed = fs::metadata(&destination).msg()?;
        if landed.len() != size {
            let e = format!(
                "The destination holds {} bytes after the rename, expected {}.",
                landed.len(),
                size
            );
            let _ = append_record(&journal, &record(JobState::Failed, Some(&e)));
            return Err(e);
        }
        let landed_digest = content_digest(&destination)?;
        if landed_digest != digest {
            let e = "The file changed on the destination drive.".to_string();
            let _ = append_record(&journal, &record(JobState::Failed, Some(&e)));
            return Err(e);
        }
        append_record(&journal, &record(JobState::Committed, None))?;
        Ok(SaveReceipt {
            source: source.display().to_string(),
            destination: destination.display().to_string(),
            size,
            digest,
        })
    }

    /// Scans the journal file without mutating it, distinguishing torn EOF
    /// tails from mid-file corrupt lines while preserving valid trailing
    /// records.
    pub fn scan_journal(&self) -> R<JournalScan> {
        scan_journal_file(&self.journal_path())
    }

    /// The valid journal records, as they stand, without recovering anything.
    pub fn journal_records(&self) -> R<Vec<JournalRecord>> {
        Ok(self.scan_journal()?.records)
    }

    /// Recovers every save job the journal holds. A pure torn EOF tail is
    /// trimmed; mid-file corrupt lines are quarantined to a sidecar file and
    /// all valid trailing records are preserved by an atomic rewrite instead
    /// of being silently truncated. Each job is then resumed, committed,
    /// cleaned or reported lost according to what is actually on the
    /// destination drive.
    pub fn recover_saves(&self) -> R<Vec<RecoveryOutcome>> {
        self.recover_saves_with_integrity().map(|(outcomes, _)| outcomes)
    }

    /// Recovers every save job and returns both the per-job outcomes and the
    /// journal integrity report describing any trimmed EOF tail or quarantined
    /// mid-file corrupt lines.
    pub fn recover_saves_with_integrity(&self) -> R<(Vec<RecoveryOutcome>, JournalIntegrity)> {
        let journal = self.journal_path();
        if !journal.is_file() {
            return Ok((
                Vec::new(),
                JournalIntegrity {
                    state: "clean",
                    torn_tail_bytes: 0,
                    corrupt_lines: Vec::new(),
                    quarantined_file: None,
                    warnings: Vec::new(),
                },
            ));
        }
        let scan = scan_journal_file(&journal)?;
        let integrity = if !scan.corrupt_lines.is_empty() {
            let quarantine_path = self.quarantine_path();
            quarantine_corrupt_lines(
                &quarantine_path,
                &scan.corrupt_lines,
                scan.torn_tail_bytes,
            )?;
            rewrite_journal(&journal, &scan.records)?;
            let line_nums = scan
                .corrupt_lines
                .iter()
                .map(|c| c.line.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            let mut warnings = vec![format!(
                "Quarantined {} corrupt journal line(s) ({line_nums}) to {}; preserved {} valid record(s).",
                scan.corrupt_lines.len(),
                quarantine_path.display(),
                scan.records.len()
            )];
            if scan.torn_tail_bytes > 0 {
                warnings.push(format!(
                    "Removed torn EOF tail ({} byte(s)) alongside quarantined lines.",
                    scan.torn_tail_bytes
                ));
            }
            JournalIntegrity {
                state: "quarantined",
                torn_tail_bytes: scan.torn_tail_bytes,
                corrupt_lines: scan.corrupt_lines,
                quarantined_file: Some(quarantine_path.display().to_string()),
                warnings,
            }
        } else if scan.torn_tail_bytes > 0 {
            truncate_journal(&journal, scan.clean_eof_len)?;
            JournalIntegrity {
                state: "torn_tail_trimmed",
                torn_tail_bytes: scan.torn_tail_bytes,
                corrupt_lines: Vec::new(),
                quarantined_file: None,
                warnings: vec![format!(
                    "Trimmed incomplete torn EOF tail ({} byte(s)) from journal.",
                    scan.torn_tail_bytes
                )],
            }
        } else {
            JournalIntegrity {
                state: "clean",
                torn_tail_bytes: 0,
                corrupt_lines: Vec::new(),
                quarantined_file: None,
                warnings: Vec::new(),
            }
        };
        let mut order: Vec<String> = Vec::new();
        let mut latest: BTreeMap<String, JournalRecord> = BTreeMap::new();
        for record in scan.records {
            if !latest.contains_key(&record.job) {
                order.push(record.job.clone());
            }
            latest.insert(record.job.clone(), record);
        }
        let mut outcomes = Vec::new();
        for job in order {
            let record = &latest[&job];
            outcomes.push(self.recover_one(record)?);
        }
        Ok((outcomes, integrity))
    }

    /// Recovers one job against what the destination drive actually
    /// holds. The journal record for the job is appended when the job
    /// reaches a new state.
    fn recover_one(&self, record: &JournalRecord) -> R<RecoveryOutcome> {
        let destination = PathBuf::from(&record.destination);
        let staging = PathBuf::from(&record.staging);
        let journal = self.journal_path();
        let again = |state: JobState, note: Option<&str>| JournalRecord {
            job: record.job.clone(),
            source: record.source.clone(),
            staging: record.staging.clone(),
            destination: record.destination.clone(),
            size: record.size,
            digest: record.digest.clone(),
            state,
            at_ns: now_ns(),
            note: note.map(str::to_owned),
        };
        let outcome = match record.state {
            JobState::Committed => {
                if destination.is_file() {
                    RecoveryAction::Confirmed
                } else {
                    RecoveryAction::Lost
                }
            }
            JobState::Failed => {
                if staging.is_file() {
                    fs::remove_file(&staging).msg()?;
                }
                RecoveryAction::Cleaned
            }
            JobState::Planned | JobState::Staged | JobState::Verified => {
                if !staging.is_file() {
                    if destination.is_file() {
                        // The rename happened and the last journal record
                        // is gone; prove the destination and close the job.
                        let held = fs::metadata(&destination).msg()?;
                        if held.len() == record.size
                            && content_digest(&destination)? == record.digest
                        {
                            append_record(&journal, &again(JobState::Committed, None))?;
                            RecoveryAction::Cleared
                        } else {
                            RecoveryAction::Lost
                        }
                    } else if record.state == JobState::Planned {
                        RecoveryAction::Resume
                    } else {
                        RecoveryAction::Lost
                    }
                } else {
                    let staged = fs::metadata(&staging).msg()?;
                    let digest = content_digest(&staging)?;
                    if staged.len() != record.size || digest != record.digest {
                        fs::remove_file(&staging).msg()?;
                        append_record(
                            &journal,
                            &again(JobState::Failed, Some("The staged bytes no longer match.")),
                        )?;
                        RecoveryAction::Failed
                    } else if destination.exists() {
                        let held = fs::metadata(&destination).msg()?;
                        if held.len() == record.size
                            && content_digest(&destination)? == record.digest
                        {
                            fs::remove_file(&staging).msg()?;
                            append_record(&journal, &again(JobState::Committed, None))?;
                            RecoveryAction::Cleared
                        } else {
                            fs::remove_file(&staging).msg()?;
                            append_record(
                                &journal,
                                &again(
                                    JobState::Failed,
                                    Some("The destination holds a different file."),
                                ),
                            )?;
                            RecoveryAction::Failed
                        }
                    } else {
                        fs::rename(&staging, &destination).msg()?;
                        let landed = fs::metadata(&destination).msg()?;
                        if landed.len() == record.size
                            && content_digest(&destination)? == record.digest
                        {
                            append_record(&journal, &again(JobState::Committed, None))?;
                            RecoveryAction::Committed
                        } else {
                            append_record(
                                &journal,
                                &again(
                                    JobState::Failed,
                                    Some("The file changed on the destination drive."),
                                ),
                            )?;
                            RecoveryAction::Failed
                        }
                    }
                }
            }
        };
        let detail = match &outcome {
            RecoveryAction::Confirmed => "The destination holds the committed file.".to_string(),
            RecoveryAction::Committed => "The staged bytes were verified and committed.".to_string(),
            RecoveryAction::Cleared => {
                "The commit had happened; the remnant was cleared.".to_string()
            }
            RecoveryAction::Resume => "No staging file; a later save restarts the job.".to_string(),
            RecoveryAction::Cleaned => "The failed job left no work behind.".to_string(),
            RecoveryAction::Lost => "The destination holds nothing that matches the job.".to_string(),
            RecoveryAction::Failed => "The staged bytes no longer match the job.".to_string(),
        };
        Ok(RecoveryOutcome {
            job: record.job.clone(),
            destination: record.destination.clone(),
            action: outcome,
            detail,
        })
    }
}

// ---------------------------------------------------------------------------
// The product operation
// ---------------------------------------------------------------------------

/// The one entry point the command line, the request surface and the
/// interface drive. One action per call, and every claim a result carries
/// is computed from the files themselves.
///
/// * `scan` reads a library root, catalogues its movies and episodes,
///   groups the duplicates the content signatures prove, and writes the
///   catalog state into the configured directory.
/// * `report` reports the catalog a scan wrote without reading the library
///   root again.
/// * `save` stages, verifies and commits one copy into a destination root.
/// * `recover` reads the journal of one directory and resumes, commits,
///   cleans or reports lost every job a crash left behind.
/// * `status` reports the catalog state and the save journal of one
///   directory.
pub fn operation(input: &Value, config: &Config) -> R<Value> {
    let map = input
        .as_object()
        .ok_or("library_catalog: expected a JSON object")?;
    let action = match map.get("action") {
        None | Some(Value::Null) => {
            return Err(
                "The catalog operation needs an action: scan, report, save, recover, status or a collection action."
                    .into(),
            );
        }
        Some(value) => value
            .as_str()
            .map(str::trim)
            .filter(|action| !action.is_empty())
            .ok_or("The catalog action must be text.")?
            .to_ascii_lowercase(),
    };
    let allowed: &[&str] = match action.as_str() {
        "scan" => &["action", "root", "directory", "digest"],
        "report" | "recover" | "status" => &["action", "directory"],
        "save" => &["action", "source", "destination", "file_name", "directory"],
        "collections" | "auto_group_franchises" => &["action", "root"],
        "create_collection" => &["action", "root", "name"],
        "rename_collection" => &["action", "root", "collection", "new_name"],
        "order_collections" => &["action", "root", "names"],
        "order_items" => &["action", "root", "collection", "items"],
        "delete_collection" => &["action", "root", "collection"],
        "assign_items" | "remove_items" => &["action", "root", "collection", "items"],
        other => return Err(format!("The catalog operation has no {other} action.")),
    };
    for key in map.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!("library_catalog: unknown field {key:?}"));
        }
    }
    match action.as_str() {
        "scan" => scan(input, config),
        "report" => report(input, config),
        "save" => save(input, config),
        "recover" => recover(input, config),
        "status" => status(input, config),
        "collections"
        | "create_collection"
        | "rename_collection"
        | "order_collections"
        | "order_items"
        | "delete_collection"
        | "assign_items"
        | "remove_items"
        | "auto_group_franchises" => crate::library::collection_operation(input),
        other => Err(format!("The catalog operation has no {other} action.")),
    }
}

/// Reads a library root, reconciles the catalog with it and writes the
/// catalog state. The content digest of every file the catalog does not
/// hold one for is taken, so a duplicate group is proved by the bytes and
/// not by a name.
fn scan(input: &Value, config: &Config) -> R<Value> {
    let root = argument_path(input, "root")?;
    let dir = argument_dir(input, config)?;
    let digest_content = match input.get("digest") {
        None | Some(Value::Null) => config.digest_content,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return Err("Invalid digest: expected a boolean or null.".into()),
    };
    let mut catalog = Catalog::open(&dir)?;
    let report = catalog.scan(&root, &config.scan)?;
    let mut digests = 0;
    if digest_content {
        digests = catalog.digest_missing()?;
    }
    catalog.persist()?;
    let duplicates = catalog.find_duplicates();
    let journal_scan = catalog.scan_journal()?;
    let integrity = read_only_integrity(&journal_scan);
    let franchise_collections = if config.auto_group_franchises {
        Some(crate::library::auto_group_franchises(&root)?)
    } else {
        None
    };
    Ok(json!({
        "action": "scan",
        "root": root.display().to_string(),
        "catalog_dir": dir.display().to_string(),
        "scan": {
            "added": report.added,
            "updated": report.updated,
            "unchanged": report.unchanged,
            "removed": report.removed,
            "digests_taken": digests,
            "errors": report.errors,
        },
        "catalog": catalog_summary_from(catalog.dir(), catalog.entries(), catalog.missing_entries()),
        "titles": titles_json_from(catalog.entries(), catalog.missing_entries()),
        "missing": missing_json_from(catalog.missing_entries()),
        "series": catalog.series_report().iter().map(series_json).collect::<Vec<_>>(),
        "duplicates": duplicates_json(&duplicates),
        "quality_duplicates": quality_duplicates_json(&catalog),
        "journal": journal_records_json(&journal_scan.records),
        "journal_integrity": journal_integrity_json(&integrity),
        "franchise_collections": franchise_collections,
    }))
}

/// Reports the catalog a scan wrote: what the machine holds, grouped by
/// title and by show, with the duplicate groups the signatures prove and
/// explicit missing-file markers for titles whose files disappeared.
fn report(input: &Value, config: &Config) -> R<Value> {
    let dir = argument_dir(input, config)?;
    let catalog = Catalog::open(&dir)?;
    let mut present = BTreeMap::new();
    let mut missing = catalog.missing_entries().clone();
    for (path, entry) in catalog.entries() {
        if Path::new(path).is_file() {
            present.insert(path.clone(), entry.clone());
        } else {
            missing.insert(path.clone(), entry.clone());
        }
    }
    let view = Catalog {
        dir: dir.clone(),
        entries: present,
        missing,
    };
    let duplicates = view.find_duplicates();
    Ok(json!({
        "action": "report",
        "catalog_dir": dir.display().to_string(),
        "catalog": catalog_summary_from(view.dir(), view.entries(), view.missing_entries()),
        "titles": titles_json_from(view.entries(), view.missing_entries()),
        "missing": missing_json_from(view.missing_entries()),
        "series": view.series_report().iter().map(series_json).collect::<Vec<_>>(),
        "duplicates": duplicates_json(&duplicates),
        "quality_duplicates": quality_duplicates_json(&view),
    }))
}

/// Stages, verifies and commits one copy into a destination root, and
/// reports what the journal now holds.
fn save(input: &Value, config: &Config) -> R<Value> {
    let source = argument_path(input, "source")?;
    let destination = argument_path(input, "destination")?;
    let dir = argument_dir(input, config)?;
    let file_name = match input.get("file_name") {
        None | Some(Value::Null) => source
            .file_name()
            .map(|name| name.to_string_lossy().into_owned())
            .ok_or("The source names no file.")?,
        Some(other) => other
            .as_str()
            .ok_or("The file name must be text.")?
            .to_owned(),
    };
    let catalog = Catalog::open(&dir)?;
    let receipt = catalog.save_to(&source, &destination, &file_name)?;
    let journal_scan = catalog.scan_journal()?;
    let integrity = read_only_integrity(&journal_scan);
    Ok(json!({
        "action": "save",
        "catalog_dir": dir.display().to_string(),
        "source": receipt.source,
        "destination": receipt.destination,
        "size": receipt.size,
        "digest": receipt.digest,
        "journal": journal_records_json(&journal_scan.records),
        "journal_integrity": journal_integrity_json(&integrity),
    }))
}

/// Reads the journal of one directory and recovers every job it holds.
fn recover(input: &Value, config: &Config) -> R<Value> {
    let dir = argument_dir(input, config)?;
    let catalog = Catalog::open(&dir)?;
    let (outcomes, integrity) = catalog.recover_saves_with_integrity()?;
    let jobs = outcomes
        .iter()
        .map(|outcome| {
            json!({
                "job": outcome.job,
                "destination": outcome.destination,
                "action": format!("{:?}", outcome.action),
                "detail": outcome.detail,
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "action": "recover",
        "catalog_dir": dir.display().to_string(),
        "recovered": jobs.len(),
        "jobs": jobs,
        "journal": journal_json(&catalog)?,
        "journal_integrity": journal_integrity_json(&integrity),
    }))
}

/// Reports the catalog state and the save journal of one directory: what
/// the catalog holds and which save jobs are in flight, committed, failed
/// or lost.
fn status(input: &Value, config: &Config) -> R<Value> {
    let dir = argument_dir(input, config)?;
    let catalog = Catalog::open(&dir)?;
    let journal_scan = catalog.scan_journal()?;
    let integrity = read_only_integrity(&journal_scan);
    let mut states: BTreeMap<&str, usize> = BTreeMap::new();
    for record in &journal_scan.records {
        *states.entry(record.state.label()).or_default() += 1;
    }
    Ok(json!({
        "action": "status",
        "catalog_dir": dir.display().to_string(),
        "catalog": catalog_summary_from(catalog.dir(), catalog.entries(), catalog.missing_entries()),
        "jobs": journal_scan.records.len(),
        "job_states": states,
        "journal": journal_records_json(&journal_scan.records),
        "journal_integrity": journal_integrity_json(&integrity),
    }))
}

/// What the catalog holds, as far as its state file says.
fn catalog_summary_from(
    dir: &Path,
    entries: &BTreeMap<String, CatalogEntry>,
    missing: &BTreeMap<String, CatalogEntry>,
) -> Value {
    let movies = entries
        .values()
        .filter(|entry| !entry.title.is_episode())
        .count();
    let episodes = entries
        .values()
        .filter(|entry| entry.title.is_episode())
        .count();
    let state_path = dir.join(STATE_FILE);
    json!({
        "entries": entries.len(),
        "movies": movies,
        "episodes": episodes,
        "missing": missing.len(),
        "exists": state_path.is_file(),
        "directory_exists": dir.is_dir(),
        "state": state_path.display().to_string(),
        "journal": dir.join(JOURNAL_FILE).display().to_string(),
    })
}

/// The duplicate groups the media organizer ranks by quality: the identity
/// every copy states, and the copies highest quality first, so the first
/// one is the copy the organizer keeps.
fn quality_duplicates_json(catalog: &Catalog) -> Vec<Value> {
    catalog
        .organizer_duplicate_groups()
        .iter()
        .map(|group| {
            json!({
                "identity": group.key,
                "keeper": group.keeper().file_name,
                "copies": group
                    .entries
                    .iter()
                    .map(|entry| entry.file_name.clone())
                    .collect::<Vec<_>>(),
            })
        })
        .collect()
}

/// Builds the series report from present and missing catalog entries.
fn series_report_from(
    present: &BTreeMap<String, CatalogEntry>,
    missing: &BTreeMap<String, CatalogEntry>,
) -> Vec<SeriesStatus> {
    let mut names: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut held: BTreeMap<String, BTreeMap<u32, BTreeMap<u32, usize>>> = BTreeMap::new();
    let mut missing_eps: BTreeMap<String, BTreeMap<u32, BTreeSet<u32>>> = BTreeMap::new();
    for entry in present.values() {
        if let Title::Episode {
            show,
            season,
            episode,
        } = &entry.title
        {
            let key = normalize_title(show);
            names.entry(key.clone()).or_default().insert(show.clone());
            *held
                .entry(key)
                .or_default()
                .entry(*season)
                .or_default()
                .entry(*episode)
                .or_insert(0) += 1;
        }
    }
    for entry in missing.values() {
        if let Title::Episode {
            show,
            season,
            episode,
        } = &entry.title
        {
            let key = normalize_title(show);
            names.entry(key.clone()).or_default().insert(show.clone());
            missing_eps
                .entry(key)
                .or_default()
                .entry(*season)
                .or_default()
                .insert(*episode);
        }
    }
    let mut all_shows: BTreeSet<String> = held.keys().cloned().collect();
    all_shows.extend(missing_eps.keys().cloned());
    let mut out = Vec::new();
    for key in all_shows {
        let show = names
            .get(&key)
            .and_then(|names| names.iter().next().cloned())
            .unwrap_or_default();
        let mut all_seasons: BTreeSet<u32> = BTreeSet::new();
        if let Some(s) = held.get(&key) {
            all_seasons.extend(s.keys().copied());
        }
        if let Some(s) = missing_eps.get(&key) {
            all_seasons.extend(s.keys().copied());
        }
        let mut report = SeriesStatus {
            show,
            seasons: BTreeMap::new(),
        };
        for season in all_seasons {
            let episodes_map = held.get(&key).and_then(|s| s.get(&season));
            let mut numbers: Vec<u32> = episodes_map
                .map(|m| m.keys().copied().collect())
                .unwrap_or_default();
            numbers.sort_unstable();
            let mut missing_set: BTreeSet<u32> = if let Some(&highest) = numbers.last() {
                (1..=highest).filter(|n| !numbers.contains(n)).collect()
            } else {
                BTreeSet::new()
            };
            if let Some(gone) = missing_eps.get(&key).and_then(|s| s.get(&season)) {
                for &ep in gone {
                    if !numbers.contains(&ep) {
                        missing_set.insert(ep);
                    }
                }
            }
            let repeated: Vec<u32> = episodes_map
                .map(|m| {
                    m.iter()
                        .filter(|(_, count)| **count > 1)
                        .map(|(episode, _)| *episode)
                        .collect()
                })
                .unwrap_or_default();
            report.seasons.insert(
                season,
                SeasonStatus {
                    episodes: numbers,
                    missing: missing_set.into_iter().collect(),
                    repeated,
                },
            );
        }
        out.push(report);
    }
    out
}

/// The files grouped under one title, as the operation reports them,
/// marking titles whose files disappeared as missing instead of present.
fn titles_json_from(
    present: &BTreeMap<String, CatalogEntry>,
    missing: &BTreeMap<String, CatalogEntry>,
) -> Vec<Value> {
    #[derive(Default)]
    struct GroupView {
        title: String,
        episode: bool,
        present_paths: Vec<String>,
        missing_paths: Vec<String>,
        seasons: BTreeMap<u32, Vec<u32>>,
    }
    let mut groups: BTreeMap<String, GroupView> = BTreeMap::new();
    for entry in present.values() {
        let (key, name, episode) = match &entry.title {
            Title::Movie { name } => (normalize_title(name), name.clone(), false),
            Title::Episode { show, .. } => (normalize_title(show), show.clone(), true),
        };
        let group = groups.entry(key).or_insert_with(|| GroupView {
            title: name.clone(),
            episode,
            ..Default::default()
        });
        group.episode |= episode;
        if name < group.title {
            group.title = name;
        }
        group.present_paths.push(entry.path.clone());
        if let Title::Episode { season, episode, .. } = &entry.title {
            group.seasons.entry(*season).or_default().push(*episode);
        }
    }
    for entry in missing.values() {
        let (key, name, episode) = match &entry.title {
            Title::Movie { name } => (normalize_title(name), name.clone(), false),
            Title::Episode { show, .. } => (normalize_title(show), show.clone(), true),
        };
        let group = groups.entry(key).or_insert_with(|| GroupView {
            title: name.clone(),
            episode,
            ..Default::default()
        });
        group.episode |= episode;
        if name < group.title {
            group.title = name;
        }
        group.missing_paths.push(entry.path.clone());
    }
    groups
        .into_values()
        .map(|mut group| {
            group.present_paths.sort();
            group.missing_paths.sort();
            for episodes in group.seasons.values_mut() {
                episodes.sort();
            }
            let mut counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
            for (season, episodes) in &group.seasons {
                for episode in episodes {
                    *counts.entry((*season, *episode)).or_default() += 1;
                }
            }
            let mut repeated: Vec<u32> = counts
                .iter()
                .filter(|(_, count)| **count > 1)
                .map(|((_, episode), _)| *episode)
                .collect();
            repeated.sort_unstable();
            repeated.dedup();
            let seasons = group
                .seasons
                .iter()
                .map(|(season, episodes)| json!({"season": season, "episodes": episodes}))
                .collect::<Vec<_>>();
            let is_present = !group.present_paths.is_empty();
            let is_missing = group.present_paths.is_empty() && !group.missing_paths.is_empty();
            let status = if is_missing {
                "missing"
            } else if !group.missing_paths.is_empty() {
                "partial"
            } else {
                "present"
            };
            json!({
                "title": group.title,
                "episode": group.episode,
                "status": status,
                "present": is_present,
                "missing": is_missing,
                "files": group
                    .present_paths
                    .iter()
                    .map(|path| json!({
                        "name": file_name(path),
                        "path": path,
                        "present": true,
                        "missing": false,
                    }))
                    .collect::<Vec<_>>(),
                "missing_files": group
                    .missing_paths
                    .iter()
                    .map(|path| json!({
                        "name": file_name(path),
                        "path": path,
                        "present": false,
                        "missing": true,
                    }))
                    .collect::<Vec<_>>(),
                "seasons": seasons,
                "repeated": repeated,
            })
        })
        .collect()
}

/// Top-level list of catalogued files that are missing on disk.
fn missing_json_from(missing: &BTreeMap<String, CatalogEntry>) -> Vec<Value> {
    missing
        .values()
        .map(|entry| {
            let (title, episode) = match &entry.title {
                Title::Movie { name } => (name.clone(), false),
                Title::Episode { show, .. } => (show.clone(), true),
            };
            json!({
                "title": title,
                "episode": episode,
                "name": file_name(&entry.path),
                "path": entry.path,
                "size": entry.size,
                "digest": entry.digest,
            })
        })
        .collect()
}

/// What the catalog holds for every show, season by season.
fn series_json(report: &SeriesStatus) -> Value {
    let seasons = report
        .seasons
        .iter()
        .map(|(season, held)| {
            json!({
                "season": season,
                "episodes": held.episodes,
                "missing": held.missing,
                "repeated": held.repeated,
            })
        })
        .collect::<Vec<_>>();
    json!({"show": report.show, "seasons": seasons})
}

/// The duplicate groups the catalog proves: the ones the content digests
/// call exact, and the ones a fingerprint alone can only call probable.
fn duplicates_json(report: &DuplicateReport) -> Value {
    let group = |group: &DuplicateGroup| {
        json!({
            "basis": group.basis,
            "value": group.value,
            "keeper": group.keeper,
            "files": group
                .members
                .iter()
                .map(|path| json!(file_name(path)))
                .collect::<Vec<_>>(),
        })
    };
    json!({
        "exact": report.exact.iter().map(group).collect::<Vec<_>>(),
        "probable": report.probable.iter().map(group).collect::<Vec<_>>(),
    })
}

/// Serializes journal records for JSON output.
fn journal_records_json(records: &[JournalRecord]) -> Vec<Value> {
    records
        .iter()
        .map(|record| {
            json!({
                "job": record.job,
                "source": record.source,
                "destination": record.destination,
                "state": record.state.label(),
                "size": record.size,
                "note": record.note,
            })
        })
        .collect()
}

/// Serializes journal integrity diagnostics for JSON output.
fn journal_integrity_json(integrity: &JournalIntegrity) -> Value {
    let corrupt_lines = integrity
        .corrupt_lines
        .iter()
        .map(|line| {
            json!({
                "line": line.line,
                "offset": line.offset,
                "reason": line.reason,
                "preview": line.preview,
            })
        })
        .collect::<Vec<_>>();
    json!({
        "state": integrity.state,
        "torn_tail_bytes": integrity.torn_tail_bytes,
        "corrupt_lines": corrupt_lines,
        "quarantined_file": integrity.quarantined_file,
        "warnings": integrity.warnings,
    })
}

/// The journal records of one catalog, as they stand.
fn journal_json(catalog: &Catalog) -> R<Vec<Value>> {
    Ok(journal_records_json(&catalog.journal_records()?))
}

/// The file name of a path the catalog recorded.
fn file_name(path: &str) -> String {
    Path::new(path)
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Reads one required path argument.
fn argument_path(input: &Value, key: &str) -> R<PathBuf> {
    match input.get(key) {
        None | Some(Value::Null) => Err(format!("The catalog operation needs a {key}.")),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                Err(format!("The catalog operation needs a {key}."))
            } else {
                Ok(PathBuf::from(trimmed))
            }
        }
        Some(_) => Err(format!("The catalog {key} must be a text path.")),
    }
}

/// Reads the directory an action works in: the argument when it names one,
/// the configured catalog directory when the key is omitted. Explicit null,
/// empty, whitespace-only, or non-string values are refused instead of
/// falling back silently.
fn argument_dir(input: &Value, config: &Config) -> R<PathBuf> {
    match input.get("directory") {
        None => Ok(config.catalog_dir.clone()),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                Err("The catalog operation needs a directory.".into())
            } else {
                Ok(PathBuf::from(trimmed))
            }
        }
        Some(_) => Err("The catalog directory must be a text path.".into()),
    }
}

/// Returns true when a stored catalog entry path belongs under the scanned root,
/// handling trailing separators, relative segments, and symlinked ancestors.
fn path_belongs_to_root(
    key: &str,
    root: &Path,
    prefix: &str,
    canon_root: Option<&Path>,
) -> bool {
    if key.starts_with(prefix) || Path::new(key).starts_with(root) {
        return true;
    }
    let Some(canon_root) = canon_root else {
        return false;
    };
    let mut probe = Path::new(key).parent();
    while let Some(ancestor) = probe {
        if let Ok(canon_ancestor) = fs::canonicalize(ancestor) {
            return canon_ancestor.starts_with(canon_root);
        }
        probe = ancestor.parent();
    }
    false
}

/// Parses a catalog state file into present and missing entry maps.
fn parse_catalog(
    text: &str,
) -> R<(BTreeMap<String, CatalogEntry>, BTreeMap<String, CatalogEntry>)> {
    let value: Value =
        serde_json::from_str(text).map_err(|e| format!("The catalog state is damaged: {e}"))?;
    let entries = value
        .get("entries")
        .and_then(|entries| entries.as_array())
        .ok_or("The catalog state is damaged: no entry list.")?;
    let mut present = BTreeMap::new();
    for item in entries {
        let entry =
            CatalogEntry::from_value(item).ok_or("The catalog state holds a damaged entry.")?;
        present.insert(entry.path.clone(), entry);
    }
    let mut missing = BTreeMap::new();
    match value.get("missing") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            for item in items {
                let entry = CatalogEntry::from_value(item)
                    .ok_or("The catalog state holds a damaged missing entry.")?;
                missing.insert(entry.path.clone(), entry);
            }
        }
        Some(_) => return Err("The catalog state is damaged: invalid missing entry list.".into()),
    }
    Ok((present, missing))
}

/// The catalog state as one JSON document.
fn catalog_json(
    entries: &BTreeMap<String, CatalogEntry>,
    missing: &BTreeMap<String, CatalogEntry>,
) -> String {
    let list: Vec<Value> = entries.values().map(|entry| entry.to_json()).collect();
    let missing_list: Vec<Value> = missing.values().map(|entry| entry.to_json()).collect();
    json!({"entries": list, "missing": missing_list}).to_string()
}

/// Walks one folder of a scan. `folder_season` is the season the folder
/// name states, for the files it holds.
fn walk(
    dir: &Path,
    folder_season: Option<u32>,
    options: &ScanOptions,
    seen: &mut BTreeSet<String>,
    entries: &mut BTreeMap<String, CatalogEntry>,
    report: &mut ScanReport,
) {
    let children = match fs::read_dir(dir) {
        Ok(children) => children,
        Err(e) => {
            report.errors.push(format!("{}: {e}", dir.display()));
            return;
        }
    };
    for child in children {
        let child = match child {
            Ok(child) => child,
            Err(e) => {
                report.errors.push(format!("{}: {e}", dir.display()));
                continue;
            }
        };
        let path = child.path();
        let name = child.file_name().to_string_lossy().into_owned();
        if name.starts_with('.') || name == STAGING_DIR {
            continue;
        }
        let meta = match fs::metadata(&path) {
            Ok(meta) => meta,
            Err(e) => {
                report.errors.push(format!("{}: {e}", path.display()));
                continue;
            }
        };
        if meta.is_dir() {
            walk(
                &path,
                season_from_folder(&name),
                options,
                seen,
                entries,
                report,
            );
        } else if meta.is_file() && is_media(&path, options) {
            let key = path.display().to_string();
            let stem = path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
            let title = parse_title(stem, folder_season);
            let fingerprint = fingerprint(&path, meta.len()).map(Some).unwrap_or_else(|e| {
                report.errors.push(format!("{}: {e}", path.display()));
                None
            });
            let modified = modified_ns(&meta);
            let existing = entries.get(&key);
            let changed = match existing {
                None => true,
                Some(entry) => {
                    entry.size != meta.len()
                        || entry.modified_ns != modified
                        || entry.title != title
                        || entry.fingerprint != fingerprint
                }
            };
            let digest = match (existing, changed) {
                (Some(entry), false) => entry.digest.clone(),
                _ => None,
            };
            let entry = CatalogEntry {
                path: key.clone(),
                size: meta.len(),
                modified_ns: modified,
                title,
                fingerprint,
                digest,
            };
            match existing {
                None => report.added += 1,
                Some(_) if changed => report.updated += 1,
                Some(_) => report.unchanged += 1,
            }
            seen.insert(key.clone());
            entries.insert(key, entry);
        }
    }
}

/// Copies one file, creating the destination anew and flushing it, so a
/// staged file is either complete or does not exist.
fn copy_file(from: &Path, to: &Path) -> R<()> {
    let mut input = File::open(from).msg()?;
    let mut output = File::create_new(to).msg()?;
    let mut buffer = vec![0u8; CHUNK];
    loop {
        let read = input.read(&mut buffer).msg()?;
        if read == 0 {
            break;
        }
        output.write_all(&buffer[..read]).msg()?;
    }
    output.sync_all().msg()?;
    drop(output);
    Ok(())
}

/// True when two paths live on the same filesystem, so a rename between
/// them is atomic. On Unix this is the device number; elsewhere it is
/// the volume root of the path.
fn same_filesystem(a: &Path, b: &Path) -> R<bool> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        Ok(fs::metadata(a).msg()?.dev() == fs::metadata(b).msg()?.dev())
    }
    #[cfg(not(unix))]
    {
        let root = |path: &Path| match path.components().next() {
            Some(std::path::Component::Prefix(prefix)) => {
                prefix.as_os_str().to_string_lossy().to_lowercase()
            }
            _ => String::new(),
        };
        Ok(root(a) == root(b))
    }
}

/// A job identifier: the current time in nanoseconds with the process
/// identifier, unique within a machine.
fn job_id() -> String {
    format!("{}-{}", now_ns(), std::process::id())
}

/// The current time in nanoseconds since the epoch.
fn now_ns() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0)
}

/// A file's modification time in nanoseconds since the epoch.
pub(crate) fn modified_ns(meta: &fs::Metadata) -> i64 {
    meta.modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as i64)
        .unwrap_or(0)
}

