//! Media metadata tag editor and sidecar exporter.
//!
//! The operation reads, edits and strips the tags one media container carries
//! and exports or imports them as JSON or Kodi/Plex NFO sidecars. Every
//! container is verified against real bytes before it is touched and every
//! writer re-emits the exact container it was given using bounded streaming I/O
//! governed by `crate::memory_budget`: an MP4 is rewritten as a valid MP4 with
//! its chunk-offset table corrected when the tag table changes size while `mdat`
//! streams directly from source to target, a WAV keeps its RIFF structure while
//! `data` streams, a FLAC keeps its block framing while audio frames stream, an
//! MP3 keeps its MPEG audio between a rebuilt ID3v2.4 tag and consistent ID3v1
//! handling, and a Matroska/WebM keeps its RFC 9559 EBML structure with
//! `<Targets>` preserved and seek/cue positions re-based while `Cluster` blocks
//! stream. A file whose extension disagrees with its bytes is refused before a
//! single output byte is written.
//!
//! The five actions are `inspect`, `write`, `strip`, `export_sidecar` and
//! `import_sidecar`. Writes use merge semantics: a tag named in the request is
//! set, a tag named `null` or blank is removed, and every tag the request does
//! not mention - including container-specific atoms and scoped Matroska targets
//! this editor does not map - survives untouched.

use crate::memory_budget::{self, BudgetPolicy, UNBOUNDED_CEILING};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs::{self, File, FileTimes, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::time::SystemTime;

type R<T> = Result<T, String>;

/// The canonical tags this editor moves between containers.
const TAGS: [&str; 12] = [
    "title",
    "artist",
    "album",
    "date",
    "genre",
    "comment",
    "track",
    "show",
    "season",
    "episode",
    "copyright",
    "language",
];

/// The neutral format marker newly exported JSON sidecars carry.
const SIDECAR_MARKER: &str = "media-metadata-sidecar";
/// Bounded read-only migration compatibility marker for older exported JSON sidecars.
const LEGACY_SIDECAR_MARKER: &str = "disc-library-sidecar";

/// Minimum streaming copy buffer size when a user configures a tiny ceiling.
const MIN_STREAM_CHUNK_BYTES: usize = 4096;

type TagMap = BTreeMap<String, String>;
type TagChanges = BTreeMap<String, TagChange>;

#[derive(Clone)]
enum TagChange {
    Set(String),
    Remove,
}

// ---------------------------------------------------------------------------
// R16 streaming I/O budget
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct IoBudget {
    policy: BudgetPolicy,
    chunk_bytes: usize,
    max_metadata_bytes: u64,
}

impl IoBudget {
    fn from_shared() -> Self {
        Self::from_policy(memory_budget::shared_policy())
    }

    fn from_policy(policy: BudgetPolicy) -> Self {
        let limits = policy.runtime_limits();
        let ceiling = policy.system_ceiling();
        if policy.mode.is_yolo() || ceiling == UNBOUNDED_CEILING {
            Self {
                policy,
                chunk_bytes: limits.io_chunk_bytes.max(MIN_STREAM_CHUNK_BYTES),
                max_metadata_bytes: UNBOUNDED_CEILING,
            }
        } else {
            let cap = (ceiling / 4).max(1);
            let chunk_bytes = if ceiling < MIN_STREAM_CHUNK_BYTES as u64 {
                ceiling.max(1) as usize
            } else {
                (limits.io_chunk_bytes as u64)
                    .min(cap.max(MIN_STREAM_CHUNK_BYTES as u64))
                    .min(usize::MAX as u64) as usize
            };
            Self {
                policy,
                chunk_bytes: chunk_bytes.max(1),
                max_metadata_bytes: ceiling,
            }
        }
    }

    fn check_allocation(&self, len: u64, label: &str) -> R<usize> {
        if self.max_metadata_bytes != UNBOUNDED_CEILING && len > self.max_metadata_bytes {
            return Err(format!(
                "The {label} ({len} bytes) exceeds the active {} memory budget ceiling ({} bytes); raise ceiling_bytes or switch to performance or yolo mode",
                self.policy.mode.key(),
                self.max_metadata_bytes
            ));
        }
        usize::try_from(len).map_err(|_| {
            format!("The {label} ({len} bytes) exceeds addressable memory on this platform")
        })
    }

    fn alloc_vec(&self, len: u64, label: &str) -> R<Vec<u8>> {
        let size = self.check_allocation(len, label)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(size).map_err(|_| {
            format!("Failed to allocate {size} bytes for the {label}")
        })?;
        buf.resize(size, 0);
        Ok(buf)
    }

    fn read_exact_at(&self, file: &mut File, offset: u64, len: u64, label: &str) -> R<Vec<u8>> {
        let mut buf = self.alloc_vec(len, label)?;
        if len == 0 {
            return Ok(buf);
        }
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Failed to seek to the {label}: {e}"))?;
        file.read_exact(&mut buf)
            .map_err(|e| format!("Failed to read the {label}: {e}"))?;
        Ok(buf)
    }

    fn copy_range(&self, src: &mut File, dst: &mut File, offset: u64, mut len: u64) -> R<u64> {
        if len == 0 {
            return Ok(0);
        }
        src.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Failed to seek source stream: {e}"))?;
        let buf_len = (len.min(self.chunk_bytes as u64)).max(1) as usize;
        let mut buf = Vec::new();
        buf.try_reserve_exact(buf_len)
            .map_err(|_| format!("Failed to allocate {buf_len} bytes for streaming I/O"))?;
        buf.resize(buf_len, 0);
        let mut copied = 0u64;
        while len > 0 {
            let want = (len.min(buf.len() as u64)) as usize;
            let got = src
                .read(&mut buf[..want])
                .map_err(|e| format!("Failed to read source stream: {e}"))?;
            if got == 0 {
                return Err("The source file ended before the expected stream range".into());
            }
            dst.write_all(&buf[..got])
                .map_err(|e| format!("Failed to write target stream: {e}"))?;
            len -= got as u64;
            copied += got as u64;
        }
        Ok(copied)
    }
}

fn read_prefix(file: &mut File, file_len: u64, max_len: usize) -> R<Vec<u8>> {
    let want = (file_len.min(max_len as u64)) as usize;
    let mut buf = vec![0u8; want];
    if want > 0 {
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("Failed to seek source header: {e}"))?;
        file.read_exact(&mut buf)
            .map_err(|e| format!("Failed to read source header: {e}"))?;
    }
    Ok(buf)
}

fn read_at_exact<const N: usize>(file: &mut File, offset: u64) -> R<[u8; N]> {
    let mut buf = [0u8; N];
    file.seek(SeekFrom::Start(offset))
        .map_err(|e| format!("Failed to seek at offset {offset}: {e}"))?;
    file.read_exact(&mut buf)
        .map_err(|e| format!("Failed to read {N} bytes at offset {offset}: {e}"))?;
    Ok(buf)
}

// ---------------------------------------------------------------------------
// Containers
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq)]
enum Container {
    Wav,
    Flac,
    Mp3,
    Mp4,
    M4a,
    Mov,
    Mkv,
    Webm,
}

impl Container {
    fn name(self) -> &'static str {
        match self {
            Container::Wav => "wav",
            Container::Flac => "flac",
            Container::Mp3 => "mp3",
            Container::Mp4 => "mp4",
            Container::M4a => "m4a",
            Container::Mov => "mov",
            Container::Mkv => "mkv",
            Container::Webm => "webm",
        }
    }

    fn family(self) -> &'static str {
        match self {
            Container::Wav => "wav",
            Container::Flac => "flac",
            Container::Mp3 => "mp3",
            Container::Mp4 | Container::M4a | Container::Mov => "mp4",
            Container::Mkv | Container::Webm => "matroska",
        }
    }

    fn from_extension(ext: &str) -> Option<Container> {
        Some(match ext.to_ascii_lowercase().as_str() {
            "wav" => Container::Wav,
            "flac" => Container::Flac,
            "mp3" => Container::Mp3,
            "mp4" => Container::Mp4,
            "m4a" => Container::M4a,
            "mov" => Container::Mov,
            "mkv" => Container::Mkv,
            "webm" => Container::Webm,
            _ => return None,
        })
    }

    fn supports(self, tag: &str) -> bool {
        match self {
            Container::Wav => {
                matches!(
                    tag,
                    "title" | "artist" | "album" | "date" | "genre" | "comment" | "copyright"
                )
            }
            Container::Flac | Container::Mp3 => matches!(
                tag,
                "title"
                    | "artist"
                    | "album"
                    | "date"
                    | "genre"
                    | "comment"
                    | "track"
                    | "language"
                    | "copyright"
            ),
            Container::Mp4 | Container::M4a | Container::Mov => matches!(
                tag,
                "title"
                    | "artist"
                    | "album"
                    | "date"
                    | "genre"
                    | "comment"
                    | "track"
                    | "show"
                    | "season"
                    | "episode"
                    | "copyright"
            ),
            Container::Mkv | Container::Webm => true,
        }
    }
}

fn fourcc(bytes: &[u8; 4]) -> String {
    bytes
        .iter()
        .map(|byte| {
            if byte.is_ascii_graphic() {
                *byte as char
            } else {
                '?'
            }
        })
        .collect()
}

/// Render a FourCC brand for an error message, dropping trailing padding spaces.
fn brand_label(bytes: &[u8; 4]) -> String {
    let label: String = bytes
        .iter()
        .map(|byte| {
            if byte.is_ascii_graphic() || *byte == b' ' {
                *byte as char
            } else {
                '?'
            }
        })
        .collect();
    label.trim_end().to_owned()
}

/// Confirm a path's extension, its leading bytes and, for the ISO base media
/// and Matroska families, the brand or document type the bytes declare without
/// buffering the entire file in RAM.
fn detect_file(path: &Path, budget: &IoBudget) -> R<(Container, u64)> {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let ext = path
        .extension()
        .and_then(OsStr::to_str)
        .ok_or_else(|| {
            format!(
                "The file {file_name} has no extension; supported: wav, flac, mp3, mp4, m4a, mov, mkv, webm"
            )
        })?;
    let container = Container::from_extension(ext).ok_or_else(|| {
        format!(
            "The extension {ext:?} is not a supported metadata container; supported: wav, flac, mp3, mp4, m4a, mov, mkv, webm"
        )
    })?;
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let head = read_prefix(&mut file, file_len, 64)?;
    match container {
        Container::Wav => {
            if head.len() < 12 || &head[0..4] != b"RIFF" || &head[8..12] != b"WAVE" {
                return Err(format!(
                    "The {file_name} file does not carry RIFF/WAVE bytes"
                ));
            }
        }
        Container::Flac => {
            if head.len() < 4 || &head[0..4] != b"fLaC" {
                return Err(format!(
                    "The {file_name} file does not start with the fLaC marker"
                ));
            }
        }
        Container::Mp3 => {
            let mpeg = head.len() >= 2 && head[0] == 0xFF && head[1] & 0xE0 == 0xE0;
            if head.len() < 3 || (&head[0..3] != b"ID3" && !mpeg) {
                return Err(format!(
                    "The {file_name} file is neither an ID3-tagged nor an MPEG audio file"
                ));
            }
            validate_mpeg_audio_file(&mut file, file_len, &file_name, budget)?;
        }
        Container::Mp4 | Container::M4a | Container::Mov => {
            if let Some(other) = sniff_container(&head) {
                return Err(describe_sniffed(
                    &file_name,
                    other,
                    container,
                    &mut file,
                    file_len,
                    budget,
                ));
            }
            validate_mp4_file(&mut file, file_len, container, &file_name, budget)?
        }
        Container::Mkv | Container::Webm => {
            if head.len() < 4 || head[0..4] != [0x1A, 0x45, 0xDF, 0xA3] {
                return Err(format!(
                    "The {file_name} file does not start with the EBML marker"
                ));
            }
            let doc_type = read_ebml_doctype_file(&mut file, file_len, budget)?;
            let expected = if container == Container::Mkv {
                "matroska"
            } else {
                "webm"
            };
            if doc_type != expected {
                return Err(format!(
                    "The {file_name} file is a {doc_type} document but carries a .{} extension",
                    container.name()
                ));
            }
        }
    }
    Ok((container, file_len))
}

/// Identify the container a byte stream actually carries, independent of the
/// file's extension, so a spoofed file is reported as what it really is.
fn sniff_container(bytes: &[u8]) -> Option<Container> {
    if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
        return Some(Container::Wav);
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"fLaC" {
        return Some(Container::Flac);
    }
    if bytes.len() >= 3 && &bytes[0..3] == b"ID3" {
        return Some(Container::Mp3);
    }
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] & 0xE0 == 0xE0 {
        return Some(Container::Mp3);
    }
    if bytes.len() >= 4 && bytes[0..4] == [0x1A, 0x45, 0xDF, 0xA3] {
        return Some(Container::Mkv);
    }
    None
}

/// The error reported when the bytes identify a container from a different
/// family than the file's extension claims.
fn describe_sniffed(
    file_name: &str,
    other: Container,
    expected: Container,
    file: &mut File,
    file_len: u64,
    budget: &IoBudget,
) -> String {
    match other {
        Container::Wav => format!(
            "The {file_name} file carries RIFF/WAVE bytes but has a .{} extension",
            expected.name()
        ),
        Container::Flac => format!(
            "The {file_name} file carries fLaC bytes but has a .{} extension",
            expected.name()
        ),
        Container::Mp3 => format!(
            "The {file_name} file carries MP3/ID3 audio bytes but has a .{} extension",
            expected.name()
        ),
        Container::Mkv | Container::Webm => {
            let doc_type = read_ebml_doctype_file(file, file_len, budget)
                .unwrap_or_else(|_| "matroska".to_owned());
            format!(
                "The {file_name} file is a {doc_type} document but carries a .{} extension",
                expected.name()
            )
        }
        Container::Mp4 | Container::M4a | Container::Mov => format!(
            "The {file_name} file carries ISO/QuickTime ftyp bytes but has a .{} extension",
            expected.name()
        ),
    }
}

fn validate_mp4_file(
    file: &mut File,
    file_len: u64,
    container: Container,
    file_name: &str,
    budget: &IoBudget,
) -> R<()> {
    let head = read_prefix(file, file_len, 8)?;
    if head.len() < 8 || head[4..8] != *b"ftyp" {
        return Err(format!(
            "The {file_name} file does not start with an ftyp box"
        ));
    }
    let spans = scan_mp4_boxes_file(file, 0, file_len)?;
    let ftyp = spans
        .iter()
        .find(|span| span.ty == *b"ftyp")
        .ok_or_else(|| "The MP4-family file carries no ftyp box".to_owned())?;
    let payload_len = ftyp.end - (ftyp.start + ftyp.header);
    if payload_len < 8 {
        return Err("The ftyp box is truncated".into());
    }
    let payload = budget.read_exact_at(
        file,
        ftyp.start + ftyp.header,
        payload_len.min(64),
        "MP4 ftyp box",
    )?;
    let major = [payload[0], payload[1], payload[2], payload[3]];
    let accepted: Vec<[u8; 4]> = match container {
        Container::Mp4 => vec![
            *b"isom", *b"iso2", *b"iso3", *b"iso4", *b"iso5", *b"iso6", *b"iso7", *b"iso8",
            *b"iso9", *b"mp41", *b"mp42", *b"dash",
        ],
        Container::M4a => vec![
            *b"M4A ", *b"m4p ", *b"M4B ", *b"m4b ", *b"isom", *b"iso2", *b"iso3", *b"iso4",
            *b"iso5", *b"iso6", *b"mp41", *b"mp42",
        ],
        Container::Mov => vec![*b"qt  "],
        _ => Vec::new(),
    };
    if !accepted.contains(&major) {
        return Err(format!(
            "The {file_name} file carries the ftyp brand {} which is not valid for a .{} file",
            brand_label(&major),
            container.name()
        ));
    }
    if !spans.iter().any(|span| span.ty == *b"moov") {
        return Err("The MP4-family file has no moov box".into());
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Options, tags and sources
// ---------------------------------------------------------------------------

struct Options {
    sidecar_format: String,
    preserve_timestamps: bool,
    auto_export_nfo: bool,
    overwrite: bool,
    language: String,
}

fn parse_options(input: &Value) -> R<Options> {
    let sidecar_format = match input.get("sidecar_format") {
        None => "json".to_owned(),
        Some(Value::String(text)) if text == "json" || text == "nfo" => text.clone(),
        Some(Value::String(text)) => {
            return Err(format!("The sidecar_format {text:?} must be json or nfo"));
        }
        Some(_) => return Err("The sidecar_format must be json or nfo".into()),
    };
    let preserve_timestamps = match input.get("preserve_timestamps") {
        None => true,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return Err("The preserve_timestamps field must be true or false".into()),
    };
    let auto_export_nfo = match input.get("auto_export_nfo") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return Err("The auto_export_nfo field must be true or false".into()),
    };
    let overwrite = match input.get("overwrite") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        Some(_) => return Err("The overwrite field must be true or false".into()),
    };
    // A null or blank language removes the language tag; the option only
    // carries the language a newly written comment frame starts from.
    let language = match input.get("language") {
        None => "eng".to_owned(),
        Some(Value::String(text)) if text.trim().is_empty() => "eng".to_owned(),
        Some(Value::String(text)) => normalize_language(text)?,
        Some(Value::Null) => "eng".to_owned(),
        Some(_) => return Err("The language field must be three letters of text".into()),
    };
    Ok(Options {
        sidecar_format,
        preserve_timestamps,
        auto_export_nfo,
        overwrite,
        language,
    })
}

fn normalize_language(value: &str) -> R<String> {
    let trimmed = value.trim();
    if trimmed.len() != 3 || !trimmed.bytes().all(|byte| byte.is_ascii_alphabetic()) {
        return Err(format!(
            "The language {value:?} must be three letters (for example eng)"
        ));
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn reject_unknown_fields(input: &Value) -> R<()> {
    let map = input
        .as_object()
        .ok_or_else(|| "The metadata_tag_editor input must be an object".to_owned())?;
    for key in map.keys() {
        let known = matches!(
            key.as_str(),
            "action"
                | "source"
                | "sources"
                | "output"
                | "sidecar"
                | "tags"
                | "sidecar_format"
                | "preserve_timestamps"
                | "auto_export_nfo"
                | "overwrite"
                | "language"
        ) || TAGS.contains(&key.as_str());
        if !known {
            return Err(format!("Unknown metadata_tag_editor field {key:?}"));
        }
    }
    Ok(())
}

fn parse_changes(input: &Value) -> R<TagChanges> {
    let mut changes = TagChanges::new();
    for tag in TAGS {
        if let Some(value) = input.get(tag) {
            changes.insert((*tag).to_owned(), parse_tag_value(tag, value)?);
        }
    }
    if let Some(tags) = input.get("tags") {
        let object = tags
            .as_object()
            .ok_or_else(|| "The tags field must be an object".to_owned())?;
        for (key, value) in object {
            if !TAGS.contains(&key.as_str()) {
                return Err(format!("Unknown metadata tag {key:?}"));
            }
            changes.insert(key.clone(), parse_tag_value(key, value)?);
        }
    }
    Ok(changes)
}

fn parse_tag_value(tag: &str, value: &Value) -> R<TagChange> {
    match value {
        Value::Null => Ok(TagChange::Remove),
        Value::String(text) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Ok(TagChange::Remove);
            }
            if tag == "language" {
                return Ok(TagChange::Set(normalize_language(trimmed)?));
            }
            if matches!(tag, "track" | "season" | "episode") {
                return Ok(TagChange::Set(parse_tag_number(tag, trimmed)?));
            }
            Ok(TagChange::Set(trimmed.to_owned()))
        }
        Value::Number(number) => {
            if let Some(int) = number.as_u64() {
                return Ok(TagChange::Set(int.to_string()));
            }
            if let Some(float) = number.as_f64() {
                if float.is_finite() && float >= 0.0 && float.fract() == 0.0 {
                    return Ok(TagChange::Set((float as u64).to_string()));
                }
            }
            Err(format!("The {tag} tag must be a whole number or text"))
        }
        _ => Err(format!("The {tag} tag must be text, a number, or null")),
    }
}

/// Validate a numeric tag (`track`, `season`, or `episode`) using the same
/// whole-number / `count/total` rule enforced on `write`, so persisted settings
/// defaults can be checked before writing `studio.json`.
pub fn validate_tag_number(tag: &str, text: &str) -> R<String> {
    parse_tag_number(tag, text)
}

/// A number tag names a count and may name the total beside it, as a track of
/// "2/5" does. The count is always checked; the total is only kept where the
/// container can carry it.
fn parse_tag_number(tag: &str, text: &str) -> R<String> {
    let mut parts = text.split('/');
    let head = parts.next().unwrap_or(text).trim();
    let count = head
        .parse::<u32>()
        .map_err(|_| format!("The {tag} tag {text:?} must be a whole number"))?;
    let Some(tail) = parts.next() else {
        return Ok(count.to_string());
    };
    let tail = tail.trim();
    let total = tail.parse::<u32>().map_err(|_| {
        format!("The {tag} tag {text:?} must name a whole number and a whole total")
    })?;
    if parts.next().is_some() {
        return Err(format!(
            "The {tag} tag {text:?} must name a whole number and a whole total"
        ));
    }
    Ok(format!("{count}/{total}"))
}

/// The count a container stores for a number tag: the total beside a track
/// number is kept only where the container has a place for it.
fn tag_number(value: &str) -> &str {
    value.split('/').next().unwrap_or(value).trim()
}

fn require_path(input: &Value, key: &str) -> R<PathBuf> {
    match input.get(key) {
        Some(Value::String(text)) if !text.trim().is_empty() => checked_path(text, key),
        Some(Value::String(_)) => Err(format!("The {key} path is blank")),
        Some(_) => Err(format!("The {key} field must be a path")),
        None => Err(format!("Provide a {key}")),
    }
}

/// Refuse a symbolic link whose target does not exist so it is never followed.
fn refuse_dangling_symlink(path: &Path, key: &str) -> R<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) if meta.file_type().is_symlink() => {
            if fs::metadata(path).is_err() {
                return Err(format!(
                    "The {key} path {} is a symbolic link with no target",
                    path.display()
                ));
            }
            Ok(())
        }
        Ok(_) => Ok(()),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}

/// Build a path the caller named and refuse one that walks out of the folder
/// it names or whose last link points at nothing: a dangling symbolic link is
/// never followed.
fn checked_path(text: &str, key: &str) -> R<PathBuf> {
    let path = PathBuf::from(text);
    for component in path.components() {
        if component == Component::ParentDir {
            return Err(format!(
                "The {key} path {} walks out of the folder it names",
                path.display()
            ));
        }
    }
    refuse_dangling_symlink(&path, key)?;
    Ok(path)
}

/// Check that a path the caller named may be written: it must not already hold
/// a file unless the request asks for the replacement.
fn refuse_existing(path: &Path, key: &str, overwrite: bool) -> R<()> {
    if overwrite {
        return Ok(());
    }
    match fs::symlink_metadata(path) {
        Ok(_) => Err(format!(
            "The {key} path {} already exists; pass overwrite to replace it",
            path.display()
        )),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("{}: {error}", path.display())),
    }
}

/// Apply the sidecar safety checks: refuse a dangling symbolic link, and refuse
/// any existing file or live symbolic link unless overwrite is requested.
fn check_sidecar_target(path: &Path, overwrite: bool) -> R<()> {
    refuse_dangling_symlink(path, "sidecar")?;
    refuse_existing(path, "sidecar", overwrite)
}

fn parse_sources(input: &Value, action: &str) -> R<Vec<PathBuf>> {
    if matches!(action, "export_sidecar" | "import_sidecar") && input.get("sources").is_some() {
        return Err(format!("The {action} action takes a single source"));
    }
    match input.get("sources") {
        None => Ok(vec![require_path(input, "source")?]),
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Err("The sources list is empty".into());
            }
            let mut out = Vec::new();
            for item in items {
                let text = item
                    .as_str()
                    .or_else(|| item.get("source").and_then(Value::as_str))
                    .ok_or_else(|| "Each entry of sources must be a path".to_owned())?;
                if text.trim().is_empty() {
                    return Err("A sources entry is blank".into());
                }
                out.push(checked_path(text, "sources")?);
            }
            Ok(out)
        }
        Some(_) => Err("The sources field must be a list of paths".into()),
    }
}

fn resolve_output(
    source: &Path,
    container: Container,
    output: Option<&Value>,
    batch: usize,
) -> R<PathBuf> {
    match output {
        None => Ok(source.to_path_buf()),
        Some(Value::String(text)) if !text.trim().is_empty() => {
            let path = checked_path(text, "output")?;
            if path.is_dir() {
                let stem = source
                    .file_stem()
                    .ok_or_else(|| format!("The source {} has no file name", source.display()))?;
                let ext = source
                    .extension()
                    .unwrap_or_else(|| OsStr::new(container.name()));
                return Ok(path.join(format!(
                    "{}.{}",
                    stem.to_string_lossy(),
                    ext.to_string_lossy()
                )));
            }
            if batch > 1 {
                return Err("Provide a folder output for multiple sources".into());
            }
            let ext = path.extension().and_then(OsStr::to_str).ok_or_else(|| {
                format!(
                    "The output path {} has no container extension",
                    path.display()
                )
            })?;
            let target = Container::from_extension(ext).ok_or_else(|| {
                format!(
                    "The output extension {ext:?} is not a supported metadata container; supported: wav, flac, mp3, mp4, m4a, mov, mkv, webm"
                )
            })?;
            if target.family() != container.family() {
                return Err(format!(
                    "The output extension {ext:?} does not match the source container {}",
                    container.name()
                ));
            }
            Ok(path)
        }
        Some(Value::String(_)) => Err("The output path is blank".into()),
        Some(_) => Err("The output field must be a path".into()),
    }
}

// ---------------------------------------------------------------------------
// The operation entry point
// ---------------------------------------------------------------------------

pub fn operation(input: &Value) -> R<Value> {
    run_operation(input, &BTreeSet::new())
}

/// Run the operation when saved settings defaults were merged into `input`,
/// keeping track of tag defaults that did not appear in the explicit request
/// so saved container-specific defaults (both values and `null` removals) are
/// skipped on containers that cannot carry those tags while explicit requests
/// for unsupported tags are still refused.
pub fn operation_with_defaults(
    input: &Value,
    explicit: &Map<String, Value>,
    saved_defaults: &Map<String, Value>,
) -> R<Value> {
    let explicit_tags = explicit.get("tags").and_then(Value::as_object);
    let mut default_tags = BTreeSet::new();
    for tag in TAGS {
        let is_saved = saved_defaults.contains_key(tag);
        let is_explicit = explicit.contains_key(tag)
            || explicit_tags.is_some_and(|tags| tags.contains_key(tag));
        if is_saved && !is_explicit {
            default_tags.insert(tag.to_owned());
        }
    }
    run_operation(input, &default_tags)
}

fn batch_worker_count_for(limits: memory_budget::RuntimeLimits, task_count: usize) -> usize {
    if task_count <= 1 {
        return 1;
    }
    let cores = limits.cpu_cores.max(1);
    let budget_workers = match limits.mode {
        memory_budget::ResourceMode::Yolo => cores.max(limits.parallel_encodes),
        memory_budget::ResourceMode::Performance => {
            cores.saturating_sub(1).max(limits.parallel_encodes).min(cores)
        }
        memory_budget::ResourceMode::Standard => {
            (cores / 2).max(limits.parallel_encodes).min(cores)
        }
    };
    budget_workers.clamp(1, cores).min(task_count)
}

fn batch_worker_count(policy: BudgetPolicy, task_count: usize) -> usize {
    let mut limits = policy.runtime_limits();
    limits.cpu_cores = limits.cpu_cores.max(memory_budget::host_cpu_cores()).max(1);
    batch_worker_count_for(limits, task_count)
}

/// Normalize a path into a collision key so duplicate or aliased output targets
/// are detected deterministically before parallel batch workers start writing.
fn path_collision_key(path: &Path) -> PathBuf {
    let resolved = fs::canonicalize(path).unwrap_or_else(|_| {
        let parent = match path.parent() {
            Some(p) if !p.as_os_str().is_empty() => fs::canonicalize(p)
                .unwrap_or_else(|_| std::env::current_dir().map(|cwd| cwd.join(p)).unwrap_or_else(|_| p.to_path_buf())),
            _ => std::env::current_dir().unwrap_or_else(|_| PathBuf::from(".")),
        };
        match path.file_name() {
            Some(name) => parent.join(name),
            None => parent,
        }
    });
    #[cfg(windows)]
    {
        PathBuf::from(resolved.to_string_lossy().to_lowercase())
    }
    #[cfg(not(windows))]
    {
        resolved
    }
}

/// Resolve batch output paths up front and reject colliding media targets,
/// auto-exported NFO targets, or cross-source input/output collisions before
/// dispatching parallel workers.
fn check_batch_output_collisions(
    sources: &[PathBuf],
    output: Option<&Value>,
    options: &Options,
) -> R<()> {
    let output_dir = match output {
        None => None,
        Some(Value::String(text)) if !text.trim().is_empty() => {
            let path = checked_path(text, "output")?;
            if !path.is_dir() {
                return Err("Provide a folder output for multiple sources".into());
            }
            Some(path)
        }
        Some(Value::String(_)) => return Err("The output path is blank".into()),
        Some(_) => return Err("The output field must be a path".into()),
    };

    let source_keys: Vec<PathBuf> = sources.iter().map(|s| path_collision_key(s)).collect();
    let mut resolved_targets: Vec<(usize, PathBuf, PathBuf)> = Vec::with_capacity(sources.len());
    let mut seen_targets: BTreeMap<PathBuf, usize> = BTreeMap::new();
    let mut seen_nfos: BTreeMap<PathBuf, usize> = BTreeMap::new();

    for (index, source) in sources.iter().enumerate() {
        let target = match &output_dir {
            None => source.clone(),
            Some(dir) => {
                let (Some(stem), Some(ext)) = (source.file_stem(), source.extension()) else {
                    continue;
                };
                dir.join(format!(
                    "{}.{}",
                    stem.to_string_lossy(),
                    ext.to_string_lossy()
                ))
            }
        };
        let target_key = path_collision_key(&target);
        if let Some(&prev) = seen_targets.get(&target_key) {
            return Err(format!(
                "Batch sources {} and {} would write to the same output path {}",
                prev + 1,
                index + 1,
                target.display()
            ));
        }
        seen_targets.insert(target_key.clone(), index);
        resolved_targets.push((index, target, target_key));
    }

    for (index, target, target_key) in &resolved_targets {
        for (other_idx, other_key) in source_keys.iter().enumerate() {
            if other_idx != *index && other_key == target_key {
                return Err(format!(
                    "Batch source {} output path {} collides with source {}",
                    index + 1,
                    target.display(),
                    other_idx + 1
                ));
            }
        }
        if options.auto_export_nfo {
            if let Some(stem) = target.file_stem() {
                let nfo = target.with_file_name(format!("{}.nfo", stem.to_string_lossy()));
                let nfo_key = path_collision_key(&nfo);
                if let Some(&prev) = seen_nfos.get(&nfo_key) {
                    return Err(format!(
                        "Batch sources {} and {} would write to the same sidecar path {}",
                        prev + 1,
                        index + 1,
                        nfo.display()
                    ));
                }
                for (other_idx, other_key) in source_keys.iter().enumerate() {
                    if *other_key == nfo_key {
                        return Err(format!(
                            "Batch source {} sidecar path {} collides with source {}",
                            index + 1,
                            nfo.display(),
                            other_idx + 1
                        ));
                    }
                }
                seen_nfos.insert(nfo_key, *index);
            }
        }
    }
    Ok(())
}

/// Dispatch independent per-file batch tasks across a bounded `std::thread::scope`
/// worker pool sized from the active `memory_budget` policy, assembling results
/// deterministically in original source index order and reporting the lowest
/// failing source index (`Source N: ...`) on error.
fn run_batch_indexed<F>(sources: &[PathBuf], workers: usize, task: F) -> R<Vec<Value>>
where
    F: Fn(usize, &Path) -> R<Value> + Sync,
{
    let batch = sources.len();
    if batch <= 1 || workers <= 1 {
        let mut results = Vec::with_capacity(batch);
        for (index, source) in sources.iter().enumerate() {
            let value = task(index, source).map_err(|e| {
                if batch > 1 {
                    format!("Source {}: {e}", index + 1)
                } else {
                    e
                }
            })?;
            results.push(value);
        }
        return Ok(results);
    }

    let slots: Vec<Mutex<Option<R<Value>>>> = (0..batch).map(|_| Mutex::new(None)).collect();
    let next_index = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);

    std::thread::scope(|scope| {
        for _ in 0..workers {
            scope.spawn(|| loop {
                if failed.load(Ordering::Acquire) {
                    break;
                }
                let index = next_index.fetch_add(1, Ordering::Relaxed);
                if index >= batch {
                    break;
                }
                let outcome = task(index, &sources[index]);
                if outcome.is_err() {
                    failed.store(true, Ordering::Release);
                }
                *slots[index].lock().unwrap_or_else(|e| e.into_inner()) = Some(outcome);
            });
        }
    });

    let mut results = Vec::with_capacity(batch);
    for (index, slot) in slots.into_iter().enumerate() {
        let outcome = slot
            .into_inner()
            .unwrap_or_else(|e| e.into_inner())
            .ok_or_else(|| format!("Source {}: worker produced no result", index + 1))?;
        match outcome {
            Ok(value) => results.push(value),
            Err(e) => return Err(format!("Source {}: {e}", index + 1)),
        }
    }
    Ok(results)
}

fn run_operation(input: &Value, default_tags: &BTreeSet<String>) -> R<Value> {
    reject_unknown_fields(input)?;
    let action = match input.get("action") {
        None => "inspect",
        Some(Value::String(text)) => text.as_str(),
        Some(_) => return Err("The action field must be text".into()),
    };
    if !matches!(
        action,
        "inspect" | "write" | "strip" | "export_sidecar" | "import_sidecar"
    ) {
        return Err(format!(
            "Unknown metadata_tag_editor action {action:?}; expected inspect, write, strip, export_sidecar or import_sidecar"
        ));
    }
    let budget = IoBudget::from_shared();
    let options = parse_options(input)?;
    let sources = parse_sources(input, action)?;
    let batch = sources.len();
    let workers = batch_worker_count(budget.policy, batch);
    let output = input.get("output");
    let results: Vec<Value> = match action {
        "inspect" => run_batch_indexed(&sources, workers, |_, source| {
            let (container, _) = detect_file(source, &budget)?;
            let tags = read_tags_path(container, source, &budget)?;
            Ok(json!({
                "operation": "metadata_tag_editor",
                "action": "inspect",
                "container": container.name(),
                "source": source.display().to_string(),
                "tags": tags_json(&tags),
                "tag_count": tags.len(),
            }))
        })?,
        "write" => {
            let changes = parse_changes(input)?;
            if batch > 1 {
                check_batch_output_collisions(&sources, output, &options)?;
            }
            run_batch_indexed(&sources, workers, |_, source| {
                let (container, _) = detect_file(source, &budget)?;
                let mut effective = changes.clone();
                effective.retain(|tag, _| {
                    !(default_tags.contains(tag) && !container.supports(tag))
                });
                reject_unsupported(container, &effective)?;
                let target = resolve_output(source, container, output, batch)?;
                refuse_existing_output(source, &target, &options)?;
                let nfo_target = prepare_auto_nfo(&target, &options)?;
                let (output_bytes, final_tags) = write_streamed_verified(
                    source,
                    &target,
                    &options,
                    |dst| apply_tags_stream(container, source, dst, &effective, &options, &budget),
                    |temp| verify_written_path(container, temp, &effective, &budget),
                )?;
                let mut result = json!({
                    "operation": "metadata_tag_editor",
                    "action": "write",
                    "container": container.name(),
                    "source": source.display().to_string(),
                    "output": target.display().to_string(),
                    "applied": tags_json(&applied_map(&effective)),
                    "removed": removed_list(&effective),
                    "output_bytes": output_bytes,
                });
                if let Some(nfo) = nfo_target {
                    write_sidecar(&nfo, "nfo", &final_tags)?;
                    result["nfo"] = json!(nfo.display().to_string());
                }
                Ok(result)
            })?
        }
        "strip" => {
            if batch > 1 {
                check_batch_output_collisions(&sources, output, &options)?;
            }
            run_batch_indexed(&sources, workers, |_, source| {
                let (container, _) = detect_file(source, &budget)?;
                let present = read_tags_path(container, source, &budget)?;
                let target = resolve_output(source, container, output, batch)?;
                refuse_existing_output(source, &target, &options)?;
                let nfo_target = prepare_auto_nfo(&target, &options)?;
                let (output_bytes, _) = write_streamed_verified(
                    source,
                    &target,
                    &options,
                    |dst| strip_tags_stream(container, source, dst, &budget),
                    |temp| verify_stripped_path(container, temp, &present, &budget),
                )?;
                let mut result = json!({
                    "operation": "metadata_tag_editor",
                    "action": "strip",
                    "container": container.name(),
                    "source": source.display().to_string(),
                    "output": target.display().to_string(),
                    "removed": present.keys().cloned().collect::<Vec<String>>(),
                    "output_bytes": output_bytes,
                });
                if let Some(nfo) = nfo_target {
                    write_sidecar(&nfo, "nfo", &TagMap::new())?;
                    result["nfo"] = json!(nfo.display().to_string());
                }
                Ok(result)
            })?
        }
        "export_sidecar" => {
            let source = &sources[0];
            let (container, _) = detect_file(source, &budget)?;
            let sidecar = require_path(input, "sidecar")?;
            let tags = read_tags_path(container, source, &budget)?;
            let (target, format) = resolve_sidecar_target(&sidecar, &options)?;
            check_sidecar_target(&target, options.overwrite)?;
            write_sidecar(&target, &format, &tags)?;
            vec![json!({
                "operation": "metadata_tag_editor",
                "action": "export_sidecar",
                "container": container.name(),
                "source": source.display().to_string(),
                "sidecar": target.display().to_string(),
                "format": format,
                "tags": tags_json(&tags),
                "tag_count": tags.len(),
            })]
        }
        "import_sidecar" => {
            let source = &sources[0];
            let (container, _) = detect_file(source, &budget)?;
            let sidecar = require_path(input, "sidecar")?;
            let sidecar_tags = read_sidecar(&sidecar)?;
            let mut imported: TagChanges = TagChanges::new();
            for (tag, value) in sidecar_tags {
                let change = parse_tag_value(&tag, &Value::String(value))?;
                if matches!(change, TagChange::Set(_)) {
                    imported.insert(tag, change);
                }
            }
            reject_unsupported(container, &imported)?;
            let target = resolve_output(source, container, output, 1)?;
            refuse_existing_output(source, &target, &options)?;
            let nfo_target = prepare_auto_nfo(&target, &options)?;
            let (output_bytes, final_tags) = write_streamed_verified(
                source,
                &target,
                &options,
                |dst| apply_tags_stream(container, source, dst, &imported, &options, &budget),
                |temp| verify_written_path(container, temp, &imported, &budget),
            )?;
            let mut result = json!({
                "operation": "metadata_tag_editor",
                "action": "import_sidecar",
                "container": container.name(),
                "source": source.display().to_string(),
                "output": target.display().to_string(),
                "sidecar": sidecar.display().to_string(),
                "applied": tags_json(&applied_map(&imported)),
                "removed": removed_list(&imported),
                "output_bytes": output_bytes,
            });
            if let Some(nfo) = nfo_target {
                write_sidecar(&nfo, "nfo", &final_tags)?;
                result["nfo"] = json!(nfo.display().to_string());
            }
            vec![result]
        }
        _ => return Err(format!("Unknown metadata_tag_editor action {action:?}")),
    };
    if sources.len() == 1 {
        results
            .into_iter()
            .next()
            .ok_or_else(|| "The operation produced no result".to_owned())
    } else {
        Ok(json!({
            "operation": "metadata_tag_editor",
            "action": action,
            "results": results,
        }))
    }
}

fn reject_unsupported(container: Container, changes: &TagChanges) -> R<()> {
    for tag in changes.keys() {
        if !container.supports(tag) {
            return Err(format!(
                "The {} container does not carry the {tag} tag",
                container.name()
            ));
        }
    }
    Ok(())
}

/// Refuse to replace a file the request did not name as its source unless the
/// request asks for the replacement.
fn refuse_existing_output(source: &Path, target: &Path, options: &Options) -> R<()> {
    if target == source {
        return Ok(());
    }
    refuse_existing(target, "output", options.overwrite)
}

/// Read the temporary file that is about to replace the target back and confirm
/// it carries the tags the request asked for, so a file is never replaced by
/// bytes this editor cannot read again.
fn verify_written_path(
    container: Container,
    written_path: &Path,
    changes: &TagChanges,
    budget: &IoBudget,
) -> R<TagMap> {
    let tags = read_tags_path(container, written_path, budget).map_err(|error| {
        format!(
            "The written {} file cannot be read back: {error}",
            container.name()
        )
    })?;
    for (tag, change) in changes {
        match change {
            TagChange::Set(value) => {
                let expected = stored_tag_value(container, tag, value);
                let actual = tags.get(tag).map(String::as_str).unwrap_or("");
                if !tag_reads_back(container, tag, &expected, actual) {
                    return Err(format!(
                        "The written {} file reads the {tag} tag as {actual:?} instead of {expected:?}",
                        container.name()
                    ));
                }
            }
            TagChange::Remove => {
                if tags.contains_key(tag) {
                    return Err(format!(
                        "The written {} file still carries the {tag} tag",
                        container.name()
                    ));
                }
            }
        }
    }
    Ok(tags)
}

/// Confirm that a stripped temporary file carries none of the tags it carried.
fn verify_stripped_path(
    container: Container,
    stripped_path: &Path,
    present: &TagMap,
    budget: &IoBudget,
) -> R<TagMap> {
    let tags = read_tags_path(container, stripped_path, budget).map_err(|error| {
        format!(
            "The stripped {} file cannot be read back: {error}",
            container.name()
        )
    })?;
    for tag in present.keys() {
        if tags.contains_key(tag) {
            return Err(format!(
                "The stripped {} file still carries the {tag} tag",
                container.name()
            ));
        }
    }
    Ok(tags)
}

/// Confirm that a written tag reads back accurately. Text tags require exact
/// equality; MP4 `track` allows a preserved total suffix when only the track
/// count was requested.
fn tag_reads_back(container: Container, tag: &str, expected: &str, actual: &str) -> bool {
    if actual == expected {
        return true;
    }
    if container.family() == "mp4" && tag == "track" && !expected.contains('/') {
        return actual.starts_with(&format!("{expected}/"));
    }
    false
}

/// The value a container stores for a tag: only containers that drop a slash
/// total on numeric tags (`track` on MP3, `season`/`episode` on MP4-family)
/// normalize to the leading number; all text tags are stored verbatim.
fn stored_tag_value(container: Container, tag: &str, value: &str) -> String {
    match (container, tag) {
        (Container::Mp3, "track")
        | (Container::Mp4 | Container::M4a | Container::Mov, "season" | "episode") => {
            tag_number(value).to_owned()
        }
        _ => value.to_owned(),
    }
}

fn tags_json(tags: &TagMap) -> Value {
    let mut object = Map::new();
    for (key, value) in tags {
        object.insert(key.clone(), json!(value));
    }
    Value::Object(object)
}

fn applied_map(changes: &TagChanges) -> TagMap {
    let mut out = TagMap::new();
    for (tag, change) in changes {
        if let TagChange::Set(value) = change {
            out.insert(tag.clone(), value.clone());
        }
    }
    out
}

fn removed_list(changes: &TagChanges) -> Vec<String> {
    let mut out = Vec::new();
    for (tag, change) in changes {
        if matches!(change, TagChange::Remove) {
            out.push(tag.clone());
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Output writing and timestamps
// ---------------------------------------------------------------------------

static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

fn create_temp_file(target: &Path) -> R<(PathBuf, File)> {
    let folder = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let name = target
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| format!("The output path {} has no file name", target.display()))?;
    let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
    let mut counter = 0u32;
    loop {
        let candidate = folder.join(format!(
            ".{name}.{}.{seq}.{counter}.tmp",
            std::process::id()
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
                counter += 1;
                if counter > 4096 {
                    return Err(format!(
                        "{}: no temporary file name is free",
                        target.display()
                    ));
                }
            }
            Err(error) => return Err(format!("{}: {error}", candidate.display())),
        }
    }
}

/// Stream output into a unique temporary file in the target's own folder,
/// sync and verify it before renaming it atomically into place, so a reader
/// never sees a half-written file, a failed write leaves the original intact,
/// and no temporary file is left behind.
fn write_streamed_verified<W, V>(
    source: &Path,
    target: &Path,
    options: &Options,
    writer: W,
    verifier: V,
) -> R<(u64, TagMap)>
where
    W: FnOnce(&mut File) -> R<u64>,
    V: FnOnce(&Path) -> R<TagMap>,
{
    let times = if options.preserve_timestamps {
        Some(capture_times(source)?)
    } else {
        None
    };
    let (temporary, mut file) = create_temp_file(target)?;
    let outcome = (|| -> R<(u64, TagMap)> {
        let bytes_written = writer(&mut file)?;
        file.flush()
            .map_err(|e| format!("{}: {e}", temporary.display()))?;
        file.sync_all()
            .map_err(|e| format!("{}: {e}", temporary.display()))?;
        drop(file);
        let tags = verifier(&temporary)?;
        fs::rename(&temporary, target).map_err(|e| format!("{}: {e}", target.display()))?;
        if let Some(times) = &times {
            apply_times(target, times)?;
        }
        Ok((bytes_written, tags))
    })();
    if outcome.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    outcome
}

/// Write small sidecar bytes atomically through a temporary file and rename.
fn write_bytes_atomically(target: &Path, bytes: &[u8]) -> R<()> {
    let (temporary, mut file) = create_temp_file(target)?;
    let outcome = (|| -> R<()> {
        file.write_all(bytes)
            .map_err(|e| format!("{}: {e}", temporary.display()))?;
        file.sync_all()
            .map_err(|e| format!("{}: {e}", temporary.display()))?;
        drop(file);
        fs::rename(&temporary, target).map_err(|e| format!("{}: {e}", target.display()))?;
        Ok(())
    })();
    if outcome.is_err() {
        let _ = fs::remove_file(&temporary);
    }
    outcome
}

fn capture_times(path: &Path) -> R<(SystemTime, SystemTime)> {
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let accessed = meta
        .accessed()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let modified = meta
        .modified()
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((accessed, modified))
}

fn apply_times(path: &Path, times: &(SystemTime, SystemTime)) -> R<()> {
    let file = OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let stamped = FileTimes::new().set_accessed(times.0).set_modified(times.1);
    file.set_times(stamped)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

fn prepare_auto_nfo(target: &Path, options: &Options) -> R<Option<PathBuf>> {
    if !options.auto_export_nfo {
        return Ok(None);
    }
    let stem = target
        .file_stem()
        .ok_or_else(|| "The output has no file name".to_owned())?;
    let path = target.with_file_name(format!("{}.nfo", stem.to_string_lossy()));
    check_sidecar_target(&path, options.overwrite)?;
    Ok(Some(path))
}

// ---------------------------------------------------------------------------
// Per-container dispatch
// ---------------------------------------------------------------------------

fn read_tags_path(container: Container, path: &Path, budget: &IoBudget) -> R<TagMap> {
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    match container {
        Container::Wav => read_wav_tags_file(&mut file, file_len, budget),
        Container::Flac => read_flac_tags_file(&mut file, file_len, budget),
        Container::Mp3 => read_mp3_tags_file(&mut file, file_len, budget),
        Container::Mp4 | Container::M4a | Container::Mov => {
            read_mp4_tags_file(&mut file, file_len, budget)
        }
        Container::Mkv | Container::Webm => read_mkv_tags_file(&mut file, file_len, budget),
    }
}

fn apply_tags_stream(
    container: Container,
    source: &Path,
    dst: &mut File,
    changes: &TagChanges,
    options: &Options,
    budget: &IoBudget,
) -> R<u64> {
    let mut src = File::open(source).map_err(|e| format!("{}: {e}", source.display()))?;
    let file_len = src
        .metadata()
        .map_err(|e| format!("{}: {e}", source.display()))?
        .len();
    match container {
        Container::Wav => write_wav_stream(&mut src, file_len, dst, changes, budget),
        Container::Flac => write_flac_stream(&mut src, file_len, dst, changes, budget),
        Container::Mp3 => write_mp3_stream(&mut src, file_len, dst, changes, &options.language, budget),
        Container::Mp4 | Container::M4a | Container::Mov => {
            write_mp4_stream(&mut src, file_len, dst, changes, budget)
        }
        Container::Mkv | Container::Webm => {
            write_mkv_stream(&mut src, file_len, dst, changes, budget)
        }
    }
}

fn strip_tags_stream(
    container: Container,
    source: &Path,
    dst: &mut File,
    budget: &IoBudget,
) -> R<u64> {
    let mut src = File::open(source).map_err(|e| format!("{}: {e}", source.display()))?;
    let file_len = src
        .metadata()
        .map_err(|e| format!("{}: {e}", source.display()))?
        .len();
    match container {
        Container::Wav => strip_wav_stream(&mut src, file_len, dst, budget),
        Container::Flac => strip_flac_stream(&mut src, file_len, dst, budget),
        Container::Mp3 => strip_mp3_stream(&mut src, file_len, dst, budget),
        Container::Mp4 | Container::M4a | Container::Mov => {
            strip_mp4_stream(&mut src, file_len, dst, budget)
        }
        Container::Mkv | Container::Webm => strip_mkv_stream(&mut src, file_len, dst, budget),
    }
}

// ---------------------------------------------------------------------------
// WAV (LIST/INFO)
// ---------------------------------------------------------------------------

fn wav_atom(tag: &str) -> Option<[u8; 4]> {
    let id = match tag {
        "title" => *b"INAM",
        "artist" => *b"IART",
        "album" => *b"IPRD",
        "date" => *b"ICRD",
        "genre" => *b"IGNR",
        "comment" => *b"ICMT",
        "copyright" => *b"ICOP",
        _ => return None,
    };
    Some(id)
}

fn wav_tag(id: &[u8; 4]) -> Option<&'static str> {
    Some(match id {
        b"INAM" => "title",
        b"IART" => "artist",
        b"IPRD" => "album",
        b"ICRD" => "date",
        b"IGNR" => "genre",
        b"ICMT" => "comment",
        b"ICOP" => "copyright",
        _ => return None,
    })
}

struct WaveChunk {
    id: [u8; 4],
    start: u64,
    payload: u64,
    size: u64,
    span: u64,
    is_info: bool,
}

fn scan_wave_chunks_file(file: &mut File, file_len: u64) -> R<Vec<WaveChunk>> {
    if file_len < 12 {
        return Err("The RIFF file is truncated".into());
    }
    let mut out = Vec::new();
    let mut pos = 12u64;
    while pos + 8 <= file_len {
        let header = read_at_exact::<8>(file, pos)?;
        let id = [header[0], header[1], header[2], header[3]];
        let size = u32::from_le_bytes([header[4], header[5], header[6], header[7]]) as u64;
        let pad = size % 2;
        let span = 8u64
            .checked_add(size)
            .and_then(|v| v.checked_add(pad))
            .ok_or_else(|| "The RIFF chunk size overflows".to_owned())?;
        if pos + span > file_len {
            return Err(format!(
                "The {} chunk does not fit the RIFF file",
                String::from_utf8_lossy(&id)
            ));
        }
        let is_info = if id == *b"LIST" && size >= 4 {
            let list_type = read_at_exact::<4>(file, pos + 8)?;
            list_type == *b"INFO"
        } else {
            false
        };
        out.push(WaveChunk {
            id,
            start: pos,
            payload: pos + 8,
            size,
            span,
            is_info,
        });
        pos += span;
    }
    if pos != file_len {
        return Err("The RIFF file has trailing bytes after its last chunk".into());
    }
    Ok(out)
}

struct InfoSub {
    id: [u8; 4],
    payload: usize,
    size: usize,
}

fn parse_info_subs(bytes: &[u8], lo: usize, hi: usize) -> R<Vec<InfoSub>> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos + 8 <= hi {
        let id = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let pad = size % 2;
        if pos + 8 + size + pad > hi {
            return Err("The INFO list does not fit its chunks".into());
        }
        out.push(InfoSub {
            id,
            payload: pos + 8,
            size,
        });
        pos += 8 + size + pad;
    }
    if pos != hi {
        return Err("The INFO list has trailing bytes".into());
    }
    Ok(out)
}

fn decode_info_value(data: &[u8]) -> String {
    let end = data
        .iter()
        .rposition(|byte| *byte != 0)
        .map_or(0, |last| last + 1);
    let trimmed = &data[..end];
    match String::from_utf8(trimmed.to_vec()) {
        Ok(text) => text,
        Err(_) => trimmed.iter().map(|byte| char::from(*byte)).collect(),
    }
}

fn encode_info_value(value: &str) -> Vec<u8> {
    let mut out = value.as_bytes().to_vec();
    out.push(0);
    if out.len() % 2 != 0 {
        out.push(0);
    }
    out
}

fn info_chunk(subs: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"LIST");
    // A RIFF sub-chunk of an odd size is followed by a pad byte, and the pad
    // byte counts towards the size of the list that holds it.
    let inner: usize = 4 + subs
        .iter()
        .map(|(_, payload)| 8 + payload.len() + payload.len() % 2)
        .sum::<usize>();
    out.extend_from_slice(&(inner as u32).to_le_bytes());
    out.extend_from_slice(b"INFO");
    for (id, payload) in subs {
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
        if payload.len() % 2 != 0 {
            out.push(0);
        }
    }
    out
}

fn read_wav_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let chunks = scan_wave_chunks_file(file, file_len)?;
    let mut tags = TagMap::new();
    for chunk in &chunks {
        if chunk.is_info {
            let info_body = budget.read_exact_at(
                file,
                chunk.payload + 4,
                chunk.size - 4,
                "WAV INFO list",
            )?;
            let subs = parse_info_subs(&info_body, 0, info_body.len())?;
            for sub in subs {
                if let Some(tag) = wav_tag(&sub.id) {
                    if !tags.contains_key(tag) {
                        tags.insert(
                            tag.to_owned(),
                            decode_info_value(&info_body[sub.payload..sub.payload + sub.size]),
                        );
                    }
                }
            }
        }
    }
    Ok(tags)
}

fn write_wav_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
) -> R<u64> {
    let chunks = scan_wave_chunks_file(src, file_len)?;
    let info_index = chunks.iter().position(|chunk| chunk.is_info);
    let mut subs: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let mut emitted: Vec<&str> = Vec::new();
    if let Some(index) = info_index {
        let chunk = &chunks[index];
        let info_body =
            budget.read_exact_at(src, chunk.payload + 4, chunk.size - 4, "WAV INFO list")?;
        let parsed = parse_info_subs(&info_body, 0, info_body.len())?;
        for sub in parsed {
            match wav_tag(&sub.id) {
                Some(tag) => match changes.get(tag) {
                    Some(TagChange::Set(value)) => {
                        subs.push((sub.id, encode_info_value(value)));
                        emitted.push(tag);
                    }
                    Some(TagChange::Remove) => {}
                    None => subs.push((
                        sub.id,
                        info_body[sub.payload..sub.payload + sub.size].to_vec(),
                    )),
                },
                None => subs.push((
                    sub.id,
                    info_body[sub.payload..sub.payload + sub.size].to_vec(),
                )),
            }
        }
    }
    for tag in TAGS {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.contains(&tag) {
                if let Some(id) = wav_atom(tag) {
                    subs.push((id, encode_info_value(value)));
                }
            }
        }
    }
    let new_info = if subs.is_empty() && info_index.is_none() {
        None
    } else {
        Some(info_chunk(&subs))
    };
    let insert_after = if info_index.is_none() && new_info.is_some() {
        chunks
            .iter()
            .position(|chunk| chunk.id == *b"fmt ")
            .map_or(0, |index| index + 1)
    } else {
        usize::MAX
    };
    let mut body_len = 4u64; // "WAVE"
    if info_index.is_none() && insert_after == 0 {
        if let Some(info) = &new_info {
            body_len = body_len
                .checked_add(info.len() as u64)
                .ok_or_else(|| "WAV RIFF body size overflow".to_owned())?;
        }
    }
    for (index, chunk) in chunks.iter().enumerate() {
        if Some(index) == info_index {
            if let Some(info) = &new_info {
                body_len = body_len
                    .checked_add(info.len() as u64)
                    .ok_or_else(|| "WAV RIFF body size overflow".to_owned())?;
            }
        } else {
            body_len = body_len
                .checked_add(chunk.span)
                .ok_or_else(|| "WAV RIFF body size overflow".to_owned())?;
            if info_index.is_none() && insert_after != usize::MAX && index + 1 == insert_after {
                if let Some(info) = &new_info {
                    body_len = body_len
                        .checked_add(info.len() as u64)
                        .ok_or_else(|| "WAV RIFF body size overflow".to_owned())?;
                }
            }
        }
    }
    let riff_size = u32::try_from(body_len)
        .map_err(|_| "The rewritten WAV exceeds the 4 GiB RIFF container limit".to_owned())?;
    let mut header = [0u8; 12];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    dst.write_all(&header)
        .map_err(|e| format!("Failed to write WAV header: {e}"))?;
    if info_index.is_none() && insert_after == 0 {
        if let Some(info) = &new_info {
            dst.write_all(info)
                .map_err(|e| format!("Failed to write WAV INFO list: {e}"))?;
        }
    }
    for (index, chunk) in chunks.iter().enumerate() {
        if Some(index) == info_index {
            if let Some(info) = &new_info {
                dst.write_all(info)
                    .map_err(|e| format!("Failed to write WAV INFO list: {e}"))?;
            }
        } else {
            budget.copy_range(src, dst, chunk.start, chunk.span)?;
            if info_index.is_none() && insert_after != usize::MAX && index + 1 == insert_after {
                if let Some(info) = &new_info {
                    dst.write_all(info)
                        .map_err(|e| format!("Failed to write WAV INFO list: {e}"))?;
                }
            }
        }
    }
    Ok(8 + body_len)
}

fn strip_wav_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    budget: &IoBudget,
) -> R<u64> {
    let chunks = scan_wave_chunks_file(src, file_len)?;
    if !chunks.iter().any(|chunk| chunk.is_info) {
        return budget.copy_range(src, dst, 0, file_len);
    }
    let mut body_len = 4u64;
    for chunk in &chunks {
        if !chunk.is_info {
            body_len = body_len
                .checked_add(chunk.span)
                .ok_or_else(|| "WAV RIFF body size overflow".to_owned())?;
        }
    }
    let riff_size = u32::try_from(body_len)
        .map_err(|_| "The stripped WAV exceeds the 4 GiB RIFF container limit".to_owned())?;
    let mut header = [0u8; 12];
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&riff_size.to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    dst.write_all(&header)
        .map_err(|e| format!("Failed to write WAV header: {e}"))?;
    for chunk in &chunks {
        if !chunk.is_info {
            budget.copy_range(src, dst, chunk.start, chunk.span)?;
        }
    }
    Ok(8 + body_len)
}

// ---------------------------------------------------------------------------
// FLAC (VORBIS_COMMENT)
// ---------------------------------------------------------------------------

fn flac_atom(tag: &str) -> &'static str {
    match tag {
        "title" => "TITLE",
        "artist" => "ARTIST",
        "album" => "ALBUM",
        "date" => "DATE",
        "genre" => "GENRE",
        "comment" => "COMMENT",
        "track" => "TRACKNUMBER",
        "language" => "LANGUAGE",
        "copyright" => "COPYRIGHT",
        _ => "",
    }
}

/// The canonical tag a FLAC VORBIS_COMMENT atom carries, or None for keys this
/// editor does not map.
fn flac_canonical(atom: &str) -> Option<&'static str> {
    let upper = atom.to_ascii_uppercase();
    if upper == "DESCRIPTION" {
        return Some("comment");
    }
    TAGS.iter()
        .find(|tag| {
            let mapped = flac_atom(tag);
            !mapped.is_empty() && mapped == upper
        })
        .copied()
}

struct FlacBlock {
    ty: u8,
    last: bool,
    header: u64,
    payload: u64,
    size: u64,
}

fn scan_flac_blocks_file(file: &mut File, file_len: u64) -> R<(Vec<FlacBlock>, u64)> {
    if file_len < 8 {
        return Err("The file does not start with the fLaC marker".into());
    }
    let magic = read_at_exact::<4>(file, 0)?;
    if &magic != b"fLaC" {
        return Err("The file does not start with the fLaC marker".into());
    }
    let mut out = Vec::new();
    let mut pos = 4u64;
    loop {
        if pos + 4 > file_len {
            return Err("The FLAC metadata is truncated".into());
        }
        let hdr = read_at_exact::<4>(file, pos)?;
        let first = hdr[0];
        let last = first & 0x80 != 0;
        let ty = first & 0x7F;
        let size = ((hdr[1] as u64) << 16) | ((hdr[2] as u64) << 8) | hdr[3] as u64;
        if pos + 4 + size > file_len {
            return Err("The FLAC metadata does not fit the file".into());
        }
        out.push(FlacBlock {
            ty,
            last,
            header: pos,
            payload: pos + 4,
            size,
        });
        pos += 4 + size;
        if last {
            break;
        }
    }
    Ok((out, pos))
}

fn parse_vc(payload: &[u8]) -> R<(Vec<u8>, Vec<(String, String)>)> {
    if payload.len() < 8 {
        return Err("The VORBIS_COMMENT block is truncated".into());
    }
    let vlen = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    if 4 + vlen + 4 > payload.len() {
        return Err("The VORBIS_COMMENT vendor string does not fit".into());
    }
    let vendor = payload[4..4 + vlen].to_vec();
    let mut pos = 4 + vlen;
    let count = u32::from_le_bytes([
        payload[pos],
        payload[pos + 1],
        payload[pos + 2],
        payload[pos + 3],
    ]) as usize;
    pos += 4;
    let mut entries = Vec::new();
    for _ in 0..count {
        if pos + 4 > payload.len() {
            return Err("The VORBIS_COMMENT comment count does not fit".into());
        }
        let len = u32::from_le_bytes([
            payload[pos],
            payload[pos + 1],
            payload[pos + 2],
            payload[pos + 3],
        ]) as usize;
        pos += 4;
        if pos + len > payload.len() {
            return Err("A VORBIS_COMMENT entry does not fit".into());
        }
        let text = &payload[pos..pos + len];
        pos += len;
        if let Some(eq) = text.iter().position(|byte| *byte == b'=') {
            entries.push((
                String::from_utf8_lossy(&text[..eq]).into_owned(),
                String::from_utf8_lossy(&text[eq + 1..]).into_owned(),
            ));
        }
    }
    Ok((vendor, entries))
}

/// Provenance/tool fingerprints that must never survive in a written FLAC
/// VORBIS_COMMENT vendor string (firm No-Digital-Trail rule; aligned with
/// `media_pipeline::metadata::FORBIDDEN_STRINGS`).
const FORBIDDEN_VENDOR_MARKERS: &[&[u8]] = &[
    b"lavf",
    b"lavc",
    b"x264",
    b"x265",
    b"media foundation",
    b"ffmpeg",
    b"libav",
    b"handbrake",
    b"makemkv",
    b"mkvmerge",
    b"mp4box",
    b"gpac",
    b"matroska",
    b"disclib-stats-01",
    b"disc library",
    b"disclibrary",
    b"disc-library",
    b"disclib",
];

/// Scrub forbidden provenance fingerprints from a VORBIS_COMMENT vendor string
/// (firm No-Digital-Trail rule). Newly created blocks carry an empty vendor
/// string, which is valid per RFC 9639 §8.6.
fn sanitize_flac_vendor(vendor: Vec<u8>) -> Vec<u8> {
    if vendor.is_empty() {
        return vendor;
    }
    let lower: Vec<u8> = vendor.iter().map(u8::to_ascii_lowercase).collect();
    for needle in FORBIDDEN_VENDOR_MARKERS {
        if lower.windows(needle.len()).any(|w| w == *needle) {
            return Vec::new();
        }
    }
    vendor
}

fn build_vc(vendor: &[u8], entries: &[(String, String)]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(&(vendor.len() as u32).to_le_bytes());
    out.extend_from_slice(vendor);
    out.extend_from_slice(&(entries.len() as u32).to_le_bytes());
    for (key, value) in entries {
        let text = format!("{key}={value}");
        out.extend_from_slice(&(text.len() as u32).to_le_bytes());
        out.extend_from_slice(text.as_bytes());
    }
    out
}

fn with_last_flag(payload: &[u8], last: bool) -> R<Vec<u8>> {
    if payload.len() > 0x00FF_FFFF {
        return Err("The FLAC VORBIS_COMMENT block exceeds the 16 MiB FLAC block limit".into());
    }
    let mut out = Vec::with_capacity(4 + payload.len());
    out.push(4u8 | if last { 0x80 } else { 0 });
    out.push((payload.len() >> 16) as u8);
    out.push((payload.len() >> 8) as u8);
    out.push(payload.len() as u8);
    out.extend_from_slice(payload);
    Ok(out)
}

fn read_flac_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let (blocks, _) = scan_flac_blocks_file(file, file_len)?;
    let Some(block) = blocks.iter().find(|block| block.ty == 4) else {
        return Ok(TagMap::new());
    };
    let payload = budget.read_exact_at(file, block.payload, block.size, "FLAC VORBIS_COMMENT")?;
    let (_, entries) = parse_vc(&payload)?;
    let mut tags = TagMap::new();
    for (key, value) in entries {
        if let Some(canonical) = flac_canonical(&key) {
            if !tags.contains_key(canonical) && !value.is_empty() {
                tags.insert(canonical.to_owned(), value);
            }
        }
    }
    Ok(tags)
}

fn write_flac_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
) -> R<u64> {
    let (blocks, audio) = scan_flac_blocks_file(src, file_len)?;
    if !blocks.iter().any(|block| block.ty == 0) {
        return Err("The FLAC file carries no STREAMINFO block".into());
    }
    let vc_block = blocks.iter().find(|block| block.ty == 4);
    let (vendor, entries) = match vc_block {
        Some(block) => {
            let payload =
                budget.read_exact_at(src, block.payload, block.size, "FLAC VORBIS_COMMENT")?;
            let (raw_vendor, entries) = parse_vc(&payload)?;
            (sanitize_flac_vendor(raw_vendor), entries)
        }
        None => (Vec::new(), Vec::new()),
    };
    let mut merged: Vec<(String, String)> = Vec::new();
    let mut emitted: Vec<String> = Vec::new();
    for (key, value) in &entries {
        if let Some(canonical) = flac_canonical(key) {
            match changes.get(canonical) {
                Some(TagChange::Set(value)) => {
                    let stored = if canonical == "language" {
                        normalize_language(value)?
                    } else {
                        value.clone()
                    };
                    merged.push((flac_atom(canonical).to_owned(), stored));
                    emitted.push(canonical.to_owned());
                }
                Some(TagChange::Remove) => {}
                None => merged.push((key.clone(), value.clone())),
            }
        } else {
            merged.push((key.clone(), value.clone()));
        }
    }
    for tag in TAGS {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.iter().any(|item| item.as_str() == tag) {
                let stored = if tag == "language" {
                    normalize_language(value)?
                } else {
                    value.clone()
                };
                merged.push((flac_atom(tag).to_owned(), stored));
            }
        }
    }
    let vc_payload = build_vc(&vendor, &merged);
    let need_insert = vc_block.is_none() && !merged.is_empty();
    let mut inserted = false;
    let mut written = 4u64;
    dst.write_all(b"fLaC")
        .map_err(|e| format!("Failed to write FLAC marker: {e}"))?;
    for block in &blocks {
        if block.ty == 4 {
            let encoded = with_last_flag(&vc_payload, block.last)?;
            dst.write_all(&encoded)
                .map_err(|e| format!("Failed to write FLAC VORBIS_COMMENT: {e}"))?;
            written += encoded.len() as u64;
            inserted = true;
            continue;
        }
        if need_insert && !inserted && block.ty == 0 {
            let mut hdr = read_at_exact::<4>(src, block.header)?;
            if block.last {
                hdr[0] &= 0x7F;
            }
            dst.write_all(&hdr)
                .map_err(|e| format!("Failed to write FLAC block header: {e}"))?;
            written += 4;
            written += budget.copy_range(src, dst, block.payload, block.size)?;
            let encoded = with_last_flag(&vc_payload, block.last)?;
            dst.write_all(&encoded)
                .map_err(|e| format!("Failed to write FLAC VORBIS_COMMENT: {e}"))?;
            written += encoded.len() as u64;
            inserted = true;
        } else {
            written += budget.copy_range(src, dst, block.header, 4 + block.size)?;
        }
    }
    written += budget.copy_range(src, dst, audio, file_len - audio)?;
    Ok(written)
}

fn strip_flac_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    budget: &IoBudget,
) -> R<u64> {
    let (blocks, audio) = scan_flac_blocks_file(src, file_len)?;
    let Some(vc) = blocks.iter().find(|block| block.ty == 4) else {
        return budget.copy_range(src, dst, 0, file_len);
    };
    let vc_was_last = vc.last;
    let kept: Vec<&FlacBlock> = blocks.iter().filter(|block| block.ty != 4).collect();
    let mut written = 4u64;
    dst.write_all(b"fLaC")
        .map_err(|e| format!("Failed to write FLAC marker: {e}"))?;
    for (idx, block) in kept.iter().enumerate() {
        let is_new_last = vc_was_last && idx + 1 == kept.len();
        if is_new_last {
            let mut hdr = read_at_exact::<4>(src, block.header)?;
            hdr[0] |= 0x80;
            dst.write_all(&hdr)
                .map_err(|e| format!("Failed to write FLAC block header: {e}"))?;
            written += 4;
            written += budget.copy_range(src, dst, block.payload, block.size)?;
        } else {
            written += budget.copy_range(src, dst, block.header, 4 + block.size)?;
        }
    }
    written += budget.copy_range(src, dst, audio, file_len - audio)?;
    Ok(written)
}

// ---------------------------------------------------------------------------
// MP3 (ID3v2.2 / v2.3 / v2.4, APEv2/Lyrics3 trailers, ID3v1 / ID3v1.1)
// ---------------------------------------------------------------------------

const ID3_ORDER: [&str; 9] = [
    "title",
    "artist",
    "album",
    "date",
    "genre",
    "track",
    "language",
    "copyright",
    "comment",
];

/// Standard 192-entry ID3v1 / Winamp genre table (indices 0..=191; 255 = unset).
const ID3V1_GENRES: [&str; 192] = [
    "Blues", "Classic Rock", "Country", "Dance", "Disco", "Funk", "Grunge", "Hip-Hop",
    "Jazz", "Metal", "New Age", "Oldies", "Other", "Pop", "R&B", "Rap",
    "Reggae", "Rock", "Techno", "Industrial", "Alternative", "Ska", "Death Metal", "Pranks",
    "Soundtrack", "Euro-Techno", "Ambient", "Trip-Hop", "Vocal", "Jazz+Funk", "Fusion", "Trance",
    "Classical", "Instrumental", "Acid", "House", "Game", "Sound Clip", "Gospel", "Noise",
    "AlternRock", "Bass", "Soul", "Punk", "Space", "Meditative", "Instrumental Pop", "Instrumental Rock",
    "Ethnic", "Gothic", "Darkwave", "Techno-Industrial", "Electronic", "Pop-Folk", "Eurodance", "Dream",
    "Southern Rock", "Comedy", "Cult", "Gangsta", "Top 40", "Christian Rap", "Pop/Funk", "Jungle",
    "Native American", "Cabaret", "New Wave", "Psychedelic", "Rave", "Showtunes", "Trailer", "Lo-Fi",
    "Tribal", "Acid Punk", "Acid Jazz", "Polka", "Retro", "Musical", "Rock & Roll", "Hard Rock",
    "Folk", "Folk-Rock", "National Folk", "Swing", "Fast Fusion", "Bebob", "Latin", "Revival",
    "Celtic", "Bluegrass", "Avantgarde", "Gothic Rock", "Progressive Rock", "Psychedelic Rock", "Symphonic Rock", "Slow Rock",
    "Big Band", "Chorus", "Easy Listening", "Acoustic", "Humour", "Speech", "Chanson", "Opera",
    "Chamber Music", "Sonata", "Symphony", "Booty Bass", "Primus", "Porn Groove", "Satire", "Slow Jam",
    "Club", "Tango", "Samba", "Folklore", "Ballad", "Power Ballad", "Rhythmic Soul", "Freestyle",
    "Duet", "Punk Rock", "Drum Solo", "A capella", "Euro-House", "Dance Hall", "Goa", "Drum & Bass",
    "Club-House", "Hardcore", "Terror", "Indie", "BritPop", "Negerpunk", "Polsk Punk", "Beat",
    "Christian Gangsta Rap", "Heavy Metal", "Black Metal", "Crossover", "Contemporary Christian", "Christian Rock", "Merengue", "Salsa",
    "Thrash Metal", "Anime", "Jpop", "Synthpop", "Abstract", "Art Rock", "Baroque", "Bhangra",
    "Big Beat", "Breakbeat", "Chillout", "Downtempo", "Dub", "EBM", "Eclectic", "Electro",
    "Electroclash", "Emo", "Experimental", "Garage", "Global", "IDM", "Illbient", "Industro-Goth",
    "Jam Band", "Krautrock", "Leftfield", "Lounge", "Math Rock", "New Romantic", "Nu-Breakz", "Post-Punk",
    "Post-Rock", "Psytrance", "Shoegaze", "Space Rock", "Trop Rock", "World Music", "Neoclassical", "Audiobook",
    "Audio Theatre", "Neue Deutsche Welle", "Podcast", "Indie Rock", "G-Funk", "Dubstep", "Garage Rock", "Psybient",
];

fn id3_atom(tag: &str) -> &'static str {
    match tag {
        "title" => "TIT2",
        "artist" => "TPE1",
        "album" => "TALB",
        "date" => "TDRC",
        "genre" => "TCON",
        "track" => "TRCK",
        "language" => "TLAN",
        "copyright" => "TCOP",
        "comment" => "COMM",
        _ => "",
    }
}

fn id3_tag(id: &str, version: u8) -> Option<&'static str> {
    if version == 2 {
        return Some(match id {
            "TT2" => "title",
            "TP1" => "artist",
            "TAL" => "album",
            "TYE" => "date",
            "TCO" | "CON" => "genre",
            "TRK" => "track",
            "TLA" => "language",
            "TCR" => "copyright",
            "COM" => "comment",
            _ => return None,
        });
    }
    Some(match id {
        "TIT2" | "TT2" => "title",
        "TPE1" | "TP1" => "artist",
        "TALB" | "TAL" => "album",
        "TDRC" | "TYER" | "TYE" => "date",
        "TCON" | "TCO" => "genre",
        "TRCK" | "TRK" => "track",
        "TLAN" | "TLA" => "language",
        "TCOP" | "TCR" => "copyright",
        "COMM" | "COM" => "comment",
        _ => return None,
    })
}

fn id3_v22_atom(tag: &str) -> &'static str {
    match tag {
        "title" => "TT2",
        "artist" => "TP1",
        "album" => "TAL",
        "date" => "TYE",
        "genre" => "TCO",
        "track" => "TRK",
        "language" => "TLA",
        "copyright" => "TCR",
        "comment" => "COM",
        _ => "",
    }
}

fn v22_to_v24(id: &str) -> Option<&'static str> {
    Some(match id {
        "TT2" => "TIT2",
        "TP1" => "TPE1",
        "TAL" => "TALB",
        "TYE" => "TDRC",
        "TCO" | "CON" => "TCON",
        "TRK" => "TRCK",
        "TLA" => "TLAN",
        "TCR" => "TCOP",
        "COM" => "COMM",
        "TXX" => "TXXX",
        "TT1" => "TIT1",
        "TT3" => "TIT3",
        "TP2" => "TPE2",
        "TP3" => "TPE3",
        "TP4" => "TPE4",
        "TCM" => "TCOM",
        "TXT" => "TEXT",
        "TPA" => "TPOS",
        "TBP" => "TBPM",
        "TPB" => "TPUB",
        "TEN" => "TENC",
        "TSS" => "TSSE",
        "TKE" => "TKEY",
        "TLE" => "TLEN",
        "TMT" => "TMED",
        "TDY" => "TDLY",
        "TFT" => "TFLT",
        "TRC" => "TSRC",
        "TOA" => "TOPE",
        "TOF" => "TOFN",
        "TOL" => "TOLY",
        "TOR" => "TDOR",
        "TOT" => "TOAL",
        "IPL" => "TIPL",
        "TDA" => "TDAT",
        "TIM" => "TIME",
        "TRD" => "TRDA",
        "TSI" => "TSIZ",
        "ULT" => "USLT",
        "SLT" => "SYLT",
        "GEO" => "GEOB",
        "UFI" => "UFID",
        "MCI" => "MCDI",
        "MLL" => "MLLT",
        "ETC" => "ETCO",
        "STC" => "SYTC",
        "CNT" => "PCNT",
        "POP" => "POPM",
        "BUF" => "RBUF",
        "CRA" => "AENC",
        "REV" => "RVRB",
        "WAF" => "WOAF",
        "WAR" => "WOAR",
        "WAS" => "WOAS",
        "WCM" => "WCOM",
        "WCP" => "WCOP",
        "WPB" => "WPUB",
        "WXX" => "WXXX",
        "TCP" => "TCMP",
        "TST" => "TSOT",
        "TSP" => "TSOP",
        "TSA" => "TSOA",
        "TS2" => "TSO2",
        "TSC" => "TSOC",
        "PCS" => "PCST",
        "TDS" => "TDES",
        "TID" => "TGID",
        "WFD" => "WFED",
        "TKD" => "TKWD",
        "MVN" => "MVNM",
        "MVI" => "MVIN",
        "GP1" => "GRP1",
        _ => return None,
    })
}

/// Convert an ID3v2.2 `PIC` payload (`[enc][3B fmt][pic_type][desc+term][data]`)
/// into an ID3v2.4 `APIC` payload (`[enc][mime\0][pic_type][desc+term][data]`).
fn convert_v22_pic_to_apic(payload: &[u8]) -> Option<Vec<u8>> {
    if payload.len() < 5 {
        return None;
    }
    let enc = payload[0];
    let fmt_str = std::str::from_utf8(&payload[1..4]).ok()?;
    let trimmed = fmt_str.trim_matches(|ch: char| ch == '\0' || ch.is_ascii_whitespace());
    let mime = match trimmed.to_ascii_uppercase().as_str() {
        "JPG" | "JPE" | "JPEG" => "image/jpeg".to_owned(),
        "PNG" => "image/png".to_owned(),
        "GIF" => "image/gif".to_owned(),
        "BMP" => "image/bmp".to_owned(),
        "TIF" | "TIFF" => "image/tiff".to_owned(),
        "-->" => "-->".to_owned(),
        "" => String::new(),
        other if other.bytes().all(|b| b.is_ascii_graphic()) => {
            format!("image/{}", other.to_ascii_lowercase())
        }
        _ => return None,
    };
    let mut apic = Vec::with_capacity(1 + mime.len() + 1 + (payload.len() - 4));
    apic.push(enc);
    apic.extend_from_slice(mime.as_bytes());
    apic.push(0);
    apic.extend_from_slice(&payload[4..]);
    Some(apic)
}

fn convert_v22_frame_to_v24(frame: &Id3Frame) -> Option<(String, Vec<u8>)> {
    if frame.id == "PIC" {
        let payload = convert_v22_pic_to_apic(&frame.payload)?;
        return Some(("APIC".to_owned(), payload));
    }
    v22_to_v24(&frame.id).map(|id| (id.to_owned(), frame.payload.clone()))
}

fn synchsafe_size(bytes: &[u8]) -> usize {
    ((bytes[0] as usize & 0x7F) << 21)
        | ((bytes[1] as usize & 0x7F) << 14)
        | ((bytes[2] as usize & 0x7F) << 7)
        | (bytes[3] as usize & 0x7F)
}

fn write_synchsafe(mut len: usize) -> [u8; 4] {
    let mut out = [0u8; 4];
    out[3] = (len & 0x7F) as u8;
    len >>= 7;
    out[2] = (len & 0x7F) as u8;
    len >>= 7;
    out[1] = (len & 0x7F) as u8;
    len >>= 7;
    out[0] = (len & 0x7F) as u8;
    out
}

fn deunsync(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(data.len());
    let mut index = 0;
    while index < data.len() {
        out.push(data[index]);
        if data[index] == 0xFF && index + 1 < data.len() && data[index + 1] == 0x00 {
            index += 2;
        } else {
            index += 1;
        }
    }
    out
}

struct Id3Frame {
    id: String,
    flags: [u8; 2],
    payload: Vec<u8>,
}

struct Mp3Image {
    version: u8,
    tag_end: u64,
    audio_end: u64,
    trailer_end: u64,
    frames: Vec<Id3Frame>,
    id3v1: Option<[u8; 128]>,
}

/// The bit rates an MPEG audio frame header may name, in kilobits per second.
fn mpeg_bitrates(version: u8, layer: u8) -> [u32; 16] {
    match (version, layer) {
        (3, 3) => [
            0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448, 0,
        ],
        (3, 2) => [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384, 0,
        ],
        (3, _) => [
            0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 0,
        ],
        (_, 3) => [
            0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256, 0,
        ],
        _ => [
            0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160, 0,
        ],
    }
}

/// The sample rates an MPEG audio frame header may name, in hertz.
fn mpeg_sample_rates(version: u8) -> [u32; 3] {
    match version {
        3 => [44100, 48000, 32000],
        2 => [22050, 24000, 16000],
        _ => [11025, 12000, 8000],
    }
}

struct MpegFrame {
    version: u8,
    layer: u8,
    sample_rate: u32,
    length: usize,
}

fn mpeg_frame_header_bytes(header: &[u8; 4]) -> R<MpegFrame> {
    if header[0] != 0xFF || header[1] & 0xE0 != 0xE0 {
        return Err("the frame header carries no frame sync".into());
    }
    let version = (header[1] >> 3) & 0x03;
    if version == 1 {
        return Err("the frame header names a reserved version".into());
    }
    let layer = (header[1] >> 1) & 0x03;
    if layer == 0 {
        return Err("the frame header names a reserved layer".into());
    }
    let bitrate_index = (header[2] >> 4) & 0x0F;
    if bitrate_index == 0 || bitrate_index == 15 {
        return Err("the frame header names a free or invalid bit rate".into());
    }
    let rate_index = (header[2] >> 2) & 0x03;
    if rate_index == 3 {
        return Err("the frame header names a reserved sample rate".into());
    }
    let bitrate = mpeg_bitrates(version, layer)[bitrate_index as usize];
    let sample_rate = mpeg_sample_rates(version)[rate_index as usize];
    let padding = u32::from((header[2] >> 1) & 0x01);
    // Layer I uses 4-byte slots (`(12 * bitrate / sample_rate + padding) * 4`),
    // while Layers II and III use 1-byte slots.
    let length = match layer {
        3 => (12 * bitrate * 1000 / sample_rate + padding) * 4,
        2 => 144 * bitrate * 1000 / sample_rate + padding,
        _ => {
            if version == 3 {
                144 * bitrate * 1000 / sample_rate + padding
            } else {
                72 * bitrate * 1000 / sample_rate + padding
            }
        }
    };
    Ok(MpegFrame {
        version,
        layer,
        sample_rate,
        length: length as usize,
    })
}

/// Detect standard APEv1/APEv2 and Lyrics3v1/Lyrics3v2 trailers immediately
/// preceding `end` (which sits right before ID3v1 or EOF), returning the offset
/// where the MPEG audio stream ends.
fn find_mp3_audio_end(file: &mut File, tag_end: u64, end: u64) -> R<u64> {
    let mut cur = end;
    for _ in 0..4 {
        // APEv1 / APEv2 footer (32 bytes ending at `cur`).
        if cur >= tag_end + 32 {
            let footer = read_at_exact::<32>(file, cur - 32)?;
            if &footer[0..8] == b"APETAGEX" {
                let version = u32::from_le_bytes([footer[8], footer[9], footer[10], footer[11]]);
                let tag_size =
                    u32::from_le_bytes([footer[12], footer[13], footer[14], footer[15]]) as u64;
                let flags = u32::from_le_bytes([footer[20], footer[21], footer[22], footer[23]]);
                let has_header = (flags & 0x8000_0000) != 0;
                let total = tag_size.saturating_add(if has_header { 32 } else { 0 });
                if (version == 1000 || version == 2000)
                    && tag_size >= 32
                    && cur >= tag_end + total
                {
                    let start = cur - total;
                    let valid_header = if has_header {
                        read_at_exact::<8>(file, start).is_ok_and(|hdr| &hdr == b"APETAGEX")
                    } else {
                        true
                    };
                    if valid_header {
                        cur = start;
                        continue;
                    }
                }
            }
        }
        // Lyrics3v2 (`LYRICSBEGIN ... <6-digit size> LYRICS200`).
        if cur >= tag_end + 15 {
            let tail = read_at_exact::<15>(file, cur - 15)?;
            if &tail[6..15] == b"LYRICS200" {
                if let Ok(size_str) = std::str::from_utf8(&tail[0..6]) {
                    if let Ok(body_size) = size_str.parse::<u64>() {
                        let total = body_size.saturating_add(15);
                        if body_size >= 11 && cur >= tag_end + total {
                            let start = cur - total;
                            if read_at_exact::<11>(file, start)
                                .is_ok_and(|hdr| &hdr == b"LYRICSBEGIN")
                            {
                                cur = start;
                                continue;
                            }
                        }
                    }
                }
            }
        }
        // Lyrics3v1 (`LYRICSBEGIN ... LYRICSEND`, max 5100 bytes).
        if cur >= tag_end + 20 {
            let tail = read_at_exact::<9>(file, cur - 9)?;
            if &tail == b"LYRICSEND" {
                let window_len = (cur - tag_end).min(5120) as usize;
                let window_start = cur - window_len as u64;
                let mut window = vec![0u8; window_len];
                file.seek(SeekFrom::Start(window_start))
                    .map_err(|e| format!("Failed to seek Lyrics3 trailer: {e}"))?;
                file.read_exact(&mut window)
                    .map_err(|e| format!("Failed to read Lyrics3 trailer: {e}"))?;
                if let Some(rel) = window.windows(11).rposition(|w| w == b"LYRICSBEGIN") {
                    cur = window_start + rel as u64;
                    continue;
                }
            }
        }
        break;
    }
    Ok(cur)
}

/// Confirm that the audio behind an ID3 tag is a run of valid MPEG frames
/// using bounded streaming I/O (never buffering the entire MP3 in RAM).
fn validate_mpeg_audio_file(
    file: &mut File,
    file_len: u64,
    file_name: &str,
    budget: &IoBudget,
) -> R<()> {
    let image = parse_mp3_file(file, file_len, budget)
        .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
    let mut pos = image.tag_end;
    let audio_end = image.audio_end;
    if pos >= audio_end {
        return Err(format!(
            "The {file_name} file carries no MPEG audio behind its tag"
        ));
    }
    let window_cap = budget.chunk_bytes.clamp(MIN_STREAM_CHUNK_BYTES, 64 * 1024);
    let mut buf = Vec::new();
    buf.try_reserve_exact(window_cap)
        .map_err(|_| format!("Failed to allocate {window_cap} bytes for MPEG validation"))?;
    buf.resize(window_cap, 0);
    let mut buf_start = 0u64;
    let mut buf_len = 0usize;

    let mut read_header_at = |offset: u64| -> R<[u8; 4]> {
        if offset + 4 > audio_end {
            return Err("the frame header is truncated".into());
        }
        if offset < buf_start || offset + 4 > buf_start + buf_len as u64 {
            let want = ((audio_end - offset).min(buf.len() as u64)) as usize;
            file.seek(SeekFrom::Start(offset))
                .map_err(|e| format!("failed to seek MPEG frame: {e}"))?;
            file.read_exact(&mut buf[..want])
                .map_err(|e| format!("failed to read MPEG frame: {e}"))?;
            buf_start = offset;
            buf_len = want;
        }
        let rel = (offset - buf_start) as usize;
        Ok([buf[rel], buf[rel + 1], buf[rel + 2], buf[rel + 3]])
    };

    let first_hdr = read_header_at(pos)
        .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
    let first = mpeg_frame_header_bytes(&first_hdr)
        .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
    while pos < audio_end {
        let hdr = read_header_at(pos)
            .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
        let frame = mpeg_frame_header_bytes(&hdr)
            .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
        if frame.version != first.version
            || frame.layer != first.layer
            || frame.sample_rate != first.sample_rate
        {
            return Err(format!(
                "The {file_name} file carries an MPEG frame that does not follow the first one"
            ));
        }
        if pos + frame.length as u64 > audio_end {
            return Err(format!(
                "The {file_name} file ends inside an MPEG audio frame"
            ));
        }
        pos += frame.length as u64;
    }
    Ok(())
}

fn parse_mp3_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<Mp3Image> {
    let mut frames = Vec::new();
    let mut tag_end = 0u64;
    let prefix = read_prefix(file, file_len, 10)?;
    let version = if prefix.len() >= 3 && &prefix[0..3] == b"ID3" {
        if prefix.len() < 10 {
            return Err("The ID3 header is truncated".into());
        }
        let version = prefix[3];
        if !(2..=4).contains(&version) {
            return Err(format!("Unsupported ID3v2 version {version}"));
        }
        let flags = prefix[5];
        let unsync = flags & 0x80 != 0;
        let footer = version >= 4 && flags & 0x10 != 0;
        let plain = u32::from_be_bytes([prefix[6], prefix[7], prefix[8], prefix[9]]) as u64;
        let sync = synchsafe_size(&prefix[6..10]) as u64;
        let size = if version >= 4 || prefix[6..10].iter().all(|byte| byte & 0x80 == 0) {
            sync
        } else {
            plain
        };
        let region_end = 10u64
            .checked_add(size)
            .and_then(|v| v.checked_add(if footer { 10 } else { 0 }))
            .ok_or_else(|| "The ID3 tag size overflows".to_owned())?;
        if region_end > file_len {
            return Err("The ID3 tag does not fit the file".into());
        }
        let mut region = budget.read_exact_at(file, 10, size, "ID3v2 tag")?;
        if unsync {
            region = deunsync(&region);
        }
        let mut start = 0;
        if flags & 0x40 != 0 && region.len() >= 4 {
            let esize = if version >= 4 {
                synchsafe_size(&region[0..4])
            } else {
                u32::from_be_bytes([region[0], region[1], region[2], region[3]]) as usize
            };
            if 4 + esize <= region.len() {
                start = 4 + esize;
            }
        }
        frames = parse_id3_frames(&region[start..], version)?;
        if start > 0 && frames.is_empty() {
            frames = parse_id3_frames(&region, version)?;
        }
        tag_end = region_end;
        version
    } else {
        0
    };
    let id3v1 = if file_len >= tag_end + 128 {
        let tail = read_at_exact::<128>(file, file_len - 128)?;
        if &tail[0..3] == b"TAG" {
            Some(tail)
        } else {
            None
        }
    } else {
        None
    };
    let trailer_end = if id3v1.is_some() {
        file_len - 128
    } else {
        file_len
    };
    let audio_end = find_mp3_audio_end(file, tag_end, trailer_end)?;
    Ok(Mp3Image {
        version,
        tag_end,
        audio_end,
        trailer_end,
        frames,
        id3v1,
    })
}

fn parse_id3_frames(region: &[u8], version: u8) -> R<Vec<Id3Frame>> {
    let header = if version == 2 { 6 } else { 10 };
    let id_len = if version == 2 { 3 } else { 4 };
    let mut out = Vec::new();
    let mut pos = 0;
    while pos + header <= region.len() {
        let id_bytes = &region[pos..pos + id_len];
        if id_bytes[0] == 0 {
            break;
        }
        if !id_bytes.iter().all(|byte| byte.is_ascii_alphanumeric()) {
            break;
        }
        let size = if version == 2 {
            ((region[pos + 3] as usize) << 16)
                | ((region[pos + 4] as usize) << 8)
                | region[pos + 5] as usize
        } else if version == 4 {
            synchsafe_size(&region[pos + 4..pos + 8])
        } else {
            let plain = u32::from_be_bytes([
                region[pos + 4],
                region[pos + 5],
                region[pos + 6],
                region[pos + 7],
            ]) as usize;
            if pos + header + plain <= region.len() {
                plain
            } else {
                synchsafe_size(&region[pos + 4..pos + 8])
            }
        };
        if pos + header + size > region.len() {
            return Err("An ID3 frame does not fit the tag".into());
        }
        let flags = if version == 2 {
            [0, 0]
        } else {
            [region[pos + 8], region[pos + 9]]
        };
        let payload = region[pos + header..pos + header + size].to_vec();
        out.push(Id3Frame {
            id: String::from_utf8_lossy(id_bytes).into_owned(),
            flags,
            payload,
        });
        pos += header + size;
    }
    Ok(out)
}

fn decode_latin1(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| char::from(*byte)).collect()
}

fn decode_utf16_le(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut index = 0;
    while index + 1 < bytes.len() {
        let unit = u16::from_le_bytes([bytes[index], bytes[index + 1]]);
        if (0xD800..0xDC00).contains(&unit) && index + 3 < bytes.len() {
            let low = u16::from_le_bytes([bytes[index + 2], bytes[index + 3]]);
            if (0xDC00..0xE000).contains(&low) {
                let combined = 0x10000 | ((unit as u32 - 0xD800) << 10) | (low as u32 - 0xDC00);
                if let Some(ch) = char::from_u32(combined) {
                    out.push(ch);
                    index += 4;
                    continue;
                }
            }
        }
        if let Some(ch) = char::from_u32(unit as u32) {
            out.push(ch);
        }
        index += 2;
    }
    out
}

fn decode_utf16_be(bytes: &[u8]) -> String {
    let mut out = String::new();
    let mut index = 0;
    while index + 1 < bytes.len() {
        let unit = u16::from_be_bytes([bytes[index], bytes[index + 1]]);
        if (0xD800..0xDC00).contains(&unit) && index + 3 < bytes.len() {
            let low = u16::from_be_bytes([bytes[index + 2], bytes[index + 3]]);
            if (0xDC00..0xE000).contains(&low) {
                let combined = 0x10000 | ((unit as u32 - 0xD800) << 10) | (low as u32 - 0xDC00);
                if let Some(ch) = char::from_u32(combined) {
                    out.push(ch);
                    index += 4;
                    continue;
                }
            }
        }
        if let Some(ch) = char::from_u32(unit as u32) {
            out.push(ch);
        }
        index += 2;
    }
    out
}

fn decode_utf16(bytes: &[u8]) -> String {
    if bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] == 0xFE {
        decode_utf16_le(&bytes[2..])
    } else if bytes.len() >= 2 && bytes[0] == 0xFE && bytes[1] == 0xFF {
        decode_utf16_be(&bytes[2..])
    } else {
        decode_utf16_le(bytes)
    }
}

fn decode_id3_text(enc: u8, bytes: &[u8], _version: u8) -> String {
    let decoded = match enc {
        0 => decode_latin1(bytes),
        1 => decode_utf16(bytes),
        2 => decode_utf16_be(bytes),
        3 => match String::from_utf8(bytes.to_vec()) {
            Ok(text) => text,
            Err(_) => decode_latin1(bytes),
        },
        _ => decode_latin1(bytes),
    };
    decoded.trim_end_matches('\0').to_owned()
}

fn decode_comm(payload: &[u8], version: u8) -> String {
    // ID3v2.2 COM, v2.3 COMM, and v2.4 COMM all share the same payload layout:
    // [text_encoding: u8][language: 3 bytes][short_desc + terminator][text].
    if payload.len() < 5 {
        return String::new();
    }
    let enc = payload[0];
    let rest = &payload[4..];
    let term_len = if enc == 1 || enc == 2 { 2 } else { 1 };
    let mut desc_end = None;
    let mut index = 0;
    while index + term_len <= rest.len() {
        if rest[index..index + term_len].iter().all(|byte| *byte == 0) {
            desc_end = Some(index + term_len);
            break;
        }
        index += term_len;
    }
    let text = match desc_end {
        Some(end) => &rest[end..],
        None => rest,
    };
    decode_id3_text(enc, text, version)
}

fn decode_txxx(payload: &[u8], version: u8) -> Option<(String, String)> {
    if payload.len() < 2 {
        return None;
    }
    let enc = payload[0];
    let rest = &payload[1..];
    let term_len = if enc == 1 || enc == 2 { 2 } else { 1 };
    let mut index = 0;
    while index + term_len <= rest.len() {
        if rest[index..index + term_len].iter().all(|byte| *byte == 0) {
            let desc = decode_id3_text(enc, &rest[..index], version);
            let value = decode_id3_text(enc, &rest[index + term_len..], version);
            return Some((desc, value));
        }
        index += term_len;
    }
    None
}

fn is_txxx_frame(id: &str, version: u8) -> bool {
    id == "TXXX" || (version == 2 && id == "TXX")
}

fn is_txxx_comment(frame: &Id3Frame, version: u8) -> bool {
    if !is_txxx_frame(&frame.id, version) {
        return false;
    }
    decode_txxx(&frame.payload, version)
        .is_some_and(|(desc, _)| desc.trim().eq_ignore_ascii_case("comment"))
}

fn id3_frame_tag(frame: &Id3Frame, version: u8) -> Option<&'static str> {
    if let Some(tag) = id3_tag(&frame.id, version) {
        return Some(tag);
    }
    if is_txxx_comment(frame, version) {
        return Some("comment");
    }
    None
}

fn decode_id3_frame_text(frame: &Id3Frame, tag: &str, version: u8) -> Option<String> {
    if is_txxx_frame(&frame.id, version) {
        let (_, text) = decode_txxx(&frame.payload, version)?;
        return if text.trim().is_empty() {
            None
        } else {
            Some(text)
        };
    }
    decode_frame_text(tag, &frame.payload, version)
}

fn decode_frame_text(tag: &str, payload: &[u8], version: u8) -> Option<String> {
    if payload.is_empty() {
        return None;
    }
    if tag == "comment" {
        let text = decode_comm(payload, version);
        return if text.trim().is_empty() {
            None
        } else {
            Some(text)
        };
    }
    // ID3v2.2, v2.3, and v2.4 text information frames all lead with a 1-byte
    // text encoding indicator (0 = ISO-8859-1, 1 = UTF-16/UCS-2 with BOM,
    // 2 = UTF-16BE, 3 = UTF-8).
    let text = decode_id3_text(payload[0], &payload[1..], version);
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

fn decode_id3v1_field(slice: &[u8]) -> Option<String> {
    let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
    let text = decode_latin1(&slice[..end]);
    let trimmed = text.trim_end();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

fn read_id3v1_tags(v1: &[u8; 128]) -> TagMap {
    let mut tags = TagMap::new();
    if &v1[0..3] != b"TAG" {
        return tags;
    }
    if let Some(title) = decode_id3v1_field(&v1[3..33]) {
        tags.insert("title".to_owned(), title);
    }
    if let Some(artist) = decode_id3v1_field(&v1[33..63]) {
        tags.insert("artist".to_owned(), artist);
    }
    if let Some(album) = decode_id3v1_field(&v1[63..93]) {
        tags.insert("album".to_owned(), album);
    }
    if let Some(year) = decode_id3v1_field(&v1[93..97]) {
        tags.insert("date".to_owned(), year);
    }
    let has_v11_track = v1[125] == 0 && v1[126] != 0;
    let comment_slice = if has_v11_track {
        &v1[97..125]
    } else {
        &v1[97..127]
    };
    if let Some(comment) = decode_id3v1_field(comment_slice) {
        tags.insert("comment".to_owned(), comment);
    }
    if has_v11_track {
        tags.insert("track".to_owned(), v1[126].to_string());
    }
    let genre_idx = v1[127] as usize;
    let all_fields_blank = v1[3..127].iter().all(|&b| b == 0);
    if genre_idx < ID3V1_GENRES.len() && !(all_fields_blank && genre_idx == 0) {
        tags.insert("genre".to_owned(), ID3V1_GENRES[genre_idx].to_owned());
    }
    tags
}

fn encode_latin1_fixed(value: &str, max_len: usize) -> Option<Vec<u8>> {
    let mut bytes = Vec::with_capacity(value.len());
    for ch in value.chars() {
        let code = ch as u32;
        if code == 0 || code > 0xFF {
            return None;
        }
        bytes.push(code as u8);
    }
    if bytes.len() > max_len {
        return None;
    }
    Some(bytes)
}

/// Build an updated 128-byte ID3v1.1 block matching `tags` whenever every
/// ID3v1-applicable tag fits faithfully without truncation or contradiction.
/// Returns `None` when no ID3v1 fields remain or when a tag cannot be stored
/// faithfully in ID3v1 (leaving ID3v2.4 as the single authoritative tag block).
fn build_consistent_id3v1(tags: &TagMap) -> Option<[u8; 128]> {
    let mut out = [0u8; 128];
    out[0..3].copy_from_slice(b"TAG");
    out[127] = 0xFF;
    let mut any = false;

    if let Some(title) = tags.get("title") {
        let bytes = encode_latin1_fixed(title, 30)?;
        out[3..3 + bytes.len()].copy_from_slice(&bytes);
        any = true;
    }
    if let Some(artist) = tags.get("artist") {
        let bytes = encode_latin1_fixed(artist, 30)?;
        out[33..33 + bytes.len()].copy_from_slice(&bytes);
        any = true;
    }
    if let Some(album) = tags.get("album") {
        let bytes = encode_latin1_fixed(album, 30)?;
        out[63..63 + bytes.len()].copy_from_slice(&bytes);
        any = true;
    }
    if let Some(date) = tags.get("date") {
        let bytes = encode_latin1_fixed(date, 4)?;
        out[93..93 + bytes.len()].copy_from_slice(&bytes);
        any = true;
    }
    let track_num = match tags.get("track") {
        Some(track) => {
            let n = tag_number(track).parse::<u32>().ok()?;
            if !(1..=255).contains(&n) {
                return None;
            }
            any = true;
            Some(n as u8)
        }
        None => None,
    };
    if let Some(comment) = tags.get("comment") {
        let limit = if track_num.is_some() { 28 } else { 30 };
        let bytes = encode_latin1_fixed(comment, limit)?;
        out[97..97 + bytes.len()].copy_from_slice(&bytes);
        any = true;
    }
    if let Some(track) = track_num {
        out[125] = 0;
        out[126] = track;
    }
    if let Some(genre) = tags.get("genre") {
        let idx = ID3V1_GENRES
            .iter()
            .position(|entry| entry.eq_ignore_ascii_case(genre))?;
        out[127] = idx as u8;
        any = true;
    }
    if any {
        Some(out)
    } else {
        None
    }
}

fn read_mp3_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let image = parse_mp3_file(file, file_len, budget)?;
    let mut tags = TagMap::new();
    for frame in &image.frames {
        let Some(tag) = id3_frame_tag(frame, image.version) else {
            continue;
        };
        if tags.contains_key(tag) {
            continue;
        }
        if let Some(value) = decode_id3_frame_text(frame, tag, image.version) {
            tags.insert(tag.to_owned(), value);
        }
    }
    if let Some(v1) = &image.id3v1 {
        for (tag, value) in read_id3v1_tags(v1) {
            tags.entry(tag).or_insert(value);
        }
    }
    Ok(tags)
}

/// The text an ID3 frame stores: the language frame carries the language of
/// the comment and a track frame carries its count alone.
fn id3_frame_value(tag: &str, value: &str, language: &str) -> String {
    if tag == "language" {
        return language.to_owned();
    }
    if tag == "track" {
        return tag_number(value).to_owned();
    }
    value.to_owned()
}

fn build_frame(tag: &str, value: &str, language: &str) -> Vec<u8> {
    let id = id3_atom(tag);
    let mut payload = Vec::with_capacity(4 + value.len());
    // The text of an ID3v2.4 frame is written as UTF-8.
    payload.push(3u8);
    if tag == "comment" {
        payload.extend_from_slice(language.as_bytes());
        payload.push(0);
        payload.extend_from_slice(value.as_bytes());
    } else {
        payload.extend_from_slice(value.as_bytes());
    }
    let mut out = Vec::with_capacity(10 + payload.len());
    out.extend_from_slice(id.as_bytes());
    out.extend_from_slice(&write_synchsafe(payload.len()));
    out.extend_from_slice(&[0, 0]);
    out.extend_from_slice(&payload);
    out
}

fn rebuild_frame(id: &str, flags: &[u8; 2], payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(10 + payload.len());
    out.extend_from_slice(id.as_bytes());
    out.extend_from_slice(&write_synchsafe(payload.len()));
    out.extend_from_slice(flags);
    out.extend_from_slice(payload);
    out
}

fn encode_id3_v22_text(value: &str) -> (u8, Vec<u8>) {
    if value.chars().all(|ch| (ch as u32) <= 0xFF) {
        (0u8, value.chars().map(|ch| ch as u8).collect())
    } else {
        let mut bytes = Vec::with_capacity(2 + value.len() * 2);
        bytes.extend_from_slice(&[0xFF, 0xFE]);
        for unit in value.encode_utf16() {
            bytes.extend_from_slice(&unit.to_le_bytes());
        }
        (1u8, bytes)
    }
}

fn rebuild_v22_frame(id: &str, payload: &[u8]) -> R<Vec<u8>> {
    if payload.len() > 0x00FF_FFFF {
        return Err(format!(
            "The ID3v2.2 {id} frame ({} bytes) exceeds the 16 MiB ID3v2.2 frame size limit",
            payload.len()
        ));
    }
    let len = payload.len();
    let mut out = Vec::with_capacity(6 + len);
    out.extend_from_slice(id.as_bytes());
    out.push(((len >> 16) & 0xFF) as u8);
    out.push(((len >> 8) & 0xFF) as u8);
    out.push((len & 0xFF) as u8);
    out.extend_from_slice(payload);
    Ok(out)
}

fn build_v22_frame(tag: &str, value: &str, language: &str) -> R<Vec<u8>> {
    let id = id3_v22_atom(tag);
    let (enc, text_bytes) = encode_id3_v22_text(value);
    let mut payload = Vec::with_capacity(6 + text_bytes.len());
    payload.push(enc);
    if tag == "comment" {
        payload.extend_from_slice(language.as_bytes());
        if enc == 1 {
            payload.extend_from_slice(&[0, 0]);
        } else {
            payload.push(0);
        }
    }
    payload.extend_from_slice(&text_bytes);
    rebuild_v22_frame(id, &payload)
}

fn write_mp3_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    language_default: &str,
    budget: &IoBudget,
) -> R<u64> {
    let image = parse_mp3_file(src, file_len, budget)?;
    let v1_existing = image
        .id3v1
        .as_ref()
        .map(read_id3v1_tags)
        .unwrap_or_default();
    let mut existing_tlan: Option<String> = None;
    let mut existing_comm_lang: Option<String> = None;
    for frame in &image.frames {
        match id3_tag(&frame.id, image.version) {
            Some("language") if existing_tlan.is_none() && frame.payload.len() >= 2 => {
                let raw = decode_id3_text(frame.payload[0], &frame.payload[1..], image.version);
                if let Ok(norm) = normalize_language(&raw) {
                    existing_tlan = Some(norm);
                }
            }
            Some("comment") if existing_comm_lang.is_none() && frame.payload.len() >= 4 => {
                let raw = String::from_utf8_lossy(&frame.payload[1..4]);
                if let Ok(norm) = normalize_language(&raw) {
                    existing_comm_lang = Some(norm);
                }
            }
            _ => {}
        }
    }
    let existing_language = existing_tlan.or(existing_comm_lang);
    let language = match changes.get("language") {
        Some(TagChange::Set(value)) => normalize_language(value)?,
        _ => existing_language.unwrap_or_else(|| language_default.to_owned()),
    };

    // Upgrade ID3v2.2 to ID3v2.4 whenever every preserved frame maps losslessly
    // (including PIC -> APIC MIME conversion and all standard v2.2 frames). If
    // any preserved v2.2 frame cannot be mapped losslessly, keep ID3v2.2 framing
    // so zero metadata or artwork bytes are ever silently dropped.
    let keep_v22 = image.version == 2
        && image.frames.iter().any(|frame| match id3_frame_tag(frame, 2) {
            Some(tag) => changes.get(tag).is_none() && convert_v22_frame_to_v24(frame).is_none(),
            None => convert_v22_frame_to_v24(frame).is_none(),
        });

    let mut out_frames: Vec<Vec<u8>> = Vec::new();
    let mut emitted: Vec<&str> = Vec::new();
    let mut final_tags = TagMap::new();
    for frame in &image.frames {
        match id3_frame_tag(frame, image.version) {
            Some(tag) => match changes.get(tag) {
                Some(TagChange::Set(value)) => {
                    if !emitted.contains(&tag) {
                        let frame_value = id3_frame_value(tag, value, &language);
                        let built = if keep_v22 {
                            build_v22_frame(tag, &frame_value, &language)?
                        } else {
                            build_frame(tag, &frame_value, &language)
                        };
                        out_frames.push(built);
                        final_tags.insert(tag.to_owned(), frame_value);
                        emitted.push(tag);
                    }
                }
                Some(TagChange::Remove) => {}
                None => {
                    if let Some(val) = decode_id3_frame_text(frame, tag, image.version) {
                        final_tags.entry(tag.to_owned()).or_insert(val);
                    }
                    if !emitted.contains(&tag) {
                        emitted.push(tag);
                    }
                    if keep_v22 {
                        out_frames.push(rebuild_v22_frame(&frame.id, &frame.payload)?);
                    } else if image.version == 2 {
                        let (id, payload) = convert_v22_frame_to_v24(frame)
                            .unwrap_or_else(|| (frame.id.clone(), frame.payload.clone()));
                        out_frames.push(rebuild_frame(&id, &[0, 0], &payload));
                    } else {
                        out_frames.push(rebuild_frame(&frame.id, &frame.flags, &frame.payload));
                    }
                }
            },
            None => {
                if keep_v22 {
                    out_frames.push(rebuild_v22_frame(&frame.id, &frame.payload)?);
                } else if image.version == 2 {
                    if let Some((id, payload)) = convert_v22_frame_to_v24(frame) {
                        out_frames.push(rebuild_frame(&id, &[0, 0], &payload));
                    }
                } else {
                    out_frames.push(rebuild_frame(&frame.id, &frame.flags, &frame.payload));
                }
            }
        }
    }
    for tag in ID3_ORDER {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.contains(&tag) {
                let frame_value = id3_frame_value(tag, value, &language);
                let built = if keep_v22 {
                    build_v22_frame(tag, &frame_value, &language)?
                } else {
                    build_frame(tag, &frame_value, &language)
                };
                out_frames.push(built);
                final_tags.insert(tag.to_owned(), frame_value);
                emitted.push(tag);
            }
        } else if !matches!(changes.get(tag), Some(TagChange::Remove)) && !emitted.contains(&tag) {
            // Migrate untouched ID3v1 tags into ID3v2 so they survive
            // consistently even if the ID3v1 block is updated or dropped.
            if let Some(v1_val) = v1_existing.get(tag) {
                let frame_value = id3_frame_value(tag, v1_val, &language);
                let built = if keep_v22 {
                    build_v22_frame(tag, &frame_value, &language)?
                } else {
                    build_frame(tag, &frame_value, &language)
                };
                out_frames.push(built);
                final_tags.insert(tag.to_owned(), frame_value);
                emitted.push(tag);
            }
        }
    }
    let body_len: usize = out_frames.iter().map(Vec::len).sum();
    if body_len > 0x0FFF_FFFF {
        return Err(format!(
            "The ID3v2 tag ({body_len} bytes) exceeds the 256 MiB ID3v2 size limit"
        ));
    }
    let mut header = [0u8; 10];
    header[0..3].copy_from_slice(b"ID3");
    header[3] = if keep_v22 { 2 } else { 4 };
    header[4] = 0;
    header[5] = 0;
    header[6..10].copy_from_slice(&write_synchsafe(body_len));
    dst.write_all(&header)
        .map_err(|e| format!("Failed to write ID3v2 header: {e}"))?;
    let mut written = 10u64;
    for frame in &out_frames {
        dst.write_all(frame)
            .map_err(|e| format!("Failed to write ID3v2 frame: {e}"))?;
        written += frame.len() as u64;
    }
    // Stream MPEG audio plus any preserved APEv2/Lyrics3 trailers verbatim.
    if image.trailer_end > image.tag_end {
        written += budget.copy_range(src, dst, image.tag_end, image.trailer_end - image.tag_end)?;
    }
    // Update ID3v1 consistently if the source had one and every ID3v1 tag fits
    // faithfully; otherwise omit ID3v1 so stale or truncated values never linger.
    if image.id3v1.is_some() {
        if let Some(updated_v1) = build_consistent_id3v1(&final_tags) {
            dst.write_all(&updated_v1)
                .map_err(|e| format!("Failed to write ID3v1 trailer: {e}"))?;
            written += 128;
        }
    }
    Ok(written)
}

fn strip_mp3_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    budget: &IoBudget,
) -> R<u64> {
    let image = parse_mp3_file(src, file_len, budget)?;
    if image.tag_end == 0 && image.audio_end == file_len {
        return budget.copy_range(src, dst, 0, file_len);
    }
    if image.audio_end > image.tag_end {
        budget.copy_range(src, dst, image.tag_end, image.audio_end - image.tag_end)
    } else {
        Ok(0)
    }
}

// ---------------------------------------------------------------------------
// MP4 family (moov/udta/meta/ilst and QuickTime udta)
// ---------------------------------------------------------------------------

const MP4_ATOMS: [([u8; 4], &str); 11] = [
    (*b"\xa9nam", "title"),
    (*b"\xa9ART", "artist"),
    (*b"\xa9alb", "album"),
    (*b"\xa9day", "date"),
    (*b"\xa9gen", "genre"),
    (*b"\xa9cmt", "comment"),
    (*b"trkn", "track"),
    (*b"tvsh", "show"),
    (*b"tvsn", "season"),
    (*b"tven", "episode"),
    (*b"cprt", "copyright"),
];

fn mp4_atom(tag: &str) -> Option<[u8; 4]> {
    MP4_ATOMS
        .iter()
        .find(|(_, name)| *name == tag)
        .map(|(atom, _)| *atom)
}

fn mp4_tag(ty: &[u8; 4]) -> Option<&'static str> {
    MP4_ATOMS
        .iter()
        .find(|(atom, _)| atom == ty)
        .map(|(_, name)| *name)
}

struct Mp4FileSpan {
    ty: [u8; 4],
    start: u64,
    end: u64,
    header: u64,
}

fn scan_mp4_boxes_file(file: &mut File, lo: u64, hi: u64) -> R<Vec<Mp4FileSpan>> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos + 8 <= hi {
        let hdr = read_at_exact::<8>(file, pos)?;
        let raw = u32::from_be_bytes([hdr[0], hdr[1], hdr[2], hdr[3]]) as u64;
        let ty = [hdr[4], hdr[5], hdr[6], hdr[7]];
        let (header, total) = if raw == 1 {
            if pos + 16 > hi {
                return Err("A 64-bit box size does not fit".into());
            }
            let wide = read_at_exact::<8>(file, pos + 8)?;
            (16u64, u64::from_be_bytes(wide))
        } else if raw == 0 {
            (8u64, hi - pos)
        } else {
            (8u64, raw)
        };
        if total < header || pos.checked_add(total).is_none_or(|end| end > hi) {
            return Err(format!(
                "The {} box at byte {pos} does not fit its container",
                fourcc(&ty)
            ));
        }
        out.push(Mp4FileSpan {
            ty,
            start: pos,
            end: pos + total,
            header,
        });
        pos += total;
    }
    if pos != hi {
        return Err(format!(
            "The container has {} trailing bytes after its last box",
            hi - pos
        ));
    }
    Ok(out)
}

struct Mp4Span {
    ty: [u8; 4],
    start: usize,
    end: usize,
    header: usize,
}

fn parse_mp4_boxes(buf: &[u8], lo: usize, hi: usize) -> R<Vec<Mp4Span>> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos + 8 <= hi {
        let raw = u32::from_be_bytes([buf[pos], buf[pos + 1], buf[pos + 2], buf[pos + 3]]) as usize;
        let ty = [buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]];
        let (header, total) = if raw == 1 {
            if pos + 16 > hi {
                return Err("A 64-bit box size does not fit".into());
            }
            let big = u64::from_be_bytes([
                buf[pos + 8],
                buf[pos + 9],
                buf[pos + 10],
                buf[pos + 11],
                buf[pos + 12],
                buf[pos + 13],
                buf[pos + 14],
                buf[pos + 15],
            ]) as usize;
            (16usize, big)
        } else if raw == 0 {
            (8usize, hi - pos)
        } else {
            (8usize, raw)
        };
        if total < header || pos + total > hi {
            return Err(format!(
                "The {} box at byte {pos} does not fit its container",
                fourcc(&ty)
            ));
        }
        out.push(Mp4Span {
            ty,
            start: pos,
            end: pos + total,
            header,
        });
        pos += total;
    }
    if pos != hi {
        return Err(format!(
            "The container has {} trailing bytes after its last box",
            hi - pos
        ));
    }
    Ok(out)
}

fn box_wrap(ty: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let total = 8u64 + payload.len() as u64;
    if let Ok(len32) = u32::try_from(total) {
        let mut out = Vec::with_capacity(8 + payload.len());
        out.extend_from_slice(&len32.to_be_bytes());
        out.extend_from_slice(ty);
        out.extend_from_slice(payload);
        out
    } else {
        let wide = 16u64 + payload.len() as u64;
        let mut out = Vec::with_capacity(16 + payload.len());
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(ty);
        out.extend_from_slice(&wide.to_be_bytes());
        out.extend_from_slice(payload);
        out
    }
}

fn full_box(ty: &[u8; 4], version: u8, flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + payload.len());
    body.push(version);
    body.extend_from_slice(&flags.to_be_bytes()[1..]);
    body.extend_from_slice(payload);
    box_wrap(ty, &body)
}

fn mp4_text_item(ty: &[u8; 4], text: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(4 + text.len());
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(text.as_bytes());
    box_wrap(ty, &full_box(b"data", 0, 1, &body))
}

/// A number item carries a big-endian integer of the type 21.
fn mp4_number_item(ty: &[u8; 4], value: u32) -> Vec<u8> {
    let mut body = Vec::with_capacity(8);
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(&value.to_be_bytes());
    box_wrap(ty, &full_box(b"data", 0, 21, &body))
}

/// A trkn item carries a four-byte locale, two reserved bytes, the track
/// number, the total and two more reserved bytes.
fn mp4_trkn_item(track: u16, total: u16) -> Vec<u8> {
    let mut body = Vec::with_capacity(12);
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(&[0, 0]);
    body.extend_from_slice(&track.to_be_bytes());
    body.extend_from_slice(&total.to_be_bytes());
    body.extend_from_slice(&[0, 0]);
    box_wrap(b"trkn", &full_box(b"data", 0, 0, &body))
}

/// QuickTime international text atom: `[u16 byte_len][u16 iso_lang][utf8 bytes]`.
fn mp4_quicktime_item(ty: &[u8; 4], text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut body = Vec::with_capacity(4 + bytes.len());
    body.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
    body.extend_from_slice(&[0x55, 0xC4]);
    body.extend_from_slice(bytes);
    box_wrap(ty, &body)
}

/// Decode a QuickTime `udta` international text atom record:
/// `[u16 byte_len][u16 lang_code][byte_len bytes of text]`, supporting any
/// Macintosh or ISO 639-2/T language code, multi-language records, UTF-8,
/// Latin-1, and BOM-marked UTF-16BE / UTF-16LE.
fn mp4_quicktime_value(payload: &[u8]) -> Option<String> {
    if payload.len() < 4 {
        return None;
    }
    let byte_len = u16::from_be_bytes([payload[0], payload[1]]) as usize;
    let text_bytes = if 4 + byte_len <= payload.len() {
        &payload[4..4 + byte_len]
    } else if payload.starts_with(&[0x55, 0xC4]) {
        // Legacy layout where language code precedes length.
        let len = u16::from_be_bytes([payload[2], payload[3]]) as usize;
        let rest = payload.get(4..)?;
        &rest[..len.min(rest.len())]
    } else {
        payload
    };
    if text_bytes.is_empty() {
        return None;
    }
    let text = if text_bytes.starts_with(&[0xFE, 0xFF]) {
        decode_utf16_be(&text_bytes[2..])
    } else if text_bytes.starts_with(&[0xFF, 0xFE]) {
        decode_utf16_le(&text_bytes[2..])
    } else {
        match std::str::from_utf8(text_bytes) {
            Ok(s) => s.to_owned(),
            Err(_) => decode_latin1(text_bytes),
        }
    };
    let cleaned = text.trim_start_matches('\u{feff}').trim_end_matches('\0');
    if cleaned.is_empty() {
        None
    } else {
        Some(cleaned.to_owned())
    }
}

/// The data type of an ilst data box and the bytes of its value.
fn mp4_data_value(payload: &[u8]) -> (u32, &[u8]) {
    let word = |index: usize| -> u32 {
        match payload.get(index..index + 4) {
            Some(slice) => u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]),
            None => 0,
        }
    };
    let known = |value: u32| {
        matches!(
            value,
            0 | 1 | 2 | 13 | 14 | 21 | 22 | 65 | 66 | 67 | 74 | 75 | 76 | 77
        )
    };
    let first = word(0);
    let second = word(4);
    if first == 0 && second != 0 && known(second) {
        return (second, payload.get(12..).unwrap_or(&[]));
    }
    if known(first) {
        return (first, payload.get(8..).unwrap_or(&[]));
    }
    (first, payload.get(8..).unwrap_or(&[]))
}

fn mp4_trkn_fields(payload: &[u8]) -> Option<(u16, u16)> {
    for offset in [8usize, 12] {
        let Some(value) = payload.get(offset..) else {
            continue;
        };
        if value.len() < 8 {
            continue;
        }
        let track = u16::from_be_bytes([value[2], value[3]]);
        let total = u16::from_be_bytes([value[4], value[5]]);
        if track != 0 || total != 0 {
            return Some((track, total));
        }
    }
    None
}

fn mp4_integer_value(value: &[u8]) -> Option<String> {
    if value.is_empty() || value.len() > 4 {
        return None;
    }
    let mut number = 0i64;
    for byte in value {
        number = (number << 8) | i64::from(*byte);
    }
    let bits = 8 * value.len();
    let sign = 1i64 << (bits - 1);
    if number & sign != 0 {
        number -= 1i64 << bits;
    }
    Some(number.to_string())
}

fn mp4_item_value(ty: &[u8; 4], item: &[u8]) -> Option<String> {
    let Ok(outer_spans) = parse_mp4_boxes(item, 0, item.len()) else {
        return None;
    };
    let Some(outer) = outer_spans.first() else {
        return None;
    };
    let Ok(spans) = parse_mp4_boxes(item, outer.start + outer.header, outer.end) else {
        return None;
    };
    let Some(data) = spans.first() else {
        return None;
    };
    if data.ty != *b"data" {
        return None;
    }
    let payload = &item[data.start + data.header..data.end];
    if ty == b"trkn" {
        let (track, total) = mp4_trkn_fields(payload)?;
        return Some(if total > 0 {
            format!("{track}/{total}")
        } else {
            track.to_string()
        });
    }
    let (kind, value) = mp4_data_value(payload);
    if kind == 21 {
        return mp4_integer_value(value);
    }
    if value.is_empty() {
        return None;
    }
    Some(
        String::from_utf8_lossy(value)
            .trim_end_matches('\0')
            .to_owned(),
    )
}

fn mp4_trkn_total(item: &[u8]) -> u16 {
    let Ok(outer_spans) = parse_mp4_boxes(item, 0, item.len()) else {
        return 0;
    };
    let Some(outer) = outer_spans.first() else {
        return 0;
    };
    let Ok(spans) = parse_mp4_boxes(item, outer.start + outer.header, outer.end) else {
        return 0;
    };
    let Some(data) = spans.first() else {
        return 0;
    };
    if data.ty != *b"data" {
        return 0;
    }
    let payload = &item[data.start + data.header..data.end];
    mp4_trkn_fields(payload).map_or(0, |(_, total)| total)
}

fn read_mp4_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let spans = scan_mp4_boxes_file(file, 0, file_len)?;
    let moov_file = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let moov_bytes = budget.read_exact_at(
        file,
        moov_file.start,
        moov_file.end - moov_file.start,
        "MP4 moov box",
    )?;
    let moov = Mp4Span {
        ty: *b"moov",
        start: 0,
        end: moov_bytes.len(),
        header: moov_file.header as usize,
    };
    let mut tags = TagMap::new();
    if let Some((ilst, _)) = find_ilst(&moov_bytes, &moov) {
        if let Ok(items) = parse_mp4_boxes(&moov_bytes, ilst.start + ilst.header, ilst.end) {
            for item in items {
                let raw = &moov_bytes[item.start..item.end];
                if let Some(tag) = mp4_tag(&item.ty) {
                    if !tags.contains_key(tag) {
                        if let Some(value) = mp4_item_value(&item.ty, raw) {
                            if !value.is_empty() {
                                tags.insert(tag.to_owned(), value);
                            }
                        }
                    }
                }
            }
        }
    }
    for (tag, value) in mp4_quicktime_tags(&moov_bytes, &moov) {
        tags.entry(tag.to_owned()).or_insert(value);
    }
    Ok(tags)
}

fn mp4_quicktime_spans(bytes: &[u8], moov: &Mp4Span) -> Vec<Mp4Span> {
    let mut out = Vec::new();
    let Ok(moov_children) = parse_mp4_boxes(bytes, moov.start + moov.header, moov.end) else {
        return out;
    };
    let Some(udta) = moov_children.iter().find(|span| span.ty == *b"udta") else {
        return out;
    };
    let Ok(udta_children) = parse_mp4_boxes(bytes, udta.start + udta.header, udta.end) else {
        return out;
    };
    for span in &udta_children {
        if mp4_tag(&span.ty).is_some() {
            out.push(Mp4Span {
                ty: span.ty,
                start: span.start,
                end: span.end,
                header: span.header,
            });
        }
    }
    out
}

fn mp4_quicktime_tags(bytes: &[u8], moov: &Mp4Span) -> Vec<(&'static str, String)> {
    let mut out = Vec::new();
    for span in mp4_quicktime_spans(bytes, moov) {
        let Some(tag) = mp4_tag(&span.ty) else {
            continue;
        };
        let payload = &bytes[span.start + span.header..span.end];
        if let Some(value) = mp4_quicktime_value(payload) {
            if !value.is_empty() {
                out.push((tag, value));
            }
        }
    }
    out
}

fn parse_mp4_track(value: &str) -> R<(u16, Option<u16>)> {
    let mut parts = value.split('/');
    let count = parts.next().unwrap_or(value).trim();
    let count = count
        .parse::<u32>()
        .map_err(|_| format!("The track tag {value:?} must be a whole number"))?;
    if count > u16::MAX as u32 {
        return Err(format!(
            "The track tag {count} exceeds the MP4 track range of 65535"
        ));
    }
    let total = match parts.next() {
        None => None,
        Some(text) => {
            let text = text.trim();
            let total = text.parse::<u32>().map_err(|_| {
                format!("The track tag {value:?} must name a whole number and a whole total")
            })?;
            if total > u16::MAX as u32 {
                return Err(format!(
                    "The track tag {total} exceeds the MP4 track range of 65535"
                ));
            }
            Some(total as u16)
        }
    };
    Ok((count as u16, total))
}

fn build_mp4_item(tag: &str, value: &str, trkn_total: u16) -> R<Vec<u8>> {
    let atom =
        mp4_atom(tag).ok_or_else(|| format!("The MP4 container has no atom for the {tag} tag"))?;
    if tag == "track" {
        let (track, total) = parse_mp4_track(value)?;
        return Ok(mp4_trkn_item(track, total.unwrap_or(trkn_total)));
    }
    if matches!(tag, "season" | "episode") {
        let number = tag_number(value)
            .parse::<u32>()
            .map_err(|_| format!("The {tag} tag {value:?} must be a whole number"))?;
        if number > i32::MAX as u32 {
            return Err(format!(
                "The {tag} tag {number} exceeds the MP4 number range of 2147483647"
            ));
        }
        return Ok(mp4_number_item(&atom, number));
    }
    Ok(mp4_text_item(&atom, value))
}

fn concat_items(items: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for item in items {
        out.extend_from_slice(item);
    }
    out
}

fn hdlr_box() -> Vec<u8> {
    let mut body = Vec::with_capacity(24);
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(b"mdir");
    body.extend_from_slice(&[0u8; 12]);
    body.push(0);
    full_box(b"hdlr", 0, 0, &body)
}

fn build_meta_box(items: &[Vec<u8>]) -> Vec<u8> {
    let hdlr = hdlr_box();
    let ilst = box_wrap(b"ilst", &concat_items(items));
    let mut body = Vec::with_capacity(hdlr.len() + ilst.len() + 4);
    body.extend_from_slice(&[0, 0, 0, 0]);
    body.extend_from_slice(&hdlr);
    body.extend_from_slice(&ilst);
    box_wrap(b"meta", &body)
}

fn rebuild_meta_payload(bytes: &[u8], meta: &Mp4Span, items: &[Vec<u8>]) -> Option<Vec<u8>> {
    let payload_start = meta.start + meta.header;
    let ver_flags = &bytes[payload_start..payload_start + 4];
    let children = parse_mp4_boxes(bytes, payload_start + 4, meta.end).ok()?;
    let ilst = children.iter().find(|span| span.ty == *b"ilst");
    let mut body = Vec::new();
    body.extend_from_slice(ver_flags);
    let mut replaced = false;
    for span in &children {
        if let Some(ilst) = ilst {
            if span.start == ilst.start {
                if !items.is_empty() {
                    body.extend_from_slice(&box_wrap(b"ilst", &concat_items(items)));
                }
                replaced = true;
                continue;
            }
        }
        body.extend_from_slice(&bytes[span.start..span.end]);
    }
    if !replaced && !items.is_empty() {
        body.extend_from_slice(&box_wrap(b"ilst", &concat_items(items)));
    }
    if body.len() == 4 {
        None
    } else {
        Some(box_wrap(b"meta", &body))
    }
}

struct Mp4Carriers {
    ilst: Vec<Vec<u8>>,
    quicktime: Vec<Vec<u8>>,
}

fn rebuild_udta_payload(
    bytes: &[u8],
    udta_children: &[Mp4Span],
    carriers: &Mp4Carriers,
) -> Vec<u8> {
    let mut body = Vec::new();
    let mut found_carrier = false;
    for span in udta_children {
        if span.ty == *b"meta" {
            if let Some(meta_box) = rebuild_meta_payload(bytes, span, &carriers.ilst) {
                body.extend_from_slice(&meta_box);
            }
            found_carrier = true;
            continue;
        }
        if span.ty == *b"ilst" {
            if !carriers.ilst.is_empty() {
                body.extend_from_slice(&box_wrap(b"ilst", &concat_items(&carriers.ilst)));
            }
            found_carrier = true;
            continue;
        }
        if mp4_tag(&span.ty).is_some() {
            continue;
        }
        body.extend_from_slice(&bytes[span.start..span.end]);
    }
    if !found_carrier && !carriers.ilst.is_empty() {
        body.extend_from_slice(&build_meta_box(&carriers.ilst));
    }
    if !carriers.quicktime.is_empty() {
        body.extend_from_slice(&concat_items(&carriers.quicktime));
    }
    body
}

fn rebuild_moov(bytes: &[u8], moov: &Mp4Span, carriers: &Mp4Carriers) -> R<Vec<u8>> {
    let moov_children = parse_mp4_boxes(bytes, moov.start + moov.header, moov.end)?;
    let udta_index = moov_children.iter().position(|span| span.ty == *b"udta");
    let new_udta: Option<Vec<u8>> = match udta_index {
        None => {
            if carriers.ilst.is_empty() && carriers.quicktime.is_empty() {
                None
            } else {
                let mut body = Vec::new();
                if !carriers.ilst.is_empty() {
                    body.extend_from_slice(&build_meta_box(&carriers.ilst));
                }
                body.extend_from_slice(&concat_items(&carriers.quicktime));
                Some(body)
            }
        }
        Some(index) => {
            let udta = &moov_children[index];
            let udta_children = parse_mp4_boxes(bytes, udta.start + udta.header, udta.end)?;
            Some(rebuild_udta_payload(bytes, &udta_children, carriers))
        }
    };
    let mut out = Vec::new();
    for (index, span) in moov_children.iter().enumerate() {
        if Some(index) == udta_index {
            if let Some(payload) = &new_udta {
                if !payload.is_empty() {
                    out.extend_from_slice(&box_wrap(b"udta", payload));
                }
            }
            continue;
        }
        out.extend_from_slice(&bytes[span.start..span.end]);
    }
    if udta_index.is_none() {
        if let Some(payload) = &new_udta {
            if !payload.is_empty() {
                out.extend_from_slice(&box_wrap(b"udta", payload));
            }
        }
    }
    Ok(box_wrap(b"moov", &out))
}

fn write_mp4_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
) -> R<u64> {
    let spans = scan_mp4_boxes_file(src, 0, file_len)?;
    let moov_file = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let moov_bytes = budget.read_exact_at(
        src,
        moov_file.start,
        moov_file.end - moov_file.start,
        "MP4 moov box",
    )?;
    let moov = Mp4Span {
        ty: *b"moov",
        start: 0,
        end: moov_bytes.len(),
        header: moov_file.header as usize,
    };
    let mut existing: Vec<(Vec<u8>, Option<String>)> = Vec::new();
    let mut trkn_total: u16 = 0;
    let has_ilst = find_ilst(&moov_bytes, &moov).is_some();
    if let Some((ilst, _)) = find_ilst(&moov_bytes, &moov) {
        let items = parse_mp4_boxes(&moov_bytes, ilst.start + ilst.header, ilst.end)?;
        for item in items {
            let raw = &moov_bytes[item.start..item.end];
            if item.ty == *b"trkn" {
                trkn_total = mp4_trkn_total(raw);
            }
            existing.push((raw.to_vec(), mp4_tag(&item.ty).map(str::to_owned)));
        }
    }
    let mut merged: Vec<Vec<u8>> = Vec::new();
    let mut emitted: Vec<&str> = Vec::new();
    for (raw, tag) in &existing {
        match tag {
            Some(tag) => match changes.get(tag.as_str()) {
                Some(TagChange::Set(value)) => {
                    merged.push(build_mp4_item(tag, value, trkn_total)?);
                    emitted.push(tag);
                }
                Some(TagChange::Remove) => {}
                None => merged.push(raw.clone()),
            },
            None => merged.push(raw.clone()),
        }
    }
    let mut quicktime: Vec<Vec<u8>> = Vec::new();
    for span in mp4_quicktime_spans(&moov_bytes, &moov) {
        let tag = mp4_tag(&span.ty).unwrap_or_default();
        let raw = &moov_bytes[span.start..span.end];
        if has_ilst {
            if !changes.contains_key(tag) {
                quicktime.push(raw.to_vec());
            }
            continue;
        }
        match changes.get(tag) {
            Some(TagChange::Set(value)) => {
                quicktime.push(mp4_quicktime_item(&span.ty, value));
                emitted.push(tag);
            }
            Some(TagChange::Remove) => {}
            None => quicktime.push(raw.to_vec()),
        }
    }
    for tag in TAGS {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.contains(&tag) {
                merged.push(build_mp4_item(tag, value, trkn_total)?);
            }
        }
    }
    let carriers = Mp4Carriers {
        ilst: merged,
        quicktime,
    };
    let mut moov_out = rebuild_moov(&moov_bytes, &moov, &carriers)?;
    let delta = moov_out.len() as i64 - (moov_file.end - moov_file.start) as i64;
    fix_mp4_offsets(&mut moov_out, moov_file.end, delta)?;
    let mut written = 0u64;
    for span in &spans {
        if span.start == moov_file.start {
            dst.write_all(&moov_out)
                .map_err(|e| format!("Failed to write MP4 moov box: {e}"))?;
            written += moov_out.len() as u64;
        } else {
            written += budget.copy_range(src, dst, span.start, span.end - span.start)?;
        }
    }
    Ok(written)
}

fn find_ilst(bytes: &[u8], moov: &Mp4Span) -> Option<(Mp4Span, usize)> {
    let moov_children = parse_mp4_boxes(bytes, moov.start + moov.header, moov.end).ok()?;
    let udta = moov_children.iter().find(|span| span.ty == *b"udta")?;
    let udta_children = parse_mp4_boxes(bytes, udta.start + udta.header, udta.end).ok()?;
    if let Some(meta) = udta_children.iter().find(|span| span.ty == *b"meta") {
        let meta_children = parse_mp4_boxes(bytes, meta.start + meta.header + 4, meta.end).ok()?;
        let ilst = meta_children.iter().find(|span| span.ty == *b"ilst")?;
        Some((
            Mp4Span {
                ty: ilst.ty,
                start: ilst.start,
                end: ilst.end,
                header: ilst.header,
            },
            meta.start + meta.header,
        ))
    } else {
        let ilst = udta_children.iter().find(|span| span.ty == *b"ilst")?;
        Some((
            Mp4Span {
                ty: ilst.ty,
                start: ilst.start,
                end: ilst.end,
                header: ilst.header,
            },
            udta.start + udta.header,
        ))
    }
}

fn strip_mp4_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    budget: &IoBudget,
) -> R<u64> {
    let spans = scan_mp4_boxes_file(src, 0, file_len)?;
    let moov_file = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let moov_bytes = budget.read_exact_at(
        src,
        moov_file.start,
        moov_file.end - moov_file.start,
        "MP4 moov box",
    )?;
    let moov = Mp4Span {
        ty: *b"moov",
        start: 0,
        end: moov_bytes.len(),
        header: moov_file.header as usize,
    };
    let carriers = Mp4Carriers {
        ilst: Vec::new(),
        quicktime: Vec::new(),
    };
    let mut moov_out = rebuild_moov(&moov_bytes, &moov, &carriers)?;
    let delta = moov_out.len() as i64 - (moov_file.end - moov_file.start) as i64;
    fix_mp4_offsets(&mut moov_out, moov_file.end, delta)?;
    let mut written = 0u64;
    for span in &spans {
        if span.start == moov_file.start {
            dst.write_all(&moov_out)
                .map_err(|e| format!("Failed to write MP4 moov box: {e}"))?;
            written += moov_out.len() as u64;
        } else {
            written += budget.copy_range(src, dst, span.start, span.end - span.start)?;
        }
    }
    Ok(written)
}

fn fix_mp4_offsets(moov: &mut Vec<u8>, moov_end_old: u64, delta: i64) -> R<()> {
    if delta == 0 {
        return Ok(());
    }
    let moov_header = if moov.len() >= 16
        && moov[4..8] == *b"moov"
        && u32::from_be_bytes([moov[0], moov[1], moov[2], moov[3]]) == 1
    {
        16
    } else {
        8
    };
    let children = parse_mp4_boxes(moov, moov_header, moov.len())?;
    for span in &children {
        if span.ty != *b"trak" {
            continue;
        }
        fix_trak(moov, span, moov_end_old, delta)?;
    }
    Ok(())
}

fn fix_trak(moov: &mut Vec<u8>, span: &Mp4Span, moov_end_old: u64, delta: i64) -> R<()> {
    let children = parse_mp4_boxes(moov, span.start + span.header, span.end)?;
    for child in &children {
        if child.ty != *b"mdia" {
            continue;
        }
        let grandchildren = parse_mp4_boxes(moov, child.start + child.header, child.end)?;
        for grandchild in &grandchildren {
            if grandchild.ty != *b"minf" {
                continue;
            }
            let deeper =
                parse_mp4_boxes(moov, grandchild.start + grandchild.header, grandchild.end)?;
            for leaf in &deeper {
                if leaf.ty != *b"stbl" {
                    continue;
                }
                let innermost = parse_mp4_boxes(moov, leaf.start + leaf.header, leaf.end)?;
                for entry in &innermost {
                    if entry.ty == *b"stco" || entry.ty == *b"co64" {
                        patch_offset_box(moov, entry, moov_end_old, delta)?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn patch_offset_box(moov: &mut Vec<u8>, span: &Mp4Span, moov_end_old: u64, delta: i64) -> R<()> {
    let entry_size = if span.ty == *b"stco" { 4 } else { 8 };
    let start = span.start + span.header;
    let len = span.end - start;
    let mut count_pos = None;
    if len >= 8 {
        let count = u32::from_be_bytes([
            moov[start + 4],
            moov[start + 5],
            moov[start + 6],
            moov[start + 7],
        ]) as usize;
        if 8 + count * entry_size == len {
            count_pos = Some(start + 4);
        }
    }
    if count_pos.is_none() && len >= 4 {
        let count = u32::from_be_bytes([
            moov[start],
            moov[start + 1],
            moov[start + 2],
            moov[start + 3],
        ]) as usize;
        if 4 + count * entry_size == len {
            count_pos = Some(start);
        }
    }
    let Some(count_pos) = count_pos else {
        return Ok(());
    };
    let count = u32::from_be_bytes([
        moov[count_pos],
        moov[count_pos + 1],
        moov[count_pos + 2],
        moov[count_pos + 3],
    ]) as usize;
    let entries = count_pos + 4;
    for index in 0..count {
        let at = entries + index * entry_size;
        if entry_size == 4 {
            let value =
                u32::from_be_bytes([moov[at], moov[at + 1], moov[at + 2], moov[at + 3]]) as u64;
            if value >= moov_end_old {
                let shifted = i128::from(value) + i128::from(delta);
                if shifted < 0 {
                    return Err("A chunk offset would move before the start of the file".into());
                }
                let updated = u32::try_from(shifted).map_err(|_| {
                    "A 32-bit MP4 stco chunk offset would exceed the 4 GiB limit".to_owned()
                })?;
                moov[at..at + 4].copy_from_slice(&updated.to_be_bytes());
            }
        } else {
            let mut buffer = [0u8; 8];
            buffer.copy_from_slice(&moov[at..at + 8]);
            let value = u64::from_be_bytes(buffer);
            if value >= moov_end_old {
                let shifted = i128::from(value) + i128::from(delta);
                if shifted < 0 {
                    return Err("A chunk offset would move before the start of the file".into());
                }
                let updated = u64::try_from(shifted)
                    .map_err(|_| "A 64-bit MP4 co64 chunk offset overflowed".to_owned())?;
                moov[at..at + 8].copy_from_slice(&updated.to_be_bytes());
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Matroska / WebM (RFC 9559 EBML Tags + streaming Segment rewrite)
// ---------------------------------------------------------------------------

const EBML_ID: u32 = 0x1A45_DFA3;
const SEGMENT_ID: u32 = 0x1853_8067;
const DOCTYPE_ID: u32 = 0x4282;
const TAGS_ID: u32 = 0x1254_C367;
const INFO_ID: u32 = 0x1549_A966;
/// Segment Info Title (`0x7BA9`).
const TITLE_ID: u32 = 0x7BA9;
/// RFC 9559 Matroska `Tag` (`0x7373`).
const TAG_ID: u32 = 0x7373;
/// RFC 9559 Matroska `Targets` (`0x63C0`), mandatory master element under `Tag`.
const TARGETS_ID: u32 = 0x63C0;
/// RFC 9559 Matroska `TargetTypeValue` (`0x68CA`) under `Targets`.
const TARGET_TYPE_VALUE_ID: u32 = 0x68CA;
/// RFC 9559 Matroska `TagTrackUID` (`0x63C5`) under `Targets`.
const TAG_TRACK_UID_ID: u32 = 0x63C5;
/// RFC 9559 Matroska `TagEditionUID` (`0x63C9`) under `Targets`.
const TAG_EDITION_UID_ID: u32 = 0x63C9;
/// RFC 9559 Matroska `TagChapterUID` (`0x63C4`) under `Targets`.
const TAG_CHAPTER_UID_ID: u32 = 0x63C4;
/// RFC 9559 Matroska `TagAttachmentUID` (`0x63C6`) under `Targets`.
const TAG_ATTACHMENT_UID_ID: u32 = 0x63C6;
const SIMPLE_TAG_ID: u32 = 0x67C8;
const TAG_NAME_ID: u32 = 0x45A3;
const TAG_STRING_ID: u32 = 0x4487;
const SEEK_HEAD_ID: u32 = 0x114D_9B74;
const SEEK_ID: u32 = 0x4DBB;
const SEEK_POSITION_ID: u32 = 0x53AC;
const SEEK_TARGET_ID: u32 = 0x53AB;
const CUES_ID: u32 = 0x1C53_BB6B;
const CUE_POINT_ID: u32 = 0x00BB;
const CUE_TRACK_POSITIONS_ID: u32 = 0x00B7;
const CUE_CLUSTER_POSITION_ID: u32 = 0x00F1;

#[derive(Clone)]
struct EbmlFileSpan {
    id: u32,
    start: u64,
    data_start: u64,
    data_end: u64,
}

#[derive(Clone)]
struct Ebml {
    id: u32,
    start: usize,
    data_start: usize,
    data_end: usize,
}

fn ebml_id_len(first: u8) -> usize {
    if first & 0x80 != 0 {
        1
    } else if first & 0x40 != 0 {
        2
    } else if first & 0x20 != 0 {
        3
    } else {
        4
    }
}

fn ebml_size_len(first: u8) -> usize {
    if first & 0x80 != 0 {
        1
    } else if first & 0x40 != 0 {
        2
    } else if first & 0x20 != 0 {
        3
    } else if first & 0x10 != 0 {
        4
    } else if first & 0x08 != 0 {
        5
    } else if first & 0x04 != 0 {
        6
    } else if first & 0x02 != 0 {
        7
    } else {
        8
    }
}

fn scan_ebml_elem_file(file: &mut File, pos: u64, hi: u64) -> R<EbmlFileSpan> {
    if pos >= hi {
        return Err("The EBML element does not fit".into());
    }
    let avail = (hi - pos).min(12) as usize;
    let mut buf = [0u8; 12];
    file.seek(SeekFrom::Start(pos))
        .map_err(|e| format!("Failed to seek EBML element: {e}"))?;
    file.read_exact(&mut buf[..avail])
        .map_err(|e| format!("Failed to read EBML element header: {e}"))?;
    let id_len = ebml_id_len(buf[0]);
    if id_len + 1 > avail {
        return Err("The EBML element header is truncated".into());
    }
    let mut id: u32 = 0;
    for byte in &buf[..id_len] {
        id = (id << 8) | (*byte as u32);
    }
    let size_len = ebml_size_len(buf[id_len]);
    if id_len + size_len > avail {
        return Err("The EBML element size is truncated".into());
    }
    let mask = (1u64 << (8 - size_len)) - 1;
    let mut size: u64 = (buf[id_len] as u64) & mask;
    for byte in &buf[id_len + 1..id_len + size_len] {
        size = (size << 8) | (*byte as u64);
    }
    let data_start = pos + (id_len + size_len) as u64;
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    let data_end = if unknown {
        hi
    } else {
        data_start
            .checked_add(size)
            .ok_or_else(|| "The EBML element size overflows".to_owned())?
    };
    if data_end > hi {
        return Err("The EBML element does not fit its parent".into());
    }
    Ok(EbmlFileSpan {
        id,
        start: pos,
        data_start,
        data_end,
    })
}

fn scan_ebml_children_file(file: &mut File, lo: u64, hi: u64) -> R<Vec<EbmlFileSpan>> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos < hi {
        let elem = scan_ebml_elem_file(file, pos, hi)?;
        pos = elem.data_end;
        out.push(elem);
    }
    Ok(out)
}

fn parse_ebml_elem(bytes: &[u8], pos: usize, hi: usize) -> R<Ebml> {
    if pos >= hi {
        return Err("The EBML element does not fit".into());
    }
    let id_len = ebml_id_len(bytes[pos]);
    if pos + id_len + 1 > hi {
        return Err("The EBML element header is truncated".into());
    }
    let mut id: u32 = 0;
    for index in 0..id_len {
        id = (id << 8) | bytes[pos + index] as u32;
    }
    let size_pos = pos + id_len;
    let size_len = ebml_size_len(bytes[size_pos]);
    if size_pos + size_len > hi {
        return Err("The EBML element size is truncated".into());
    }
    let mask = (1u64 << (8 - size_len)) - 1;
    let mut size: u64 = (bytes[size_pos] as u64) & mask;
    for index in 1..size_len {
        size = (size << 8) | bytes[size_pos + index] as u64;
    }
    let data_start = size_pos + size_len;
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    let data_end = if unknown {
        hi
    } else {
        data_start
            .checked_add(usize::try_from(size).map_err(|_| "EBML element size overflow")?)
            .ok_or_else(|| "EBML element size overflow".to_owned())?
    };
    if data_end > hi {
        return Err("The EBML element does not fit its parent".into());
    }
    Ok(Ebml {
        id,
        start: pos,
        data_start,
        data_end,
    })
}

fn walk_ebml(bytes: &[u8], lo: usize, hi: usize) -> R<Vec<Ebml>> {
    let mut out = Vec::new();
    let mut pos = lo;
    while pos < hi {
        let elem = parse_ebml_elem(bytes, pos, hi)?;
        pos = elem.data_end;
        out.push(elem);
    }
    Ok(out)
}

fn read_ebml_uint(bytes: &[u8], elem: &Ebml) -> Option<u64> {
    let data = &bytes[elem.data_start..elem.data_end];
    if data.len() > 8 {
        return None;
    }
    let mut value: u64 = 0;
    for byte in data {
        value = (value << 8) | *byte as u64;
    }
    Some(value)
}

fn uint_bytes(value: u64) -> Vec<u8> {
    let bytes = value.to_be_bytes();
    let first = bytes.iter().position(|byte| *byte != 0).unwrap_or(7);
    bytes[first..].to_vec()
}

fn ebml_write_id(out: &mut Vec<u8>, id: u32) {
    if id > 0x00FF_FFFF {
        out.extend_from_slice(&id.to_be_bytes());
    } else if id > 0x0000_FFFF {
        out.extend_from_slice(&id.to_be_bytes()[1..4]);
    } else if id > 0x0000_00FF {
        out.extend_from_slice(&(id as u16).to_be_bytes());
    } else {
        out.push(id as u8);
    }
}

fn ebml_write_size_u64(out: &mut Vec<u8>, len: u64) {
    if len < 0x7F {
        out.push(0x80 | (len as u8));
    } else if len < 0x3FFF {
        out.extend_from_slice(&(0x4000u16 | (len as u16)).to_be_bytes());
    } else if len < 0x1F_FFFF {
        out.extend_from_slice(&(0x20_0000u32 | (len as u32)).to_be_bytes()[1..4]);
    } else if len < 0x0FFF_FFFF {
        out.extend_from_slice(&(0x1000_0000u32 | (len as u32)).to_be_bytes());
    } else {
        out.extend_from_slice(&(0x0100_0000_0000_0000u64 | len).to_be_bytes());
    }
}

fn ebml_elem(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    ebml_write_id(&mut out, id);
    ebml_write_size_u64(&mut out, body.len() as u64);
    out.extend_from_slice(body);
    out
}

fn ebml_reemit(bytes: &[u8], elem: &Ebml) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + elem.data_end - elem.data_start);
    ebml_write_id(&mut out, elem.id);
    ebml_write_size_u64(&mut out, (elem.data_end - elem.data_start) as u64);
    out.extend_from_slice(&bytes[elem.data_start..elem.data_end]);
    out
}

fn ebml_reemit_verbatim(bytes: &[u8], elem: &Ebml) -> Vec<u8> {
    bytes[elem.start..elem.data_end].to_vec()
}

fn read_ebml_doctype_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<String> {
    let header = scan_ebml_elem_file(file, 0, file_len)?;
    if header.id != EBML_ID {
        return Err("The file does not start with the EBML header".into());
    }
    let header_body = budget.read_exact_at(
        file,
        header.data_start,
        header.data_end - header.data_start,
        "EBML header",
    )?;
    let children = walk_ebml(&header_body, 0, header_body.len())?;
    for child in children {
        if child.id == DOCTYPE_ID {
            return Ok(
                String::from_utf8_lossy(&header_body[child.data_start..child.data_end])
                    .into_owned(),
            );
        }
    }
    Err("The EBML header carries no DocType".into())
}

fn mkv_atom(tag: &str) -> &'static str {
    match tag {
        "title" => "TITLE",
        "artist" => "ARTIST",
        "album" => "ALBUM",
        "date" => "DATE",
        "genre" => "GENRE",
        "comment" => "COMMENT",
        "track" => "TRACKNUMBER",
        "show" => "SHOW",
        "season" => "SEASON",
        "episode" => "EPISODE",
        "copyright" => "COPYRIGHT",
        "language" => "LANGUAGE",
        _ => "",
    }
}

fn mkv_tag(name: &str) -> Option<&'static str> {
    let upper = name.to_ascii_uppercase();
    Some(match upper.as_str() {
        "TITLE" => "title",
        "ARTIST" => "artist",
        "ALBUM" => "album",
        "DATE" => "date",
        "GENRE" => "genre",
        "COMMENT" => "comment",
        "TRACKNUMBER" => "track",
        "SHOW" => "show",
        "SEASON" => "season",
        "EPISODE" => "episode",
        "COPYRIGHT" => "copyright",
        "LANGUAGE" => "language",
        _ => return None,
    })
}

struct MkvSimpleTag {
    name: String,
    value: String,
    raw: Vec<u8>,
}

struct MkvGlobalTag {
    target_type_value: Option<u64>,
    targets_extra: Vec<Vec<u8>>,
    simple_tags: Vec<MkvSimpleTag>,
}

enum MkvTagItem {
    Global(MkvGlobalTag),
    /// A `<Tag>` targeting a specific track, edition, chapter, or attachment
    /// via nonzero UIDs; preserved byte-for-byte verbatim across writes/strips.
    Scoped(Vec<u8>),
    /// Non-`<Tag>` element inside `<Tags>` (e.g. `Void`), preserved verbatim.
    Other(Vec<u8>),
}

struct MkvFileLayout {
    segment: EbmlFileSpan,
    children: Vec<EbmlFileSpan>,
    tags_index: Option<usize>,
    info_index: Option<usize>,
    info_bytes: Option<Vec<u8>>,
    info_title: Option<String>,
    tag_items: Vec<MkvTagItem>,
}

fn mkv_info_title(info_payload: &[u8]) -> Option<String> {
    let children = walk_ebml(info_payload, 0, info_payload.len()).ok()?;
    let title = children.iter().find(|elem| elem.id == TITLE_ID)?;
    let text = String::from_utf8(info_payload[title.data_start..title.data_end].to_vec()).ok()?;
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn is_scoped_uid_id(id: u32) -> bool {
    matches!(
        id,
        TAG_TRACK_UID_ID | TAG_EDITION_UID_ID | TAG_CHAPTER_UID_ID | TAG_ATTACHMENT_UID_ID
    )
}

fn parse_mkv_tag_items(tags_payload: &[u8]) -> R<Vec<MkvTagItem>> {
    let tag_children = walk_ebml(tags_payload, 0, tags_payload.len())?;
    let mut items = Vec::with_capacity(tag_children.len());
    for child in &tag_children {
        if child.id != TAG_ID {
            items.push(MkvTagItem::Other(ebml_reemit_verbatim(tags_payload, child)));
            continue;
        }
        let inner = walk_ebml(tags_payload, child.data_start, child.data_end)?;
        let mut scoped = false;
        let mut target_type_value: Option<u64> = None;
        let mut targets_extra: Vec<Vec<u8>> = Vec::new();
        if let Some(targets) = inner.iter().find(|elem| elem.id == TARGETS_ID) {
            let target_fields = walk_ebml(tags_payload, targets.data_start, targets.data_end)?;
            for field in &target_fields {
                if is_scoped_uid_id(field.id) {
                    if read_ebml_uint(tags_payload, field).is_some_and(|uid| uid != 0) {
                        scoped = true;
                        break;
                    }
                    targets_extra.push(ebml_reemit_verbatim(tags_payload, field));
                } else if field.id == TARGET_TYPE_VALUE_ID {
                    target_type_value = read_ebml_uint(tags_payload, field);
                } else {
                    targets_extra.push(ebml_reemit_verbatim(tags_payload, field));
                }
            }
        }
        if scoped {
            items.push(MkvTagItem::Scoped(ebml_reemit_verbatim(tags_payload, child)));
            continue;
        }
        let mut simple_tags = Vec::new();
        for simple in inner.iter().filter(|elem| elem.id == SIMPLE_TAG_ID) {
            let fields =
                walk_ebml(tags_payload, simple.data_start, simple.data_end).unwrap_or_default();
            let name = fields
                .iter()
                .find(|elem| elem.id == TAG_NAME_ID)
                .and_then(|elem| {
                    String::from_utf8(tags_payload[elem.data_start..elem.data_end].to_vec()).ok()
                });
            let value = fields
                .iter()
                .find(|elem| elem.id == TAG_STRING_ID)
                .and_then(|elem| {
                    String::from_utf8(tags_payload[elem.data_start..elem.data_end].to_vec()).ok()
                });
            if let (Some(name), Some(value)) = (name, value) {
                simple_tags.push(MkvSimpleTag {
                    name,
                    value,
                    raw: ebml_reemit_verbatim(tags_payload, simple),
                });
            }
        }
        items.push(MkvTagItem::Global(MkvGlobalTag {
            target_type_value,
            targets_extra,
            simple_tags,
        }));
    }
    Ok(items)
}

fn parse_mkv_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<MkvFileLayout> {
    let header = scan_ebml_elem_file(file, 0, file_len)?;
    if header.id != EBML_ID {
        return Err("The file does not start with the EBML header".into());
    }
    let top = scan_ebml_children_file(file, header.data_end, file_len)?;
    let segment = top
        .iter()
        .find(|elem| elem.id == SEGMENT_ID)
        .cloned()
        .ok_or_else(|| "The file carries no Segment element".to_owned())?;
    let children = scan_ebml_children_file(file, segment.data_start, segment.data_end)?;
    let tags_index = children.iter().position(|elem| elem.id == TAGS_ID);
    let info_index = children.iter().position(|elem| elem.id == INFO_ID);
    let info_bytes = match info_index {
        Some(idx) => {
            let info = &children[idx];
            Some(budget.read_exact_at(
                file,
                info.data_start,
                info.data_end - info.data_start,
                "Matroska Info element",
            )?)
        }
        None => None,
    };
    let info_title = info_bytes.as_deref().and_then(mkv_info_title);
    let tag_items = match tags_index {
        Some(idx) => {
            let tags = &children[idx];
            let tags_payload = budget.read_exact_at(
                file,
                tags.data_start,
                tags.data_end - tags.data_start,
                "Matroska Tags element",
            )?;
            parse_mkv_tag_items(&tags_payload)?
        }
        None => Vec::new(),
    };
    Ok(MkvFileLayout {
        segment,
        children,
        tags_index,
        info_index,
        info_bytes,
        info_title,
        tag_items,
    })
}

fn read_mkv_tags_file(file: &mut File, file_len: u64, budget: &IoBudget) -> R<TagMap> {
    let layout = parse_mkv_file(file, file_len, budget)?;
    let mut tags = TagMap::new();
    for item in &layout.tag_items {
        if let MkvTagItem::Global(global) = item {
            for simple in &global.simple_tags {
                if let Some(tag) = mkv_tag(&simple.name) {
                    if !tags.contains_key(tag) && !simple.value.is_empty() {
                        tags.insert(tag.to_owned(), simple.value.clone());
                    }
                }
            }
        }
    }
    if let Some(title) = &layout.info_title {
        if !tags.contains_key("title") {
            tags.insert("title".to_owned(), title.clone());
        }
    }
    Ok(tags)
}

fn build_simple_tag(name: &str, value: &str) -> Vec<u8> {
    let mut simple = Vec::new();
    simple.extend_from_slice(&ebml_elem(TAG_NAME_ID, name.as_bytes()));
    simple.extend_from_slice(&ebml_elem(TAG_STRING_ID, value.as_bytes()));
    ebml_elem(SIMPLE_TAG_ID, &simple)
}

/// Build an RFC 9559 Matroska `<Tag>` (`0x7373`) whose `<TargetTypeValue>`
/// (`0x68CA`) is wrapped inside the mandatory `<Targets>` (`0x63C0`) master
/// element.
fn build_global_tag(
    target_type_value: u64,
    targets_extra: &[Vec<u8>],
    simple_tags: &[Vec<u8>],
) -> Vec<u8> {
    let mut targets_body = Vec::new();
    targets_body.extend_from_slice(&ebml_elem(
        TARGET_TYPE_VALUE_ID,
        &uint_bytes(target_type_value),
    ));
    for extra in targets_extra {
        targets_body.extend_from_slice(extra);
    }
    let mut body = Vec::new();
    body.extend_from_slice(&ebml_elem(TARGETS_ID, &targets_body));
    for simple in simple_tags {
        body.extend_from_slice(simple);
    }
    ebml_elem(TAG_ID, &body)
}

fn rebuild_tags_for_write(
    layout: &MkvFileLayout,
    changes: &TagChanges,
) -> R<Option<Vec<u8>>> {
    let first_global = layout
        .tag_items
        .iter()
        .position(|item| matches!(item, MkvTagItem::Global(_)));
    let mut emitted: BTreeSet<&str> = BTreeSet::new();
    let mut body = Vec::new();

    for (idx, item) in layout.tag_items.iter().enumerate() {
        match item {
            MkvTagItem::Scoped(raw) | MkvTagItem::Other(raw) => {
                body.extend_from_slice(raw);
            }
            MkvTagItem::Global(global) => {
                let mut rebuilt_simples: Vec<Vec<u8>> = Vec::new();
                for st in &global.simple_tags {
                    match mkv_tag(&st.name) {
                        Some(tag) => match changes.get(tag) {
                            Some(TagChange::Set(value)) => {
                                if emitted.insert(tag) {
                                    let stored = if tag == "language" {
                                        normalize_language(value)?
                                    } else {
                                        value.clone()
                                    };
                                    rebuilt_simples
                                        .push(build_simple_tag(mkv_atom(tag), &stored));
                                }
                            }
                            Some(TagChange::Remove) => {}
                            None => {
                                rebuilt_simples.push(st.raw.clone());
                            }
                        },
                        None => rebuilt_simples.push(st.raw.clone()),
                    }
                }
                if Some(idx) == first_global {
                    for tag in TAGS {
                        if let Some(TagChange::Set(value)) = changes.get(tag) {
                            if !emitted.contains(tag)
                                && !(tag == "title" && layout.info_title.is_some())
                            {
                                let stored = if tag == "language" {
                                    normalize_language(value)?
                                } else {
                                    value.clone()
                                };
                                rebuilt_simples.push(build_simple_tag(mkv_atom(tag), &stored));
                                emitted.insert(tag);
                            }
                        }
                    }
                }
                if !rebuilt_simples.is_empty() {
                    let ttv = global.target_type_value.unwrap_or(50);
                    body.extend_from_slice(&build_global_tag(
                        ttv,
                        &global.targets_extra,
                        &rebuilt_simples,
                    ));
                }
            }
        }
    }

    if first_global.is_none() {
        let mut new_simples: Vec<Vec<u8>> = Vec::new();
        for tag in TAGS {
            if let Some(TagChange::Set(value)) = changes.get(tag) {
                if !(tag == "title" && layout.info_title.is_some()) {
                    let stored = if tag == "language" {
                        normalize_language(value)?
                    } else {
                        value.clone()
                    };
                    new_simples.push(build_simple_tag(mkv_atom(tag), &stored));
                }
            }
        }
        if !new_simples.is_empty() {
            body.extend_from_slice(&build_global_tag(50, &[], &new_simples));
        }
    }

    if body.is_empty() {
        Ok(None)
    } else {
        Ok(Some(ebml_elem(TAGS_ID, &body)))
    }
}

fn rebuild_tags_for_strip(layout: &MkvFileLayout) -> Option<Vec<u8>> {
    let mut body = Vec::new();
    for item in &layout.tag_items {
        if let MkvTagItem::Scoped(raw) = item {
            body.extend_from_slice(raw);
        }
    }
    if body.is_empty() {
        None
    } else {
        Some(ebml_elem(TAGS_ID, &body))
    }
}

struct MkvPositions {
    old: Vec<u64>,
    new: Vec<u64>,
}

impl MkvPositions {
    fn apply(&self, position: u64) -> u64 {
        let mut result = position;
        for index in 0..self.old.len() {
            if self.old[index] > position {
                break;
            }
            result = self.new[index] + (position - self.old[index]);
        }
        result
    }
}

fn mkv_positions(old: &[u64], lengths: &[u64]) -> MkvPositions {
    let mut new = Vec::with_capacity(old.len());
    let mut running = 0u64;
    for length in lengths {
        new.push(running);
        running += *length;
    }
    MkvPositions {
        old: old.to_vec(),
        new,
    }
}

enum MkvChildPlan {
    Keep(EbmlFileSpan),
    Replace(Option<Vec<u8>>),
    SeekHead(Vec<u8>),
    Cues(Vec<u8>),
}

fn rebuild_seekhead(head_payload: &[u8], positions: &MkvPositions, live: &[u32]) -> Vec<u8> {
    let seeks = walk_ebml(head_payload, 0, head_payload.len()).unwrap_or_default();
    let mut body = Vec::new();
    for seek in &seeks {
        if seek.id != SEEK_ID {
            body.extend_from_slice(&ebml_reemit_verbatim(head_payload, seek));
            continue;
        }
        let fields = walk_ebml(head_payload, seek.data_start, seek.data_end).unwrap_or_default();
        let target = fields
            .iter()
            .find(|field| field.id == SEEK_TARGET_ID)
            .and_then(|field| {
                let data = &head_payload[field.data_start..field.data_end];
                if data.len() == 4 {
                    Some(u32::from_be_bytes([data[0], data[1], data[2], data[3]]))
                } else {
                    None
                }
            });
        if target.is_some_and(|target| !live.contains(&target)) {
            continue;
        }
        let mut seek_body = Vec::new();
        for field in &fields {
            if field.id == SEEK_POSITION_ID {
                if let Some(old) = read_ebml_uint(head_payload, field) {
                    let shifted = positions.apply(old);
                    seek_body.extend_from_slice(&ebml_elem(SEEK_POSITION_ID, &uint_bytes(shifted)));
                } else {
                    seek_body.extend_from_slice(&ebml_reemit_verbatim(head_payload, field));
                }
            } else {
                seek_body.extend_from_slice(&ebml_reemit_verbatim(head_payload, field));
            }
        }
        body.extend_from_slice(&ebml_elem(SEEK_ID, &seek_body));
    }
    ebml_elem(SEEK_HEAD_ID, &body)
}

fn rebuild_cues(cues_payload: &[u8], positions: &MkvPositions) -> Vec<u8> {
    let points = walk_ebml(cues_payload, 0, cues_payload.len()).unwrap_or_default();
    let mut body = Vec::new();
    for point in &points {
        if point.id != CUE_POINT_ID {
            body.extend_from_slice(&ebml_reemit_verbatim(cues_payload, point));
            continue;
        }
        let fields = walk_ebml(cues_payload, point.data_start, point.data_end).unwrap_or_default();
        let mut point_body = Vec::new();
        for field in &fields {
            if field.id == CUE_TRACK_POSITIONS_ID {
                let inner =
                    walk_ebml(cues_payload, field.data_start, field.data_end).unwrap_or_default();
                let mut inner_body = Vec::new();
                for sub in &inner {
                    if sub.id == CUE_CLUSTER_POSITION_ID {
                        if let Some(old) = read_ebml_uint(cues_payload, sub) {
                            let shifted = positions.apply(old);
                            inner_body.extend_from_slice(&ebml_elem(
                                CUE_CLUSTER_POSITION_ID,
                                &uint_bytes(shifted),
                            ));
                        } else {
                            inner_body.extend_from_slice(&ebml_reemit_verbatim(cues_payload, sub));
                        }
                    } else {
                        inner_body.extend_from_slice(&ebml_reemit_verbatim(cues_payload, sub));
                    }
                }
                point_body.extend_from_slice(&ebml_elem(CUE_TRACK_POSITIONS_ID, &inner_body));
            } else {
                point_body.extend_from_slice(&ebml_reemit_verbatim(cues_payload, field));
            }
        }
        body.extend_from_slice(&ebml_elem(CUE_POINT_ID, &point_body));
    }
    ebml_elem(CUES_ID, &body)
}

fn rebuild_info(info_payload: &[u8], title: Option<&str>) -> Option<Vec<u8>> {
    let children = walk_ebml(info_payload, 0, info_payload.len()).ok()?;
    let mut body = Vec::new();
    let mut found = false;
    for child in &children {
        if child.id == TITLE_ID {
            found = true;
            if let Some(title) = title {
                body.extend_from_slice(&ebml_elem(TITLE_ID, title.as_bytes()));
            }
            continue;
        }
        body.extend_from_slice(&ebml_reemit(info_payload, child));
    }
    if !found {
        if let Some(title) = title {
            body.extend_from_slice(&ebml_elem(TITLE_ID, title.as_bytes()));
        }
    }
    if body.is_empty() {
        None
    } else {
        Some(ebml_elem(INFO_ID, &body))
    }
}

fn emit_mkv_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    layout: &MkvFileLayout,
    new_tags: Option<Vec<u8>>,
    new_info: Option<Vec<u8>>,
    replace_info: bool,
    budget: &IoBudget,
) -> R<u64> {
    let segment_start = layout.segment.data_start;
    let mut new_tags_opt = new_tags;
    let mut new_info_opt = new_info;
    let mut plans: Vec<MkvChildPlan> = Vec::with_capacity(layout.children.len());
    for (index, child) in layout.children.iter().enumerate() {
        if layout.tags_index == Some(index) {
            plans.push(MkvChildPlan::Replace(new_tags_opt.take()));
        } else if replace_info && layout.info_index == Some(index) {
            plans.push(MkvChildPlan::Replace(new_info_opt.take()));
        } else if child.id == SEEK_HEAD_ID {
            let payload = budget.read_exact_at(
                src,
                child.data_start,
                child.data_end - child.data_start,
                "Matroska SeekHead element",
            )?;
            plans.push(MkvChildPlan::SeekHead(payload));
        } else if child.id == CUES_ID {
            let payload = budget.read_exact_at(
                src,
                child.data_start,
                child.data_end - child.data_start,
                "Matroska Cues element",
            )?;
            plans.push(MkvChildPlan::Cues(payload));
        } else {
            plans.push(MkvChildPlan::Keep(child.clone()));
        }
    }

    let old: Vec<u64> = layout
        .children
        .iter()
        .map(|child| child.start - segment_start)
        .collect();
    let live: Vec<u32> = layout
        .children
        .iter()
        .enumerate()
        .filter(|(index, _)| !matches!(plans[*index], MkvChildPlan::Replace(None)))
        .map(|(_, child)| child.id)
        .collect();
    let mut lengths: Vec<u64> = layout
        .children
        .iter()
        .enumerate()
        .map(|(index, child)| match &plans[index] {
            MkvChildPlan::Keep(_) => child.data_end - child.start,
            MkvChildPlan::Replace(Some(body)) => body.len() as u64,
            MkvChildPlan::Replace(None) => 0,
            MkvChildPlan::SeekHead(_) | MkvChildPlan::Cues(_) => child.data_end - child.start,
        })
        .collect();
    for _ in 0..8 {
        let positions = mkv_positions(&old, &lengths);
        let mut settled = true;
        for (index, plan) in plans.iter().enumerate() {
            let length = match plan {
                MkvChildPlan::SeekHead(payload) => {
                    rebuild_seekhead(payload, &positions, &live).len() as u64
                }
                MkvChildPlan::Cues(payload) => rebuild_cues(payload, &positions).len() as u64,
                _ => lengths[index],
            };
            if length != lengths[index] {
                lengths[index] = length;
                settled = false;
            }
        }
        if settled {
            break;
        }
    }
    let positions = mkv_positions(&old, &lengths);
    let appended_tags = if layout.tags_index.is_none() {
        new_tags_opt
    } else {
        None
    };

    // Build final SeekHead / Cues buffers and exact total segment body length
    // before streaming a single Cluster byte to disk.
    let mut final_heads: BTreeMap<usize, Vec<u8>> = BTreeMap::new();
    let mut segment_body_len = 0u64;
    for (index, plan) in plans.iter().enumerate() {
        match plan {
            MkvChildPlan::Keep(span) => segment_body_len += span.data_end - span.start,
            MkvChildPlan::Replace(Some(rep)) => segment_body_len += rep.len() as u64,
            MkvChildPlan::Replace(None) => {}
            MkvChildPlan::SeekHead(payload) => {
                let rebuilt = rebuild_seekhead(payload, &positions, &live);
                segment_body_len += rebuilt.len() as u64;
                final_heads.insert(index, rebuilt);
            }
            MkvChildPlan::Cues(payload) => {
                let rebuilt = rebuild_cues(payload, &positions);
                segment_body_len += rebuilt.len() as u64;
                final_heads.insert(index, rebuilt);
            }
        }
    }
    if let Some(tags) = &appended_tags {
        segment_body_len += tags.len() as u64;
    }

    // Stream file in one bounded pass: EBML header + Segment header + children + trailing bytes.
    let mut written = budget.copy_range(src, dst, 0, layout.segment.start)?;
    let mut seg_hdr = Vec::with_capacity(16);
    ebml_write_id(&mut seg_hdr, SEGMENT_ID);
    ebml_write_size_u64(&mut seg_hdr, segment_body_len);
    dst.write_all(&seg_hdr)
        .map_err(|e| format!("Failed to write Matroska Segment header: {e}"))?;
    written += seg_hdr.len() as u64;

    for (index, plan) in plans.iter().enumerate() {
        match plan {
            MkvChildPlan::Keep(span) => {
                written += budget.copy_range(src, dst, span.start, span.data_end - span.start)?;
            }
            MkvChildPlan::Replace(Some(replacement)) => {
                dst.write_all(replacement)
                    .map_err(|e| format!("Failed to write Matroska element: {e}"))?;
                written += replacement.len() as u64;
            }
            MkvChildPlan::Replace(None) => {}
            MkvChildPlan::SeekHead(_) | MkvChildPlan::Cues(_) => {
                if let Some(rebuilt) = final_heads.get(&index) {
                    dst.write_all(rebuilt)
                        .map_err(|e| format!("Failed to write Matroska index: {e}"))?;
                    written += rebuilt.len() as u64;
                }
            }
        }
    }
    if let Some(tags) = &appended_tags {
        dst.write_all(tags)
            .map_err(|e| format!("Failed to write Matroska Tags: {e}"))?;
        written += tags.len() as u64;
    }
    if layout.segment.data_end < file_len {
        written += budget.copy_range(
            src,
            dst,
            layout.segment.data_end,
            file_len - layout.segment.data_end,
        )?;
    }
    Ok(written)
}

fn write_mkv_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    changes: &TagChanges,
    budget: &IoBudget,
) -> R<u64> {
    let layout = parse_mkv_file(src, file_len, budget)?;
    let new_tags = rebuild_tags_for_write(&layout, changes)?;
    let replace_info = layout.info_bytes.is_some() && changes.contains_key("title");
    let new_info = if replace_info {
        let info_bytes = layout.info_bytes.as_deref().unwrap_or(&[]);
        let title = match changes.get("title") {
            Some(TagChange::Set(value)) => Some(value.as_str()),
            Some(TagChange::Remove) => None,
            None => layout.info_title.as_deref(),
        };
        rebuild_info(info_bytes, title)
    } else {
        None
    };
    emit_mkv_stream(
        src,
        file_len,
        dst,
        &layout,
        new_tags,
        new_info,
        replace_info,
        budget,
    )
}

fn strip_mkv_stream(
    src: &mut File,
    file_len: u64,
    dst: &mut File,
    budget: &IoBudget,
) -> R<u64> {
    let layout = parse_mkv_file(src, file_len, budget)?;
    let has_global_tags = layout
        .tag_items
        .iter()
        .any(|item| matches!(item, MkvTagItem::Global(_)));
    if !has_global_tags && layout.info_title.is_none() {
        return budget.copy_range(src, dst, 0, file_len);
    }
    let new_tags = rebuild_tags_for_strip(&layout);
    let replace_info = layout.info_bytes.is_some() && layout.info_title.is_some();
    let new_info = if replace_info {
        layout
            .info_bytes
            .as_deref()
            .and_then(|bytes| rebuild_info(bytes, None))
    } else {
        None
    };
    emit_mkv_stream(
        src,
        file_len,
        dst,
        &layout,
        new_tags,
        new_info,
        replace_info,
        budget,
    )
}

// ---------------------------------------------------------------------------
// Sidecars
// ---------------------------------------------------------------------------

fn export_json(tags: &TagMap) -> String {
    let mut object = Map::new();
    object.insert("format".into(), json!(SIDECAR_MARKER));
    let mut inner = Map::new();
    for (key, value) in tags {
        inner.insert(key.clone(), json!(value));
    }
    object.insert("tags".into(), Value::Object(inner));
    format!(
        "{}\n",
        serde_json::to_string_pretty(&Value::Object(object)).expect("sidecar JSON serialises")
    )
}

fn escape_xml(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    for ch in value.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(ch),
        }
    }
    out
}

fn export_nfo(tags: &TagMap) -> String {
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<metadata>\n");
    for (key, value) in tags {
        out.push_str(&format!("  <{key}>{}</{key}>\n", escape_xml(value)));
    }
    out.push_str("</metadata>\n");
    out
}

fn unescape_xml(value: &str) -> String {
    let mut out = String::with_capacity(value.len());
    let mut rest = value;
    while let Some(at) = rest.find('&') {
        out.push_str(&rest[..at]);
        let after = &rest[at + 1..];
        let end = after.find(';').unwrap_or(0);
        let entity = &after[..end];
        match entity {
            "amp" => {
                out.push('&');
                rest = &after[end + 1..];
            }
            "lt" => {
                out.push('<');
                rest = &after[end + 1..];
            }
            "gt" => {
                out.push('>');
                rest = &after[end + 1..];
            }
            "quot" => {
                out.push('"');
                rest = &after[end + 1..];
            }
            "apos" => {
                out.push('\'');
                rest = &after[end + 1..];
            }
            _ => {
                let digits = if let Some(number) = entity.strip_prefix('#') {
                    if let Some(hex) = number.strip_prefix(&['x', 'X'][..]) {
                        Some((16, hex))
                    } else {
                        Some((10, number))
                    }
                } else if let Some(hex) = entity.strip_prefix(&['x', 'X'][..]) {
                    Some((16, hex))
                } else {
                    None
                };
                let mut replaced = false;
                if let Some((radix, digits)) = digits {
                    if let Ok(code) = u32::from_str_radix(digits, radix) {
                        if let Some(ch) = char::from_u32(code) {
                            out.push(ch);
                            replaced = true;
                        }
                    }
                }
                if replaced {
                    rest = &after[end + 1..];
                } else {
                    out.push('&');
                    rest = after;
                }
            }
        }
    }
    out.push_str(rest);
    out
}

fn import_json(text: &str) -> R<TagMap> {
    let value: Value =
        serde_json::from_str(text).map_err(|e| format!("The sidecar JSON does not parse: {e}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "The sidecar is not a recognized metadata sidecar".to_owned())?;
    for key in object.keys() {
        if key != "format" && key != "tags" {
            return Err(format!("Unknown sidecar field {key:?}"));
        }
    }
    let marker = object.get("format").and_then(Value::as_str);
    if marker != Some(SIDECAR_MARKER) && marker != Some(LEGACY_SIDECAR_MARKER) {
        return Err("The sidecar is not a recognized metadata sidecar".into());
    }
    let tags_value = object
        .get("tags")
        .ok_or_else(|| "The sidecar carries no tags object".to_owned())?;
    let tags_object = tags_value
        .as_object()
        .ok_or_else(|| "The sidecar tags object is malformed".to_owned())?;
    let mut tags = TagMap::new();
    for (key, value) in tags_object {
        if !TAGS.contains(&key.as_str()) {
            return Err(format!("Unknown sidecar tag {key:?}"));
        }
        let text = value
            .as_str()
            .ok_or_else(|| format!("The sidecar tag {key:?} must be text"))?;
        if !text.trim().is_empty() {
            tags.insert(key.clone(), text.to_owned());
        }
    }
    Ok(tags)
}

fn import_nfo(text: &str) -> R<TagMap> {
    let mut rest = text.trim_start();
    if rest.starts_with("<?") {
        let end = rest
            .find("?>")
            .ok_or("The sidecar XML declaration is unterminated")?;
        rest = rest[end + 2..].trim_start();
    }
    loop {
        if rest.starts_with("<!--") {
            let end = rest
                .find("-->")
                .ok_or("The sidecar comment is unterminated")?;
            rest = rest[end + 3..].trim_start();
            continue;
        }
        break;
    }
    let after_root = rest
        .strip_prefix("<metadata>")
        .ok_or_else(|| "The sidecar is not a recognized metadata sidecar".to_owned())?;
    let end = after_root
        .find("</metadata>")
        .ok_or_else(|| "The sidecar metadata element is unterminated".to_owned())?;
    let body = &after_root[..end];
    let mut rest = body.trim_start();
    let mut tags = TagMap::new();
    while !rest.is_empty() {
        if rest.starts_with("<!--") {
            let end = rest
                .find("-->")
                .ok_or("The sidecar comment is unterminated")?;
            rest = rest[end + 3..].trim_start();
            continue;
        }
        if !rest.starts_with('<') {
            return Err("The sidecar carries stray text between its elements".into());
        }
        let close = rest
            .find('>')
            .ok_or("The sidecar element is unterminated")?;
        let head = &rest[1..close];
        if head.starts_with('/') {
            return Err("The sidecar carries an unexpected closing element".into());
        }
        let name = head.split_whitespace().next().unwrap_or("");
        if name.is_empty()
            || !name
                .chars()
                .all(|ch| ch.is_ascii_alphanumeric() || ch == '_' || ch == '-')
        {
            return Err(format!("The sidecar carries the element {name:?}"));
        }
        if head.ends_with('/') {
            rest = rest[close + 1..].trim_start();
            continue;
        }
        let tag = if TAGS.contains(&name) {
            name
        } else {
            return Err(format!("Unknown sidecar tag {name:?}"));
        };
        let closer = format!("</{name}>");
        let text_end = rest[close + 1..]
            .find(&closer)
            .ok_or_else(|| "The sidecar element is unterminated".to_owned())?;
        let raw = &rest[close + 1..close + 1 + text_end];
        let value = unescape_xml(raw);
        let value = value.trim().to_owned();
        if !value.is_empty() {
            tags.insert(tag.to_owned(), value);
        }
        rest = rest[close + 1 + text_end + closer.len()..].trim_start();
    }
    Ok(tags)
}

fn read_sidecar(path: &Path) -> R<TagMap> {
    let ext = path
        .extension()
        .and_then(OsStr::to_str)
        .ok_or_else(|| format!("The sidecar {} has no extension", path.display()))?;
    let lowered = ext.to_ascii_lowercase();
    if lowered != "json" && lowered != "nfo" {
        return Err(format!(
            "The sidecar extension {lowered:?} is not supported; use .json or .nfo"
        ));
    }
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if lowered == "nfo" {
        import_nfo(&text)
    } else {
        import_json(&text)
    }
}

fn write_sidecar(path: &Path, format: &str, tags: &TagMap) -> R<()> {
    let text = match format {
        "json" => export_json(tags),
        "nfo" => export_nfo(tags),
        _ => return Err(format!("Unknown sidecar format {format:?}")),
    };
    write_bytes_atomically(path, text.as_bytes())
}

fn resolve_sidecar_target(sidecar: &Path, options: &Options) -> R<(PathBuf, String)> {
    match sidecar.extension().and_then(OsStr::to_str) {
        Some(ext) => match ext.to_ascii_lowercase().as_str() {
            "json" => Ok((sidecar.to_path_buf(), "json".to_owned())),
            "nfo" => Ok((sidecar.to_path_buf(), "nfo".to_owned())),
            other => Err(format!(
                "The sidecar extension {other:?} is not supported; use .json or .nfo"
            )),
        },
        None => {
            let format = options.sidecar_format.clone();
            let ext = if format == "nfo" { "nfo" } else { "json" };
            Ok((sidecar.with_extension(ext), format))
        }
    }
}

#[cfg(test)]
mod unit_tests {
    use super::*;
    use crate::memory_budget::{BudgetPolicy, Ceiling, MemoryCapacity, ResourceMode};

    #[test]
    fn io_budget_respects_standard_performance_and_yolo_policies() {
        let cap = MemoryCapacity::new(32 << 30, 24 << 30, 0, 0, false);

        let std_budget = IoBudget::from_policy(BudgetPolicy::new(ResourceMode::Standard, cap));
        assert_eq!(std_budget.max_metadata_bytes, 16 << 30);
        assert_eq!(std_budget.chunk_bytes, 1 << 20);

        let tight = IoBudget::from_policy(BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            cap,
            memory_budget::DEFAULT_RESERVE_BYTES,
            Ceiling::Bytes(64 << 10),
        ));
        assert_eq!(tight.max_metadata_bytes, 64 << 10);
        assert!(tight.chunk_bytes <= 16 << 10);
        assert!(tight.check_allocation(128 << 10, "test block").is_err());

        let perf_budget =
            IoBudget::from_policy(BudgetPolicy::new(ResourceMode::Performance, cap));
        assert_eq!(perf_budget.max_metadata_bytes, 30 << 30);

        let yolo_budget = IoBudget::from_policy(BudgetPolicy::with_ceiling(
            ResourceMode::Yolo,
            cap,
            memory_budget::DEFAULT_RESERVE_BYTES,
            Ceiling::Bytes(64 << 10),
        ));
        assert_eq!(yolo_budget.max_metadata_bytes, UNBOUNDED_CEILING);
        assert_eq!(
            yolo_budget.chunk_bytes,
            memory_budget::YOLO_DELIVERY_CHUNK_BYTES
        );
        assert!(yolo_budget.check_allocation(128 << 10, "test block").is_ok());
    }

    #[test]
    fn quicktime_udta_decodes_iso_lang_multilang_ascii_and_utf16_bom() {
        // Standard QuickTime English (0x15C7) UTF-8.
        let mut eng = Vec::new();
        eng.extend_from_slice(&5u16.to_be_bytes());
        eng.extend_from_slice(&0x15C7u16.to_be_bytes());
        eng.extend_from_slice(b"Hello");
        assert_eq!(mp4_quicktime_value(&eng).as_deref(), Some("Hello"));

        // Multi-language ASCII must not be misclassified as UTF-16BE.
        let mut multi = eng.clone();
        multi.extend_from_slice(&7u16.to_be_bytes());
        multi.extend_from_slice(&0x1A45u16.to_be_bytes());
        multi.extend_from_slice(b"Bonjour");
        assert_eq!(mp4_quicktime_value(&multi).as_deref(), Some("Hello"));

        // UTF-16BE with BOM.
        let mut utf16 = Vec::new();
        utf16.extend_from_slice(&6u16.to_be_bytes());
        utf16.extend_from_slice(&0x15C7u16.to_be_bytes());
        utf16.extend_from_slice(&[0xFE, 0xFF, 0x00, b'H', 0x00, b'i']);
        assert_eq!(mp4_quicktime_value(&utf16).as_deref(), Some("Hi"));
    }

    #[test]
    fn mpeg_layer1_padding_uses_four_byte_slot() {
        // MPEG-1 (version=3), Layer I (layer=3), 128 kbps (index=4), 44100 Hz (index=0).
        // Unpadded: (12 * 128000 / 44100) * 4 = 34 * 4 = 136 bytes.
        // Padded:   (12 * 128000 / 44100 + 1) * 4 = 35 * 4 = 140 bytes.
        let unpadded = [0xFF, 0xFE, 0x40, 0x00];
        let padded = [0xFF, 0xFE, 0x42, 0x00];
        assert_eq!(mpeg_frame_header_bytes(&unpadded).unwrap().length, 136);
        assert_eq!(mpeg_frame_header_bytes(&padded).unwrap().length, 140);
    }

    #[test]
    fn id3v22_decodes_encoding_byte_for_text_and_comm() {
        // Latin-1 (0x00) TT2 payload.
        assert_eq!(
            decode_frame_text("title", b"\x00Legacy Title", 2).as_deref(),
            Some("Legacy Title")
        );
        // UTF-16LE with BOM (0x01) TT2 payload.
        let mut u16_title = vec![0x01, 0xFF, 0xFE];
        for ch in "Hi".encode_utf16() {
            u16_title.extend_from_slice(&ch.to_le_bytes());
        }
        assert_eq!(decode_frame_text("title", &u16_title, 2).as_deref(), Some("Hi"));
        // ID3v2.2 COM frame: enc(0) + lang("eng") + desc("desc\0") + comment("Note").
        assert_eq!(
            decode_frame_text("comment", b"\x00engdesc\x00Note", 2).as_deref(),
            Some("Note")
        );
    }

    #[test]
    fn id3v22_pic_converts_to_apic_for_jpeg_png_gif_and_link() {
        // JPEG front cover with ISO-8859-1 description.
        let mut jpg_pic = vec![0x00, b'J', b'P', b'G', 0x03];
        jpg_pic.extend_from_slice(b"Cover\0");
        jpg_pic.extend_from_slice(&[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10]);
        let apic = convert_v22_pic_to_apic(&jpg_pic).expect("JPG PIC converts");
        assert_eq!(apic[0], 0x00);
        assert_eq!(&apic[1..12], b"image/jpeg\0");
        assert_eq!(apic[12], 0x03);
        assert_eq!(&apic[13..19], b"Cover\0");
        assert_eq!(&apic[19..], &[0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10]);

        // PNG with UTF-16LE description.
        let mut png_pic = vec![0x01, b'P', b'N', b'G', 0x04, 0xFF, 0xFE, b'A', 0x00, 0x00, 0x00];
        png_pic.extend_from_slice(&[0x89, 0x50, 0x4E, 0x47]);
        let png_apic = convert_v22_pic_to_apic(&png_pic).expect("PNG PIC converts");
        assert_eq!(png_apic[0], 0x01);
        assert_eq!(&png_apic[1..11], b"image/png\0");
        assert_eq!(&png_apic[11..], &png_pic[4..]);

        // External URL link ("-->") per ID3v2.2 §4.15.
        let link_pic = b"\x00-->\x03\x00https://example.com/art.jpg";
        let link_apic = convert_v22_pic_to_apic(link_pic).expect("URL PIC converts");
        assert_eq!(&link_apic[1..5], b"-->\0");
        assert_eq!(&link_apic[5..], &link_pic[4..]);

        // Truncated PIC payload returns None so caller retains v2.2 instead of corrupting.
        assert!(convert_v22_pic_to_apic(&[0x00, b'J', b'P', b'G']).is_none());
    }

    #[test]
    fn id3v22_standard_frame_mapping_covers_common_frames_and_guards_incompatible() {
        assert_eq!(v22_to_v24("TCM"), Some("TCOM"));
        assert_eq!(v22_to_v24("TPA"), Some("TPOS"));
        assert_eq!(v22_to_v24("TBP"), Some("TBPM"));
        assert_eq!(v22_to_v24("ULT"), Some("USLT"));
        assert_eq!(v22_to_v24("GEO"), Some("GEOB"));
        assert_eq!(v22_to_v24("TP2"), Some("TPE2"));
        assert_eq!(v22_to_v24("IPL"), Some("TIPL"));
        assert_eq!(v22_to_v24("TCP"), Some("TCMP"));
        // Incompatible binary payloads or unknown frames must not be blindly renamed.
        assert_eq!(v22_to_v24("CRM"), None);
        assert_eq!(v22_to_v24("RVA"), None);
        assert_eq!(v22_to_v24("EQU"), None);
        assert_eq!(v22_to_v24("LNK"), None);
        assert_eq!(v22_to_v24("XYZ"), None);
    }

    #[test]
    fn batch_worker_count_respects_r4_topology_and_r16_modes() {
        let mk = |mode: ResourceMode, cores: usize| memory_budget::RuntimeLimits {
            mode,
            cpu_cores: cores,
            parallel_encodes: if mode.is_yolo() { cores } else { 2 },
            queue_memory_capped: !mode.is_yolo(),
            replay_ring_bytes: 256 << 20,
            io_chunk_bytes: 1 << 20,
            io_sync_each_chunk: !mode.is_yolo(),
            accelerators_uncapped: mode.is_yolo(),
            software_caps_lifted: mode.is_yolo(),
        };

        // Single task or single core stays 1 (no oversubscription).
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Standard, 16), 1), 1);
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Standard, 1), 10), 1);
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Yolo, 1), 10), 1);

        // Multi-core Standard uses multicore by default (>= 2, half cores on >=4-core hosts).
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Standard, 2), 8), 2);
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Standard, 4), 8), 2);
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Standard, 8), 16), 4);
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Standard, 16), 32), 8);
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Standard, 16), 3), 3);

        // Performance scales up while leaving 1 core headroom on >=3-core hosts.
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Performance, 8), 16), 7);
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Performance, 16), 32), 15);

        // YOLO maxes out all available cores without exceeding task count.
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Yolo, 8), 16), 8);
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Yolo, 16), 32), 16);
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Yolo, 16), 5), 5);
    }

    #[test]
    fn run_batch_indexed_is_concurrent_deterministic_and_reports_lowest_error() {
        use std::collections::HashSet;
        use std::time::Duration;

        let sources: Vec<PathBuf> = (0..8).map(|i| PathBuf::from(format!("f{i}.wav"))).collect();
        let seen_threads = Mutex::new(HashSet::new());
        let results = run_batch_indexed(&sources, 4, |idx, path| {
            seen_threads
                .lock()
                .unwrap()
                .insert(std::thread::current().id());
            // Reverse sleep delays so later indices finish before earlier indices.
            std::thread::sleep(Duration::from_millis(((8 - idx) * 6) as u64));
            Ok(json!({ "idx": idx, "path": path.display().to_string() }))
        })
        .expect("batch succeeds");

        assert_eq!(results.len(), 8);
        for (idx, item) in results.iter().enumerate() {
            assert_eq!(item["idx"], json!(idx), "deterministic index ordering");
            assert_eq!(item["path"], json!(format!("f{idx}.wav")));
        }
        assert!(
            seen_threads.lock().unwrap().len() >= 2,
            "multicore batch must execute across multiple worker threads"
        );

        // Index 2 fails slowly while index 4 fails immediately: lowest failing index (Source 3) must win.
        let err = run_batch_indexed(&sources, 4, |idx, _| {
            if idx == 2 {
                std::thread::sleep(Duration::from_millis(30));
                return Err("slow fail".into());
            }
            if idx == 4 {
                return Err("fast fail".into());
            }
            Ok(json!({ "idx": idx }))
        })
        .expect_err("failing batch returns error");
        assert_eq!(err, "Source 3: slow fail");
    }
}
