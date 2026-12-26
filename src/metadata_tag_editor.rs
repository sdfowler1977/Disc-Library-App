//! Media metadata tag editor and sidecar exporter.
//!
//! Inspect, write, strip, export_sidecar and import_sidecar share the same
//! readers and staged writers. WAV, AIFF, FLAC, Ogg Opus, WavPack, MPEG audio,
//! ISO movie and Matroska containers keep their encoded media streams. The
//! movie writer relocates chunk and fragment references. Matroska positions
//! and checksums are rebuilt after tag edits.
//!
//! Scalar writes merge only the named tags. Null or blank removes a tag and
//! an explicit keep overrides a saved default. Encoding and operator fields
//! are scrubbed on publication. Extended JSON inventories carry repeated
//! FLAC comments and embedded pictures or ordered Matroska tag trees. These
//! replace their full inventories on import, so the scalar projection never
//! flattens distinct values. Preview stages the same edits without publishing.

use crate::memory_budget::{self, BudgetPolicy, UNBOUNDED_CEILING};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs::{self, File, FileTimes, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::SystemTime;

type R<T> = Result<T, String>;

include!("metadata_tag_editor/resources.rs");

/// The canonical tags this editor moves between containers.
const TAGS: [&str; 28] = [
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
    "album_artist",
    "composer",
    "conductor",
    "disc",
    "subtitle",
    "grouping",
    "publisher",
    "bpm",
    "isrc",
    "catalog_number",
    "lyrics",
    "network",
    "synopsis",
    "sort_title",
    "sort_artist",
    "sort_album",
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
        retain(len.saturating_mul(8), label)?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(size)
            .map_err(|_| format!("Failed to allocate {size} bytes for the {label}"))?;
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
        for chunk in buf.chunks_mut(self.chunk_bytes) {
            check_cancelled()?;
            file.read_exact(chunk)
                .map_err(|e| format!("Failed to read the {label}: {e}"))?;
        }
        Ok(buf)
    }

    fn copy_range(&self, src: &mut File, dst: &mut File, offset: u64, mut len: u64) -> R<u64> {
        if len == 0 {
            return Ok(0);
        }
        src.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Failed to seek source stream: {e}"))?;
        let buf_len = (len.min(self.chunk_bytes as u64)).max(1) as usize;
        let _window = Reservation::new(buf_len as u64, "streaming buffer")?;
        let mut buf = Vec::new();
        buf.try_reserve_exact(buf_len)
            .map_err(|_| format!("Failed to allocate {buf_len} bytes for streaming I/O"))?;
        buf.resize(buf_len, 0);
        let mut copied = 0u64;
        while len > 0 {
            check_cancelled()?;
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
    let mut buf = Vec::new();
    buf.try_reserve_exact(want)
        .map_err(|_| "Cannot allocate media header")?;
    buf.resize(want, 0);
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
    Aiff,
    Opus,
    Packed,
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
            Container::Aiff => "aiff",
            Container::Opus => "opus",
            Container::Packed => "wv",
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
            Container::Aiff => "aiff",
            Container::Opus => "opus",
            Container::Packed => "wv",
            Container::Flac => "flac",
            Container::Mp3 => "mp3",
            Container::Mp4 | Container::M4a | Container::Mov => "mp4",
            Container::Mkv | Container::Webm => "matroska",
        }
    }

    fn from_extension(ext: &str) -> Option<Container> {
        Some(match ext.to_ascii_lowercase().as_str() {
            "wav" => Container::Wav,
            "aiff" | "aif" | "aifc" => Container::Aiff,
            "opus" | "ogg" => Container::Opus,
            "wv" => Container::Packed,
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
                    "title"
                        | "artist"
                        | "album"
                        | "date"
                        | "genre"
                        | "comment"
                        | "copyright"
                        | "album_artist"
                        | "composer"
                        | "subtitle"
                        | "grouping"
                        | "publisher"
                        | "isrc"
                        | "synopsis"
                )
            }
            Container::Flac
            | Container::Mp3
            | Container::Aiff
            | Container::Opus
            | Container::Packed => matches!(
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
                    | "album_artist"
                    | "composer"
                    | "conductor"
                    | "disc"
                    | "subtitle"
                    | "grouping"
                    | "publisher"
                    | "bpm"
                    | "isrc"
                    | "catalog_number"
                    | "lyrics"
                    | "network"
                    | "synopsis"
                    | "sort_title"
                    | "sort_artist"
                    | "sort_album"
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
                    | "album_artist"
                    | "composer"
                    | "conductor"
                    | "disc"
                    | "subtitle"
                    | "grouping"
                    | "publisher"
                    | "bpm"
                    | "isrc"
                    | "catalog_number"
                    | "lyrics"
                    | "network"
                    | "synopsis"
                    | "sort_title"
                    | "sort_artist"
                    | "sort_album"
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
    detect_as(path, path, budget)
}

fn detect_as(bytes: &Path, path: &Path, budget: &IoBudget) -> R<(Container, u64)> {
    let file_name = path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| path.display().to_string());
    let ext = path
        .extension()
        .and_then(OsStr::to_str)
        .ok_or_else(|| {
            format!(
                "The file {file_name} has no extension; supported: wav, flac, mp3, mp4, m4a, mov, mkv, webm, opus, ogg (Opus), aif, aiff, aifc, wv"
            )
        })?;
    let container = Container::from_extension(ext).ok_or_else(|| {
        format!(
            "The extension {ext:?} is not a supported metadata container; supported: wav, flac, mp3, mp4, m4a, mov, mkv, webm, opus, ogg (Opus), aif, aiff, aifc, wv"
        )
    })?;
    let mut file = File::open(bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let file_len = file
        .metadata()
        .map_err(|e| format!("{}: {e}", path.display()))?
        .len();
    let head = read_prefix(&mut file, file_len, 64)?;
    match container {
        Container::Opus | Container::Packed | Container::Aiff => {
            if sniff_container(&head) != Some(container) {
                return Err(format!(
                    "The {file_name} header does not match its extension"
                ));
            }
            if container == Container::Aiff
                && ext.eq_ignore_ascii_case("aifc")
                && &head[8..12] != b"AIFC"
            {
                return Err("An .aifc file requires a compressed-form header".into());
            }
        }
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
                    &file_name, other, container, &mut file, file_len, budget,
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
    if bytes.starts_with(b"FORM") && matches!(bytes.get(8..12), Some(b"AIFF" | b"AIFC")) {
        return Some(Container::Aiff);
    }
    if bytes.starts_with(b"OggS") {
        return Some(Container::Opus);
    }
    if bytes.starts_with(b"wvpk") {
        return Some(Container::Packed);
    }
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
        Container::Aiff | Container::Opus | Container::Packed => format!(
            "The {file_name} file has a {} header but a .{} extension",
            other.name(),
            expected.name()
        ),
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
    if spans.iter().filter(|s| s.ty == *b"moov").count() != 1
        || !spans
            .iter()
            .any(|s| s.ty == *b"mdat" && s.end > s.start + s.header)
    {
        return Err("Expected one movie box and nonempty media data".into());
    }
    if container == Container::M4a {
        for movie in spans.iter().filter(|s| s.ty == *b"moov") {
            for track in scan_mp4_boxes_file(file, movie.start + movie.header, movie.end)? {
                if track.ty != *b"trak" {
                    continue;
                }
                for media in scan_mp4_boxes_file(file, track.start + track.header, track.end)? {
                    if media.ty != *b"mdia" {
                        continue;
                    }
                    for handler in scan_mp4_boxes_file(file, media.start + media.header, media.end)?
                    {
                        if handler.ty != *b"hdlr" {
                            continue;
                        }
                        if handler.end - handler.start < handler.header + 12
                            || read_at_exact::<4>(file, handler.start + handler.header + 8)?
                                == *b"vide"
                        {
                            return Err("A video track cannot be relabelled as M4A audio".into());
                        }
                    }
                }
            }
        }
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
                | "fields"
                | "extended"
                | "preview"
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
            if value.as_object().is_some_and(|o| {
                o.len() == 1 && o.get("mode").and_then(Value::as_str) == Some("keep")
            }) {
                changes.remove(key);
                continue;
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
            if matches!(tag, "track" | "disc" | "season" | "episode") {
                return Ok(TagChange::Set(parse_tag_number(tag, trimmed)?));
            }
            if tag == "bpm" {
                let bpm = trimmed
                    .parse::<u32>()
                    .map_err(|_| format!("The bpm tag {trimmed:?} must be a whole number"))?;
                return Ok(TagChange::Set(bpm.to_string()));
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

/// Validate a numeric tag (`track`, `disc`, `season`, `episode`, or `bpm`)
/// using the same whole-number / `count/total` rule enforced on `write`, so
/// persisted settings defaults can be checked before writing `studio.json`.
pub fn validate_tag_number(tag: &str, text: &str) -> R<String> {
    if tag == "bpm" {
        let bpm = text
            .trim()
            .parse::<u32>()
            .map_err(|_| format!("The bpm tag {text:?} must be a whole number"))?;
        return Ok(bpm.to_string());
    }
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
    if input.get("source").is_some() && input.get("sources").is_some() {
        return Err("Provide either source or sources, never both".into());
    }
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
                    "The output extension {ext:?} is not a supported metadata container; supported: wav, flac, mp3, mp4, m4a, mov, mkv, webm, opus, ogg (Opus), aif, aiff, aifc, wv"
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
    operation_cancellable(input, Arc::new(AtomicBool::new(false)))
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
    operation_with_cancellation(input, explicit, saved_defaults, None)
}

/// An interop cancellation applies to this request and all its batch workers.
pub fn operation_with_cancellation(
    input: &Value,
    explicit: &Map<String, Value>,
    saved_defaults: &Map<String, Value>,
    cancel: Option<Arc<AtomicBool>>,
) -> R<Value> {
    let explicit_tags = explicit.get("tags").and_then(Value::as_object);
    let mut default_tags = BTreeSet::new();
    for tag in TAGS {
        let is_saved = saved_defaults.contains_key(tag);
        let is_explicit =
            explicit.contains_key(tag) || explicit_tags.is_some_and(|tags| tags.contains_key(tag));
        if is_saved && !is_explicit {
            default_tags.insert(tag.to_owned());
        }
    }
    run_operation(input, &default_tags, cancel.unwrap_or_default())
}

fn batch_worker_count_for(limits: memory_budget::RuntimeLimits, task_count: usize) -> usize {
    if task_count <= 1 {
        return 1;
    }
    let cores = limits.cpu_cores.max(1);
    let budget_workers = match limits.mode {
        memory_budget::ResourceMode::Yolo => cores.max(limits.parallel_encodes),
        memory_budget::ResourceMode::Performance => cores
            .saturating_sub(1)
            .max(limits.parallel_encodes)
            .min(cores),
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
            Some(p) if !p.as_os_str().is_empty() => fs::canonicalize(p).unwrap_or_else(|_| {
                std::env::current_dir()
                    .map(|cwd| cwd.join(p))
                    .unwrap_or_else(|_| p.to_path_buf())
            }),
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
fn run_batch_indexed<T: Send, F>(sources: &[PathBuf], workers: usize, task: F) -> R<Vec<T>>
where
    F: Fn(usize, &Path) -> R<T> + Sync,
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

    let slots: Vec<Mutex<Option<R<T>>>> = (0..batch).map(|_| Mutex::new(None)).collect();
    let next_index = AtomicUsize::new(0);
    let failed = AtomicBool::new(false);
    let space = CURRENT.with_borrow(Clone::clone);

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
                let outcome = in_workspace(space.clone(), || task(index, &sources[index]));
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

include!("metadata_tag_editor/request.rs");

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
    engine: &ContainerCodecLease,
    container: Container,
    written_path: &Path,
    changes: &TagChanges,
    budget: &IoBudget,
) -> R<TagMap> {
    let tags = engine.read_tags(written_path, budget).map_err(|error| {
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
    engine: &ContainerCodecLease,
    container: Container,
    stripped_path: &Path,
    present: &TagMap,
    budget: &IoBudget,
) -> R<TagMap> {
    let tags = engine.read_tags(stripped_path, budget).map_err(|error| {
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
    if container.family() == "mp4" && matches!(tag, "track" | "disc") && !expected.contains('/') {
        return actual.starts_with(&format!("{expected}/"));
    }
    false
}

/// The value a container stores for a tag: only containers that drop a slash
/// total on numeric tags (`season`/`episode` on MP4-family)
/// normalize to the leading number; all text tags are stored verbatim.
fn stored_tag_value(container: Container, tag: &str, value: &str) -> String {
    match (container, tag) {
        (Container::Mp4 | Container::M4a | Container::Mov, "season" | "episode") => {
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
            .read(true)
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

// Per-container format implementations are bound on demand via
// `ContainerCodecEngine` (`resources.rs`) and executed exclusively through
// `ContainerCodecLease` in `request.rs`.
include!("metadata_tag_editor/audio.rs");
include!("metadata_tag_editor/interleaved.rs");
include!("metadata_tag_editor/opus.rs");
include!("metadata_tag_editor/packed.rs");
include!("metadata_tag_editor/mpeg.rs");
include!("metadata_tag_editor/movie.rs");
include!("metadata_tag_editor/segment.rs");
include!("metadata_tag_editor/interchange.rs");
include!("metadata_tag_editor/publication.rs");

// ---------------------------------------------------------------------------
// Sidecars
// ---------------------------------------------------------------------------

#[derive(serde::Serialize)]
struct JsonSidecar<'a> {
    format: &'static str,
    tags: &'a TagMap,
    #[serde(skip_serializing_if = "Option::is_none")]
    fields: Option<&'a Value>,
}

fn import_json(text: &str) -> R<(TagMap, Option<Value>)> {
    // Compact lists and maps can occupy much more than their wire length.
    // Charge their structural tokens before constructing the JSON tree.
    let mut quoted = false;
    let mut escaped = false;
    let mut nodes = 0u64;
    for chunk in text.as_bytes().chunks(16384) {
        check_cancelled()?;
        for &byte in chunk {
            match byte {
                _ if escaped => escaped = false,
                b'\\' if quoted => escaped = true,
                b'"' => quoted = !quoted,
                b'{' | b'[' | b',' | b':' if !quoted => nodes += 1,
                _ => {}
            }
        }
    }
    retain(nodes.saturating_mul(256), "sidecar JSON tree")?;
    let mut value: Value =
        serde_json::from_str(text).map_err(|e| format!("The sidecar JSON does not parse: {e}"))?;
    let object = value
        .as_object()
        .ok_or_else(|| "The sidecar is not a recognized metadata sidecar".to_owned())?;
    for key in object.keys() {
        if key != "format" && key != "tags" && key != "fields" {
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
    let fields = value.get_mut("fields").map(Value::take);
    if fields
        .as_ref()
        .is_some_and(|inventory| !inventory.is_object())
    {
        return Err("The sidecar fields must be an object".into());
    }
    Ok((tags, fields))
}

fn read_sidecar(path: &Path, budget: &IoBudget) -> R<(TagMap, Option<Value>, FileState)> {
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
    let before = FileState::source(path)?;
    let mut file = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let len = file.metadata().map_err(|e| e.to_string())?.len();
    let bytes = budget.read_exact_at(&mut file, 0, len, "sidecar text and parsed fields")?;
    if file.read(&mut [0u8]).map_err(|e| e.to_string())? != 0 {
        return Err("The sidecar changed during import".into());
    }
    let text = String::from_utf8(bytes).map_err(|_| "The sidecar must be UTF-8")?;
    let (tags, fields) = if lowered == "nfo" {
        (import_nfo(&text)?, None)
    } else {
        import_json(&text)?
    };
    if FileState::source(path)? != before {
        return Err(format!("{} changed during import", path.display()));
    }
    Ok((tags, fields, before))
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
    fn late_creation_protects_media_and_sidecars_even_after_validation() {
        let dir = std::env::temp_dir().join(format!("publication-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        for name in ["destination.wav", "inventory.json", "library.nfo"] {
            let target = dir.join(name);
            let (mut stage, mut file) = StagedFile::create(&target, false).unwrap();
            file.write_all(b"editor data").unwrap();
            stage.seal(file).unwrap();
            stage.validate().unwrap();
            fs::write(&target, b"competing data").unwrap();
            assert!(stage.publish().is_err());
            assert_eq!(fs::read(&target).unwrap(), b"competing data");
            let temporary = stage.temporary.clone();
            drop(stage);
            assert!(!temporary.exists());
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn stale_import_snapshot_prevents_publication() {
        let dir = std::env::temp_dir().join(format!("staged-import-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        let source = dir.join("source.wav");
        let sidecar = dir.join("album.json");
        fs::write(&source, b"unchanged").unwrap();
        fs::write(&sidecar, b"first").unwrap();
        let original = FileState::source(&source).unwrap();
        let imported = Some((sidecar.clone(), FileState::source(&sidecar).unwrap()));
        let (mut stage, mut file) = StagedFile::create(&source, true).unwrap();
        file.write_all(b"staged edit").unwrap();
        stage.seal(file).unwrap();
        let edit = Edit {
            source: source.clone(),
            original,
            imported,
            outputs: vec![stage],
            result: Value::Null,
        };
        edit.validate().unwrap();
        fs::write(&sidecar, b"changed during staging").unwrap();
        let error = publish_edits(vec![edit]).unwrap_err();
        assert!(error.contains("changed during import"), "{error}");
        assert_eq!(fs::read(&source).unwrap(), b"unchanged");
        fs::remove_dir_all(&dir).unwrap();
    }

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

        let perf_budget = IoBudget::from_policy(BudgetPolicy::new(ResourceMode::Performance, cap));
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
        assert!(yolo_budget
            .check_allocation(128 << 10, "test block")
            .is_ok());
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
        assert_eq!(
            decode_frame_text("title", &u16_title, 2).as_deref(),
            Some("Hi")
        );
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
        let mut png_pic = vec![
            0x01, b'P', b'N', b'G', 0x04, 0xFF, 0xFE, b'A', 0x00, 0x00, 0x00,
        ];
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
        assert_eq!(
            batch_worker_count_for(mk(ResourceMode::Standard, 16), 32),
            8
        );
        assert_eq!(batch_worker_count_for(mk(ResourceMode::Standard, 16), 3), 3);

        // Performance scales up while leaving 1 core headroom on >=3-core hosts.
        assert_eq!(
            batch_worker_count_for(mk(ResourceMode::Performance, 8), 16),
            7
        );
        assert_eq!(
            batch_worker_count_for(mk(ResourceMode::Performance, 16), 32),
            15
        );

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

    #[test]
    fn on_demand_codec_engines_load_per_family_use_crc_tables_and_reclaim_on_drop() {
        let _lock = crate::overrides::test_env_lock();
        let opus_key = codec_module_key_for_family("opus").unwrap();
        let mkv_key = codec_module_key_for_family("matroska").unwrap();
        let mp4_key = codec_module_key_for_family("mp4").unwrap();

        let rec_before = codec_engine_reclamations();
        let (ogg_before, ebml_before) = codec_crc_table_hits();

        // 1. Acquiring Opus loads ONLY the Opus codec engine (not MKV or MP4)
        //    and routes Ogg CRC-32 through its loaded 256-entry lookup table.
        {
            let opus = acquire_container_engine(Container::Opus).expect("load opus engine");
            assert!(memory_budget::is_module_loaded_shared(opus_key));
            assert!(!memory_budget::is_module_loaded_shared(mkv_key));
            assert!(!memory_budget::is_module_loaded_shared(mp4_key));
            assert!(opus.supports_tag("title"));
            assert!(!opus.supports_tag("show"));

            let sample = b"OggS\x00\x02sample-opus-page-payload-0123456789";
            let expected_bitwise = {
                let mut crc = 0u32;
                for &byte in sample {
                    crc ^= (byte as u32) << 24;
                    for _ in 0..8 {
                        crc = (crc << 1)
                            ^ if crc & 0x8000_0000 != 0 {
                                0x04c1_1db7
                            } else {
                                0
                            };
                    }
                }
                crc
            };
            let via_engine = with_active_engine(&opus.engine, || ogg_crc(sample));
            assert_eq!(via_engine, expected_bitwise);
            assert!(codec_crc_table_hits().0 > ogg_before);
        }
        assert!(
            !memory_budget::is_module_loaded_shared(opus_key),
            "opus codec engine must unload when last lease drops"
        );
        assert!(
            codec_engine_reclamations() > rec_before,
            "opus codec engine drop must reclaim heap allocations"
        );

        // 2. Acquiring Matroska loads ONLY the Matroska engine and routes EBML
        //    CRC-32 through its loaded 256-entry lookup table.
        let rec_mid = codec_engine_reclamations();
        {
            let mkv = acquire_container_engine(Container::Mkv).expect("load mkv engine");
            assert!(memory_budget::is_module_loaded_shared(mkv_key));
            assert!(!memory_budget::is_module_loaded_shared(opus_key));
            assert!(mkv.supports_tag("show"));
            assert!(mkv.supports_tag("language"));

            let sample = b"EBML-matroska-segment-payload-9876543210";
            let expected_bitwise = {
                let mut crc = !0u32;
                for &byte in sample {
                    crc ^= byte as u32;
                    for _ in 0..8 {
                        crc = (crc >> 1) ^ (0xEDB8_8320 & (0u32.wrapping_sub(crc & 1)));
                    }
                }
                !crc
            };
            let via_engine = with_active_engine(&mkv.engine, || ebml_crc32(sample));
            assert_eq!(via_engine, expected_bitwise);
            assert!(codec_crc_table_hits().1 > ebml_before);
        }
        assert!(!memory_budget::is_module_loaded_shared(mkv_key));
        assert!(codec_engine_reclamations() > rec_mid);

        // 3. Under a tight R16 budget that holds only one codec engine at a time,
        //    loading a second engine via memory_budget genuinely LRU-evicts and
        //    drops the first engine.
        let saved = memory_budget::shared_config();
        struct Restore(memory_budget::BudgetConfig);
        impl Drop for Restore {
            fn drop(&mut self) {
                memory_budget::apply_shared_config(self.0);
            }
        }
        let _restore = Restore(saved);
        let opus_bytes = ContainerCodecEngine::estimated_bytes(ContainerCodecFamily::Opus);
        let mkv_bytes = ContainerCodecEngine::estimated_bytes(ContainerCodecFamily::Matroska);
        let single_slot_ceiling = opus_bytes.max(mkv_bytes).saturating_add(128);
        memory_budget::apply_shared_config(memory_budget::BudgetConfig {
            mode: memory_budget::ResourceMode::Standard,
            ceiling: memory_budget::Ceiling::Bytes(single_slot_ceiling),
            reserve: None,
        });
        let rec_before_evict = codec_engine_reclamations();
        let (e1, _) = memory_budget::load_module_shared(opus_key, opus_bytes, 0, || {
            ContainerCodecEngine::build(ContainerCodecFamily::Opus)
        })
        .expect("opus fits in single-engine ceiling");
        drop(e1);
        assert!(memory_budget::is_module_loaded_shared(opus_key));

        let (e2, report) = memory_budget::load_module_shared(mkv_key, mkv_bytes, 0, || {
            ContainerCodecEngine::build(ContainerCodecFamily::Matroska)
        })
        .expect("mkv evicts opus and loads cleanly");
        assert!(
            report.evicted.iter().any(|k| k == opus_key),
            "tight R16 budget must LRU-evict opus when loading mkv: {:?}",
            report.evicted
        );
        assert!(!memory_budget::is_module_loaded_shared(opus_key));
        assert!(memory_budget::is_module_loaded_shared(mkv_key));
        assert!(
            codec_engine_reclamations() > rec_before_evict,
            "LRU-evicted opus engine must drop and reclaim its tables"
        );
        drop(e2);
        let _ = memory_budget::unload_shared(mkv_key);
    }
}
