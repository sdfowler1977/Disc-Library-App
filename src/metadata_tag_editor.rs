//! Media metadata tag editor and sidecar exporter.
//!
//! The operation reads, edits and strips the tags one media container carries
//! and exports or imports them as JSON or Kodi/Plex NFO sidecars. Every
//! container is verified against real bytes before it is touched and every
//! writer re-emits the exact container it was given: an MP4 is rewritten as a
//! valid MP4 with its chunk-offset table corrected when the tag table changes
//! size, a WAV keeps its RIFF structure, a FLAC keeps its block framing, an
//! MP3 keeps its MPEG audio between a rebuilt ID3v2.4 tag and an ID3v1 block,
//! and a Matroska/WebM keeps its EBML structure with any seek and cue
//! positions re-based. A file whose extension disagrees with its bytes is
//! refused before a single output byte is written.
//!
//! The five actions are `inspect`, `write`, `strip`, `export_sidecar` and
//! `import_sidecar`. Writes use merge semantics: a tag named in the request is
//! set, a tag named `null` or blank is removed, and every tag the request does
//! not mention - including container-specific atoms this editor does not map -
//! survives untouched.

use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsStr;
use std::fs::{self, FileTimes, OpenOptions};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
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

/// The sidecar marker a JSON sidecar must carry to be recognised.
const SIDECAR_MARKER: &str = "disc-library-sidecar";

type TagMap = BTreeMap<String, String>;
type TagChanges = BTreeMap<String, TagChange>;

#[derive(Clone)]
enum TagChange {
    Set(String),
    Remove,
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
/// and Matroska families, the brand or document type the bytes declare.
fn detect(path: &Path) -> R<(Container, Vec<u8>)> {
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
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    match container {
        Container::Wav => {
            if bytes.len() < 12 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
                return Err(format!(
                    "The {file_name} file does not carry RIFF/WAVE bytes"
                ));
            }
        }
        Container::Flac => {
            if bytes.len() < 4 || &bytes[0..4] != b"fLaC" {
                return Err(format!(
                    "The {file_name} file does not start with the fLaC marker"
                ));
            }
        }
        Container::Mp3 => {
            let mpeg = bytes.len() >= 2 && bytes[0] == 0xFF && bytes[1] & 0xE0 == 0xE0;
            if bytes.len() < 3 || (&bytes[0..3] != b"ID3" && !mpeg) {
                return Err(format!(
                    "The {file_name} file is neither an ID3-tagged nor an MPEG audio file"
                ));
            }
            validate_mpeg_audio(&bytes, &file_name)?;
        }
        Container::Mp4 | Container::M4a | Container::Mov => {
            if let Some(other) = sniff_container(&bytes) {
                return Err(describe_sniffed(&file_name, other, container, &bytes));
            }
            validate_mp4(&bytes, container, &file_name)?
        }
        Container::Mkv | Container::Webm => {
            if bytes.len() < 4 || bytes[0..4] != [0x1A, 0x45, 0xDF, 0xA3] {
                return Err(format!(
                    "The {file_name} file does not start with the EBML marker"
                ));
            }
            let doc_type = read_ebml_doctype(&bytes)?;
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
    Ok((container, bytes))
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
    bytes: &[u8],
) -> String {
    match other {
        Container::Wav => format!("The {file_name} file does not carry RIFF/WAVE bytes"),
        Container::Flac => format!("The {file_name} file does not start with the fLaC marker"),
        Container::Mp3 => {
            format!("The {file_name} file is neither an ID3-tagged nor an MPEG audio file")
        }
        Container::Mkv | Container::Webm => {
            let doc_type = read_ebml_doctype(bytes).unwrap_or_else(|_| "matroska".to_owned());
            format!(
                "The {file_name} file is a {doc_type} document but carries a .{} extension",
                expected.name()
            )
        }
        Container::Mp4 | Container::M4a | Container::Mov => {
            format!("The {file_name} file does not start with an ftyp box")
        }
    }
}

fn validate_mp4(bytes: &[u8], container: Container, file_name: &str) -> R<()> {
    if bytes.len() < 8 || bytes[4..8] != *b"ftyp" {
        return Err(format!(
            "The {file_name} file does not start with an ftyp box"
        ));
    }
    let spans = parse_mp4_boxes(bytes, 0, bytes.len())?;
    let ftyp = spans
        .iter()
        .find(|span| span.ty == *b"ftyp")
        .ok_or_else(|| "The MP4-family file carries no ftyp box".to_owned())?;
    let payload = &bytes[ftyp.start + ftyp.header..ftyp.end];
    if payload.len() < 8 {
        return Err("The ftyp box is truncated".into());
    }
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
    let options = parse_options(input)?;
    let changes = parse_changes(input)?;
    let sources = parse_sources(input, action)?;
    let batch = sources.len();
    let output = input.get("output");
    let mut results: Vec<Value> = Vec::with_capacity(sources.len());
    match action {
        "inspect" => {
            for (index, source) in sources.iter().enumerate() {
                let outcome = (|| -> R<Value> {
                    let (container, bytes) = detect(source)?;
                    let tags = read_tags(container, &bytes)?;
                    Ok(json!({
                        "operation": "metadata_tag_editor",
                        "action": "inspect",
                        "container": container.name(),
                        "source": source.display().to_string(),
                        "tags": tags_json(&tags),
                        "tag_count": tags.len(),
                    }))
                })();
                results.push(outcome.map_err(|e| {
                    if batch > 1 {
                        format!("Source {}: {e}", index + 1)
                    } else {
                        e
                    }
                })?);
            }
        }
        "write" => {
            for (index, source) in sources.iter().enumerate() {
                let outcome = (|| -> R<Value> {
                    let (container, bytes) = detect(source)?;
                    let mut effective = changes.clone();
                    effective.retain(|tag, _| {
                        !(default_tags.contains(tag) && !container.supports(tag))
                    });
                    reject_unsupported(container, &effective)?;
                    let target = resolve_output(source, container, output, batch)?;
                    refuse_existing_output(source, &target, &options)?;
                    let nfo_target = prepare_auto_nfo(&target, &options)?;
                    let written = apply_tags(container, &bytes, &effective, &options)?;
                    verify_written(container, &written, &effective)?;
                    write_output(source, &target, &written, &options)?;
                    let final_tags = read_tags(container, &written)?;
                    let mut result = json!({
                        "operation": "metadata_tag_editor",
                        "action": "write",
                        "container": container.name(),
                        "source": source.display().to_string(),
                        "output": target.display().to_string(),
                        "applied": tags_json(&applied_map(&effective)),
                        "removed": removed_list(&effective),
                        "output_bytes": written.len(),
                    });
                    if let Some(nfo) = nfo_target {
                        write_sidecar(&nfo, "nfo", &final_tags)?;
                        result["nfo"] = json!(nfo.display().to_string());
                    }
                    Ok(result)
                })();
                results.push(outcome.map_err(|e| {
                    if batch > 1 {
                        format!("Source {}: {e}", index + 1)
                    } else {
                        e
                    }
                })?);
            }
        }
        "strip" => {
            for (index, source) in sources.iter().enumerate() {
                let outcome = (|| -> R<Value> {
                    let (container, bytes) = detect(source)?;
                    let present = read_tags(container, &bytes)?;
                    let target = resolve_output(source, container, output, batch)?;
                    refuse_existing_output(source, &target, &options)?;
                    let nfo_target = prepare_auto_nfo(&target, &options)?;
                    let stripped = strip_tags(container, &bytes)?;
                    verify_stripped(container, &stripped, &present)?;
                    write_output(source, &target, &stripped, &options)?;
                    let mut result = json!({
                        "operation": "metadata_tag_editor",
                        "action": "strip",
                        "container": container.name(),
                        "source": source.display().to_string(),
                        "output": target.display().to_string(),
                        "removed": present.keys().cloned().collect::<Vec<String>>(),
                        "output_bytes": stripped.len(),
                    });
                    if let Some(nfo) = nfo_target {
                        write_sidecar(&nfo, "nfo", &TagMap::new())?;
                        result["nfo"] = json!(nfo.display().to_string());
                    }
                    Ok(result)
                })();
                results.push(outcome.map_err(|e| {
                    if batch > 1 {
                        format!("Source {}: {e}", index + 1)
                    } else {
                        e
                    }
                })?);
            }
        }
        "export_sidecar" => {
            let source = &sources[0];
            let (container, bytes) = detect(source)?;
            let sidecar = require_path(input, "sidecar")?;
            let tags = read_tags(container, &bytes)?;
            let (target, format) = resolve_sidecar_target(&sidecar, &options)?;
            check_sidecar_target(&target, options.overwrite)?;
            write_sidecar(&target, &format, &tags)?;
            results.push(json!({
                "operation": "metadata_tag_editor",
                "action": "export_sidecar",
                "container": container.name(),
                "source": source.display().to_string(),
                "sidecar": target.display().to_string(),
                "format": format,
                "tags": tags_json(&tags),
                "tag_count": tags.len(),
            }));
        }
        "import_sidecar" => {
            let source = &sources[0];
            let (container, bytes) = detect(source)?;
            let sidecar = require_path(input, "sidecar")?;
            let sidecar_tags = read_sidecar(&sidecar)?;
            let mut imported: TagChanges = TagChanges::new();
            for (tag, value) in sidecar_tags {
                imported.insert(tag, TagChange::Set(value));
            }
            reject_unsupported(container, &imported)?;
            let target = resolve_output(source, container, output, 1)?;
            refuse_existing_output(source, &target, &options)?;
            let nfo_target = prepare_auto_nfo(&target, &options)?;
            let written = apply_tags(container, &bytes, &imported, &options)?;
            verify_written(container, &written, &imported)?;
            write_output(source, &target, &written, &options)?;
            let final_tags = read_tags(container, &written)?;
            let mut result = json!({
                "operation": "metadata_tag_editor",
                "action": "import_sidecar",
                "container": container.name(),
                "source": source.display().to_string(),
                "output": target.display().to_string(),
                "sidecar": sidecar.display().to_string(),
                "applied": tags_json(&applied_map(&imported)),
                "removed": removed_list(&imported),
                "output_bytes": written.len(),
            });
            if let Some(nfo) = nfo_target {
                write_sidecar(&nfo, "nfo", &final_tags)?;
                result["nfo"] = json!(nfo.display().to_string());
            }
            results.push(result);
        }
        _ => return Err(format!("Unknown metadata_tag_editor action {action:?}")),
    }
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

/// Read the bytes that are about to be written back and confirm they carry
/// the tags the request asked for, so a file is never replaced by bytes this
/// editor cannot read again.
fn verify_written(container: Container, written: &[u8], changes: &TagChanges) -> R<()> {
    let tags = read_tags(container, written).map_err(|error| {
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
                if !tag_reads_back(&expected, actual) {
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
    Ok(())
}

/// Confirm that a stripped file carries none of the tags it carried.
fn verify_stripped(container: Container, stripped: &[u8], present: &TagMap) -> R<()> {
    let tags = read_tags(container, stripped).map_err(|error| {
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
    Ok(())
}

/// A tag value that names a total reads back with the total the container kept
/// beside it.
fn tag_reads_back(expected: &str, actual: &str) -> bool {
    actual == expected || actual.starts_with(&format!("{expected}/"))
}

/// The value a container stores for a tag: the MP4 family keeps the total
/// beside a track number, the other containers keep the number alone.
fn stored_tag_value(container: Container, tag: &str, value: &str) -> String {
    if container.family() == "mp4" && tag == "track" {
        return value.to_owned();
    }
    tag_number(value).to_owned()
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

fn write_output(source: &Path, target: &Path, bytes: &[u8], options: &Options) -> R<()> {
    let times = if options.preserve_timestamps {
        Some(capture_times(source)?)
    } else {
        None
    };
    write_bytes_atomically(target, bytes)?;
    if let Some(times) = &times {
        apply_times(target, times)?;
    }
    Ok(())
}

/// Write bytes through a temporary file in the target's own folder and a
/// rename, so a reader never sees a half-written file, a failed write leaves
/// the original in place, and no temporary file is left behind.
fn write_bytes_atomically(target: &Path, bytes: &[u8]) -> R<()> {
    let folder = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
        _ => PathBuf::from("."),
    };
    let name = target
        .file_name()
        .and_then(OsStr::to_str)
        .ok_or_else(|| format!("The output path {} has no file name", target.display()))?;
    let mut counter = 0u32;
    let temporary = loop {
        let candidate = folder.join(format!(".{name}.{}.{counter}.tmp", std::process::id()));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                drop(file);
                break candidate;
            }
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
    };
    let outcome = (|| -> R<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .truncate(true)
            .open(&temporary)
            .map_err(|e| format!("{}: {e}", temporary.display()))?;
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

fn read_tags(container: Container, bytes: &[u8]) -> R<TagMap> {
    match container {
        Container::Wav => read_wav_tags(bytes),
        Container::Flac => read_flac_tags(bytes),
        Container::Mp3 => read_mp3_tags(bytes),
        Container::Mp4 | Container::M4a | Container::Mov => read_mp4_tags(bytes),
        Container::Mkv | Container::Webm => read_mkv_tags(bytes),
    }
}

fn apply_tags(
    container: Container,
    bytes: &[u8],
    changes: &TagChanges,
    options: &Options,
) -> R<Vec<u8>> {
    match container {
        Container::Wav => write_wav(bytes, changes),
        Container::Flac => write_flac(bytes, changes),
        Container::Mp3 => write_mp3(bytes, changes, &options.language),
        Container::Mp4 | Container::M4a | Container::Mov => write_mp4(bytes, changes),
        Container::Mkv | Container::Webm => write_mkv(bytes, changes),
    }
}

fn strip_tags(container: Container, bytes: &[u8]) -> R<Vec<u8>> {
    match container {
        Container::Wav => strip_wav(bytes),
        Container::Flac => strip_flac(bytes),
        Container::Mp3 => strip_mp3(bytes),
        Container::Mp4 | Container::M4a | Container::Mov => strip_mp4(bytes),
        Container::Mkv | Container::Webm => strip_mkv(bytes),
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
    payload: usize,
    size: usize,
    span: usize,
}

fn parse_wave_chunks(bytes: &[u8]) -> R<Vec<WaveChunk>> {
    let mut out = Vec::new();
    let mut pos = 12;
    while pos + 8 <= bytes.len() {
        let id = [bytes[pos], bytes[pos + 1], bytes[pos + 2], bytes[pos + 3]];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let pad = size % 2;
        if pos + 8 + size + pad > bytes.len() {
            return Err(format!(
                "The {} chunk does not fit the RIFF file",
                String::from_utf8_lossy(&id)
            ));
        }
        out.push(WaveChunk {
            id,
            payload: pos + 8,
            size,
            span: 8 + size + pad,
        });
        pos += 8 + size + pad;
    }
    if pos != bytes.len() {
        return Err("The RIFF file has trailing bytes after its last chunk".into());
    }
    Ok(out)
}

struct InfoSub {
    id: [u8; 4],
    payload: usize,
    size: usize,
}

fn is_info_list(bytes: &[u8], chunk: &WaveChunk) -> bool {
    chunk.id == *b"LIST" && chunk.size >= 4 && &bytes[chunk.payload..chunk.payload + 4] == b"INFO"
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

fn read_wav_tags(bytes: &[u8]) -> R<TagMap> {
    let chunks = parse_wave_chunks(bytes)?;
    let mut tags = TagMap::new();
    for chunk in &chunks {
        if is_info_list(bytes, chunk) {
            let subs = parse_info_subs(bytes, chunk.payload + 4, chunk.payload + chunk.size)?;
            for sub in subs {
                if let Some(tag) = wav_tag(&sub.id) {
                    if !tags.contains_key(tag) {
                        tags.insert(
                            tag.to_owned(),
                            decode_info_value(&bytes[sub.payload..sub.payload + sub.size]),
                        );
                    }
                }
            }
        }
    }
    Ok(tags)
}

fn write_wav(bytes: &[u8], changes: &TagChanges) -> R<Vec<u8>> {
    let chunks = parse_wave_chunks(bytes)?;
    let info_index = chunks.iter().position(|chunk| is_info_list(bytes, chunk));
    let mut subs: Vec<([u8; 4], Vec<u8>)> = Vec::new();
    let mut emitted: Vec<&str> = Vec::new();
    if let Some(index) = info_index {
        let chunk = &chunks[index];
        let parsed = parse_info_subs(bytes, chunk.payload + 4, chunk.payload + chunk.size)?;
        for sub in parsed {
            match wav_tag(&sub.id) {
                Some(tag) => match changes.get(tag) {
                    Some(TagChange::Set(value)) => {
                        subs.push((sub.id, encode_info_value(value)));
                        emitted.push(tag);
                    }
                    Some(TagChange::Remove) => {}
                    None => {
                        subs.push((sub.id, bytes[sub.payload..sub.payload + sub.size].to_vec()))
                    }
                },
                None => subs.push((sub.id, bytes[sub.payload..sub.payload + sub.size].to_vec())),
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
    let insert_after = if info_index.is_none() {
        chunks
            .iter()
            .position(|chunk| chunk.id == *b"fmt ")
            .map_or(0, |index| index + 1)
    } else {
        usize::MAX
    };
    let mut pieces: Vec<Vec<u8>> = Vec::new();
    if info_index.is_none() && insert_after == 0 {
        pieces.push(info_chunk(&subs));
    }
    for (index, chunk) in chunks.iter().enumerate() {
        if Some(index) == info_index {
            pieces.push(info_chunk(&subs));
        } else {
            pieces.push(bytes[chunk.payload - 8..chunk.payload - 8 + chunk.span].to_vec());
            if info_index.is_none() && insert_after != usize::MAX && index + 1 == insert_after {
                pieces.push(info_chunk(&subs));
            }
        }
    }
    let mut body = b"WAVE".to_vec();
    for piece in pieces {
        body.extend_from_slice(&piece);
    }
    let mut out = Vec::with_capacity(12 + body.len());
    out.extend_from_slice(b"RIFF");
    // The size of the RIFF chunk counts every byte that follows it.
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}

fn strip_wav(bytes: &[u8]) -> R<Vec<u8>> {
    let chunks = parse_wave_chunks(bytes)?;
    if !chunks.iter().any(|chunk| is_info_list(bytes, chunk)) {
        return Ok(bytes.to_vec());
    }
    let mut body = b"WAVE".to_vec();
    for chunk in &chunks {
        if is_info_list(bytes, chunk) {
            continue;
        }
        body.extend_from_slice(&bytes[chunk.payload - 8..chunk.payload - 8 + chunk.span]);
    }
    let mut out = Vec::with_capacity(12 + body.len());
    out.extend_from_slice(b"RIFF");
    // The size of the RIFF chunk counts every byte that follows it.
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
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
/// editor does not map. This is the reverse of flac_atom, so an atom such as
/// TRACKNUMBER resolves to its canonical "track" tag instead of being dropped.
/// DESCRIPTION is the atom the Vorbis Comment standard and the common
/// encoders use for the comment, so it resolves to the "comment" tag too.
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
    header: usize,
    payload: usize,
    size: usize,
}

fn parse_flac_blocks(bytes: &[u8]) -> R<(Vec<FlacBlock>, usize)> {
    if bytes.len() < 8 || &bytes[0..4] != b"fLaC" {
        return Err("The file does not start with the fLaC marker".into());
    }
    let mut out = Vec::new();
    let mut pos = 4;
    loop {
        if pos + 4 > bytes.len() {
            return Err("The FLAC metadata is truncated".into());
        }
        let first = bytes[pos];
        let last = first & 0x80 != 0;
        let ty = first & 0x7F;
        let size = ((bytes[pos + 1] as usize) << 16)
            | ((bytes[pos + 2] as usize) << 8)
            | bytes[pos + 3] as usize;
        if pos + 4 + size > bytes.len() {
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

fn with_last_flag(payload: &[u8], last: bool) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + payload.len());
    out.push(4u8 | if last { 0x80 } else { 0 });
    out.push((payload.len() >> 16) as u8);
    out.push((payload.len() >> 8) as u8);
    out.push(payload.len() as u8);
    out.extend_from_slice(payload);
    out
}

fn read_flac_tags(bytes: &[u8]) -> R<TagMap> {
    let (blocks, _) = parse_flac_blocks(bytes)?;
    let Some(block) = blocks.iter().find(|block| block.ty == 4) else {
        return Ok(TagMap::new());
    };
    let (_, entries) = parse_vc(&bytes[block.payload..block.payload + block.size])?;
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

fn write_flac(bytes: &[u8], changes: &TagChanges) -> R<Vec<u8>> {
    let (blocks, audio) = parse_flac_blocks(bytes)?;
    if !blocks.iter().any(|block| block.ty == 0) {
        return Err("The FLAC file carries no STREAMINFO block".into());
    }
    let vc_block = blocks.iter().find(|block| block.ty == 4);
    let (vendor, entries) = match vc_block {
        Some(block) => parse_vc(&bytes[block.payload..block.payload + block.size])?,
        None => (b"disc-library-metadata".to_vec(), Vec::new()),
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
    let mut out = b"fLaC".to_vec();
    for block in &blocks {
        if block.ty == 4 {
            out.extend_from_slice(&with_last_flag(&vc_payload, block.last));
            inserted = true;
            continue;
        }
        let start = out.len();
        out.extend_from_slice(&bytes[block.header..block.header + 4 + block.size]);
        if need_insert && !inserted && block.ty == 0 {
            if block.last {
                out[start] &= 0x7F;
            }
            out.extend_from_slice(&with_last_flag(&vc_payload, block.last));
            inserted = true;
        }
    }
    out.extend_from_slice(&bytes[audio..]);
    Ok(out)
}

fn strip_flac(bytes: &[u8]) -> R<Vec<u8>> {
    let (blocks, audio) = parse_flac_blocks(bytes)?;
    let Some(vc) = blocks.iter().find(|block| block.ty == 4) else {
        return Ok(bytes.to_vec());
    };
    let vc_was_last = vc.last;
    let mut out = b"fLaC".to_vec();
    let mut last_position: Option<usize> = None;
    for block in &blocks {
        if block.ty == 4 {
            continue;
        }
        last_position = Some(out.len());
        out.extend_from_slice(&bytes[block.header..block.header + 4 + block.size]);
    }
    if vc_was_last {
        if let Some(position) = last_position {
            out[position] |= 0x80;
        }
    }
    out.extend_from_slice(&bytes[audio..]);
    Ok(out)
}

// ---------------------------------------------------------------------------
// MP3 (ID3v2.4, ID3v1)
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
            "CON" => "genre",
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

fn v22_to_v24(id: &str) -> Option<String> {
    Some(match id {
        "TT2" => "TIT2",
        "TP1" => "TPE1",
        "TAL" => "TALB",
        "TYE" => "TDRC",
        "CON" => "TCON",
        "TRK" => "TRCK",
        "TLA" => "TLAN",
        "TCR" => "TCOP",
        "COM" => "COMM",
        "TXX" => "TXXX",
        _ => return None,
    })
    .map(str::to_owned)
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
    tag_end: usize,
    frames: Vec<Id3Frame>,
    id3v1: Option<Vec<u8>>,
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

/// The parts of an MPEG audio frame header this editor checks: the frame
/// sync, the version, the layer, the bit rate and the sample rate.
struct MpegFrame {
    version: u8,
    layer: u8,
    sample_rate: u32,
    length: usize,
}

fn mpeg_frame_header(bytes: &[u8], pos: usize) -> R<MpegFrame> {
    if pos + 4 > bytes.len() {
        return Err("the frame header is truncated".into());
    }
    let header = &bytes[pos..pos + 4];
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
    // The frame length follows the samples a frame carries: 384 for Layer I,
    // 1152 for Layer II, and 1152 for Layer III of MPEG-1 but 576 for the
    // half-rate versions.
    let length = match layer {
        3 => (12 * bitrate * 1000 / sample_rate) * 4 + padding,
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

/// Confirm that the audio behind an ID3 tag is a run of MPEG frames, so a file
/// that only claims to be an MP3 is refused before a byte of it is touched.
fn validate_mpeg_audio(bytes: &[u8], file_name: &str) -> R<()> {
    let image = parse_mp3(bytes)
        .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
    let audio_end = bytes.len() - if image.id3v1.is_some() { 128 } else { 0 };
    let mut pos = image.tag_end;
    if pos >= audio_end {
        return Err(format!(
            "The {file_name} file carries no MPEG audio behind its tag"
        ));
    }
    let first = mpeg_frame_header(bytes, pos)
        .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
    while pos < audio_end {
        let frame = mpeg_frame_header(bytes, pos)
            .map_err(|error| format!("The {file_name} file carries no MPEG audio: {error}"))?;
        if frame.version != first.version
            || frame.layer != first.layer
            || frame.sample_rate != first.sample_rate
        {
            return Err(format!(
                "The {file_name} file carries an MPEG frame that does not follow the first one"
            ));
        }
        if pos + frame.length > audio_end {
            return Err(format!(
                "The {file_name} file ends inside an MPEG audio frame"
            ));
        }
        pos += frame.length;
    }
    Ok(())
}

fn parse_mp3(bytes: &[u8]) -> R<Mp3Image> {
    let mut frames = Vec::new();
    let mut tag_end = 0usize;
    let version = if bytes.len() >= 3 && &bytes[0..3] == b"ID3" {
        if bytes.len() < 10 {
            return Err("The ID3 header is truncated".into());
        }
        let version = bytes[3];
        if !(2..=4).contains(&version) {
            return Err(format!("Unsupported ID3v2 version {version}"));
        }
        let flags = bytes[5];
        let unsync = flags & 0x80 != 0;
        let footer = version >= 4 && flags & 0x10 != 0;
        let plain = u32::from_be_bytes([bytes[6], bytes[7], bytes[8], bytes[9]]) as usize;
        let sync = synchsafe_size(&bytes[6..10]);
        let size = if version >= 4 || bytes[6..10].iter().all(|byte| byte & 0x80 == 0) {
            sync
        } else {
            plain
        };
        let region_end = 10 + size + if footer { 10 } else { 0 };
        if region_end > bytes.len() {
            return Err("The ID3 tag does not fit the file".into());
        }
        let mut region = bytes[10..10 + size].to_vec();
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
    let id3v1 = if bytes.len() >= 128 && &bytes[bytes.len() - 128..bytes.len() - 125] == b"TAG" {
        Some(bytes[bytes.len() - 128..].to_vec())
    } else {
        None
    };
    Ok(Mp3Image {
        version,
        tag_end,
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
            [region[pos + id_len], region[pos + id_len + 1]]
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
    if version == 2 {
        if payload.len() < 3 {
            return String::new();
        }
        return decode_latin1(&payload[3..])
            .trim_end_matches('\0')
            .to_owned();
    }
    if payload.len() < 5 {
        return String::new();
    }
    let enc = payload[0];
    let rest = &payload[4..];
    // The description is closed by a terminator as wide as the text it
    // precedes: two bytes for the UTF-16 encodings and one byte otherwise.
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
    let text = if version == 2 {
        decode_latin1(payload).trim_end_matches('\0').to_owned()
    } else {
        decode_id3_text(payload[0], &payload[1..], version)
    };
    if text.trim().is_empty() {
        None
    } else {
        Some(text)
    }
}

fn read_mp3_tags(bytes: &[u8]) -> R<TagMap> {
    let image = parse_mp3(bytes)?;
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

fn write_mp3(bytes: &[u8], changes: &TagChanges, language_default: &str) -> R<Vec<u8>> {
    let image = parse_mp3(bytes)?;
    let mut existing_language: Option<String> = None;
    for frame in &image.frames {
        match id3_tag(&frame.id, image.version) {
            Some("language") if frame.payload.len() >= 4 => {
                existing_language = Some(decode_id3_text(
                    frame.payload[0],
                    &frame.payload[1..],
                    image.version,
                ));
                break;
            }
            Some("comment") if frame.payload.len() >= 4 => {
                existing_language =
                    Some(String::from_utf8_lossy(&frame.payload[1..4]).into_owned());
                break;
            }
            _ => {}
        }
    }
    let language = match changes.get("language") {
        Some(TagChange::Set(value)) => normalize_language(value)?,
        _ => existing_language
            .as_deref()
            .map(normalize_language)
            .transpose()?
            .unwrap_or_else(|| language_default.to_owned()),
    };
    let mut out_frames: Vec<Vec<u8>> = Vec::new();
    let mut emitted: Vec<&str> = Vec::new();
    for frame in &image.frames {
        match id3_frame_tag(frame, image.version) {
            Some(tag) => match changes.get(tag) {
                Some(TagChange::Set(value)) => {
                    if !emitted.contains(&tag) {
                        let frame_value = id3_frame_value(tag, value, &language);
                        out_frames.push(build_frame(tag, &frame_value, &language));
                        emitted.push(tag);
                    }
                }
                Some(TagChange::Remove) => {}
                None => {
                    let id = if image.version == 2 {
                        v22_to_v24(&frame.id).unwrap_or_else(|| frame.id.clone())
                    } else {
                        frame.id.clone()
                    };
                    out_frames.push(rebuild_frame(&id, &frame.flags, &frame.payload));
                }
            },
            None => {
                let id = if image.version == 2 {
                    v22_to_v24(&frame.id)
                } else {
                    Some(frame.id.clone())
                };
                if let Some(id) = id {
                    out_frames.push(rebuild_frame(&id, &frame.flags, &frame.payload));
                }
            }
        }
    }
    for tag in ID3_ORDER {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.contains(&tag) {
                let frame_value = id3_frame_value(tag, value, &language);
                out_frames.push(build_frame(tag, &frame_value, &language));
            }
        }
    }
    let mut body: Vec<u8> = Vec::new();
    for frame in &out_frames {
        body.extend_from_slice(frame);
    }
    let audio_end = bytes.len() - if image.id3v1.is_some() { 128 } else { 0 };
    let audio: &[u8] = if audio_end > image.tag_end {
        &bytes[image.tag_end..audio_end]
    } else {
        &[]
    };
    let mut out = Vec::with_capacity(10 + body.len() + audio.len() + 128);
    out.extend_from_slice(b"ID3");
    out.push(4);
    out.push(0);
    out.push(0);
    out.extend_from_slice(&write_synchsafe(body.len()));
    out.extend_from_slice(&body);
    out.extend_from_slice(audio);
    if let Some(v1) = &image.id3v1 {
        out.extend_from_slice(v1);
    }
    Ok(out)
}

fn strip_mp3(bytes: &[u8]) -> R<Vec<u8>> {
    let image = parse_mp3(bytes)?;
    if image.tag_end == 0 && image.id3v1.is_none() {
        return Ok(bytes.to_vec());
    }
    let audio_end = bytes.len() - if image.id3v1.is_some() { 128 } else { 0 };
    let audio: &[u8] = if audio_end > image.tag_end {
        &bytes[image.tag_end..audio_end]
    } else {
        &[]
    };
    Ok(audio.to_vec())
}

// ---------------------------------------------------------------------------
// MP4 family (moov/udta/meta/ilst)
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
    let mut out = Vec::with_capacity(8 + payload.len());
    out.extend_from_slice(&((8 + payload.len()) as u32).to_be_bytes());
    out.extend_from_slice(ty);
    out.extend_from_slice(payload);
    out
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

/// The QuickTime form of a tag: the atom holds the length of the text and the
/// text itself. The QuickTime writer marks an eight-bit text with a csound
/// style marker, which some writers place in front of the length and some
/// place behind it.
fn mp4_quicktime_item(ty: &[u8; 4], text: &str) -> Vec<u8> {
    let bytes = text.as_bytes();
    let mut body = Vec::with_capacity(4 + bytes.len());
    body.extend_from_slice(&(bytes.len() as u16).to_be_bytes());
    body.extend_from_slice(&[0x55, 0xC4]);
    body.extend_from_slice(bytes);
    box_wrap(ty, &body)
}

/// The text a QuickTime tag atom carries.
fn mp4_quicktime_value(payload: &[u8]) -> Option<String> {
    if payload.len() < 2 {
        return None;
    }
    const MARKER: [u8; 2] = [0x55, 0xC4];
    let (length, body) = if payload.starts_with(&MARKER) {
        let size = payload.get(2..4)?;
        let length = u16::from_be_bytes([size[0], size[1]]) as usize;
        (length, payload.get(4..)?)
    } else if payload.get(2..4) == Some(MARKER.as_slice()) {
        let length = u16::from_be_bytes([payload[0], payload[1]]) as usize;
        (length, payload.get(4..)?)
    } else {
        let length = u16::from_be_bytes([payload[0], payload[1]]) as usize;
        (length, payload.get(2..)?)
    };
    if body.is_empty() {
        return None;
    }
    // A wide text holds one character for every two bytes.
    let text = if length > 0 && body.len() >= length * 2 {
        decode_utf16_be(&body[..length * 2])
    } else {
        String::from_utf8_lossy(&body[..length.min(body.len())]).into_owned()
    };
    let text = text.trim_start_matches('\u{feff}');
    Some(text.trim_end_matches('\0').to_owned())
}

/// The data type of an ilst data box and the bytes of its value. The common
/// writers put the type first and the locale next; the writers that follow
/// the full box form put a version and flags first, the type second and the
/// locale third.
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

/// The track number and the total a trkn item carries.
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

/// The number a number item carries.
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

/// The total-tracks field of a trkn item.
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

fn read_mp4_tags(bytes: &[u8]) -> R<TagMap> {
    let spans = parse_mp4_boxes(bytes, 0, bytes.len())?;
    let moov = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let mut tags = TagMap::new();
    if let Some((ilst, _)) = find_ilst(bytes, moov) {
        if let Ok(items) = parse_mp4_boxes(bytes, ilst.start + ilst.header, ilst.end) {
            for item in items {
                let raw = &bytes[item.start..item.end];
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
    // A QuickTime file carries its tags straight in the user data box.
    for (tag, value) in mp4_quicktime_tags(bytes, moov) {
        tags.entry(tag.to_owned()).or_insert(value);
    }
    Ok(tags)
}

/// The tag atoms a QuickTime file carries straight in the user data box of its
/// moov box.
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

/// The tags a QuickTime file carries straight in the user data box of its moov
/// box.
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

/// The track number and the total a track tag names.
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

/// The carriers a rebuilt user data box writes: the items of an item list and
/// the tag atoms a QuickTime file keeps beside them.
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
            // A QuickTime tag atom is replaced by the tags the request carries.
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

fn write_mp4(bytes: &[u8], changes: &TagChanges) -> R<Vec<u8>> {
    let spans = parse_mp4_boxes(bytes, 0, bytes.len())?;
    let moov = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let moov_end_old = moov.end;
    let mut existing: Vec<(Vec<u8>, Option<String>)> = Vec::new();
    let mut trkn_total: u16 = 0;
    let has_ilst = find_ilst(bytes, moov).is_some();
    if let Some((ilst, _)) = find_ilst(bytes, moov) {
        let items = parse_mp4_boxes(bytes, ilst.start + ilst.header, ilst.end)?;
        for item in items {
            let raw = &bytes[item.start..item.end];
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
    // A QuickTime file keeps its tags straight in the user data box.
    let mut quicktime: Vec<Vec<u8>> = Vec::new();
    for span in mp4_quicktime_spans(bytes, moov) {
        let tag = mp4_tag(&span.ty).unwrap_or_default();
        let raw = &bytes[span.start..span.end];
        if has_ilst {
            // The item list carries the tags; a QuickTime atom is only kept
            // while the request leaves its tag alone.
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
    let new_moov = rebuild_moov(bytes, moov, &carriers)?;
    let delta = new_moov.len() as i64 - (moov.end - moov.start) as i64;
    let mut moov_out = new_moov;
    fix_mp4_offsets(&mut moov_out, moov_end_old, delta)?;
    let mut out = Vec::with_capacity(bytes.len() + (delta.max(0) as usize));
    for span in &spans {
        if span.start == moov.start {
            out.extend_from_slice(&moov_out);
        } else {
            out.extend_from_slice(&bytes[span.start..span.end]);
        }
    }
    Ok(out)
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

fn strip_mp4(bytes: &[u8]) -> R<Vec<u8>> {
    let spans = parse_mp4_boxes(bytes, 0, bytes.len())?;
    let moov = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let moov_end_old = moov.end;
    let carriers = Mp4Carriers {
        ilst: Vec::new(),
        quicktime: Vec::new(),
    };
    let new_moov = rebuild_moov(bytes, moov, &carriers)?;
    let delta = new_moov.len() as i64 - (moov.end - moov.start) as i64;
    let mut moov_out = new_moov;
    fix_mp4_offsets(&mut moov_out, moov_end_old, delta)?;
    let mut out = Vec::new();
    for span in &spans {
        if span.start == moov.start {
            out.extend_from_slice(&moov_out);
        } else {
            out.extend_from_slice(&bytes[span.start..span.end]);
        }
    }
    Ok(out)
}

fn fix_mp4_offsets(moov: &mut Vec<u8>, moov_end_old: usize, delta: i64) -> R<()> {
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

fn fix_trak(moov: &mut Vec<u8>, span: &Mp4Span, moov_end_old: usize, delta: i64) -> R<()> {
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

fn patch_offset_box(moov: &mut Vec<u8>, span: &Mp4Span, moov_end_old: usize, delta: i64) -> R<()> {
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
            if value >= moov_end_old as u64 {
                let shifted = value as i64 + delta;
                if shifted < 0 {
                    return Err("A chunk offset would move before the start of the file".into());
                }
                let bytes = (shifted as u64).to_be_bytes();
                moov[at] = bytes[4];
                moov[at + 1] = bytes[5];
                moov[at + 2] = bytes[6];
                moov[at + 3] = bytes[7];
            }
        } else {
            let mut buffer = [0u8; 8];
            buffer.copy_from_slice(&moov[at..at + 8]);
            let value = u64::from_be_bytes(buffer);
            if value >= moov_end_old as u64 {
                let shifted = value as i64 + delta;
                if shifted < 0 {
                    return Err("A chunk offset would move before the start of the file".into());
                }
                let bytes = (shifted as u64).to_be_bytes();
                moov[at..at + 8].copy_from_slice(&bytes);
            }
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Matroska / WebM (EBML Tags)
// ---------------------------------------------------------------------------

const EBML_ID: u32 = 0x1A45_DFA3;
const SEGMENT_ID: u32 = 0x1853_8067;
const DOCTYPE_ID: u32 = 0x4282;
const TAGS_ID: u32 = 0x1254_C367;
const INFO_ID: u32 = 0x1549_A966;
/// The title the segment information holds.
const TITLE_ID: u32 = 0x7BA9;
const TAG_ID: u32 = 0x73C4;
/// The tag element the current writers use.
const TAG_ID_MODERN: u32 = 0x7373;
const TARGET_TYPE_VALUE_ID: u32 = 0x63CA;
/// The target type the current writers use.
const TARGET_TYPE_VALUE_MODERN_ID: u32 = 0x68CA;
const SIMPLE_TAG_ID: u32 = 0x67C8;
const TAG_NAME_ID: u32 = 0x45A3;
const TAG_STRING_ID: u32 = 0x4487;
const SEEK_HEAD_ID: u32 = 0x114D_9B74;
const SEEK_ID: u32 = 0x4DBB;
const SEEK_POSITION_ID: u32 = 0x53AC;
/// The element a seek names, so a seek of a removed element can go.
const SEEK_TARGET_ID: u32 = 0x53AB;
const CUES_ID: u32 = 0x1C53_BB6B;
const CUE_POINT_ID: u32 = 0x00BB;
const CUE_TRACK_POSITIONS_ID: u32 = 0x00B7;
const CUE_CLUSTER_POSITION_ID: u32 = 0x00F1;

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

/// The width of a size integer follows the place of its marker bit, and it
/// may reach eight bytes: a writer that cannot name a length in four bytes
/// reaches for a longer form.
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
    // The size of an EBML element is a variable length integer: the first
    // byte holds the marker of its width and the value follows in the bits
    // that are left.
    let mask = (1u64 << (8 - size_len)) - 1;
    let mut size: u64 = (bytes[size_pos] as u64) & mask;
    for index in 1..size_len {
        size = (size << 8) | bytes[size_pos + index] as u64;
    }
    let data_start = size_pos + size_len;
    // A writer that does not know the length yet fills every value bit.
    let unknown = size == (1u64 << (7 * size_len)) - 1;
    let data_end = if unknown {
        hi
    } else {
        data_start + size as usize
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

fn ebml_write_size(out: &mut Vec<u8>, len: usize) {
    if len < 0x7F {
        out.push(0x80 | (len as u8));
    } else if len < 0x3FFF {
        out.extend_from_slice(&(0x4000u16 | (len as u16)).to_be_bytes());
    } else if len < 0x1F_FFFF {
        out.extend_from_slice(&(0x20_0000u32 | (len as u32)).to_be_bytes()[1..4]);
    } else if len < 0x0FFF_FFFF {
        out.extend_from_slice(&(0x1000_0000u32 | (len as u32)).to_be_bytes());
    } else {
        out.extend_from_slice(&(0x0100_0000_0000_0000u64 | (len as u64)).to_be_bytes());
    }
}

fn ebml_elem(id: u32, body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + body.len());
    ebml_write_id(&mut out, id);
    ebml_write_size(&mut out, body.len());
    out.extend_from_slice(body);
    out
}

fn ebml_reemit(bytes: &[u8], elem: &Ebml) -> Vec<u8> {
    let mut out = Vec::with_capacity(12 + elem.data_end - elem.data_start);
    ebml_write_id(&mut out, elem.id);
    ebml_write_size(&mut out, elem.data_end - elem.data_start);
    out.extend_from_slice(&bytes[elem.data_start..elem.data_end]);
    out
}

/// Copy an element as it stands, header and body, so that an element that
/// did not change keeps its length. A writer that names a length in a
/// wider form than it needs would otherwise move every element behind it.
fn ebml_reemit_verbatim(bytes: &[u8], elem: &Ebml) -> Vec<u8> {
    let mut out = Vec::with_capacity(elem.data_end - elem.start);
    out.extend_from_slice(&bytes[elem.start..elem.data_end]);
    out
}

fn read_ebml_doctype(bytes: &[u8]) -> R<String> {
    let header = parse_ebml_elem(bytes, 0, bytes.len())?;
    if header.id != EBML_ID {
        return Err("The file does not start with the EBML header".into());
    }
    let children = walk_ebml(bytes, header.data_start, header.data_end)?;
    for child in children {
        if child.id == DOCTYPE_ID {
            return Ok(
                String::from_utf8_lossy(&bytes[child.data_start..child.data_end]).into_owned(),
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

struct MkvLayout {
    header_end: usize,
    segment: Ebml,
    tags: Option<Ebml>,
    /// The segment information box, which may hold the title on its own.
    info: Option<Ebml>,
    info_title: Option<String>,
    target_type: Option<u64>,
    /// The tag element the file writes, so a rewrite keeps the shape.
    tag_id: u32,
    /// The element that carries the target type, so a rewrite keeps it too.
    target_type_id: u32,
    entries: Vec<(String, String)>,
}

/// The title the segment information box holds.
fn mkv_info_title(bytes: &[u8], info: &Ebml) -> Option<String> {
    let children = walk_ebml(bytes, info.data_start, info.data_end).ok()?;
    let title = children.iter().find(|elem| elem.id == TITLE_ID)?;
    let text = String::from_utf8(bytes[title.data_start..title.data_end].to_vec()).ok()?;
    if text.is_empty() {
        None
    } else {
        Some(text)
    }
}

fn parse_mkv(bytes: &[u8]) -> R<MkvLayout> {
    let header = parse_ebml_elem(bytes, 0, bytes.len())?;
    if header.id != EBML_ID {
        return Err("The file does not start with the EBML header".into());
    }
    let top = walk_ebml(bytes, header.data_end, bytes.len())?;
    let segment = top
        .iter()
        .find(|elem| elem.id == SEGMENT_ID)
        .cloned()
        .ok_or_else(|| "The file carries no Segment element".to_owned())?;
    let segment_children = walk_ebml(bytes, segment.data_start, segment.data_end)?;
    let tags = segment_children
        .iter()
        .find(|elem| elem.id == TAGS_ID)
        .cloned();
    let info = segment_children
        .iter()
        .find(|elem| elem.id == INFO_ID)
        .cloned();
    let info_title = info.as_ref().and_then(|info| mkv_info_title(bytes, info));
    let (target_type, target_type_id, tag_id, entries) = match &tags {
        None => (None, TARGET_TYPE_VALUE_MODERN_ID, TAG_ID_MODERN, Vec::new()),
        Some(tags) => {
            let tag_children = walk_ebml(bytes, tags.data_start, tags.data_end)?;
            let mut target_type: Option<u64> = None;
            let mut target_type_id = TARGET_TYPE_VALUE_MODERN_ID;
            let mut tag_id = TAG_ID_MODERN;
            let mut entries: Vec<(String, String)> = Vec::new();
            // A file may hold more than one tag element; each of them carries
            // its own simple tags.
            for first in tag_children
                .iter()
                .filter(|elem| elem.id == TAG_ID || elem.id == TAG_ID_MODERN)
            {
                if tag_id == TAG_ID_MODERN && first.id == TAG_ID {
                    tag_id = TAG_ID;
                }
                let inner = walk_ebml(bytes, first.data_start, first.data_end)?;
                if target_type.is_none() {
                    if let Some(elem) = inner
                        .iter()
                        .find(|elem| elem.id == TARGET_TYPE_VALUE_MODERN_ID)
                    {
                        target_type = read_ebml_uint(bytes, elem);
                        target_type_id = TARGET_TYPE_VALUE_MODERN_ID;
                    } else if let Some(elem) =
                        inner.iter().find(|elem| elem.id == TARGET_TYPE_VALUE_ID)
                    {
                        // The older writers name the target type with this
                        // element and hold a small number in it.
                        let value = read_ebml_uint(bytes, elem);
                        if elem.data_end - elem.data_start <= 2 {
                            target_type = value;
                            target_type_id = TARGET_TYPE_VALUE_ID;
                        }
                    }
                }
                for simple in inner.iter().filter(|elem| elem.id == SIMPLE_TAG_ID) {
                    let fields =
                        walk_ebml(bytes, simple.data_start, simple.data_end).unwrap_or_default();
                    let name = fields
                        .iter()
                        .find(|elem| elem.id == TAG_NAME_ID)
                        .and_then(|elem| {
                            String::from_utf8(bytes[elem.data_start..elem.data_end].to_vec()).ok()
                        });
                    let value = fields
                        .iter()
                        .find(|elem| elem.id == TAG_STRING_ID)
                        .and_then(|elem| {
                            String::from_utf8(bytes[elem.data_start..elem.data_end].to_vec()).ok()
                        });
                    if let (Some(name), Some(value)) = (name, value) {
                        entries.push((name, value));
                    }
                }
            }
            (target_type, target_type_id, tag_id, entries)
        }
    };
    Ok(MkvLayout {
        header_end: header.data_end,
        segment,
        tags,
        info,
        info_title,
        target_type,
        tag_id,
        target_type_id,
        entries,
    })
}

fn read_mkv_tags(bytes: &[u8]) -> R<TagMap> {
    let layout = parse_mkv(bytes)?;
    let mut tags = TagMap::new();
    for (name, value) in &layout.entries {
        if let Some(tag) = mkv_tag(name) {
            if !tags.contains_key(tag) && !value.is_empty() {
                tags.insert(tag.to_owned(), value.clone());
            }
        }
    }
    // The segment information may hold the title on its own.
    if let Some(title) = &layout.info_title {
        if !tags.contains_key("title") {
            tags.insert("title".to_owned(), title.clone());
        }
    }
    Ok(tags)
}

fn build_tag(
    tag_id: u32,
    target_type_id: u32,
    target_type: u64,
    merged: &[(String, String)],
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&ebml_elem(target_type_id, &uint_bytes(target_type)));
    for (name, value) in merged {
        let mut simple = Vec::new();
        simple.extend_from_slice(&ebml_elem(TAG_NAME_ID, name.as_bytes()));
        simple.extend_from_slice(&ebml_elem(TAG_STRING_ID, value.as_bytes()));
        body.extend_from_slice(&ebml_elem(SIMPLE_TAG_ID, &simple));
    }
    ebml_elem(tag_id, &body)
}

fn rebuild_tags(
    bytes: &[u8],
    layout: &MkvLayout,
    merged: &[(String, String)],
    target_type: u64,
) -> Option<Vec<u8>> {
    let tag_children = match &layout.tags {
        None => Vec::new(),
        Some(tags) => walk_ebml(bytes, tags.data_start, tags.data_end).unwrap_or_default(),
    };
    let mut body = Vec::new();
    let mut first_done = false;
    for child in &tag_children {
        if (child.id == TAG_ID || child.id == TAG_ID_MODERN) && !first_done {
            body.extend_from_slice(&build_tag(
                layout.tag_id,
                layout.target_type_id,
                target_type,
                merged,
            ));
            first_done = true;
            continue;
        }
        if child.id == TAG_ID || child.id == TAG_ID_MODERN {
            // The entries of the other tag elements are merged into the first.
            continue;
        }
        body.extend_from_slice(&ebml_reemit(bytes, child));
    }
    if !first_done && !merged.is_empty() {
        body.extend_from_slice(&build_tag(
            layout.tag_id,
            layout.target_type_id,
            target_type,
            merged,
        ));
    }
    if body.is_empty() {
        None
    } else {
        Some(ebml_elem(TAGS_ID, &body))
    }
}

/// The place of the children of a segment, and where they land after the
/// segment is rewritten.
///
/// A Matroska file holds positions that name the place of an element inside
/// the segment: the seek head names the elements a reader may jump to and
/// the cue index names the clusters. Those positions are counted from the
/// first byte of the segment data, so an element that grows moves every
/// element that stands behind it.
struct MkvPositions {
    /// The place of every child of the segment, as the file holds it now.
    old: Vec<u64>,
    /// The place of every child of the segment, as the rewritten file holds
    /// it.
    new: Vec<u64>,
}

impl MkvPositions {
    /// The place a position the file holds moves to.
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

/// The places the children of a segment land, given the length each of them
/// takes in the rewritten segment.
fn mkv_positions(old: &[u64], lengths: &[usize]) -> MkvPositions {
    let mut new = Vec::with_capacity(old.len());
    let mut running = 0u64;
    for length in lengths {
        new.push(running);
        running += *length as u64;
    }
    MkvPositions {
        old: old.to_vec(),
        new,
    }
}

/// What a child of the segment becomes in the rewritten segment.
enum MkvChild {
    /// The element is written as it stands.
    Keep,
    /// The element is replaced by other bytes, or dropped.
    Replace(Option<Vec<u8>>),
    /// The element holds positions and is rebuilt.
    SeekHead,
    /// The element holds positions and is rebuilt.
    Cues,
}

fn rebuild_seekhead(bytes: &[u8], head: &Ebml, positions: &MkvPositions, live: &[u32]) -> Vec<u8> {
    let seeks = walk_ebml(bytes, head.data_start, head.data_end).unwrap_or_default();
    let mut body = Vec::new();
    for seek in &seeks {
        if seek.id != SEEK_ID {
            body.extend_from_slice(&ebml_reemit_verbatim(bytes, seek));
            continue;
        }
        let fields = walk_ebml(bytes, seek.data_start, seek.data_end).unwrap_or_default();
        // The seek names the element it points at, so a seek of an element
        // the file no longer holds is dropped.
        let target = fields
            .iter()
            .find(|field| field.id == SEEK_TARGET_ID)
            .and_then(|field| {
                let data = &bytes[field.data_start..field.data_end];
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
                if let Some(old) = read_ebml_uint(bytes, field) {
                    let shifted = positions.apply(old);
                    seek_body.extend_from_slice(&ebml_elem(SEEK_POSITION_ID, &uint_bytes(shifted)));
                } else {
                    seek_body.extend_from_slice(&ebml_reemit_verbatim(bytes, field));
                }
            } else {
                seek_body.extend_from_slice(&ebml_reemit_verbatim(bytes, field));
            }
        }
        body.extend_from_slice(&ebml_elem(SEEK_ID, &seek_body));
    }
    ebml_elem(SEEK_HEAD_ID, &body)
}

fn rebuild_cues(bytes: &[u8], cues: &Ebml, positions: &MkvPositions) -> Vec<u8> {
    let points = walk_ebml(bytes, cues.data_start, cues.data_end).unwrap_or_default();
    let mut body = Vec::new();
    for point in &points {
        if point.id != CUE_POINT_ID {
            body.extend_from_slice(&ebml_reemit_verbatim(bytes, point));
            continue;
        }
        let fields = walk_ebml(bytes, point.data_start, point.data_end).unwrap_or_default();
        let mut point_body = Vec::new();
        for field in &fields {
            if field.id == CUE_TRACK_POSITIONS_ID {
                let inner = walk_ebml(bytes, field.data_start, field.data_end).unwrap_or_default();
                let mut inner_body = Vec::new();
                for sub in &inner {
                    if sub.id == CUE_CLUSTER_POSITION_ID {
                        if let Some(old) = read_ebml_uint(bytes, sub) {
                            let shifted = positions.apply(old);
                            inner_body.extend_from_slice(&ebml_elem(
                                CUE_CLUSTER_POSITION_ID,
                                &uint_bytes(shifted),
                            ));
                        } else {
                            inner_body.extend_from_slice(&ebml_reemit_verbatim(bytes, sub));
                        }
                    } else {
                        inner_body.extend_from_slice(&ebml_reemit_verbatim(bytes, sub));
                    }
                }
                point_body.extend_from_slice(&ebml_elem(CUE_TRACK_POSITIONS_ID, &inner_body));
            } else {
                point_body.extend_from_slice(&ebml_reemit_verbatim(bytes, field));
            }
        }
        body.extend_from_slice(&ebml_elem(CUE_POINT_ID, &point_body));
    }
    ebml_elem(CUES_ID, &body)
}

/// Rebuild the segment information box with the title the request carries.
fn rebuild_info(bytes: &[u8], info: &Ebml, title: Option<&str>) -> Option<Vec<u8>> {
    let children = walk_ebml(bytes, info.data_start, info.data_end).ok()?;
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
        body.extend_from_slice(&ebml_reemit(bytes, child));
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

fn emit_mkv(
    bytes: &[u8],
    layout: &MkvLayout,
    new_tags: Option<&[u8]>,
    new_info: Option<&[u8]>,
) -> R<Vec<u8>> {
    let segment_start = layout.segment.data_start;
    let children = walk_ebml(bytes, segment_start, layout.segment.data_end)?;
    // What each child of the segment becomes.
    let plans: Vec<MkvChild> = children
        .iter()
        .map(|child| {
            if layout
                .tags
                .as_ref()
                .is_some_and(|tags| tags.start == child.start)
            {
                MkvChild::Replace(new_tags.map(<[u8]>::to_vec))
            } else if layout
                .info
                .as_ref()
                .is_some_and(|info| info.start == child.start)
            {
                MkvChild::Replace(new_info.map(<[u8]>::to_vec))
            } else if child.id == SEEK_HEAD_ID {
                MkvChild::SeekHead
            } else if child.id == CUES_ID {
                MkvChild::Cues
            } else {
                MkvChild::Keep
            }
        })
        .collect();
    // The place of every child, counted from the first byte of the segment
    // data, as the file holds it now.
    let old: Vec<u64> = children
        .iter()
        .map(|child| (child.start - segment_start) as u64)
        .collect();
    // The elements the rewritten file still holds, so a seek that names a
    // removed element can go.
    let live: Vec<u32> = children
        .iter()
        .enumerate()
        .filter(|(index, _)| !matches!(plans[*index], MkvChild::Replace(None)))
        .map(|(_, child)| child.id)
        .collect();
    // The length every child takes in the rewritten segment. The two
    // elements that carry positions depend on the place of the others, and
    // the place of the others depends on the length of the two, so the
    // rounds settle the two against each other.
    let mut lengths: Vec<usize> = children
        .iter()
        .enumerate()
        .map(|(index, child)| match &plans[index] {
            MkvChild::Keep => child.data_end - child.start,
            MkvChild::Replace(Some(body)) => body.len(),
            MkvChild::Replace(None) => 0,
            MkvChild::SeekHead | MkvChild::Cues => child.data_end - child.start,
        })
        .collect();
    for _ in 0..8 {
        let positions = mkv_positions(&old, &lengths);
        let mut settled = true;
        for (index, plan) in plans.iter().enumerate() {
            let length = match plan {
                MkvChild::SeekHead => {
                    rebuild_seekhead(bytes, &children[index], &positions, &live).len()
                }
                MkvChild::Cues => rebuild_cues(bytes, &children[index], &positions).len(),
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
    let mut body = Vec::new();
    for (index, plan) in plans.iter().enumerate() {
        match plan {
            MkvChild::Keep => {
                body.extend_from_slice(&ebml_reemit_verbatim(bytes, &children[index]))
            }
            MkvChild::Replace(Some(replacement)) => body.extend_from_slice(&replacement),
            MkvChild::Replace(None) => {}
            MkvChild::SeekHead => body.extend_from_slice(&rebuild_seekhead(
                bytes,
                &children[index],
                &positions,
                &live,
            )),
            MkvChild::Cues => {
                body.extend_from_slice(&rebuild_cues(bytes, &children[index], &positions))
            }
        }
    }
    // A file that carried no tag element gains one at the end of the
    // segment, which moves nothing that stands before it.
    if layout.tags.is_none() {
        if let Some(new_tags) = new_tags {
            body.extend_from_slice(new_tags);
        }
    }
    let mut segment = Vec::with_capacity(body.len() + 16);
    ebml_write_id(&mut segment, SEGMENT_ID);
    ebml_write_size(&mut segment, body.len());
    segment.extend_from_slice(&body);
    let mut file = Vec::with_capacity(layout.header_end + segment.len());
    file.extend_from_slice(&bytes[0..layout.header_end]);
    file.extend_from_slice(&segment);
    // Whatever the file holds after the segment keeps its place.
    if layout.segment.data_end < bytes.len() {
        file.extend_from_slice(&bytes[layout.segment.data_end..]);
    }
    Ok(file)
}

fn write_mkv(bytes: &[u8], changes: &TagChanges) -> R<Vec<u8>> {
    let layout = parse_mkv(bytes)?;
    let mut merged: Vec<(String, String)> = Vec::new();
    let mut emitted: Vec<&str> = Vec::new();
    for (name, value) in &layout.entries {
        match mkv_tag(name) {
            Some(tag) => match changes.get(tag) {
                Some(TagChange::Set(value)) => {
                    let stored = if tag == "language" {
                        normalize_language(value)?
                    } else {
                        value.clone()
                    };
                    merged.push((mkv_atom(tag).to_owned(), stored));
                    emitted.push(tag);
                }
                Some(TagChange::Remove) => {}
                None => merged.push((name.clone(), value.clone())),
            },
            None => merged.push((name.clone(), value.clone())),
        }
    }
    for tag in TAGS {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            // The title lives in the segment information when the file keeps
            // it there, so it is not written a second time.
            if !emitted.contains(&tag) && !(tag == "title" && layout.info_title.is_some()) {
                let stored = if tag == "language" {
                    normalize_language(value)?
                } else {
                    value.clone()
                };
                merged.push((mkv_atom(tag).to_owned(), stored));
            }
        }
    }
    let target_type = layout.target_type.unwrap_or(50);
    let new_tags = if layout.tags.is_some() || !merged.is_empty() {
        rebuild_tags(bytes, &layout, &merged, target_type)
    } else {
        None
    };
    // The segment information holds the title when the file keeps it there.
    let new_info = match (&layout.info, layout.info_title.as_ref()) {
        (Some(info), _) => {
            let title = match changes.get("title") {
                Some(TagChange::Set(value)) => Some(value.clone()),
                Some(TagChange::Remove) => None,
                None => layout.info_title.clone(),
            };
            rebuild_info(bytes, info, title.as_deref())
        }
        _ => None,
    };
    emit_mkv(bytes, &layout, new_tags.as_deref(), new_info.as_deref())
}

fn strip_mkv(bytes: &[u8]) -> R<Vec<u8>> {
    let layout = parse_mkv(bytes)?;
    if layout.tags.is_none() && layout.info_title.is_none() {
        return Ok(bytes.to_vec());
    }
    // The title in the segment information goes with the tags.
    let new_info = match &layout.info {
        Some(info) => rebuild_info(bytes, info, None),
        None => None,
    };
    emit_mkv(bytes, &layout, None, new_info.as_deref())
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
        .ok_or_else(|| "The sidecar is not a disc-library metadata sidecar".to_owned())?;
    for key in object.keys() {
        if key != "format" && key != "tags" {
            return Err(format!("Unknown sidecar field {key:?}"));
        }
    }
    let marker = object.get("format").and_then(Value::as_str);
    if marker != Some(SIDECAR_MARKER) {
        return Err("The sidecar is not a disc-library metadata sidecar".into());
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
        .ok_or_else(|| "The sidecar is not a disc-library metadata sidecar".to_owned())?;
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
