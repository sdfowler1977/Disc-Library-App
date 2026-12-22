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
use std::collections::BTreeMap;
use std::ffi::OsStr;
use std::fs::{self, FileTimes, OpenOptions};
use std::path::{Path, PathBuf};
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
        Container::Mp3 => format!(
            "The {file_name} file is neither an ID3-tagged nor an MPEG audio file"
        ),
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
    let language = match input.get("language") {
        None => "eng".to_owned(),
        Some(Value::String(text)) => normalize_language(text)?,
        Some(_) => return Err("The language field must be three letters of text".into()),
    };
    Ok(Options {
        sidecar_format,
        preserve_timestamps,
        auto_export_nfo,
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
                let number = parse_tag_number(tag, trimmed)?;
                return Ok(TagChange::Set(number.to_string()));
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

fn parse_tag_number(tag: &str, text: &str) -> R<u32> {
    let head = text.split('/').next().unwrap_or(text).trim();
    head.parse::<u32>()
        .map_err(|_| format!("The {tag} tag {text:?} must be a whole number"))
}

fn require_path(input: &Value, key: &str) -> R<PathBuf> {
    match input.get(key) {
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(PathBuf::from(text)),
        Some(Value::String(_)) => Err(format!("The {key} path is blank")),
        Some(_) => Err(format!("The {key} field must be a path")),
        None => Err(format!("Provide a {key}")),
    }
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
                out.push(PathBuf::from(text));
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
            let path = PathBuf::from(text);
            if path.is_dir() {
                let stem = source.file_stem().ok_or_else(|| {
                    format!("The source {} has no file name", source.display())
                })?;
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
                format!("The output path {} has no container extension", path.display())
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
                results.push(
                    outcome.map_err(|e| {
                        if batch > 1 {
                            format!("Source {}: {e}", index + 1)
                        } else {
                            e
                        }
                    })?,
                );
            }
        }
        "write" => {
            for (index, source) in sources.iter().enumerate() {
                let outcome = (|| -> R<Value> {
                    let (container, bytes) = detect(source)?;
                    reject_unsupported(container, &changes)?;
                    let target = resolve_output(source, container, output, batch)?;
                    let written = apply_tags(container, &bytes, &changes, &options)?;
                    write_output(source, &target, &written, &options)?;
                    let final_tags = read_tags(container, &written)?;
                    let mut result = json!({
                        "operation": "metadata_tag_editor",
                        "action": "write",
                        "container": container.name(),
                        "source": source.display().to_string(),
                        "output": target.display().to_string(),
                        "applied": tags_json(&applied_map(&changes)),
                        "removed": removed_list(&changes),
                        "output_bytes": written.len(),
                    });
                    if options.auto_export_nfo {
                        let nfo = auto_nfo(&target, &final_tags)?;
                        result["nfo"] = json!(nfo.display().to_string());
                    }
                    Ok(result)
                })();
                results.push(
                    outcome.map_err(|e| {
                        if batch > 1 {
                            format!("Source {}: {e}", index + 1)
                        } else {
                            e
                        }
                    })?,
                );
            }
        }
        "strip" => {
            for (index, source) in sources.iter().enumerate() {
                let outcome = (|| -> R<Value> {
                    let (container, bytes) = detect(source)?;
                    let present = read_tags(container, &bytes)?;
                    let target = resolve_output(source, container, output, batch)?;
                    let stripped = strip_tags(container, &bytes)?;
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
                    if options.auto_export_nfo {
                        let nfo = auto_nfo(&target, &TagMap::new())?;
                        result["nfo"] = json!(nfo.display().to_string());
                    }
                    Ok(result)
                })();
                results.push(
                    outcome.map_err(|e| {
                        if batch > 1 {
                            format!("Source {}: {e}", index + 1)
                        } else {
                            e
                        }
                    })?,
                );
            }
        }
        "export_sidecar" => {
            let source = &sources[0];
            let (container, bytes) = detect(source)?;
            let sidecar = require_path(input, "sidecar")?;
            let tags = read_tags(container, &bytes)?;
            let (target, format) = resolve_sidecar_target(&sidecar, &options)?;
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
            let written = apply_tags(container, &bytes, &imported, &options)?;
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
            if options.auto_export_nfo {
                let nfo = auto_nfo(&target, &final_tags)?;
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
    fs::write(target, bytes).map_err(|e| format!("{}: {e}", target.display()))?;
    if let Some(times) = &times {
        apply_times(target, times)?;
    }
    Ok(())
}

fn capture_times(path: &Path) -> R<(SystemTime, SystemTime)> {
    let meta = fs::metadata(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let accessed = meta.accessed().map_err(|e| format!("{}: {e}", path.display()))?;
    let modified = meta.modified().map_err(|e| format!("{}: {e}", path.display()))?;
    Ok((accessed, modified))
}

fn apply_times(path: &Path, times: &(SystemTime, SystemTime)) -> R<()> {
    let file = OpenOptions::new()
        .write(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let stamped = FileTimes::new()
        .set_accessed(times.0)
        .set_modified(times.1);
    file.set_times(stamped).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(())
}

fn auto_nfo(target: &Path, tags: &TagMap) -> R<PathBuf> {
    let stem = target
        .file_stem()
        .ok_or_else(|| "The output has no file name".to_owned())?;
    let path = target.with_file_name(format!("{}.nfo", stem.to_string_lossy()));
    write_sidecar(&path, "nfo", tags)?;
    Ok(path)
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
        let size =
            u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
                as usize;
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
        let size =
            u32::from_le_bytes([bytes[pos + 4], bytes[pos + 5], bytes[pos + 6], bytes[pos + 7]])
                as usize;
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
    let inner: usize = 4 + subs.iter().map(|(_, payload)| 8 + payload.len()).sum::<usize>();
    out.extend_from_slice(&(inner as u32).to_le_bytes());
    out.extend_from_slice(b"INFO");
    for (id, payload) in subs {
        out.extend_from_slice(id);
        out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
        out.extend_from_slice(payload);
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
                    None => subs.push((sub.id, bytes[sub.payload..sub.payload + sub.size].to_vec())),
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
    out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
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
    out.extend_from_slice(&((body.len() + 4) as u32).to_le_bytes());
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
fn flac_canonical(atom: &str) -> Option<&'static str> {
    let upper = atom.to_ascii_uppercase();
    TAGS
        .iter()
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
    let vlen =
        u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]) as usize;
    if 4 + vlen + 4 > payload.len() {
        return Err("The VORBIS_COMMENT vendor string does not fit".into());
    }
    let vendor = payload[4..4 + vlen].to_vec();
    let mut pos = 4 + vlen;
    let count = u32::from_le_bytes([payload[pos], payload[pos + 1], payload[pos + 2], payload[pos + 3]]) as usize;
    pos += 4;
    let mut entries = Vec::new();
    for _ in 0..count {
        if pos + 4 > payload.len() {
            return Err("The VORBIS_COMMENT comment count does not fit".into());
        }
        let len = u32::from_le_bytes([payload[pos], payload[pos + 1], payload[pos + 2], payload[pos + 3]]) as usize;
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
        out.extend_from_slice(&bytes[block.header..block.header + 4 + block.size]);
        if need_insert && !inserted && block.ty == 0 {
            out.extend_from_slice(&with_last_flag(&vc_payload, false));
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
        let size = if version >= 4 {
            sync
        } else if 10 + plain <= bytes.len() {
            plain
        } else {
            sync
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
            let plain =
                u32::from_be_bytes([region[pos + 4], region[pos + 5], region[pos + 6], region[pos + 7]])
                    as usize;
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
                let combined =
                    0x10000 | ((unit as u32 - 0xD800) << 10) | (low as u32 - 0xDC00);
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
                let combined =
                    0x10000 | ((unit as u32 - 0xD800) << 10) | (low as u32 - 0xDC00);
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

fn decode_id3_text(enc: u8, bytes: &[u8], version: u8) -> String {
    let decoded = match enc {
        0 => decode_latin1(bytes),
        1 => {
            if version >= 4 {
                match String::from_utf8(bytes.to_vec()) {
                    Ok(text) => text,
                    Err(_) => decode_latin1(bytes),
                }
            } else {
                decode_utf16(bytes)
            }
        }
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
        return decode_latin1(&payload[3..]).trim_end_matches('\0').to_owned();
    }
    if payload.len() < 5 {
        return String::new();
    }
    let enc = payload[0];
    let rest = &payload[4..];
    let term_len = if enc == 2 || enc == 3 { 2 } else { 1 };
    let mut desc_end = None;
    let mut index = 0;
    while index + term_len <= rest.len() {
        if rest[index..index + term_len].iter().all(|byte| *byte == 0) {
            desc_end = Some(index + term_len);
            break;
        }
        index += 1;
    }
    let text = match desc_end {
        Some(end) => &rest[end..],
        None => rest,
    };
    decode_id3_text(enc, text, version)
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
        let Some(tag) = id3_tag(&frame.id, image.version) else {
            continue;
        };
        if tags.contains_key(tag) {
            continue;
        }
        if let Some(value) = decode_frame_text(tag, &frame.payload, image.version) {
            tags.insert(tag.to_owned(), value);
        }
    }
    Ok(tags)
}

fn build_frame(tag: &str, value: &str, language: &str) -> Vec<u8> {
    let id = id3_atom(tag);
    let mut payload = Vec::with_capacity(4 + value.len());
    payload.push(1u8);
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
                existing_language =
                    Some(decode_id3_text(frame.payload[0], &frame.payload[1..], image.version));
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
        match id3_tag(&frame.id, image.version) {
            Some(tag) => match changes.get(tag) {
                Some(TagChange::Set(value)) => {
                    let frame_value = if tag == "language" {
                        language.clone()
                    } else {
                        value.clone()
                    };
                    out_frames.push(build_frame(tag, &frame_value, &language));
                    emitted.push(tag);
                }
                Some(TagChange::Remove) => {}
                None => out_frames.push(rebuild_frame(&frame.id, &frame.flags, &frame.payload)),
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
                let frame_value = if tag == "language" {
                    language.clone()
                } else {
                    value.clone()
                };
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

fn mp4_trkn_item(track: u16, total: u16) -> Vec<u8> {
    let mut body = Vec::with_capacity(4);
    body.extend_from_slice(&track.to_be_bytes());
    body.extend_from_slice(&total.to_be_bytes());
    box_wrap(b"trkn", &full_box(b"data", 0, 0, &body))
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
    if payload.len() < 4 {
        return None;
    }
    let mut rest = &payload[4..];
    if rest.len() >= 4 && rest[0] == 0 && rest[1] == 0 && rest[2] == 0 && rest[3] == 0 {
        rest = &rest[4..];
    }
    if ty == b"trkn" {
        if rest.len() < 2 {
            return None;
        }
        let track = u16::from_be_bytes([rest[0], rest[1]]);
        return Some(track.to_string());
    }
    Some(String::from_utf8_lossy(rest).into_owned())
}

/// The total-tracks field of a trkn item. Real files carry either a compact
/// `[track][total]` payload or an 8-byte padded variant with the total at a
/// different offset; a zero direct candidate selects the shifted one.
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
    if payload.len() < 8 {
        return 0;
    }
    let mut rest = &payload[4..];
    if rest.len() >= 8 && rest[0] == 0 && rest[1] == 0 && rest[2] == 0 && rest[3] == 0 {
        rest = &rest[4..];
    }
    if rest.len() < 4 {
        return 0;
    }
    let direct = u16::from_be_bytes([rest[2], rest[3]]);
    if rest.len() >= 6 && direct == 0 {
        let shifted = u16::from_be_bytes([rest[4], rest[5]]);
        if shifted != 0 {
            return shifted;
        }
    }
    direct
}

fn read_mp4_tags(bytes: &[u8]) -> R<TagMap> {
    let spans = parse_mp4_boxes(bytes, 0, bytes.len())?;
    let moov = spans
        .iter()
        .find(|span| span.ty == *b"moov")
        .ok_or_else(|| "The MP4 file has no moov box".to_owned())?;
    let mut tags = TagMap::new();
    let Some((ilst, _)) = find_ilst(bytes, moov) else {
        return Ok(tags);
    };
    let Ok(items) = parse_mp4_boxes(bytes, ilst.start + ilst.header, ilst.end) else {
        return Ok(tags);
    };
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
    Ok(tags)
}

fn build_mp4_item(tag: &str, value: &str, trkn_total: u16) -> R<Vec<u8>> {
    let atom = mp4_atom(tag)
        .ok_or_else(|| format!("The MP4 container has no atom for the {tag} tag"))?;
    if tag == "track" {
        let track = value
            .parse::<u32>()
            .map_err(|_| format!("The track tag {value:?} must be a whole number"))?;
        if track > u16::MAX as u32 {
            return Err(format!(
                "The track tag {track} exceeds the MP4 track range of 65535"
            ));
        }
        return Ok(mp4_trkn_item(track as u16, trkn_total));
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

fn rebuild_udta_payload(bytes: &[u8], udta_children: &[Mp4Span], items: &[Vec<u8>]) -> Vec<u8> {
    let mut body = Vec::new();
    let meta = udta_children.iter().find(|span| span.ty == *b"meta");
    let direct_ilst = udta_children.iter().find(|span| span.ty == *b"ilst");
    let mut handled = false;
    for span in udta_children {
        if let Some(meta) = meta {
            if span.start == meta.start {
                if let Some(meta_box) = rebuild_meta_payload(bytes, meta, items) {
                    body.extend_from_slice(&meta_box);
                }
                handled = true;
                continue;
            }
        } else if let Some(ilst) = direct_ilst {
            if span.start == ilst.start {
                if !items.is_empty() {
                    body.extend_from_slice(&box_wrap(b"ilst", &concat_items(items)));
                }
                handled = true;
                continue;
            }
        }
        body.extend_from_slice(&bytes[span.start..span.end]);
    }
    if !handled && !items.is_empty() {
        body.extend_from_slice(&build_meta_box(items));
    }
    body
}

fn rebuild_moov(bytes: &[u8], moov: &Mp4Span, items: &[Vec<u8>]) -> R<Vec<u8>> {
    let moov_children = parse_mp4_boxes(bytes, moov.start + moov.header, moov.end)?;
    let udta_index = moov_children.iter().position(|span| span.ty == *b"udta");
    let new_udta: Option<Vec<u8>> = match udta_index {
        None => {
            if items.is_empty() {
                None
            } else {
                Some(build_meta_box(items))
            }
        }
        Some(index) => {
            let udta = &moov_children[index];
            let udta_children = parse_mp4_boxes(bytes, udta.start + udta.header, udta.end)?;
            Some(rebuild_udta_payload(bytes, &udta_children, items))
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
    for tag in TAGS {
        if let Some(TagChange::Set(value)) = changes.get(tag) {
            if !emitted.contains(&tag) {
                merged.push(build_mp4_item(tag, value, trkn_total)?);
            }
        }
    }
    let new_moov = rebuild_moov(bytes, moov, &merged)?;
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
        let meta_children =
            parse_mp4_boxes(bytes, meta.start + meta.header + 4, meta.end).ok()?;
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
    let new_moov = rebuild_moov(bytes, moov, &[])?;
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
    let moov_header = if moov.len() >= 16 && moov[4..8] == *b"moov" && u32::from_be_bytes([moov[0], moov[1], moov[2], moov[3]]) == 1 {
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

fn fix_trak(
    moov: &mut Vec<u8>,
    span: &Mp4Span,
    moov_end_old: usize,
    delta: i64,
) -> R<()> {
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
            let deeper = parse_mp4_boxes(moov, grandchild.start + grandchild.header, grandchild.end)?;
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

fn patch_offset_box(
    moov: &mut Vec<u8>,
    span: &Mp4Span,
    moov_end_old: usize,
    delta: i64,
) -> R<()> {
    let entry_size = if span.ty == *b"stco" { 4 } else { 8 };
    let start = span.start + span.header;
    let len = span.end - start;
    let mut count_pos = None;
    if len >= 8 {
        let count = u32::from_be_bytes([moov[start + 4], moov[start + 5], moov[start + 6], moov[start + 7]]) as usize;
        if 8 + count * entry_size == len {
            count_pos = Some(start + 4);
        }
    }
    if count_pos.is_none() && len >= 4 {
        let count = u32::from_be_bytes([moov[start], moov[start + 1], moov[start + 2], moov[start + 3]]) as usize;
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
const TAG_ID: u32 = 0x73C4;
const TARGET_TYPE_VALUE_ID: u32 = 0x63CA;
const SIMPLE_TAG_ID: u32 = 0x67C8;
const TAG_NAME_ID: u32 = 0x45A3;
const TAG_STRING_ID: u32 = 0x4487;
const SEEK_HEAD_ID: u32 = 0x114D_9B74;
const SEEK_ID: u32 = 0x4DBB;
const SEEK_POSITION_ID: u32 = 0x53AC;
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
    let size_len = ebml_id_len(bytes[size_pos]);
    if size_pos + size_len > hi {
        return Err("The EBML element size is truncated".into());
    }
    let mask = (1u64 << (7 * size_len)) - 1;
    let mut size: u64 = (bytes[size_pos] as u64) & mask;
    for index in 1..size_len {
        size = (size << 8) | bytes[size_pos + index] as u64;
    }
    let data_start = size_pos + size_len;
    let unknown = size == mask;
    let data_end = if unknown { hi } else { data_start + size as usize };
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

fn read_ebml_doctype(bytes: &[u8]) -> R<String> {
    let header = parse_ebml_elem(bytes, 0, bytes.len())?;
    if header.id != EBML_ID {
        return Err("The file does not start with the EBML header".into());
    }
    let children = walk_ebml(bytes, header.data_start, header.data_end)?;
    for child in children {
        if child.id == DOCTYPE_ID {
            return Ok(String::from_utf8_lossy(&bytes[child.data_start..child.data_end]).into_owned());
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
    target_type: Option<u64>,
    entries: Vec<(String, String)>,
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
    let tags = segment_children.iter().find(|elem| elem.id == TAGS_ID).cloned();
    let (target_type, entries) = match &tags {
        None => (None, Vec::new()),
        Some(tags) => {
            let tag_children = walk_ebml(bytes, tags.data_start, tags.data_end)?;
            let first = tag_children.iter().find(|elem| elem.id == TAG_ID);
            match first {
                None => (None, Vec::new()),
                Some(first) => {
                    let inner = walk_ebml(bytes, first.data_start, first.data_end)?;
                    let target = inner
                        .iter()
                        .find(|elem| elem.id == TARGET_TYPE_VALUE_ID)
                        .and_then(|elem| read_ebml_uint(bytes, elem));
                    let mut entries = Vec::new();
                    for simple in inner.iter().filter(|elem| elem.id == SIMPLE_TAG_ID) {
                        let fields =
                            walk_ebml(bytes, simple.data_start, simple.data_end).unwrap_or_default();
                        let name = fields
                            .iter()
                            .find(|elem| elem.id == TAG_NAME_ID)
                            .and_then(|elem| String::from_utf8(bytes[elem.data_start..elem.data_end].to_vec()).ok());
                        let value = fields
                            .iter()
                            .find(|elem| elem.id == TAG_STRING_ID)
                            .and_then(|elem| String::from_utf8(bytes[elem.data_start..elem.data_end].to_vec()).ok());
                        if let (Some(name), Some(value)) = (name, value) {
                            entries.push((name, value));
                        }
                    }
                    (target, entries)
                }
            }
        }
    };
    Ok(MkvLayout {
        header_end: header.data_end,
        segment,
        tags,
        target_type,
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
    Ok(tags)
}

fn build_tag(target_type: u64, merged: &[(String, String)]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&ebml_elem(
        TARGET_TYPE_VALUE_ID,
        &uint_bytes(target_type),
    ));
    for (name, value) in merged {
        let mut simple = Vec::new();
        simple.extend_from_slice(&ebml_elem(TAG_NAME_ID, name.as_bytes()));
        simple.extend_from_slice(&ebml_elem(TAG_STRING_ID, value.as_bytes()));
        body.extend_from_slice(&ebml_elem(SIMPLE_TAG_ID, &simple));
    }
    ebml_elem(TAG_ID, &body)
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
        if child.id == TAG_ID && !first_done {
            body.extend_from_slice(&build_tag(target_type, merged));
            first_done = true;
            continue;
        }
        body.extend_from_slice(&ebml_reemit(bytes, child));
    }
    if !first_done && !merged.is_empty() {
        body.extend_from_slice(&build_tag(target_type, merged));
    }
    if body.is_empty() {
        None
    } else {
        Some(ebml_elem(TAGS_ID, &body))
    }
}

fn shift_position(old: u64, delta: i64, tags_rel: usize) -> u64 {
    if (old as usize) >= tags_rel {
        let shifted = old as i64 + delta;
        if shifted >= 0 {
            shifted as u64
        } else {
            0
        }
    } else {
        old
    }
}

fn rebuild_seekhead(bytes: &[u8], head: &Ebml, delta: i64, tags_rel: usize) -> Vec<u8> {
    let seeks = walk_ebml(bytes, head.data_start, head.data_end).unwrap_or_default();
    let mut body = Vec::new();
    for seek in &seeks {
        if seek.id != SEEK_ID {
            body.extend_from_slice(&ebml_reemit(bytes, seek));
            continue;
        }
        let fields = walk_ebml(bytes, seek.data_start, seek.data_end).unwrap_or_default();
        let mut seek_body = Vec::new();
        for field in &fields {
            if field.id == SEEK_POSITION_ID {
                if let Some(old) = read_ebml_uint(bytes, field) {
                    let shifted = shift_position(old, delta, tags_rel);
                    seek_body.extend_from_slice(&ebml_elem(SEEK_POSITION_ID, &uint_bytes(shifted)));
                } else {
                    seek_body.extend_from_slice(&ebml_reemit(bytes, field));
                }
            } else {
                seek_body.extend_from_slice(&ebml_reemit(bytes, field));
            }
        }
        body.extend_from_slice(&ebml_elem(SEEK_ID, &seek_body));
    }
    ebml_elem(SEEK_HEAD_ID, &body)
}

fn rebuild_cues(bytes: &[u8], cues: &Ebml, delta: i64, tags_rel: usize) -> Vec<u8> {
    let points = walk_ebml(bytes, cues.data_start, cues.data_end).unwrap_or_default();
    let mut body = Vec::new();
    for point in &points {
        if point.id != CUE_POINT_ID {
            body.extend_from_slice(&ebml_reemit(bytes, point));
            continue;
        }
        let fields = walk_ebml(bytes, point.data_start, point.data_end).unwrap_or_default();
        let mut point_body = Vec::new();
        for field in &fields {
            if field.id == CUE_TRACK_POSITIONS_ID {
                let inner =
                    walk_ebml(bytes, field.data_start, field.data_end).unwrap_or_default();
                let mut inner_body = Vec::new();
                for sub in &inner {
                    if sub.id == CUE_CLUSTER_POSITION_ID {
                        if let Some(old) = read_ebml_uint(bytes, sub) {
                            let shifted = shift_position(old, delta, tags_rel);
                            inner_body
                                .extend_from_slice(&ebml_elem(CUE_CLUSTER_POSITION_ID, &uint_bytes(shifted)));
                        } else {
                            inner_body.extend_from_slice(&ebml_reemit(bytes, sub));
                        }
                    } else {
                        inner_body.extend_from_slice(&ebml_reemit(bytes, sub));
                    }
                }
                point_body.extend_from_slice(&ebml_elem(CUE_TRACK_POSITIONS_ID, &inner_body));
            } else {
                point_body.extend_from_slice(&ebml_reemit(bytes, field));
            }
        }
        body.extend_from_slice(&ebml_elem(CUE_POINT_ID, &point_body));
    }
    ebml_elem(CUES_ID, &body)
}

fn emit_mkv(bytes: &[u8], layout: &MkvLayout, new_tags: Option<&[u8]>) -> R<Vec<u8>> {
    let segment_children = walk_ebml(bytes, layout.segment.data_start, layout.segment.data_end)?;
    let old_tags_len = layout.tags.as_ref().map_or(0, |tags| tags.data_end - tags.start);
    let new_tags_len = new_tags.map_or(0, |tags| tags.len());
    let delta = new_tags_len as i64 - old_tags_len as i64;
    let tags_rel = layout
        .tags
        .as_ref()
        .map_or(usize::MAX, |tags| tags.start - layout.segment.data_start);
    let mut body = Vec::new();
    for child in &segment_children {
        if layout.tags.as_ref().is_some_and(|tags| child.start == tags.start) {
            if let Some(new_tags) = new_tags {
                body.extend_from_slice(new_tags);
            }
            continue;
        }
        if child.id == SEEK_HEAD_ID {
            body.extend_from_slice(&rebuild_seekhead(bytes, child, delta, tags_rel));
        } else if child.id == CUES_ID {
            body.extend_from_slice(&rebuild_cues(bytes, child, delta, tags_rel));
        } else {
            body.extend_from_slice(&ebml_reemit(bytes, child));
        }
    }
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
            if !emitted.contains(&tag) {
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
    emit_mkv(bytes, &layout, new_tags.as_deref())
}

fn strip_mkv(bytes: &[u8]) -> R<Vec<u8>> {
    let layout = parse_mkv(bytes)?;
    if layout.tags.is_none() {
        return Ok(bytes.to_vec());
    }
    emit_mkv(bytes, &layout, None)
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
        out.push_str(&format!(
            "  <{key}>{}</{key}>\n",
            escape_xml(value)
        ));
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
        let end = rest.find("?>").ok_or("The sidecar XML declaration is unterminated")?;
        rest = rest[end + 2..].trim_start();
    }
    loop {
        if rest.starts_with("<!--") {
            let end = rest.find("-->").ok_or("The sidecar comment is unterminated")?;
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
            let end = rest.find("-->").ok_or("The sidecar comment is unterminated")?;
            rest = rest[end + 3..].trim_start();
            continue;
        }
        if !rest.starts_with('<') {
            return Err("The sidecar carries stray text between its elements".into());
        }
        let close = rest.find('>').ok_or("The sidecar element is unterminated")?;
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
    fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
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