//! Playback preview thumbnails: the chapter and scrub previews a player shows
//! while the user moves along a video's timeline.
//!
//! One preview set is a folder that holds a thumbnail for every chapter, a
//! timestamped image at every configured interval, and an index naming each
//! image and the time it stands for. The set is generated on the active
//! compute topology with one reader per worker, every image is written
//! through the product's own encoders, and the set can be regenerated when
//! the source changes, cancelled while it runs, exported as a timestamped
//! sheet with its own index, and looked up by time so a player shows the
//! matching preview. The scaling, fitting, labelling, and encoding the
//! contact sheet already owns are reused as they are, so both surfaces
//! compose and write pictures the same way.

use std::collections::BTreeSet;
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::contact_sheet::{
    chapter_at, encode_canvas, field_bool, field_choice, field_color, field_float, field_text,
    field_uint, fit_picture, format_timestamp, frame_at_time, frame_duration_ms, frame_time_ms,
    pack, precision_picture, Fit, Format, ScaleFilter,
};
use crate::footage::{probe_precision_header, PrecisionHeader, PrecisionVideoReader};
use disc_library::content_fingerprint::content_digest;
use disc_library::interchange_atoms::Chapter;
use disc_library::live_chapter_markers::read_chapters;
use disc_library::media_pipeline::{active_topology, compute};
use disc_library::memory_budget::{reserve_host_chunk, reserve_host_memory, HostMemoryLease};
use disc_library::time_remap::{Colour, Picture};

type R<T> = Result<T, String>;

/// Exact IEEE 754 binary64 representation of 2^64 (`u64::MAX + 1`), used to
/// check whether a floating-point value lies strictly within `0..=u64::MAX`.
const U64_EXCLUSIVE_UPPER_F64: f64 = 18_446_744_073_709_551_616.0;

/// The operation name the registry, CLI, RPC, and GUI all carry.
pub const OPERATION: &str = "playback_preview_thumbnails";

/// The index file a preview set carries by default.
pub const DEFAULT_INDEX_NAME: &str = "preview_index.json";

/// The sheet index file an exported preview sheet carries by default.
pub const DEFAULT_SHEET_INDEX_NAME: &str = "preview_sheet_index.json";

/// The file a running generation announces itself with. A cancellation
/// request from another process is told by this file that a generation is
/// running, and the request itself is written beside it.
pub const STATE_FILE_NAME: &str = "generation.state";

/// The file a cancellation request is written to. A generation reads it
/// between the images it writes and stops when it finds it.
pub const CANCEL_FILE_NAME: &str = "cancel.request";

/// What one preview in a set stands for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PreviewKind {
    /// The image marks the start of a chapter.
    Chapter,
    /// The image marks a fixed interval along the timeline.
    Interval,
}

impl PreviewKind {
    fn name(self) -> &'static str {
        match self {
            PreviewKind::Chapter => "chapter",
            PreviewKind::Interval => "interval",
        }
    }

    fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "chapter" => Ok(PreviewKind::Chapter),
            "interval" => Ok(PreviewKind::Interval),
            other => Err(format!(
                "The preview kind must be one of chapter, interval, got {other}"
            )),
        }
    }
}

/// What one run of the operation does.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    /// Build the preview set from the source.
    Generate,
    /// Build the preview set again when the source changed.
    Regenerate,
    /// Ask a running generation to stop.
    Cancel,
    /// Compose the preview set into a timestamped sheet and an index.
    Export,
    /// Find the preview and the chapter a time falls on.
    Lookup,
    /// Report the state of the preview set without changing it.
    Status,
}

impl Action {
    fn name(self) -> &'static str {
        match self {
            Action::Generate => "generate",
            Action::Regenerate => "regenerate",
            Action::Cancel => "cancel",
            Action::Export => "export",
            Action::Lookup => "lookup",
            Action::Status => "status",
        }
    }

    fn parse(text: &str) -> R<Self> {
        match text.trim() {
            "generate" => Ok(Action::Generate),
            "regenerate" => Ok(Action::Regenerate),
            "cancel" => Ok(Action::Cancel),
            "export" => Ok(Action::Export),
            "lookup" => Ok(Action::Lookup),
            "status" => Ok(Action::Status),
            other => Err(format!(
                "{OPERATION}: unknown action '{other}' (expected generate, regenerate, cancel, export, lookup or status)"
            )),
        }
    }
}

/// One preview image a set holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreviewEntry {
    /// Where in the source the image stands, in milliseconds.
    pub timestamp_ms: u64,
    /// Whether the image marks a chapter or an interval.
    pub kind: PreviewKind,
    /// The chapter the image marks, when it marks one.
    pub chapter: Option<usize>,
    /// The chapter title the image marks, when it marks one.
    pub title: Option<String>,
    /// The image file name inside the preview set folder.
    pub file: String,
}

impl PreviewEntry {
    fn to_json(&self) -> Value {
        json!({
            "timestamp_ms": self.timestamp_ms,
            "kind": self.kind.name(),
            "chapter": self.chapter,
            "title": self.title,
            "file": self.file,
        })
    }

    fn from_json(value: &Value) -> R<Self> {
        let timestamp_ms = value["timestamp_ms"]
            .as_u64()
            .ok_or_else(|| format!("{OPERATION}: a preview entry carries no timestamp"))?;
        let kind = PreviewKind::parse(
            value["kind"]
                .as_str()
                .ok_or_else(|| format!("{OPERATION}: a preview entry carries no kind"))?,
        )?;
        let file = value["file"]
            .as_str()
            .ok_or_else(|| format!("{OPERATION}: a preview entry carries no file name"))?;
        let file = validate_plain_file_name("preview entry file", file)?;
        let chapter = match value["chapter"].as_u64() {
            Some(number) => Some(usize::try_from(number).map_err(|_| {
                format!("{OPERATION}: a preview entry chapter index is out of range")
            })?),
            None => None,
        };
        Ok(Self {
            timestamp_ms,
            kind,
            chapter,
            title: value["title"].as_str().map(str::to_owned),
            file,
        })
    }
}

/// Everything one run of the operation reads from its request.
#[derive(Debug)]
struct Options {
    source: PathBuf,
    output_dir: PathBuf,
    action: Action,
    interval_ms: u64,
    chapter_thumbnails: bool,
    thumbnail_width: u32,
    thumbnail_height: u32,
    scale_filter: ScaleFilter,
    fit: Fit,
    format: Format,
    background: u32,
    label_timestamp: bool,
    label_chapter: bool,
    label_px: u32,
    label_color: u32,
    sheet_rows: u32,
    sheet_columns: u32,
    sheet_spacing: u32,
    sheet_margin: u32,
    sheet_cell_width: u32,
    sheet_cell_height: u32,
    sheet_name_pattern: String,
    index_name: String,
    sheet_index_name: String,
    start_ms: u64,
    end_ms: u64,
    workers: u32,
    force: bool,
    position_ms: u64,
}

/// Reads one non-negative 64-bit whole number field from the request.
fn field_u64(input: &Value, key: &str, default: u64) -> R<u64> {
    match input.get(key) {
        Some(Value::Number(value)) => {
            if let Some(unsigned) = value.as_u64() {
                Ok(unsigned)
            } else if let Some(signed) = value.as_i64() {
                u64::try_from(signed).map_err(|_| format!("The {key} must not be negative"))
            } else if let Some(number) = value.as_f64() {
                if !number.is_finite() {
                    Err(format!("The {key} must be a whole number"))
                } else if number < 0.0 {
                    Err(format!("The {key} must not be negative"))
                } else if number.fract() != 0.0 {
                    Err(format!("The {key} must be a whole number"))
                } else if number >= U64_EXCLUSIVE_UPPER_F64 {
                    Err(format!("The {key} is out of range"))
                } else {
                    Ok(number as u64)
                }
            } else {
                Err(format!("The {key} must be a whole number"))
            }
        }
        Some(Value::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a whole number")),
    }
}

/// Validates an optional output directory path (empty or free of NUL bytes and
/// `..` parent-directory traversal).
fn validate_output_dir(raw: &str) -> R<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(PathBuf::new());
    }
    if raw.contains('\0') {
        return Err(format!(
            "{OPERATION}: the output_dir must not contain NUL bytes"
        ));
    }
    if Path::new(trimmed)
        .components()
        .any(|component| matches!(component, Component::ParentDir))
        || trimmed.split(['/', '\\']).any(|segment| segment == "..")
    {
        return Err(format!(
            "{OPERATION}: the output_dir must not contain '..' parent-directory traversal"
        ));
    }
    Ok(PathBuf::from(trimmed))
}

/// Validates a single-component plain file name staying strictly inside the
/// preview output directory.
fn validate_plain_file_name(field: &str, raw: &str) -> R<String> {
    disc_library::settings_registry::validate_plain_file_name(raw)
        .map_err(|reason| format!("{OPERATION}: invalid {field} '{raw}': {reason}"))?;
    Ok(raw.trim().to_string())
}

/// Validates a preview or sheet index file name (`index_name` /
/// `sheet_index_name`), rejecting path traversal, separators, drive prefixes,
/// and reserved control/staging/image names.
pub fn validate_index_name(field: &str, raw: &str) -> R<String> {
    disc_library::settings_registry::validate_preview_index_name(raw)
        .map_err(|reason| format!("{OPERATION}: invalid {field} '{raw}': {reason}"))?;
    Ok(raw.trim().to_string())
}

fn parse_options(request: &Value) -> R<Options> {
    // The action is read first: a request that names no action at all is a
    // request for a generation, and a request that names a wrong one is
    // refused whatever the source turns out to be.
    let action = Action::parse(&field_text(request, "action", "generate"))?;
    let source = field_text(request, "source", "");
    if source.trim().is_empty() {
        return Err(format!("{OPERATION}: the source is required"));
    }
    let source = PathBuf::from(source.trim());
    if !source.is_file() {
        return Err(format!("{OPERATION}: {} is not a file", source.display()));
    }
    let interval_seconds = field_float(request, "interval_seconds", 5.0)?;
    if !(interval_seconds > 0.0) {
        return Err(format!(
            "{OPERATION}: the interval_seconds must be greater than zero"
        ));
    }
    let scaled_ms = interval_seconds * 1000.0;
    if !scaled_ms.is_finite() || scaled_ms >= U64_EXCLUSIVE_UPPER_F64 {
        return Err(format!(
            "{OPERATION}: the interval_seconds exceeds the u64 millisecond range (max {} ms)",
            u64::MAX
        ));
    }
    let interval_ms = scaled_ms.round() as u64;
    if interval_ms == 0 {
        return Err(format!(
            "{OPERATION}: the interval_seconds must round to at least 1 ms"
        ));
    }
    let output_dir = validate_output_dir(&field_text(request, "output_dir", ""))?;
    let format = Format::parse(&field_choice(
        request,
        "format",
        &["png", "jpeg", "webp"],
        "png",
    )?)?;
    let index_name = {
        let name = field_text(request, "index_name", "");
        if name.trim().is_empty() {
            DEFAULT_INDEX_NAME.to_string()
        } else {
            validate_index_name("index_name", &name)?
        }
    };
    let explicit_sheet_index = request
        .get("sheet_index_name")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.trim().is_empty());
    let sheet_index_name = {
        let name = field_text(request, "sheet_index_name", "");
        if name.trim().is_empty() {
            DEFAULT_SHEET_INDEX_NAME.to_string()
        } else {
            validate_index_name("sheet_index_name", &name)?
        }
    };
    if (action == Action::Export || explicit_sheet_index)
        && index_name.eq_ignore_ascii_case(&sheet_index_name)
    {
        return Err(format!(
            "{OPERATION}: sheet_index_name ('{sheet_index_name}') must differ from index_name ('{index_name}') so exporting does not overwrite the preview index"
        ));
    }
    let sheet_name_pattern = {
        let pattern = field_text(request, "sheet_name_pattern", "");
        if pattern.trim().is_empty() {
            "{name}_preview_sheet_{page}".to_string()
        } else {
            validate_plain_file_name("sheet_name_pattern", &pattern)?
        }
    };
    let thumbnail_width = field_uint(request, "thumbnail_width", 160)?;
    if thumbnail_width == 0 {
        return Err(format!(
            "{OPERATION}: the thumbnail_width must be greater than zero"
        ));
    }
    let label_px = field_uint(request, "label_px", 14)?;
    if label_px == 0 {
        return Err(format!(
            "{OPERATION}: the label_px must be greater than zero"
        ));
    }
    let sheet_rows = field_uint(request, "sheet_rows", 4)?;
    if sheet_rows == 0 {
        return Err(format!(
            "{OPERATION}: the sheet_rows must be greater than zero"
        ));
    }
    let sheet_columns = field_uint(request, "sheet_columns", 5)?;
    if sheet_columns == 0 {
        return Err(format!(
            "{OPERATION}: the sheet_columns must be greater than zero"
        ));
    }
    Ok(Options {
        source,
        output_dir,
        action,
        interval_ms,
        chapter_thumbnails: field_bool(request, "chapter_thumbnails", true)?,
        thumbnail_width,
        thumbnail_height: field_uint(request, "thumbnail_height", 0)?,
        scale_filter: ScaleFilter::parse(&field_choice(
            request,
            "scale_filter",
            &["nearest", "bilinear", "box"],
            "bilinear",
        )?)?,
        fit: Fit::parse(&field_choice(
            request,
            "fit",
            &["contain", "stretch", "crop"],
            "contain",
        )?)?,
        format,
        background: field_color(request, "background", 0x00_00_00)?,
        label_timestamp: field_bool(request, "label_timestamp", false)?,
        label_chapter: field_bool(request, "label_chapter", false)?,
        label_px,
        label_color: field_color(request, "label_color", 0xff_ff_ff)?,
        sheet_rows,
        sheet_columns,
        sheet_spacing: field_uint(request, "sheet_spacing", 8)?,
        sheet_margin: field_uint(request, "sheet_margin", 8)?,
        sheet_cell_width: field_uint(request, "sheet_cell_width", 0)?,
        sheet_cell_height: field_uint(request, "sheet_cell_height", 0)?,
        sheet_name_pattern,
        index_name,
        sheet_index_name,
        start_ms: field_u64(request, "start_ms", 0)?,
        end_ms: field_u64(request, "end_ms", 0)?,
        workers: field_uint(request, "workers", 0)?,
        force: field_bool(request, "force", false)?,
        position_ms: field_u64(request, "position_ms", 0)?,
    })
}

/// The folder a preview set lives in: the one the request names, or one
/// beside the source named after it.
pub fn preview_directory(source: &Path, output_dir: &Path) -> PathBuf {
    if output_dir.as_os_str().is_empty() {
        let stem = source
            .file_stem()
            .map(|stem| stem.to_string_lossy().to_string())
            .unwrap_or_else(|| "source".to_string());
        source
            .parent()
            .map(|parent| parent.join(format!("{stem}_previews")))
            .unwrap_or_else(|| PathBuf::from(format!("{stem}_previews")))
    } else {
        output_dir.to_path_buf()
    }
}

/// The file the set's index is written to, validated to stay strictly inside
/// `directory`.
pub fn checked_index_path(directory: &Path, index_name: &str) -> R<PathBuf> {
    let clean = validate_index_name("index_name", index_name)?;
    Ok(directory.join(clean))
}

/// The file the set's index is written to.
pub fn index_path(directory: &Path, index_name: &str) -> PathBuf {
    checked_index_path(directory, index_name).unwrap_or_else(|_| directory.join(DEFAULT_INDEX_NAME))
}

/// The name a generation announces itself with while it runs.
fn state_path(directory: &Path) -> PathBuf {
    directory.join(STATE_FILE_NAME)
}

/// The file a cancellation request is written to.
fn cancel_path(directory: &Path) -> PathBuf {
    directory.join(CANCEL_FILE_NAME)
}

/// The milliseconds since the epoch, the stamp an index carries.
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|since| u64::try_from(since.as_millis()).unwrap_or(u64::MAX))
        .unwrap_or(0)
}

/// The index a preview set carries.
struct Index {
    source: PathBuf,
    source_size: u64,
    source_fingerprint: String,
    generated_at_ms: u64,
    duration_ms: u64,
    interval_ms: u64,
    format: String,
    width: u32,
    height: u32,
    complete: bool,
    cancelled: bool,
    planned_previews: usize,
    entries: Vec<PreviewEntry>,
}

impl Index {
    /// Whether the index records a complete, uncanceled build covering every
    /// planned preview.
    fn is_complete(&self) -> bool {
        self.complete
            && !self.cancelled
            && self.planned_previews > 0
            && self.entries.len() == self.planned_previews
    }

    fn to_json(&self) -> Value {
        json!({
            "operation": OPERATION,
            "source": self.source.display().to_string(),
            "source_size": self.source_size,
            "source_fingerprint": self.source_fingerprint,
            "generated_at_ms": self.generated_at_ms,
            "duration_ms": self.duration_ms,
            "interval_ms": self.interval_ms,
            "format": self.format,
            "width": self.width,
            "height": self.height,
            "complete": self.complete,
            "cancelled": self.cancelled,
            "planned_previews": self.planned_previews,
            "previews": self.entries.iter().map(PreviewEntry::to_json).collect::<Vec<_>>(),
        })
    }

    fn from_json(value: &Value) -> R<Self> {
        let entries = value["previews"]
            .as_array()
            .ok_or_else(|| format!("{OPERATION}: the preview index carries no previews"))?
            .iter()
            .map(PreviewEntry::from_json)
            .collect::<R<Vec<_>>>()?;
        let cancelled = value["cancelled"].as_bool().unwrap_or(false);
        let planned_previews = match value["planned_previews"].as_u64() {
            Some(count) => usize::try_from(count).map_err(|_| {
                format!("{OPERATION}: the preview index planned_previews is out of range")
            })?,
            None => entries.len(),
        };
        let width = u32::try_from(value["width"].as_u64().unwrap_or(0))
            .map_err(|_| format!("{OPERATION}: the preview index width exceeds u32::MAX"))?;
        let height = u32::try_from(value["height"].as_u64().unwrap_or(0))
            .map_err(|_| format!("{OPERATION}: the preview index height exceeds u32::MAX"))?;
        let complete = value
            .get("complete")
            .and_then(Value::as_bool)
            .unwrap_or(false)
            && !cancelled
            && planned_previews > 0
            && entries.len() == planned_previews;
        Ok(Self {
            source: PathBuf::from(value["source"].as_str().unwrap_or_default().to_owned()),
            source_size: value["source_size"].as_u64().unwrap_or(0),
            source_fingerprint: value["source_fingerprint"]
                .as_str()
                .unwrap_or_default()
                .to_owned(),
            generated_at_ms: value["generated_at_ms"].as_u64().unwrap_or(0),
            duration_ms: value["duration_ms"].as_u64().unwrap_or(0),
            interval_ms: value["interval_ms"].as_u64().unwrap_or(0),
            format: value["format"].as_str().unwrap_or("png").to_owned(),
            width,
            height,
            complete,
            cancelled,
            planned_previews,
            entries,
        })
    }
}

/// Reads the index a preview set carries. Refuses invalid index names that
/// attempt to escape `directory`.
pub fn read_index(directory: &Path, index_name: &str) -> Option<Index> {
    let path = checked_index_path(directory, index_name).ok()?;
    let bytes = fs::read(path).ok()?;
    let value: Value = serde_json::from_slice(&bytes).ok()?;
    Index::from_json(&value).ok()
}

/// The preview set a player shows for a source: the folder it lives in and
/// every preview it holds, in time order.
pub struct PreviewSet {
    /// The folder the set lives in.
    pub directory: PathBuf,
    /// The format the images are written in.
    pub format: Format,
    /// Nominal thumbnail width recorded in the index.
    pub width: u32,
    /// Nominal thumbnail height recorded in the index.
    pub height: u32,
    /// Every preview the set holds, in time order.
    pub entries: Vec<PreviewEntry>,
}

/// Whether a requested source path refers to the same file as the path
/// recorded in a preview index.
fn same_source_path(requested: &Path, recorded: &Path) -> bool {
    if recorded.as_os_str().is_empty() {
        return false;
    }
    if requested == recorded {
        return true;
    }
    match (fs::canonicalize(requested), fs::canonicalize(recorded)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Whether an index matches the requested source file's path, size, and
/// full content digest.
fn index_matches_source(
    index: &Index,
    source: &Path,
    source_size: u64,
    current_fingerprint: &str,
) -> bool {
    same_source_path(source, &index.source)
        && !index.source_fingerprint.is_empty()
        && index.source_fingerprint == current_fingerprint
        && index.source_size == source_size
}

/// Validates that the format recorded by `index` is decodable and that every
/// referenced preview image file exists inside `directory`, is a non-empty
/// regular file, can be opened and read, and begins with the expected image
/// format signature:
/// - PNG: 8-byte signature `\x89PNG\r\n\x1a\n` (ISO/IEC 15948 Section 5.2)
/// - JPEG: 3-byte SOI (`0xFF 0xD8`) + marker prefix (`0xFF`) (ITU-T T.81)
/// - WebP: 12-byte `RIFF....WEBP` container header (RFC 9649 Section 3)
fn validate_preview_files(index: &Index, directory: &Path) -> R<()> {
    let format = Format::parse(&index.format).map_err(|_| {
        format!(
            "{OPERATION}: the preview set in {} carries unsupported format '{}'",
            directory.display(),
            index.format
        )
    })?;
    if !matches!(format, Format::Png | Format::Jpeg | Format::Webp) {
        return Err(format!(
            "{OPERATION}: the preview set in {} carries unsupported format '{}'",
            directory.display(),
            format.extension()
        ));
    }
    for entry in &index.entries {
        let clean = validate_plain_file_name("preview entry file", &entry.file)?;
        let path = directory.join(&clean);
        let mut file = fs::File::open(&path).map_err(|e| {
            format!(
                "{OPERATION}: preview image {} is missing or unreadable ({e}); run regenerate",
                path.display()
            )
        })?;
        let meta = file.metadata().map_err(|e| {
            format!(
                "{OPERATION}: cannot inspect preview image {} ({e}); run regenerate",
                path.display()
            )
        })?;
        if !meta.is_file() || meta.len() == 0 {
            return Err(format!(
                "{OPERATION}: preview image {} is missing or empty; run regenerate",
                path.display()
            ));
        }
        let mut header = [0u8; 12];
        let required = match format {
            Format::Png => 8,
            Format::Jpeg => 3,
            Format::Webp => 12,
            _ => unreachable!(),
        };
        let mut filled = 0usize;
        while filled < required {
            match file.read(&mut header[filled..required]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    return Err(format!(
                        "{OPERATION}: preview image {} is unreadable ({e}); run regenerate",
                        path.display()
                    ));
                }
            }
        }
        let valid_signature = match format {
            Format::Png => filled >= 8 && &header[..8] == b"\x89PNG\r\n\x1a\n",
            Format::Jpeg => filled >= 3 && header[..3] == [0xff, 0xd8, 0xff],
            Format::Webp => filled >= 12 && &header[..4] == b"RIFF" && &header[8..12] == b"WEBP",
            _ => false,
        };
        if !valid_signature {
            return Err(format!(
                "{OPERATION}: preview image {} is truncated or corrupt; run regenerate",
                path.display()
            ));
        }
    }
    Ok(())
}

/// Whether an index is complete both in its metadata and on disk (every
/// referenced preview file exists and is readable).
fn index_is_complete_on_disk(index: &Index, directory: &Path) -> bool {
    index.is_complete() && validate_preview_files(index, directory).is_ok()
}

/// Whether an index is complete on disk and matches the requested source
/// file's path, size, and full content digest.
fn index_is_current(
    index: &Index,
    directory: &Path,
    source: &Path,
    source_size: u64,
    current_fingerprint: &str,
) -> bool {
    index_is_complete_on_disk(index, directory)
        && index_matches_source(index, source, source_size, current_fingerprint)
}

/// Validates that a preview index belongs to the requested source file and
/// still matches its current full content digest.
fn validate_index_for_source(index: &Index, source: &Path, directory: &Path) -> R<()> {
    if !same_source_path(source, &index.source) {
        let recorded = if index.source.as_os_str().is_empty() {
            "<unknown>".to_string()
        } else {
            index.source.display().to_string()
        };
        return Err(format!(
            "{OPERATION}: the preview set in {} belongs to {recorded}, not {}; run generate or regenerate for this source",
            directory.display(),
            source.display(),
        ));
    }
    let source_size = fs::metadata(source)
        .map_err(|e| format!("{OPERATION}: cannot read {}: {e}", source.display()))?
        .len();
    let current = source_fingerprint(source)?;
    if index.source_fingerprint.is_empty()
        || index.source_fingerprint != current
        || index.source_size != source_size
    {
        return Err(format!(
            "{OPERATION}: the preview set in {} is out of date for {} (source fingerprint mismatch); run regenerate",
            directory.display(),
            source.display(),
        ));
    }
    Ok(())
}

/// Validates that a preview index matches `source`, is complete, and every
/// referenced preview image exists and is readable on disk.
fn validate_usable_index(index: &Index, source: &Path, directory: &Path) -> R<()> {
    validate_index_for_source(index, source, directory)?;
    if !index.is_complete() {
        return Err(format!(
            "{OPERATION}: the preview set in {} is incomplete; run regenerate",
            directory.display(),
        ));
    }
    validate_preview_files(index, directory)
}

/// Finds the preview set a source has, when it has one matching the source
/// path and current fingerprint with every referenced preview image present
/// and readable on disk.
pub fn preview_set(source: &Path, output_dir: &Path, index_name: &str) -> Option<PreviewSet> {
    if !output_dir.as_os_str().is_empty()
        && validate_output_dir(&output_dir.to_string_lossy()).is_err()
    {
        return None;
    }
    let directory = preview_directory(source, output_dir);
    let index = read_index(&directory, index_name)?;
    validate_usable_index(&index, source, &directory).ok()?;
    let format = Format::parse(&index.format).ok()?;
    Some(PreviewSet {
        directory,
        format,
        width: index.width,
        height: index.height,
        entries: index.entries,
    })
}

/// One decoded preview image paired with its live R16 host memory reservation.
///
/// `pixels` is declared before `lease` so the pixel buffer is always freed
/// before its reservation is returned to the shared ledger.
pub struct LeasedPreviewImage {
    pub width: u32,
    pub height: u32,
    pub pixels: Vec<u32>,
    lease: HostMemoryLease,
}

impl LeasedPreviewImage {
    /// Exact retained packed pixel bytes held by this image.
    pub fn retained_bytes(&self) -> usize {
        self.pixels.len().saturating_mul(std::mem::size_of::<u32>())
    }

    /// Host bytes currently reserved in the shared R16 ledger for this image.
    pub fn leased_bytes(&self) -> usize {
        usize::try_from(self.lease.bytes()).unwrap_or(usize::MAX)
    }
}

/// Reads one preview image back as a packed, R16-leased picture the player can
/// draw without aborting on allocation failure or bypassing memory budgets.
pub fn read_preview_image_leased(
    directory: &Path,
    entry: &PreviewEntry,
    format: Format,
) -> R<LeasedPreviewImage> {
    let frame = read_preview_frame(directory, entry, format)?;
    let width = frame.width;
    let height = frame.height;
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| format!("{OPERATION}: preview image dimensions overflow pixel count"))?;
    let expected_rgb = pixel_count
        .checked_mul(3)
        .ok_or_else(|| format!("{OPERATION}: preview RGB buffer overflows"))?;
    if frame.rgb.len() < expected_rgb {
        return Err(format!(
            "{OPERATION}: cannot decode the preview image: truncated RGB samples"
        ));
    }
    let canvas_bytes = (pixel_count as u64)
        .checked_mul(std::mem::size_of::<u32>() as u64)
        .ok_or_else(|| format!("{OPERATION}: preview image size overflows byte accounting"))?;
    let lease = reserve_host_memory(canvas_bytes, frame.unreserved_resident_bytes() as u64)
        .map_err(|e| format!("{OPERATION}: {e}"))?;
    let mut canvas = Vec::new();
    canvas.try_reserve_exact(pixel_count).map_err(|e| {
        format!("{OPERATION}: cannot allocate preview image ({width}x{height}): {e}")
    })?;
    for sample in frame.rgb[..expected_rgb].chunks_exact(3) {
        canvas.push(pack(
            u32::from(sample[0]),
            u32::from(sample[1]),
            u32::from(sample[2]),
        ));
    }
    drop(frame);
    Ok(LeasedPreviewImage {
        width,
        height,
        pixels: canvas,
        lease,
    })
}

/// Reads one preview image back as a packed picture the player can draw.
#[allow(dead_code)]
pub fn read_preview_image(
    directory: &Path,
    entry: &PreviewEntry,
    format: Format,
) -> R<(u32, u32, Vec<u32>)> {
    let leased = read_preview_image_leased(directory, entry, format)?;
    Ok((leased.width, leased.height, leased.pixels))
}

/// Decodes one preview image file through the R16-leased `preview_media_io`
/// decoder after validating that `entry.file` stays strictly inside `directory`.
fn read_preview_frame(
    directory: &Path,
    entry: &PreviewEntry,
    format: Format,
) -> R<disc_library::preview_media_io::FrameData> {
    if !matches!(format, Format::Png | Format::Jpeg | Format::Webp) {
        return Err(format!(
            "{OPERATION}: the preview format {} has no decoder",
            format.extension()
        ));
    }
    let clean = validate_plain_file_name("preview entry file", &entry.file)?;
    let path = directory.join(clean);
    if !path.is_file() {
        return Err(format!(
            "{OPERATION}: cannot read {}: not a file",
            path.display()
        ));
    }
    disc_library::preview_media_io::read_source_frame(
        &path,
        &disc_library::preview_media_io::FrameSelector::default(),
        0,
    )
    .map_err(|e| format!("{OPERATION}: cannot decode the preview image: {e}"))
}

/// Reads one preview image back as a picture the sheet composer uses.
fn read_preview_picture(directory: &Path, entry: &PreviewEntry, format: Format) -> R<Picture> {
    let frame = read_preview_frame(directory, entry, format)?;
    picture_from_rgb24(
        frame.width as usize,
        frame.height as usize,
        &frame.rgb,
        frame.unreserved_resident_bytes() as u64,
    )
}

/// Widens one eight bit sample into the sixteen bit value the product's own
/// rounding reads back as the same eight bit sample. The product rounds a
/// sixteen bit sample to eight bits halfway up, so an eight bit value is
/// placed in the middle of the band that rounds to it and a picture that is
/// decoded and written again keeps every sample exactly.
fn widen(sample: u8) -> u16 {
    (u32::from(sample) * 257).saturating_sub(128) as u16
}

/// Builds a picture from eight bit samples, keeping every sample exact and
/// accounting for host memory with fallible allocation.
fn picture_from_rgb24(
    width: usize,
    height: usize,
    rgb: &[u8],
    unreserved_resident: u64,
) -> R<Picture> {
    let pixel_count = width
        .checked_mul(height)
        .ok_or_else(|| format!("{OPERATION}: preview image dimensions overflow"))?;
    let expected_rgb = pixel_count
        .checked_mul(3)
        .ok_or_else(|| format!("{OPERATION}: preview RGB buffer overflows"))?;
    if rgb.len() < expected_rgb {
        return Err(format!(
            "{OPERATION}: cannot decode the preview image: truncated RGB samples"
        ));
    }
    let colour_bytes = (pixel_count as u64)
        .checked_mul(std::mem::size_of::<Colour>() as u64)
        .ok_or_else(|| format!("{OPERATION}: preview picture size overflows"))?;
    let _lease = reserve_host_memory(colour_bytes, unreserved_resident)
        .map_err(|e| format!("{OPERATION}: {e}"))?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(pixel_count).map_err(|e| {
        format!("{OPERATION}: cannot allocate preview picture ({width}x{height}): {e}")
    })?;
    for sample in rgb[..expected_rgb].chunks_exact(3) {
        pixels.push(Colour::new(
            widen(sample[0]),
            widen(sample[1]),
            widen(sample[2]),
        ));
    }
    let width_u32 = u32::try_from(width)
        .map_err(|_| format!("{OPERATION}: preview image width exceeds u32::MAX"))?;
    let height_u32 = u32::try_from(height)
        .map_err(|_| format!("{OPERATION}: preview image height exceeds u32::MAX"))?;
    Picture::with_alpha(width_u32, height_u32, pixels, None)
        .map_err(|e| format!("{OPERATION}: cannot decode the preview image: {e}"))
}

/// Writes one file atomically through a staging sibling so partial bytes are
/// never exposed at the destination path.
fn publish(path: &Path, bytes: &[u8]) -> R<()> {
    let nonce = getrandom::u64().map_err(|e| format!("cannot generate staging name: {e}"))?;
    let staging = path.with_file_name(format!(".preview-{nonce:016x}.tmp"));
    let mut file = fs::File::create_new(&staging)
        .map_err(|e| format!("cannot create staging file {}: {e}", staging.display()))?;
    let write_result = file.write_all(bytes);
    drop(file);
    let result = write_result.and_then(|()| fs::rename(&staging, path));
    if let Err(error) = result {
        let _ = fs::remove_file(&staging);
        return Err(format!("cannot write {}: {error}", path.display()));
    }
    Ok(())
}

/// The frames the requested range holds, as an inclusive first and last index
/// plus the resolved end time.
fn resolve_range(options: &Options, header: &PrecisionHeader) -> R<(usize, usize, u64, u64)> {
    let last_frame = header.frame_count - 1;
    let duration_ms = frame_time_ms(header, last_frame as u64) + frame_duration_ms(header);
    if options.start_ms > 0 && options.start_ms >= duration_ms {
        return Err(format!(
            "{OPERATION}: the start_ms {} lies beyond the end of the source ({duration_ms} ms)",
            options.start_ms
        ));
    }
    let end_ms = if options.end_ms == 0 {
        duration_ms
    } else {
        options.end_ms
    };
    if end_ms < options.start_ms {
        return Err(format!(
            "{OPERATION}: the end_ms {end_ms} lies before the start_ms {}",
            options.start_ms
        ));
    }
    let first = frame_at_time(header, options.start_ms).min(last_frame);
    let last = frame_at_time(header, end_ms.min(duration_ms)).min(last_frame);
    if first > last {
        return Err(format!(
            "{OPERATION}: the range {}..{end_ms} ms holds no frames",
            options.start_ms
        ));
    }
    Ok((first, last, options.start_ms, end_ms))
}

/// The frames the interval sampler picks: the first frame at or after each
/// sample time across the range. `step_ms` is guaranteed >= 1 ms by
/// `parse_options` so sample times advance strictly monotonically.
fn interval_frames(
    header: &PrecisionHeader,
    first: usize,
    last: usize,
    start_ms: u64,
    end_ms: u64,
    step_ms: u64,
) -> Vec<u64> {
    debug_assert!(step_ms >= 1);
    let step = step_ms.max(1);
    let mut next_sample = start_ms;
    let mut picked = Vec::new();
    for index in first..=last {
        let time = frame_time_ms(header, index as u64);
        if time >= next_sample {
            picked.push(index as u64);
            match time.checked_add(step) {
                Some(next) if next <= end_ms => next_sample = next,
                _ => break,
            }
        }
    }
    picked
}

/// The frames the previews stand on: one for every chapter start inside the
/// range and one for every interval, merged and ordered by time.
fn preview_frames(
    options: &Options,
    header: &PrecisionHeader,
    chapters: &[Chapter],
    first: usize,
    last: usize,
    start_ms: u64,
    end_ms: u64,
) -> Vec<(u64, u64, Option<usize>)> {
    let mut frames: Vec<(u64, u64, Option<usize>)> = Vec::new();
    if options.chapter_thumbnails {
        for (position, chapter) in chapters.iter().enumerate() {
            let index = frame_at_time(header, chapter.start_ms);
            if first <= index && index <= last && chapter.start_ms >= start_ms {
                frames.push((index as u64, chapter.start_ms, Some(position)));
            }
        }
    }
    for frame in interval_frames(header, first, last, start_ms, end_ms, options.interval_ms) {
        let time = frame_time_ms(header, frame);
        frames.push((frame, time, None));
    }
    frames.sort_by_key(|(frame, time, _)| (*time, *frame));
    frames.dedup_by_key(|(frame, _, _)| *frame);
    frames
}

/// The name one preview image carries.
fn preview_file(timestamp_ms: u64, chapter: Option<usize>, extension: &str) -> String {
    match chapter {
        Some(position) => format!("chapter_{position:03}.{extension}"),
        None => format!("preview_{timestamp_ms:012}.{extension}"),
    }
}

/// One frame a preview image stands on, with the chapter it marks.
#[derive(Clone)]
struct PreviewJob {
    frame: u64,
    timestamp_ms: u64,
    chapter: Option<usize>,
    title: Option<String>,
}

/// What one worker writes: the previews it produced and the bytes they hold.
struct ChunkOut {
    entries: Vec<PreviewEntry>,
    bytes: u64,
    cancelled: bool,
    error: Option<String>,
}

/// The peak host memory one preview worker holds for R16 budget reservation:
/// - `source_pixels * 24`: two cached 16-bit RGB/YUV source frames in
///   `PrecisionVideoReader::open(source, 2)` (6 bytes/px each) plus the
///   decoded `Picture` (`Colour`: 6 bytes/px) and conversion scratch (6 bytes/px).
/// - `cell_bytes * 4`: packed `u32` thumbnail canvas (4 bytes/px) plus
///   resampler/encoder scanline and output buffers (3x canvas).
/// - `1 << 20` (1 MiB): container parser and per-worker reader overhead.
fn worker_slot_bytes(header: &PrecisionHeader, thumb_w: u32, thumb_h: u32) -> u64 {
    let source_pixels = (header.width.max(1) as u64).saturating_mul(header.height.max(1) as u64);
    let cell_bytes = u64::from(thumb_w)
        .saturating_mul(u64::from(thumb_h))
        .saturating_mul(4);
    source_pixels
        .saturating_mul(24)
        .saturating_add(cell_bytes.saturating_mul(4))
        .saturating_add(1 << 20)
        .max(1)
}

/// The worker budget one run resolves against: the caller's worker count and
/// the active host memory budget together decide how many run at once.
struct WorkerPlan {
    _lease: HostMemoryLease,
    workers: usize,
    scheduled_workers: usize,
}

fn plan_workers(
    topology: &compute::ComputeTopology,
    requested_workers: u32,
    jobs: usize,
    slot: u64,
) -> R<WorkerPlan> {
    let jobs = jobs.max(1);
    let slot = slot.max(1);
    let desired = topology
        .resolve_workers(requested_workers as usize, jobs)
        .max(1);
    let preferred = slot.saturating_mul(desired as u64);
    let (lease, granted) =
        reserve_host_chunk(preferred, slot, slot, 0).map_err(|e| format!("{OPERATION}: {e}"))?;
    let workers = ((granted / slot) as usize).clamp(1, desired).min(jobs);
    let scheduled_workers = if requested_workers == 0 && workers == desired {
        0
    } else {
        workers
    };
    Ok(WorkerPlan {
        _lease: lease,
        workers,
        scheduled_workers,
    })
}

/// Whether a generation has been asked to stop.
fn cancel_requested(directory: &Path, cancel: Option<&AtomicBool>) -> bool {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return true;
    }
    cancel_path(directory).is_file()
}

/// Writes the file a running generation announces itself with.
fn write_state(directory: &Path, source: &Path, started_at_ms: u64) -> R<()> {
    let document = json!({
        "operation": OPERATION,
        "state": "running",
        "pid": std::process::id(),
        "source": source.display().to_string(),
        "started_at_ms": started_at_ms,
    });
    let body = serde_json::to_vec_pretty(&document)
        .map_err(|e| format!("{OPERATION}: cannot write the generation state: {e}"))?;
    publish(&state_path(directory), &body)
}

/// Reads the file a running generation announces itself with.
fn read_state(directory: &Path) -> Option<Value> {
    let bytes = fs::read(state_path(directory)).ok()?;
    serde_json::from_slice(&bytes).ok()
}

/// Removes the file a running generation announces itself with.
fn clear_state(directory: &Path) {
    let _ = fs::remove_file(state_path(directory));
}

/// Whether `name` is a single plain filename with no directory traversal.
fn is_plain_file_name(name: &str) -> bool {
    let mut components = Path::new(name).components();
    matches!(components.next(), Some(Component::Normal(_))) && components.next().is_none()
}

/// Whether `name` matches a generated preview image file name
/// (`chapter_<digits>.<ext>` or `preview_<digits>.<ext>`).
fn is_preview_image_name(name: &str) -> bool {
    let Some((stem, ext)) = name.rsplit_once('.') else {
        return false;
    };
    if !matches!(ext, "png" | "jpg" | "jpeg" | "webp") {
        return false;
    }
    let digits = stem
        .strip_prefix("chapter_")
        .or_else(|| stem.strip_prefix("preview_"));
    digits.is_some_and(|text| !text.is_empty() && text.bytes().all(|b| b.is_ascii_digit()))
}

/// Creates a unique staging directory beside the existing preview files on the
/// same filesystem so the replacement set can be built and swapped atomically.
fn create_staging_dir(directory: &Path) -> R<PathBuf> {
    let nonce = getrandom::u64().map_err(|e| format!("{OPERATION}: staging name: {e}"))?;
    let staging = directory.join(format!(".preview-staging-{nonce:016x}"));
    fs::create_dir(&staging).map_err(|e| {
        format!(
            "{OPERATION}: cannot create staging directory {}: {e}",
            staging.display()
        )
    })?;
    Ok(staging)
}

/// Restores any backed-up prior images after a failed swap, removing any newly
/// installed files first so the directory never holds a mixed set.
fn rollback_swap(directory: &Path, backup: &Path, installed: &[String], backed_up: &[String]) {
    for name in installed {
        let _ = fs::remove_file(directory.join(name));
    }
    for name in backed_up {
        let _ = fs::rename(backup.join(name), directory.join(name));
    }
    let _ = fs::remove_dir_all(backup);
}

/// Replaces the preview image set and index transactionally from `staging`.
///
/// Old preview images are moved into a temporary backup directory first, new
/// staged images are moved into place, and the index is published atomically.
/// If any step fails, the previous image set and index are restored intact.
fn swap_staged_set(
    directory: &Path,
    staging: &Path,
    existing_files: &[String],
    new_files: &[String],
    index_file: &Path,
    index_bytes: &[u8],
) -> R<()> {
    let nonce = getrandom::u64().map_err(|e| format!("{OPERATION}: backup name: {e}"))?;
    let backup = directory.join(format!(".preview-backup-{nonce:016x}"));
    fs::create_dir(&backup).map_err(|e| {
        format!(
            "{OPERATION}: cannot create backup directory {}: {e}",
            backup.display()
        )
    })?;

    let mut old_files = BTreeSet::new();
    if let Ok(read) = fs::read_dir(directory) {
        for entry in read.flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            if is_preview_image_name(&name) && entry.path().is_file() {
                old_files.insert(name);
            }
        }
    }
    for name in existing_files.iter().chain(new_files.iter()) {
        if is_plain_file_name(name) && directory.join(name).is_file() {
            old_files.insert(name.clone());
        }
    }

    let mut backed_up = Vec::with_capacity(old_files.len());
    for name in &old_files {
        if let Err(error) = fs::rename(directory.join(name), backup.join(name)) {
            rollback_swap(directory, &backup, &[], &backed_up);
            return Err(format!(
                "{OPERATION}: cannot preserve previous preview {}: {error}",
                directory.join(name).display()
            ));
        }
        backed_up.push(name.clone());
    }

    let mut installed = Vec::with_capacity(new_files.len());
    for name in new_files {
        if !is_plain_file_name(name) {
            rollback_swap(directory, &backup, &installed, &backed_up);
            return Err(format!("{OPERATION}: invalid preview file name '{name}'"));
        }
        if let Err(error) = fs::rename(staging.join(name), directory.join(name)) {
            rollback_swap(directory, &backup, &installed, &backed_up);
            return Err(format!(
                "{OPERATION}: cannot publish preview {}: {error}",
                directory.join(name).display()
            ));
        }
        installed.push(name.clone());
    }

    if let Err(error) = publish(index_file, index_bytes) {
        rollback_swap(directory, &backup, &installed, &backed_up);
        return Err(error);
    }

    let _ = fs::remove_dir_all(&backup);
    let _ = fs::remove_dir_all(staging);
    Ok(())
}

/// The picture settings one worker renders a preview with.
#[derive(Clone, Copy)]
struct RenderSettings {
    format: Format,
    cell_w: usize,
    cell_h: usize,
    fit: Fit,
    filter: ScaleFilter,
    background: u32,
    label_timestamp: bool,
    label_chapter: bool,
    label_px: u32,
    label_color: u32,
}

/// Renders one worker's chunk of preview images.
///
/// The worker reads the frames it needs with its own reader, so the frames are
/// read once each and the memory one worker holds stays bounded.
fn build_chunk(
    chunk: &[PreviewJob],
    source: &Path,
    write_dir: &Path,
    cancel_dir: &Path,
    cancel: Option<&AtomicBool>,
    settings: RenderSettings,
    extension: &str,
) -> R<ChunkOut> {
    let RenderSettings {
        format,
        cell_w,
        cell_h,
        fit,
        filter,
        background,
        label_timestamp,
        label_chapter,
        label_px,
        label_color,
    } = settings;
    let mut reader =
        PrecisionVideoReader::open(source, 2).map_err(|e| format!("{OPERATION}: reader: {e}"))?;
    let mut entries = Vec::with_capacity(chunk.len());
    let mut bytes = 0u64;
    let mut cancelled = false;
    for job in chunk {
        if cancel_requested(cancel_dir, cancel) {
            cancelled = true;
            break;
        }
        let picture = precision_picture(
            reader
                .load_frame(job.frame as usize)
                .map_err(|e| format!("{OPERATION}: frame {}: {e}", job.frame))?,
        );
        let mut cell = fit_picture(&picture, cell_w, cell_h, fit, filter, background)
            .map_err(|e| format!("{OPERATION}: frame {}: {e}", job.frame))?;
        // 4 px inset on each horizontal/vertical edge (8 px total span),
        // matching `src/contact_sheet.rs`.
        let label_px_i32 = i32::try_from(label_px).unwrap_or(i32::MAX);
        let label_w = i32::try_from(cell_w.saturating_sub(8)).unwrap_or(i32::MAX);
        let label_h = label_px_i32.saturating_add(8);
        if label_timestamp {
            let text = format_timestamp(job.timestamp_ms);
            let cell_h_i32 = i32::try_from(cell_h).unwrap_or(i32::MAX);
            let y = cell_h_i32.saturating_sub(label_h).max(0);
            crate::contact_sheet::draw_label(
                &mut cell,
                cell_w,
                cell_h,
                4,
                y,
                label_w,
                label_h,
                &text,
                label_px_i32,
                label_color,
            );
        }
        if label_chapter {
            if let Some(title) = job.title.as_deref() {
                if !title.trim().is_empty() {
                    crate::contact_sheet::draw_label(
                        &mut cell,
                        cell_w,
                        cell_h,
                        4,
                        4,
                        label_w,
                        label_h,
                        title,
                        label_px_i32,
                        label_color,
                    );
                }
            }
        }
        let encoded = encode_canvas(format, cell_w, cell_h, &cell)
            .map_err(|e| format!("{OPERATION}: frame {}: {e}", job.frame))?;
        let file = preview_file(job.timestamp_ms, job.chapter, extension);
        publish(&write_dir.join(&file), &encoded)
            .map_err(|e| format!("{OPERATION}: frame {}: {e}", job.frame))?;
        bytes += encoded.len() as u64;
        entries.push(PreviewEntry {
            timestamp_ms: job.timestamp_ms,
            kind: if job.chapter.is_some() {
                PreviewKind::Chapter
            } else {
                PreviewKind::Interval
            },
            chapter: job.chapter,
            title: job.title.clone(),
            file,
        });
    }
    Ok(ChunkOut {
        entries,
        bytes,
        cancelled,
        error: None,
    })
}

/// Builds every preview image of the set into `write_dir` while watching
/// `cancel_dir` for cancellation requests.
fn build_set(
    options: &Options,
    header: &PrecisionHeader,
    jobs: &[PreviewJob],
    cell_w: usize,
    cell_h: usize,
    write_dir: &Path,
    cancel_dir: &Path,
    cancel: Option<&AtomicBool>,
) -> R<(Vec<PreviewEntry>, u64, bool, usize)> {
    let extension = options.format.extension();
    let topology = active_topology(false);
    let slot = worker_slot_bytes(header, options.thumbnail_width, cell_h as u32);
    let plan = plan_workers(&topology, options.workers, jobs.len(), slot)?;
    let chunks = split_jobs(jobs, plan.workers);
    let source = options.source.clone();
    let settings = RenderSettings {
        format: options.format,
        cell_w,
        cell_h,
        fit: options.fit,
        filter: options.scale_filter,
        background: options.background,
        label_timestamp: options.label_timestamp,
        label_chapter: options.label_chapter,
        label_px: options.label_px,
        label_color: options.label_color,
    };
    let write_dir = write_dir.to_path_buf();
    let cancel_dir = cancel_dir.to_path_buf();

    let (results, receipt) = compute::parallel_map_scheduled(
        &topology,
        OPERATION,
        plan.scheduled_workers,
        &chunks,
        |chunk: &Vec<PreviewJob>| match build_chunk(
            chunk,
            &source,
            &write_dir,
            &cancel_dir,
            cancel,
            settings,
            extension,
        ) {
            Ok(out) => out,
            Err(error) => ChunkOut {
                entries: Vec::new(),
                bytes: 0,
                cancelled: false,
                error: Some(error),
            },
        },
    );

    let mut entries: Vec<PreviewEntry> = Vec::new();
    let mut bytes = 0u64;
    let mut cancelled = false;
    for result in results {
        if let Some(error) = result.error {
            return Err(error);
        }
        bytes += result.bytes;
        cancelled |= result.cancelled;
        entries.extend(result.entries);
    }
    entries.sort_by_key(|entry| (entry.timestamp_ms, entry.file.clone()));
    Ok((entries, bytes, cancelled, receipt.threads))
}

/// Splits the preview jobs into one contiguous chunk per worker, with the
/// chunks balanced so no worker carries much more than another.
fn split_jobs(jobs: &[PreviewJob], workers: usize) -> Vec<Vec<PreviewJob>> {
    if jobs.is_empty() {
        return Vec::new();
    }
    let workers = workers.max(1).min(jobs.len());
    let mut chunks = Vec::with_capacity(workers);
    let mut rest = jobs;
    let mut left = workers;
    while left > 0 {
        let count = rest.len().div_ceil(left);
        let (head, tail) = rest.split_at(count);
        chunks.push(head.to_vec());
        rest = tail;
        left -= 1;
    }
    chunks
}

/// The full content digest that says whether the source changed: the SHA-256
/// of every byte in the source file so same-size edits anywhere in the file
/// invalidate cached previews.
fn source_fingerprint(source: &Path) -> R<String> {
    content_digest(source)
        .map_err(|e| format!("{OPERATION}: cannot fingerprint {}: {e}", source.display()))
}

/// Reads the header and the chapters of the source, refusing a source that
/// cannot carry a preview set.
fn read_source(options: &Options) -> R<(PrecisionHeader, Vec<Chapter>)> {
    let header =
        probe_precision_header(&options.source).map_err(|e| format!("{OPERATION}: {e}"))?;
    if header.frame_count == 0 {
        return Err(format!(
            "{OPERATION}: {} carries no frames",
            options.source.display()
        ));
    }
    let chapters = match read_chapters(&options.source) {
        Ok(chapters) => chapters,
        // A source that carries no chapter index simply has no chapters.
        Err(_) => Vec::new(),
    };
    if options.chapter_thumbnails && chapters.is_empty() {
        return Err(format!("{OPERATION}: the source carries no chapters"));
    }
    Ok((header, chapters))
}

/// Reserves the host memory one run of the source needs.
fn reserve_source(options: &Options) -> R<HostMemoryLease> {
    let source_size = fs::metadata(&options.source)
        .map(|meta| meta.len())
        .unwrap_or(0);
    reserve_host_memory(source_size, 0).map_err(|e| format!("{OPERATION}: {e}"))
}

/// The thumbnail height a request asks for, or the source aspect when the
/// request leaves it open. Minimum 1 px per ISO/IEC 15948 Section 11.2.2
/// (PNG/JPEG/WebP image dimensions must be positive); refuses values exceeding
/// `u32::MAX` rather than truncating.
fn resolve_thumbnail_height(options: &Options, header: &PrecisionHeader) -> R<u32> {
    if options.thumbnail_height > 0 {
        return Ok(options.thumbnail_height);
    }
    let width = header.width.max(1) as u64;
    let height = header.height.max(1) as u64;
    let computed = ((u64::from(options.thumbnail_width) * height) / width).max(1);
    u32::try_from(computed).map_err(|_| {
        format!("{OPERATION}: resolved thumbnail height ({computed}) exceeds u32::MAX")
    })
}

/// Generates the preview set in a staging folder beside any existing files and
/// swaps the images and index into place atomically.
fn generate(
    options: &Options,
    header: &PrecisionHeader,
    chapters: &[Chapter],
    directory: &Path,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    let (first, last, start_ms, end_ms) = resolve_range(options, header)?;
    let frames = preview_frames(options, header, chapters, first, last, start_ms, end_ms);
    if frames.is_empty() {
        return Err(format!(
            "{OPERATION}: the selected range holds no preview frames"
        ));
    }
    let jobs: Vec<PreviewJob> = frames
        .into_iter()
        .map(|(frame, timestamp_ms, chapter)| PreviewJob {
            frame,
            timestamp_ms,
            chapter,
            title: chapter.map(|position| {
                chapters
                    .get(position)
                    .map(|chapter| chapter.label.clone())
                    .unwrap_or_default()
            }),
        })
        .collect();
    let planned_previews = jobs.len();
    let source_size = fs::metadata(&options.source)
        .map_err(|e| format!("{OPERATION}: cannot read {}: {e}", options.source.display()))?
        .len();
    let source_fp = source_fingerprint(&options.source)?;
    let cell_h = resolve_thumbnail_height(options, header)?;
    let cell_w = options.thumbnail_width as usize;
    let duration_ms =
        frame_time_ms(header, (header.frame_count - 1) as u64) + frame_duration_ms(header);
    let index_file = checked_index_path(directory, &options.index_name)?;
    let staging = create_staging_dir(directory)?;
    let built = build_set(
        options,
        header,
        &jobs,
        cell_w,
        cell_h as usize,
        &staging,
        directory,
        cancel,
    );
    let (entries, bytes, cancelled, threads) = match built {
        Ok(output) => output,
        Err(error) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(error);
        }
    };
    let complete = !cancelled && entries.len() == planned_previews;

    // A cancelled or partial regeneration must leave the previous working set
    // completely intact rather than swapping in an incomplete replacement.
    if options.action == Action::Regenerate && !complete {
        let _ = fs::remove_dir_all(&staging);
        return Ok(json!({
            "operation": OPERATION,
            "action": options.action.name(),
            "source": options.source.display().to_string(),
            "output_dir": directory.display().to_string(),
            "index": index_file.display().to_string(),
            "duration_ms": duration_ms,
            "interval_ms": options.interval_ms,
            "format": options.format.extension(),
            "thumbnail_width": options.thumbnail_width,
            "thumbnail_height": cell_h,
            "chapters": chapters.len(),
            "previews": 0,
            "planned_previews": planned_previews,
            "chapter_previews": 0,
            "interval_previews": 0,
            "bytes": 0,
            "threads": threads,
            "complete": false,
            "cancelled": cancelled,
            "files": [],
            "entries": [],
        }));
    }

    let index = Index {
        source: options.source.clone(),
        source_size,
        source_fingerprint: source_fp,
        generated_at_ms: now_ms(),
        duration_ms,
        interval_ms: options.interval_ms,
        format: options.format.extension().to_string(),
        width: options.thumbnail_width,
        height: cell_h,
        complete,
        cancelled,
        planned_previews,
        entries: entries.clone(),
    };
    let body = match serde_json::to_vec_pretty(&index.to_json()) {
        Ok(body) => body,
        Err(error) => {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!(
                "{OPERATION}: cannot write the preview index: {error}"
            ));
        }
    };
    let existing_files: Vec<String> = read_index(directory, &options.index_name)
        .map(|old| old.entries.into_iter().map(|entry| entry.file).collect())
        .unwrap_or_default();
    let new_files: Vec<String> = entries.iter().map(|entry| entry.file.clone()).collect();
    if let Err(error) = swap_staged_set(
        directory,
        &staging,
        &existing_files,
        &new_files,
        &index_file,
        &body,
    ) {
        let _ = fs::remove_dir_all(&staging);
        return Err(error);
    }
    Ok(json!({
        "operation": OPERATION,
        "action": options.action.name(),
        "source": options.source.display().to_string(),
        "output_dir": directory.display().to_string(),
        "index": index_file.display().to_string(),
        "duration_ms": index.duration_ms,
        "interval_ms": options.interval_ms,
        "format": options.format.extension(),
        "thumbnail_width": options.thumbnail_width,
        "thumbnail_height": cell_h,
        "chapters": chapters.len(),
        "previews": entries.len(),
        "planned_previews": planned_previews,
        "chapter_previews": entries.iter().filter(|entry| entry.kind == PreviewKind::Chapter).count(),
        "interval_previews": entries.iter().filter(|entry| entry.kind == PreviewKind::Interval).count(),
        "bytes": bytes,
        "threads": threads,
        "complete": complete,
        "cancelled": cancelled,
        "files": entries.iter().map(|entry| entry.file.clone()).collect::<Vec<_>>(),
        "entries": entries.iter().map(PreviewEntry::to_json).collect::<Vec<_>>(),
    }))
}

/// Builds the preview set again when the source changed, the existing set is
/// incomplete, or `force` is set. The replacement set is built beside the old
/// one and swapped atomically only on complete success.
fn regenerate(options: &Options, directory: &Path, cancel: Option<&AtomicBool>) -> R<Value> {
    let source_size = fs::metadata(&options.source)
        .map_err(|e| format!("{OPERATION}: cannot read {}: {e}", options.source.display()))?
        .len();
    let current = source_fingerprint(&options.source)?;
    let existing = read_index(directory, &options.index_name);
    let up_to_date = existing.as_ref().is_some_and(|index| {
        index_is_current(index, directory, &options.source, source_size, &current)
    });
    if up_to_date && !options.force {
        let index = existing.expect("the index was read");
        return Ok(json!({
            "operation": OPERATION,
            "action": "regenerate",
            "source": options.source.display().to_string(),
            "output_dir": directory.display().to_string(),
            "regenerated": false,
            "up_to_date": true,
            "complete": true,
            "cancelled": false,
            "reason": "the source has not changed",
            "source_fingerprint": current,
            "previews": index.entries.len(),
            "planned_previews": index.planned_previews,
            "chapters": index.entries.iter().filter(|entry| entry.kind == PreviewKind::Chapter).count(),
            "generated_at_ms": index.generated_at_ms,
        }));
    }
    let different_source = existing
        .as_ref()
        .is_some_and(|index| !same_source_path(&options.source, &index.source));
    let incomplete_existing = existing
        .as_ref()
        .is_some_and(|index| !index_is_complete_on_disk(index, directory));
    let (header, chapters) = read_source(options)?;
    let _lease = reserve_source(options)?;
    fs::create_dir_all(directory)
        .map_err(|e| format!("{OPERATION}: cannot create {}: {e}", directory.display()))?;
    write_state(directory, &options.source, now_ms())?;
    let answer = generate(options, &header, &chapters, directory, cancel);
    let _ = fs::remove_file(cancel_path(directory));
    clear_state(directory);
    let mut answer = answer?;
    let committed = answer["complete"].as_bool().unwrap_or(false)
        && !answer["cancelled"].as_bool().unwrap_or(false);
    answer["action"] = json!("regenerate");
    answer["regenerated"] = json!(committed);
    answer["up_to_date"] = json!(false);
    answer["reason"] = json!(if !committed {
        "regeneration was cancelled"
    } else if different_source {
        "the preview set belonged to another source"
    } else if incomplete_existing {
        "the previous preview set was incomplete"
    } else {
        "the source changed"
    });
    answer["source_fingerprint"] = json!(current);
    Ok(answer)
}

/// Asks a running generation to stop.
fn cancel_generation(options: &Options, directory: &Path) -> R<Value> {
    let state = read_state(directory);
    let running = state
        .as_ref()
        .is_some_and(|state| state["state"].as_str() == Some("running"));
    if running {
        let body = json!({
            "operation": OPERATION,
            "requested_at_ms": now_ms(),
        })
        .to_string();
        publish(&cancel_path(directory), body.as_bytes())?;
    }
    Ok(json!({
        "operation": OPERATION,
        "action": "cancel",
        "source": options.source.display().to_string(),
        "output_dir": directory.display().to_string(),
        "cancel_requested": running,
        "state": if running { "running" } else { "idle" },
    }))
}

/// Peak host memory required to compose and encode one preview sheet page for
/// R16 budget reservation:
/// - `sheet_pixels * 4`: packed `u32` sheet canvas (4 bytes/px).
/// - `sheet_pixels * encode_multiplier`: format encoder working + output buffers
///   (PNG: 3 B/px RGB scanlines + 3 B/px stored deflate + 1 B/px framing = 7;
///   JPEG: 4 B/px BGRA + 1 B/px output = 5; WebP: 3 B/px RGB + 4 B/px ARGB +
///   1 B/px VP8L output = 8; BMP/QOI: 3 B/px RGB + 3 B/px output = 6).
/// - `cell_pixels * 8`: active fitted cell (`u32` canvas + resample buffer).
/// - `source_thumb_pixels * 16`: decoded thumbnail RGB24 + 16-bit `Picture`.
fn export_sheet_peak_bytes(
    format: Format,
    sheet_pixels: u64,
    cell_pixels: u64,
    source_thumb_pixels: u64,
) -> R<u64> {
    let canvas_bytes = sheet_pixels
        .checked_mul(4)
        .ok_or_else(|| format!("{OPERATION}: the preview sheet canvas size overflows"))?;
    let encode_multiplier: u64 = match format {
        Format::Png => 7,
        Format::Jpeg => 5,
        Format::Webp => 8,
        Format::Bmp | Format::Qoi => 6,
    };
    let encode_bytes = sheet_pixels
        .checked_mul(encode_multiplier)
        .ok_or_else(|| format!("{OPERATION}: the preview sheet encode buffer overflows"))?;
    let cell_bytes = cell_pixels
        .checked_mul(8)
        .ok_or_else(|| format!("{OPERATION}: the preview sheet cell size overflows"))?;
    let decode_bytes = source_thumb_pixels.saturating_mul(16);
    canvas_bytes
        .checked_add(encode_bytes)
        .and_then(|v| v.checked_add(cell_bytes))
        .and_then(|v| v.checked_add(decode_bytes))
        .ok_or_else(|| format!("{OPERATION}: the preview sheet memory requirement overflows"))
}

/// Composes the preview set into a timestamped sheet and writes the index
/// that names every cell.
fn export(options: &Options, directory: &Path) -> R<Value> {
    if options
        .sheet_index_name
        .eq_ignore_ascii_case(&options.index_name)
    {
        return Err(format!(
            "{OPERATION}: sheet_index_name ('{}') must differ from index_name ('{}') so exporting does not overwrite the preview index",
            options.sheet_index_name, options.index_name
        ));
    }
    let sheet_index_file = checked_index_path(directory, &options.sheet_index_name)?;
    let index = read_index(directory, &options.index_name).ok_or_else(|| {
        format!(
            "{OPERATION}: no preview set has been generated for {}; run generate first",
            options.source.display()
        )
    })?;
    validate_usable_index(&index, &options.source, directory)?;
    if index.entries.is_empty() {
        return Err(format!(
            "{OPERATION}: the preview set for {} holds no images",
            options.source.display()
        ));
    }
    let format = Format::parse(&index.format).unwrap_or(options.format);
    let cell_w_u64 = if options.sheet_cell_width > 0 {
        u64::from(options.sheet_cell_width)
    } else {
        u64::from(index.width.max(1))
    };
    let cell_h_u64 = if options.sheet_cell_height > 0 {
        u64::from(options.sheet_cell_height)
    } else {
        u64::from(index.height.max(1))
    };
    let cell_w = usize::try_from(cell_w_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet cell width is out of range"))?;
    let cell_h = usize::try_from(cell_h_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet cell height is out of range"))?;
    let per_page_u64 = u64::from(options.sheet_rows)
        .checked_mul(u64::from(options.sheet_columns))
        .ok_or_else(|| format!("{OPERATION}: the preview sheet cell grid overflows"))?;
    let per_page = usize::try_from(per_page_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet cell grid is out of range"))?;
    let pages = index.entries.len().div_ceil(per_page);
    let sheet_w_u64 = u64::from(options.sheet_margin)
        .checked_mul(2)
        .and_then(|v| {
            u64::from(options.sheet_columns)
                .checked_mul(cell_w_u64)
                .and_then(|cells| v.checked_add(cells))
        })
        .and_then(|v| {
            u64::from(options.sheet_columns - 1)
                .checked_mul(u64::from(options.sheet_spacing))
                .and_then(|gaps| v.checked_add(gaps))
        })
        .ok_or_else(|| format!("{OPERATION}: the preview sheet width overflows"))?;
    let sheet_h_u64 = u64::from(options.sheet_margin)
        .checked_mul(2)
        .and_then(|v| {
            u64::from(options.sheet_rows)
                .checked_mul(cell_h_u64)
                .and_then(|cells| v.checked_add(cells))
        })
        .and_then(|v| {
            u64::from(options.sheet_rows - 1)
                .checked_mul(u64::from(options.sheet_spacing))
                .and_then(|gaps| v.checked_add(gaps))
        })
        .ok_or_else(|| format!("{OPERATION}: the preview sheet height overflows"))?;
    // 32-bit unsigned image dimension upper bound (`u32::MAX`); stricter
    // format-specific limits (ISO/IEC 15948 Section 11.2.2 2^31 - 1 for PNG,
    // ITU-T T.81 Table B.2 65,535 for JPEG, RFC 9649 Section 3 16,384 for
    // WebP VP8L) are enforced by the encoders in `encode_canvas`.
    if sheet_w_u64 > u64::from(u32::MAX) || sheet_h_u64 > u64::from(u32::MAX) {
        return Err(format!(
            "{OPERATION}: the preview sheet is too large to encode"
        ));
    }
    let sheet_w = usize::try_from(sheet_w_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet is too large to encode"))?;
    let sheet_h = usize::try_from(sheet_h_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet is too large to encode"))?;
    let sheet_pixels_u64 = sheet_w_u64
        .checked_mul(sheet_h_u64)
        .ok_or_else(|| format!("{OPERATION}: the preview sheet pixel count overflows"))?;
    let canvas_pixels = usize::try_from(sheet_pixels_u64)
        .map_err(|_| format!("{OPERATION}: the preview sheet exceeds addressable memory"))?;
    let cell_pixels_u64 = cell_w_u64
        .checked_mul(cell_h_u64)
        .ok_or_else(|| format!("{OPERATION}: the preview sheet cell pixel count overflows"))?;
    let source_thumb_pixels =
        u64::from(index.width.max(1)).saturating_mul(u64::from(index.height.max(1)));

    // Pre-plan and validate every sheet output name before reserving memory or
    // touching the filesystem so collisions with the primary preview index,
    // sheet index, control files, or preview thumbnails are always refused.
    let stem = options
        .source
        .file_stem()
        .map(|stem| stem.to_string_lossy().to_string())
        .unwrap_or_else(|| "source".to_string());
    let extension = format.extension();
    let mut page_names = Vec::new();
    page_names
        .try_reserve_exact(pages)
        .map_err(|e| format!("{OPERATION}: cannot allocate sheet file list: {e}"))?;
    let mut reserved_lower: BTreeSet<String> = BTreeSet::new();
    reserved_lower.insert(options.index_name.to_ascii_lowercase());
    reserved_lower.insert(options.sheet_index_name.to_ascii_lowercase());
    reserved_lower.insert(STATE_FILE_NAME.to_ascii_lowercase());
    reserved_lower.insert(CANCEL_FILE_NAME.to_ascii_lowercase());
    for entry in &index.entries {
        reserved_lower.insert(entry.file.to_ascii_lowercase());
    }
    for page in 0..pages {
        let name = sheet_name(
            &options.sheet_name_pattern,
            &stem,
            page + 1,
            pages,
            extension,
        )?;
        let clean = validate_plain_file_name("sheet_name_pattern", &name)?;
        let lower = clean.to_ascii_lowercase();
        if lower.starts_with(".preview-") || !reserved_lower.insert(lower) {
            return Err(format!(
                "{OPERATION}: exported sheet file name '{clean}' collides with an existing index, preview, control, or sheet file"
            ));
        }
        page_names.push(clean);
    }

    // Reserve R16 host memory for one sheet page before creating directories
    // or allocating the pixel canvas, and allocate fallibly so even in YOLO
    // mode an OS allocation failure returns a clean error instead of aborting.
    let page_peak_bytes = export_sheet_peak_bytes(
        format,
        sheet_pixels_u64,
        cell_pixels_u64,
        source_thumb_pixels,
    )?;
    let _page_lease =
        reserve_host_memory(page_peak_bytes, 0).map_err(|e| format!("{OPERATION}: {e}"))?;
    let mut canvas = Vec::new();
    canvas.try_reserve_exact(canvas_pixels).map_err(|e| {
        format!("{OPERATION}: cannot allocate preview sheet canvas ({sheet_w}x{sheet_h}): {e}")
    })?;
    canvas.resize(canvas_pixels, options.background);

    let mut files = Vec::new();
    files
        .try_reserve_exact(pages)
        .map_err(|e| format!("{OPERATION}: cannot allocate sheet output list: {e}"))?;
    let mut cells = Vec::new();
    cells
        .try_reserve_exact(index.entries.len())
        .map_err(|e| format!("{OPERATION}: cannot allocate sheet cell index: {e}"))?;

    fs::create_dir_all(directory)
        .map_err(|e| format!("{OPERATION}: cannot create {}: {e}", directory.display()))?;
    let mut bytes = 0u64;
    for (page, name) in page_names.into_iter().enumerate() {
        if page > 0 {
            canvas.fill(options.background);
        }
        for slot in 0..per_page {
            let position = page * per_page + slot;
            let Some(entry) = index.entries.get(position) else {
                break;
            };
            let picture = read_preview_picture(directory, entry, format)?;
            let mut cell = fit_picture(
                &picture,
                cell_w,
                cell_h,
                options.fit,
                options.scale_filter,
                options.background,
            )?;
            let text = format_timestamp(entry.timestamp_ms);
            let label_px_i32 = i32::try_from(options.label_px).unwrap_or(i32::MAX);
            let label_h = label_px_i32.saturating_add(8);
            let label_w = i32::try_from(cell_w.saturating_sub(8)).unwrap_or(i32::MAX);
            let cell_h_i32 = i32::try_from(cell_h).unwrap_or(i32::MAX);
            let label_y = cell_h_i32.saturating_sub(label_h).max(0);
            crate::contact_sheet::draw_label(
                &mut cell,
                cell_w,
                cell_h,
                4,
                label_y,
                label_w,
                label_h,
                &text,
                label_px_i32,
                options.label_color,
            );
            let row = slot / options.sheet_columns as usize;
            let column = slot % options.sheet_columns as usize;
            let step_x = cell_w as u64 + u64::from(options.sheet_spacing);
            let step_y = cell_h as u64 + u64::from(options.sheet_spacing);
            let x = (u64::from(options.sheet_margin) + column as u64 * step_x) as usize;
            let y = (u64::from(options.sheet_margin) + row as u64 * step_y) as usize;
            for cell_row in 0..cell_h {
                let start = (y + cell_row) * sheet_w + x;
                canvas[start..start + cell_w]
                    .copy_from_slice(&cell[cell_row * cell_w..(cell_row + 1) * cell_w]);
            }
            cells.push(json!({
                "page": page,
                "row": row,
                "column": column,
                "timestamp_ms": entry.timestamp_ms,
                "kind": entry.kind.name(),
                "chapter": entry.chapter,
                "title": entry.title,
                "file": entry.file,
            }));
        }
        let encoded = encode_canvas(format, sheet_w, sheet_h, &canvas)?;
        publish(&directory.join(&name), &encoded)?;
        bytes += encoded.len() as u64;
        files.push(name);
    }
    let sheet_index = json!({
        "operation": OPERATION,
        "action": "export",
        "source": options.source.display().to_string(),
        "output_dir": directory.display().to_string(),
        "generated_at_ms": now_ms(),
        "sheet_width": sheet_w,
        "sheet_height": sheet_h,
        "rows": options.sheet_rows,
        "columns": options.sheet_columns,
        "format": extension,
        "cells": cells,
    });
    let body = serde_json::to_vec_pretty(&sheet_index)
        .map_err(|e| format!("{OPERATION}: cannot write the sheet index: {e}"))?;
    publish(&sheet_index_file, &body)?;
    Ok(json!({
        "operation": OPERATION,
        "action": "export",
        "source": options.source.display().to_string(),
        "output_dir": directory.display().to_string(),
        "index": sheet_index_file.display().to_string(),
        "sheets": pages,
        "sheet_width": sheet_w,
        "sheet_height": sheet_h,
        "rows": options.sheet_rows,
        "columns": options.sheet_columns,
        "format": extension,
        "cells": index.entries.len(),
        "bytes": bytes,
        "files": files,
    }))
}

/// The file name one sheet carries, from the pattern with `{name}`, `{page}`,
/// `{pages}`, and `{format}` filled in. Zero-pads `{page}` to at least 2 digits
/// (`01`..`99`), expanding automatically for 100+ pages without truncation.
fn sheet_name(
    pattern: &str,
    source_stem: &str,
    page: usize,
    pages: usize,
    extension: &str,
) -> R<String> {
    let digits = pages.to_string().len().max(2);
    let name = pattern
        .replace("{name}", source_stem)
        .replace("{page}", &format!("{page:0digits$}"))
        .replace("{pages}", &pages.to_string())
        .replace("{format}", extension)
        .replace(['/', '\\'], "_");
    let name = name.trim().to_string();
    if name.is_empty() {
        return Err(format!(
            "{OPERATION}: the sheet name pattern produces an empty name"
        ));
    }
    if Path::new(&name)
        .extension()
        .is_some_and(|extension| !extension.is_empty())
    {
        Ok(name)
    } else {
        Ok(format!("{name}.{extension}"))
    }
}

/// Finds the preview and the chapter a time falls on.
fn lookup(options: &Options, directory: &Path) -> R<Value> {
    let index = read_index(directory, &options.index_name).ok_or_else(|| {
        format!(
            "{OPERATION}: no preview set has been generated for {}; run generate first",
            options.source.display()
        )
    })?;
    validate_usable_index(&index, &options.source, directory)?;
    if index.entries.is_empty() {
        return Err(format!(
            "{OPERATION}: the preview set for {} holds no images",
            options.source.display()
        ));
    }
    let position_ms = options.position_ms;
    let mut chosen: Option<&PreviewEntry> = None;
    for entry in &index.entries {
        if entry.timestamp_ms <= position_ms {
            chosen = Some(entry);
        } else {
            break;
        }
    }
    let chosen = chosen.or_else(|| index.entries.first());
    let preview = chosen.map(|entry| {
        json!({
            "timestamp_ms": entry.timestamp_ms,
            "kind": entry.kind.name(),
            "chapter": entry.chapter,
            "title": entry.title,
            "file": entry.file,
            "path": directory.join(&entry.file).display().to_string(),
        })
    });
    let chapters: Vec<Chapter> = read_chapters(&options.source).unwrap_or_default();
    let chapter = chapter_at(&chapters, position_ms).map(|(position, chapter)| {
        json!({
            "index": position,
            "title": chapter.label,
            "start_ms": chapter.start_ms,
        })
    });
    Ok(json!({
        "operation": OPERATION,
        "action": "lookup",
        "source": options.source.display().to_string(),
        "output_dir": directory.display().to_string(),
        "position_ms": position_ms,
        "previews": index.entries.len(),
        "preview": preview,
        "chapter": chapter,
    }))
}

/// Reports the state of the preview set without changing it.
fn status(options: &Options, directory: &Path) -> R<Value> {
    let source_size = fs::metadata(&options.source)
        .map_err(|e| format!("{OPERATION}: cannot read {}: {e}", options.source.display()))?
        .len();
    let current = source_fingerprint(&options.source)?;
    let index = read_index(directory, &options.index_name);
    let running =
        read_state(directory).is_some_and(|state| state["state"].as_str() == Some("running"));
    let complete = index
        .as_ref()
        .is_some_and(|index| index_is_complete_on_disk(index, directory));
    let cancelled = index.as_ref().is_some_and(|index| index.cancelled);
    let up_to_date = index.as_ref().is_some_and(|index| {
        index_is_current(index, directory, &options.source, source_size, &current)
    });
    Ok(json!({
        "operation": OPERATION,
        "action": "status",
        "source": options.source.display().to_string(),
        "output_dir": directory.display().to_string(),
        "exists": index.is_some(),
        "running": running,
        "complete": complete,
        "cancelled": cancelled,
        "up_to_date": up_to_date,
        "source_fingerprint": current,
        "previews": index.as_ref().map(|index| index.entries.len()).unwrap_or(0),
        "planned_previews": index.as_ref().map(|index| index.planned_previews).unwrap_or(0),
        "chapters": index
            .as_ref()
            .map(|index| index
                .entries
                .iter()
                .filter(|entry| entry.kind == PreviewKind::Chapter)
                .count())
            .unwrap_or(0),
        "generated_at_ms": index
            .as_ref()
            .map(|index| index.generated_at_ms)
            .unwrap_or(0),
    }))
}

/// Runs one action of the operation.
fn run(options: &Options, cancel: Option<&AtomicBool>) -> R<Value> {
    let started = Instant::now();
    let directory = preview_directory(&options.source, &options.output_dir);
    let mut answer = match options.action {
        Action::Generate => {
            // The source is read and memory reserved before the folder is made,
            // so a refused run leaves nothing behind at all.
            let (header, chapters) = read_source(options)?;
            let _lease = reserve_source(options)?;
            fs::create_dir_all(&directory)
                .map_err(|e| format!("{OPERATION}: cannot create {}: {e}", directory.display()))?;
            write_state(&directory, &options.source, now_ms())?;
            let answer = generate(options, &header, &chapters, &directory, cancel);
            let _ = fs::remove_file(cancel_path(&directory));
            clear_state(&directory);
            answer?
        }
        Action::Regenerate => regenerate(options, &directory, cancel)?,
        Action::Cancel => cancel_generation(options, &directory)?,
        Action::Export => export(options, &directory)?,
        Action::Lookup => lookup(options, &directory)?,
        Action::Status => status(options, &directory)?,
    };
    if let Some(map) = answer.as_object_mut() {
        map.insert(
            "elapsed_ms".to_owned(),
            json!(u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)),
        );
    }
    Ok(answer)
}

/// The operation entry the CLI, RPC, and GUI all dispatch through.
pub fn operation(request: &Value) -> R<Value> {
    operation_with_cancel(request, None)
}

/// The operation entry that also answers a cancellation the caller raised.
pub fn operation_with_cancel(request: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    let options = parse_options(request)?;
    run(&options, cancel)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn actions_round_trip_through_their_names() {
        for name in [
            "generate",
            "regenerate",
            "cancel",
            "export",
            "lookup",
            "status",
        ] {
            assert_eq!(Action::parse(name).unwrap().name(), name);
        }
        assert!(Action::parse("thumbnail").is_err());
    }

    #[test]
    fn preview_kinds_round_trip_through_their_names() {
        assert_eq!(PreviewKind::parse("chapter").unwrap(), PreviewKind::Chapter);
        assert_eq!(
            PreviewKind::parse("interval").unwrap(),
            PreviewKind::Interval
        );
        assert!(PreviewKind::parse("scene").is_err());
    }

    #[test]
    fn the_preview_folder_sits_beside_the_source_when_none_is_named() {
        let source = Path::new("/media/movies/feature.mov");
        let directory = preview_directory(source, Path::new(""));
        assert_eq!(directory, Path::new("/media/movies/feature_previews"));
        let named = preview_directory(source, Path::new("/tmp/previews"));
        assert_eq!(named, Path::new("/tmp/previews"));
    }

    #[test]
    fn preview_images_are_named_by_their_chapter_or_their_time() {
        assert_eq!(
            preview_file(1_500, Some(2), "png"),
            "chapter_002.png".to_string()
        );
        assert_eq!(
            preview_file(1_500, None, "jpg"),
            "preview_000000001500.jpg".to_string()
        );
    }

    #[test]
    fn jobs_split_into_one_contiguous_chunk_per_worker() {
        let jobs: Vec<PreviewJob> = (0..7)
            .map(|frame| PreviewJob {
                frame,
                timestamp_ms: frame * 100,
                chapter: None,
                title: None,
            })
            .collect();
        let chunks = split_jobs(&jobs, 3);
        assert_eq!(chunks.len(), 3);
        assert_eq!(chunks[0].len(), 3);
        assert_eq!(chunks[1].len(), 2);
        assert_eq!(chunks[2].len(), 2);
        let mut rebuilt: Vec<u64> = chunks
            .iter()
            .flat_map(|chunk| chunk.iter().map(|job| job.frame))
            .collect();
        rebuilt.sort_unstable();
        assert_eq!(rebuilt, (0..7).collect::<Vec<u64>>());
    }

    #[test]
    fn a_missing_source_is_a_scoped_failure() {
        let request = json!({"source": "/nowhere/missing.mov"});
        let error = operation(&request).unwrap_err();
        assert!(error.contains("playback_preview_thumbnails"), "{error}");
        assert!(error.contains("is not a file"), "{error}");
    }

    #[test]
    fn an_unknown_action_is_refused() {
        let request = json!({"source": "/nowhere/missing.mov", "action": "thumbnail"});
        let error = operation(&request).unwrap_err();
        assert!(error.contains("unknown action"), "{error}");
    }

    #[test]
    fn sheet_names_fill_placeholders_and_keep_a_named_extension() {
        let name = sheet_name("{name}_sheet_{page}", "movie", 2, 10, "png").unwrap();
        assert_eq!(name, "movie_sheet_02.png");
        let kept = sheet_name("review_{page}.jpg", "movie", 1, 3, "png").unwrap();
        assert_eq!(kept, "review_01.jpg");
    }

    #[test]
    fn a_preview_entry_survives_the_index_round_trip() {
        let entry = PreviewEntry {
            timestamp_ms: 1_500,
            kind: PreviewKind::Chapter,
            chapter: Some(1),
            title: Some("Opening".to_string()),
            file: "chapter_001.png".to_string(),
        };
        let read = PreviewEntry::from_json(&entry.to_json()).unwrap();
        assert_eq!(read, entry);
    }

    #[test]
    fn index_validation_rejects_wrong_source_path_and_stale_fingerprint() {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("bloat")
                    .join("tmp")
            })
            .join(format!("ppt-unit-validate-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let source_a = base.join("source_a.mov");
        let source_b = base.join("source_b.mov");
        let source_copy = base.join("source_copy.mov");
        fs::write(&source_a, b"source-a-payload-bytes").unwrap();
        fs::write(&source_b, b"source-b-different-payload").unwrap();
        fs::write(&source_copy, b"source-a-payload-bytes").unwrap();

        let out_dir = base.join("previews");
        fs::create_dir_all(&out_dir).unwrap();
        let png =
            crate::snapshot_png::try_encode(48, 32, &vec![0x0011_2233u32; 48 * 32], &[]).unwrap();
        fs::write(out_dir.join("chapter_000.png"), &png).unwrap();
        let size_a = fs::metadata(&source_a).unwrap().len();
        let fp_a = source_fingerprint(&source_a).unwrap();
        let index = Index {
            source: source_a.clone(),
            source_size: size_a,
            source_fingerprint: fp_a,
            generated_at_ms: 1_000,
            duration_ms: 500,
            interval_ms: 150,
            format: "png".to_string(),
            width: 48,
            height: 32,
            complete: true,
            cancelled: false,
            planned_previews: 1,
            entries: vec![PreviewEntry {
                timestamp_ms: 0,
                kind: PreviewKind::Chapter,
                chapter: Some(0),
                title: Some("Opening".to_string()),
                file: "chapter_000.png".to_string(),
            }],
        };
        fs::write(
            index_path(&out_dir, DEFAULT_INDEX_NAME),
            serde_json::to_vec_pretty(&index.to_json()).unwrap(),
        )
        .unwrap();

        // Matching source passes validation and preview_set loads it.
        assert!(validate_index_for_source(&index, &source_a, &out_dir).is_ok());
        assert!(preview_set(&source_a, &out_dir, DEFAULT_INDEX_NAME).is_some());

        // Different source with different content is rejected across lookup, export, and preview_set.
        assert!(preview_set(&source_b, &out_dir, DEFAULT_INDEX_NAME).is_none());
        let lookup_err = operation(&json!({
            "action": "lookup",
            "source": source_b.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "position_ms": 0,
        }))
        .unwrap_err();
        assert!(lookup_err.contains("belongs to"), "{lookup_err}");
        let export_err = operation(&json!({
            "action": "export",
            "source": source_b.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
        }))
        .unwrap_err();
        assert!(export_err.contains("belongs to"), "{export_err}");

        // Byte-identical copy at another path is also rejected by path validation.
        assert!(preview_set(&source_copy, &out_dir, DEFAULT_INDEX_NAME).is_none());
        let copy_err = operation(&json!({
            "action": "lookup",
            "source": source_copy.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "position_ms": 0,
        }))
        .unwrap_err();
        assert!(copy_err.contains("belongs to"), "{copy_err}");

        // Mutating source_a in place invalidates its fingerprint across lookup, export, and preview_set.
        fs::write(&source_a, b"source-a-mutated-bytes-longer").unwrap();
        assert!(preview_set(&source_a, &out_dir, DEFAULT_INDEX_NAME).is_none());
        let stale_lookup = operation(&json!({
            "action": "lookup",
            "source": source_a.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "position_ms": 0,
        }))
        .unwrap_err();
        assert!(
            stale_lookup.contains("fingerprint mismatch"),
            "{stale_lookup}"
        );
        let stale_export = operation(&json!({
            "action": "export",
            "source": source_a.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
        }))
        .unwrap_err();
        assert!(
            stale_export.contains("fingerprint mismatch"),
            "{stale_export}"
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn incomplete_and_cancelled_indices_are_never_reported_up_to_date() {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("bloat")
                    .join("tmp")
            })
            .join(format!("ppt-unit-complete-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let source = base.join("source.mov");
        fs::write(&source, b"source-payload-for-completion-check").unwrap();
        let size = fs::metadata(&source).unwrap().len();
        let fp = source_fingerprint(&source).unwrap();
        let out_dir = base.join("previews");
        fs::create_dir_all(&out_dir).unwrap();

        let write_index_json = |doc: Value| {
            fs::write(
                index_path(&out_dir, DEFAULT_INDEX_NAME),
                serde_json::to_vec_pretty(&doc).unwrap(),
            )
            .unwrap();
        };
        let status_req = json!({
            "action": "status",
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
        });

        // Zero-entry cancelled index is never up_to_date.
        let cancelled_zero = Index {
            source: source.clone(),
            source_size: size,
            source_fingerprint: fp.clone(),
            generated_at_ms: 1_000,
            duration_ms: 500,
            interval_ms: 150,
            format: "png".to_string(),
            width: 48,
            height: 32,
            complete: false,
            cancelled: true,
            planned_previews: 4,
            entries: Vec::new(),
        };
        assert!(!cancelled_zero.is_complete());
        write_index_json(cancelled_zero.to_json());
        let st = operation(&status_req).unwrap();
        assert_eq!(st["exists"], json!(true));
        assert_eq!(st["complete"], json!(false));
        assert_eq!(st["cancelled"], json!(true));
        assert_eq!(st["up_to_date"], json!(false));
        assert_eq!(st["planned_previews"], json!(4));

        // Partial cancelled index is never up_to_date.
        let cancelled_partial = Index {
            entries: vec![PreviewEntry {
                timestamp_ms: 0,
                kind: PreviewKind::Chapter,
                chapter: Some(0),
                title: Some("Opening".to_string()),
                file: "chapter_000.png".to_string(),
            }],
            ..cancelled_zero
        };
        assert!(!cancelled_partial.is_complete());
        write_index_json(cancelled_partial.to_json());
        let st = operation(&status_req).unwrap();
        assert_eq!(st["complete"], json!(false));
        assert_eq!(st["cancelled"], json!(true));
        assert_eq!(st["up_to_date"], json!(false));

        // Index missing the completion flag is treated as incomplete.
        let mut legacy_doc = cancelled_partial.to_json();
        legacy_doc.as_object_mut().unwrap().remove("complete");
        legacy_doc.as_object_mut().unwrap().remove("cancelled");
        legacy_doc
            .as_object_mut()
            .unwrap()
            .remove("planned_previews");
        write_index_json(legacy_doc);
        let st = operation(&status_req).unwrap();
        assert_eq!(st["complete"], json!(false));
        assert_eq!(st["up_to_date"], json!(false));

        // Index claiming complete=true while entries < planned_previews is treated as incomplete.
        let mut mismatch_doc = cancelled_partial.to_json();
        mismatch_doc["complete"] = json!(true);
        mismatch_doc["cancelled"] = json!(false);
        mismatch_doc["planned_previews"] = json!(4);
        write_index_json(mismatch_doc);
        let st = operation(&status_req).unwrap();
        assert_eq!(st["complete"], json!(false));
        assert_eq!(st["up_to_date"], json!(false));

        // Fully complete index with matching source and readable file is up_to_date.
        let png =
            crate::snapshot_png::try_encode(48, 32, &vec![0x0011_2233u32; 48 * 32], &[]).unwrap();
        fs::write(out_dir.join("chapter_000.png"), &png).unwrap();
        let full = Index {
            source: source.clone(),
            source_size: size,
            source_fingerprint: fp,
            generated_at_ms: 1_000,
            duration_ms: 500,
            interval_ms: 150,
            format: "png".to_string(),
            width: 48,
            height: 32,
            complete: true,
            cancelled: false,
            planned_previews: 1,
            entries: vec![PreviewEntry {
                timestamp_ms: 0,
                kind: PreviewKind::Chapter,
                chapter: Some(0),
                title: Some("Opening".to_string()),
                file: "chapter_000.png".to_string(),
            }],
        };
        assert!(full.is_complete());
        write_index_json(full.to_json());
        let st = operation(&status_req).unwrap();
        assert_eq!(st["complete"], json!(true));
        assert_eq!(st["cancelled"], json!(false));
        assert_eq!(st["up_to_date"], json!(true));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn swap_staged_set_replaces_atomically_and_rolls_back_on_failure() {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("bloat")
                    .join("tmp")
            })
            .join(format!("ppt-unit-swap-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let dir = base.join("previews");
        fs::create_dir_all(&dir).unwrap();

        let old_ch = dir.join("chapter_000.png");
        let old_iv = dir.join("preview_000000000166.png");
        let old_idx = dir.join(DEFAULT_INDEX_NAME);
        let sheet = dir.join("preview_preview_sheet_01.png");
        fs::write(&old_ch, b"old-chapter").unwrap();
        fs::write(&old_iv, b"old-interval").unwrap();
        fs::write(&old_idx, b"old-index").unwrap();
        fs::write(&sheet, b"exported-sheet").unwrap();

        let existing = vec![
            "chapter_000.png".to_string(),
            "preview_000000000166.png".to_string(),
        ];

        // 1. Mid-swap failure (missing second staged image) rolls back completely.
        let staging_fail = create_staging_dir(&dir).unwrap();
        fs::write(staging_fail.join("chapter_000.png"), b"new-chapter").unwrap();
        let err = swap_staged_set(
            &dir,
            &staging_fail,
            &existing,
            &["chapter_000.png".to_string(), "chapter_001.png".to_string()],
            &old_idx,
            b"new-index",
        )
        .unwrap_err();
        assert!(err.contains("cannot publish preview"), "{err}");
        let _ = fs::remove_dir_all(&staging_fail);
        assert_eq!(fs::read(&old_ch).unwrap(), b"old-chapter");
        assert_eq!(fs::read(&old_iv).unwrap(), b"old-interval");
        assert_eq!(fs::read(&old_idx).unwrap(), b"old-index");
        assert_eq!(fs::read(&sheet).unwrap(), b"exported-sheet");
        assert!(!dir.join("chapter_001.png").exists());

        // 2. Index publish failure (target index path is a directory) rolls back completely.
        let staging_idx_fail = create_staging_dir(&dir).unwrap();
        fs::write(staging_idx_fail.join("chapter_000.webp"), b"new-webp").unwrap();
        let bad_index = dir.join("dir_as_index");
        fs::create_dir_all(&bad_index).unwrap();
        let err = swap_staged_set(
            &dir,
            &staging_idx_fail,
            &existing,
            &["chapter_000.webp".to_string()],
            &bad_index,
            b"new-index",
        )
        .unwrap_err();
        assert!(err.contains("cannot write"), "{err}");
        let _ = fs::remove_dir_all(&staging_idx_fail);
        let _ = fs::remove_dir_all(&bad_index);
        assert_eq!(fs::read(&old_ch).unwrap(), b"old-chapter");
        assert_eq!(fs::read(&old_iv).unwrap(), b"old-interval");
        assert_eq!(fs::read(&old_idx).unwrap(), b"old-index");
        assert!(!dir.join("chapter_000.webp").exists());

        // 3. Complete swap across format change removes old preview images,
        //    preserves unrelated exported sheets, and removes staging/backup dirs.
        let staging_ok = create_staging_dir(&dir).unwrap();
        fs::write(staging_ok.join("chapter_000.webp"), b"new-webp").unwrap();
        swap_staged_set(
            &dir,
            &staging_ok,
            &existing,
            &["chapter_000.webp".to_string()],
            &old_idx,
            b"new-index",
        )
        .unwrap();
        assert_eq!(fs::read(dir.join("chapter_000.webp")).unwrap(), b"new-webp");
        assert_eq!(fs::read(&old_idx).unwrap(), b"new-index");
        assert_eq!(fs::read(&sheet).unwrap(), b"exported-sheet");
        assert!(!old_ch.exists());
        assert!(!old_iv.exists());
        assert!(!staging_ok.exists());
        for entry in fs::read_dir(&dir).unwrap().flatten() {
            let name = entry.file_name().to_string_lossy().to_string();
            assert!(
                !name.starts_with(".preview-staging-") && !name.starts_with(".preview-backup-"),
                "leftover temp dir: {name}"
            );
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn millisecond_fields_parse_and_validate_full_u64_range() {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("bloat")
                    .join("tmp")
            })
            .join(format!("ppt-unit-u64-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let source = base.join("source.mov");
        fs::write(&source, b"placeholder").unwrap();

        let over_u32: u64 = u64::from(u32::MAX) + 1;
        let over_i64: u64 = (i64::MAX as u64) + 1;
        let opts = parse_options(&json!({
            "source": source.to_string_lossy(),
            "start_ms": over_u32,
            "end_ms": u64::MAX,
            "position_ms": over_i64,
        }))
        .unwrap();
        assert_eq!(opts.start_ms, over_u32);
        assert_eq!(opts.end_ms, u64::MAX);
        assert_eq!(opts.position_ms, over_i64);

        for field in ["start_ms", "end_ms", "position_ms"] {
            for bad in [
                json!(-1),
                json!(1.5),
                json!(true),
                json!("5000000000"),
                serde_json::from_str::<Value>("18446744073709551616").unwrap(),
            ] {
                let mut req = json!({ "source": source.to_string_lossy() });
                req[field] = bad.clone();
                assert!(
                    parse_options(&req).is_err(),
                    "{field}={bad} must be rejected"
                );
            }
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn same_size_edit_outside_sampled_windows_invalidates_cached_previews() {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("bloat")
                    .join("tmp")
            })
            .join(format!("ppt-unit-unsampled-edit-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        // 512 KiB leaves large unsampled gaps between the three 64 KiB windows
        // ([0..64 KiB), [224 KiB..288 KiB), [448 KiB..512 KiB)).
        let source = base.join("large_source.mov");
        let mut payload = vec![0x2au8; 512 * 1024];
        fs::write(&source, &payload).unwrap();
        let size = fs::metadata(&source).unwrap().len();
        let sampled_before = disc_library::content_fingerprint::fingerprint(&source, size).unwrap();
        let digest_before = source_fingerprint(&source).unwrap();

        let out_dir = base.join("previews");
        fs::create_dir_all(&out_dir).unwrap();
        let png =
            crate::snapshot_png::try_encode(48, 32, &vec![0x0011_2233u32; 48 * 32], &[]).unwrap();
        fs::write(out_dir.join("chapter_000.png"), &png).unwrap();
        let index = Index {
            source: source.clone(),
            source_size: size,
            source_fingerprint: digest_before.clone(),
            generated_at_ms: 1_000,
            duration_ms: 500,
            interval_ms: 150,
            format: "png".to_string(),
            width: 48,
            height: 32,
            complete: true,
            cancelled: false,
            planned_previews: 1,
            entries: vec![PreviewEntry {
                timestamp_ms: 0,
                kind: PreviewKind::Chapter,
                chapter: Some(0),
                title: Some("Opening".to_string()),
                file: "chapter_000.png".to_string(),
            }],
        };
        fs::write(
            index_path(&out_dir, DEFAULT_INDEX_NAME),
            serde_json::to_vec_pretty(&index.to_json()).unwrap(),
        )
        .unwrap();

        assert!(validate_index_for_source(&index, &source, &out_dir).is_ok());
        assert!(preview_set(&source, &out_dir, DEFAULT_INDEX_NAME).is_some());

        // Mutate bytes at 128 KiB (strictly outside all three 64 KiB sampled windows)
        // while preserving the exact file length.
        for byte in &mut payload[128 * 1024..128 * 1024 + 64] {
            *byte ^= 0xff;
        }
        fs::write(&source, &payload).unwrap();
        assert_eq!(fs::metadata(&source).unwrap().len(), size);

        // Confirm the sampled structural fingerprint did NOT notice this edit,
        // proving this test specifically guards against the sampled-window blind spot.
        let sampled_after = disc_library::content_fingerprint::fingerprint(&source, size).unwrap();
        assert_eq!(sampled_before, sampled_after);

        let digest_after = source_fingerprint(&source).unwrap();
        assert_ne!(digest_before, digest_after);

        assert!(validate_index_for_source(&index, &source, &out_dir).is_err());
        assert!(preview_set(&source, &out_dir, DEFAULT_INDEX_NAME).is_none());

        let status_res = operation(&json!({
            "action": "status",
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
        }))
        .unwrap();
        assert_eq!(status_res["exists"], json!(true));
        assert_eq!(status_res["up_to_date"], json!(false));

        let lookup_err = operation(&json!({
            "action": "lookup",
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "position_ms": 0,
        }))
        .unwrap_err();
        assert!(lookup_err.contains("fingerprint mismatch"), "{lookup_err}");

        let export_err = operation(&json!({
            "action": "export",
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
        }))
        .unwrap_err();
        assert!(export_err.contains("fingerprint mismatch"), "{export_err}");

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn index_names_and_paths_reject_traversal_reserved_names_and_collisions() {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("bloat")
                    .join("tmp")
            })
            .join(format!("ppt-unit-index-validate-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let source = base.join("source.mov");
        fs::write(&source, b"source-payload").unwrap();
        let out_dir = base.join("previews");
        fs::create_dir_all(&out_dir).unwrap();

        let bad_names = [
            "../escaped-index.json",
            "..\\escaped-index.json",
            "sub/index.json",
            "sub\\index.json",
            "/abs-index.json",
            "C:index.json",
            "a:b.json",
            ".",
            "..",
            "bad\0name.json",
            "generation.state",
            "GENERATION.STATE",
            "cancel.request",
            ".preview-tmp.json",
            "chapter_000.png",
            "preview_000000000150.webp",
        ];
        for bad in bad_names {
            assert!(
                validate_index_name("index_name", bad).is_err(),
                "validate_index_name must reject {bad:?}"
            );
            assert!(
                checked_index_path(&out_dir, bad).is_err(),
                "checked_index_path must reject {bad:?}"
            );
            assert!(
                parse_options(&json!({
                    "source": source.to_string_lossy(),
                    "output_dir": out_dir.to_string_lossy(),
                    "index_name": bad,
                }))
                .is_err(),
                "parse_options must reject index_name={bad:?}"
            );
            assert!(
                parse_options(&json!({
                    "action": "export",
                    "source": source.to_string_lossy(),
                    "output_dir": out_dir.to_string_lossy(),
                    "sheet_index_name": bad,
                }))
                .is_err(),
                "parse_options must reject sheet_index_name={bad:?}"
            );
        }

        // output_dir rejects parent traversal and NUL bytes.
        for bad_dir in ["../outside", "a/../b", "bad\0dir"] {
            assert!(
                parse_options(&json!({
                    "source": source.to_string_lossy(),
                    "output_dir": bad_dir,
                }))
                .is_err(),
                "parse_options must reject output_dir={bad_dir:?}"
            );
            assert!(
                preview_set(&source, Path::new(bad_dir), DEFAULT_INDEX_NAME).is_none(),
                "preview_set must reject output_dir={bad_dir:?}"
            );
        }

        // sheet_index_name colliding with index_name (exact or case-insensitive) is rejected.
        for colliding in ["preview_index.json", "PREVIEW_INDEX.JSON"] {
            let err = parse_options(&json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output_dir": out_dir.to_string_lossy(),
                "sheet_index_name": colliding,
            }))
            .unwrap_err();
            assert!(
                err.contains("must differ from index_name"),
                "expected collision error for {colliding}, got: {err}"
            );
        }

        // PreviewEntry::from_json rejects path traversal in entry file names.
        for bad_file in [
            "../escape.png",
            "sub/chapter_000.png",
            "C:chapter_000.png",
            "..",
        ] {
            let bad_entry = json!({
                "timestamp_ms": 0,
                "kind": "chapter",
                "chapter": 0,
                "title": "Opening",
                "file": bad_file,
            });
            assert!(
                PreviewEntry::from_json(&bad_entry).is_err(),
                "PreviewEntry::from_json must reject {bad_file:?}"
            );
        }

        // read_index and preview_set refuse to read outside output_dir even if an escaped file exists.
        let escaped_file = base.join("escaped-index.json");
        fs::write(&escaped_file, b"{}").unwrap();
        assert!(read_index(&out_dir, "../escaped-index.json").is_none());
        assert!(preview_set(&source, &out_dir, "../escaped-index.json").is_none());

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn export_sheet_enforces_r16_memory_budget_and_overflow_guards() {
        use disc_library::memory_budget::{
            enter_local_config, BudgetConfig, Ceiling, ResourceMode,
        };

        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("bloat")
                    .join("tmp")
            })
            .join(format!("ppt-unit-export-budget-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let source = base.join("source.mov");
        fs::write(&source, b"source-payload-for-export-budget").unwrap();
        let size = fs::metadata(&source).unwrap().len();
        let fp = source_fingerprint(&source).unwrap();
        let out_dir = base.join("previews");
        fs::create_dir_all(&out_dir).unwrap();

        // Write one valid tiny PNG thumbnail and matching index.
        let png =
            crate::snapshot_png::try_encode(16, 16, &vec![0x0011_2233u32; 16 * 16], &[]).unwrap();
        fs::write(out_dir.join("chapter_000.png"), &png).unwrap();
        let index = Index {
            source: source.clone(),
            source_size: size,
            source_fingerprint: fp,
            generated_at_ms: 1_000,
            duration_ms: 500,
            interval_ms: 150,
            format: "png".to_string(),
            width: 16,
            height: 16,
            complete: true,
            cancelled: false,
            planned_previews: 1,
            entries: vec![PreviewEntry {
                timestamp_ms: 0,
                kind: PreviewKind::Chapter,
                chapter: Some(0),
                title: Some("Opening".to_string()),
                file: "chapter_000.png".to_string(),
            }],
        };
        let index_bytes = serde_json::to_vec_pretty(&index.to_json()).unwrap();
        fs::write(out_dir.join(DEFAULT_INDEX_NAME), &index_bytes).unwrap();

        // 1. Standard mode tight ceiling (1 MiB) refuses a large valid sheet
        //    (e.g. 10x10 cells of 256x256 = 2560x2560 canvas ~26 MiB) BEFORE allocating or writing.
        {
            let _guard = enter_local_config(BudgetConfig {
                mode: ResourceMode::Standard,
                ceiling: Ceiling::Bytes(1 << 20),
                reserve: Some(0),
            });
            let err = operation(&json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output_dir": out_dir.to_string_lossy(),
                "sheet_rows": 10,
                "sheet_columns": 10,
                "sheet_cell_width": 256,
                "sheet_cell_height": 256,
            }))
            .unwrap_err();
            assert!(
                err.contains("memory budget"),
                "Standard budget must refuse oversized sheet export cleanly: {err}"
            );
            assert!(!out_dir.join(DEFAULT_SHEET_INDEX_NAME).exists());
            assert_eq!(
                fs::read(out_dir.join(DEFAULT_INDEX_NAME)).unwrap(),
                index_bytes
            );

            // A small sheet that fits the 1 MiB Standard budget succeeds cleanly.
            let ok = operation(&json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output_dir": out_dir.to_string_lossy(),
                "sheet_rows": 1,
                "sheet_columns": 1,
                "sheet_cell_width": 16,
                "sheet_cell_height": 16,
            }))
            .unwrap();
            assert_eq!(ok["sheets"], json!(1));
            assert!(out_dir.join(DEFAULT_SHEET_INDEX_NAME).is_file());
        }

        // 2. Dimension overflow is refused cleanly in every mode including YOLO (no panic/abort).
        {
            let _guard = enter_local_config(BudgetConfig::new(ResourceMode::Yolo));
            let err = operation(&json!({
                "action": "export",
                "source": source.to_string_lossy(),
                "output_dir": out_dir.to_string_lossy(),
                "sheet_rows": u32::MAX,
                "sheet_columns": u32::MAX,
                "sheet_cell_width": 1024,
                "sheet_cell_height": 1024,
            }))
            .unwrap_err();
            assert!(err.contains(OPERATION), "{err}");
        }

        // 3. Sheet name pattern colliding with preview_index.json is refused before writing.
        let err = operation(&json!({
            "action": "export",
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "sheet_name_pattern": "preview_index.json",
        }))
        .unwrap_err();
        assert!(err.contains("collides"), "{err}");
        assert_eq!(
            fs::read(out_dir.join(DEFAULT_INDEX_NAME)).unwrap(),
            index_bytes
        );

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn missing_empty_corrupt_or_unreadable_preview_file_invalidates_index_and_preview_set() {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("bloat")
                    .join("tmp")
            })
            .join(format!("ppt-unit-missing-file-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();

        let source = base.join("source.mov");
        fs::write(&source, b"source-payload-for-missing-file-check").unwrap();
        let size = fs::metadata(&source).unwrap().len();
        let fp = source_fingerprint(&source).unwrap();
        let out_dir = base.join("previews");
        fs::create_dir_all(&out_dir).unwrap();

        let valid_png =
            crate::snapshot_png::try_encode(16, 16, &vec![0x0044_5566u32; 16 * 16], &[]).unwrap();
        let ch0 = out_dir.join("chapter_000.png");
        let ch1 = out_dir.join("chapter_001.png");
        fs::write(&ch0, &valid_png).unwrap();
        fs::write(&ch1, &valid_png).unwrap();

        let index = Index {
            source: source.clone(),
            source_size: size,
            source_fingerprint: fp,
            generated_at_ms: 1_000,
            duration_ms: 500,
            interval_ms: 150,
            format: "png".to_string(),
            width: 16,
            height: 16,
            complete: true,
            cancelled: false,
            planned_previews: 2,
            entries: vec![
                PreviewEntry {
                    timestamp_ms: 0,
                    kind: PreviewKind::Chapter,
                    chapter: Some(0),
                    title: Some("Opening".to_string()),
                    file: "chapter_000.png".to_string(),
                },
                PreviewEntry {
                    timestamp_ms: 250,
                    kind: PreviewKind::Chapter,
                    chapter: Some(1),
                    title: Some("Closing".to_string()),
                    file: "chapter_001.png".to_string(),
                },
            ],
        };
        fs::write(
            index_path(&out_dir, DEFAULT_INDEX_NAME),
            serde_json::to_vec_pretty(&index.to_json()).unwrap(),
        )
        .unwrap();

        let status_req = json!({
            "action": "status",
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
        });
        let lookup_req = json!({
            "action": "lookup",
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
            "position_ms": 0,
        });
        let export_req = json!({
            "action": "export",
            "source": source.to_string_lossy(),
            "output_dir": out_dir.to_string_lossy(),
        });

        // Baseline: both files present and readable -> complete, up_to_date, usable.
        let st = operation(&status_req).unwrap();
        assert_eq!(st["exists"], json!(true));
        assert_eq!(st["complete"], json!(true));
        assert_eq!(st["up_to_date"], json!(true));
        assert!(preview_set(&source, &out_dir, DEFAULT_INDEX_NAME).is_some());
        assert!(operation(&lookup_req).is_ok());

        // 1. Missing chapter_000.png -> incomplete, stale, refused by preview_set/lookup/export.
        fs::remove_file(&ch0).unwrap();
        let st = operation(&status_req).unwrap();
        assert_eq!(st["exists"], json!(true));
        assert_eq!(st["complete"], json!(false));
        assert_eq!(st["up_to_date"], json!(false));
        assert!(preview_set(&source, &out_dir, DEFAULT_INDEX_NAME).is_none());
        let err = operation(&lookup_req).unwrap_err();
        assert!(err.contains("missing or unreadable"), "{err}");
        let err = operation(&export_req).unwrap_err();
        assert!(err.contains("missing or unreadable"), "{err}");

        // 2. Empty 0-byte chapter_000.png -> incomplete, stale, refused.
        fs::write(&ch0, b"").unwrap();
        let st = operation(&status_req).unwrap();
        assert_eq!(st["complete"], json!(false));
        assert_eq!(st["up_to_date"], json!(false));
        assert!(preview_set(&source, &out_dir, DEFAULT_INDEX_NAME).is_none());

        // 3. Corrupt non-PNG bytes in chapter_000.png -> incomplete, stale, refused.
        fs::write(&ch0, b"not a valid png header").unwrap();
        let st = operation(&status_req).unwrap();
        assert_eq!(st["complete"], json!(false));
        assert_eq!(st["up_to_date"], json!(false));
        assert!(preview_set(&source, &out_dir, DEFAULT_INDEX_NAME).is_none());

        // 4. Directory at chapter_000.png -> incomplete, stale, refused.
        fs::remove_file(&ch0).unwrap();
        fs::create_dir(&ch0).unwrap();
        let st = operation(&status_req).unwrap();
        assert_eq!(st["complete"], json!(false));
        assert_eq!(st["up_to_date"], json!(false));
        assert!(preview_set(&source, &out_dir, DEFAULT_INDEX_NAME).is_none());
        fs::remove_dir(&ch0).unwrap();

        // 5. Unreadable file permissions (Unix, when not running as root).
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::write(&ch0, &valid_png).unwrap();
            fs::set_permissions(&ch0, fs::Permissions::from_mode(0o000)).unwrap();
            // Skip assertion only if process runs with root/CAP_DAC_OVERRIDE.
            if fs::File::open(&ch0).is_err() {
                let st = operation(&status_req).unwrap();
                assert_eq!(st["complete"], json!(false));
                assert_eq!(st["up_to_date"], json!(false));
                assert!(preview_set(&source, &out_dir, DEFAULT_INDEX_NAME).is_none());
            }
            fs::set_permissions(&ch0, fs::Permissions::from_mode(0o644)).unwrap();
        }

        // 6. Restoring valid PNG brings status and preview_set back to complete/current.
        fs::write(&ch0, &valid_png).unwrap();
        let st = operation(&status_req).unwrap();
        assert_eq!(st["complete"], json!(true));
        assert_eq!(st["up_to_date"], json!(true));
        assert!(preview_set(&source, &out_dir, DEFAULT_INDEX_NAME).is_some());

        // 7. Metadata-incomplete index is refused by preview_set, lookup, and export
        //    even when the referenced files exist.
        let mut partial_doc = index.to_json();
        partial_doc["complete"] = json!(false);
        partial_doc["cancelled"] = json!(true);
        fs::write(
            index_path(&out_dir, DEFAULT_INDEX_NAME),
            serde_json::to_vec_pretty(&partial_doc).unwrap(),
        )
        .unwrap();
        assert!(preview_set(&source, &out_dir, DEFAULT_INDEX_NAME).is_none());
        assert!(operation(&lookup_req).unwrap_err().contains("incomplete"));
        assert!(operation(&export_req).unwrap_err().contains("incomplete"));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn parse_options_rejects_zero_positive_fields_and_out_of_range_intervals() {
        let base = std::env::var_os("CARGO_TARGET_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|| {
                PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                    .join("bloat")
                    .join("tmp")
            })
            .join(format!("ppt-unit-bounds-{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        fs::create_dir_all(&base).unwrap();
        let source = base.join("source.mov");
        fs::write(&source, b"placeholder").unwrap();

        for field in ["thumbnail_width", "label_px", "sheet_rows", "sheet_columns"] {
            let mut req = json!({ "source": source.to_string_lossy() });
            req[field] = json!(0);
            let err = parse_options(&req).unwrap_err();
            assert!(
                err.contains("greater than zero"),
                "{field}=0 must be rejected rather than clamped, got: {err}"
            );
        }

        // Sub-millisecond interval that rounds to 0 ms is rejected cleanly.
        let err = parse_options(&json!({
            "source": source.to_string_lossy(),
            "interval_seconds": 0.0001,
        }))
        .unwrap_err();
        assert!(err.contains("at least 1 ms"), "{err}");

        // Interval exceeding u64::MAX milliseconds is rejected rather than clamped.
        let err = parse_options(&json!({
            "source": source.to_string_lossy(),
            "interval_seconds": 1.0e17,
        }))
        .unwrap_err();
        assert!(err.contains("exceeds the u64 millisecond range"), "{err}");

        // Large valid interval above the old 1.0e15 cutoff (e.g. 5.0e15 s = 5.0e18 ms < u64::MAX)
        // is preserved accurately rather than clamped to u64::MAX.
        let opts = parse_options(&json!({
            "source": source.to_string_lossy(),
            "interval_seconds": 5.0e15,
        }))
        .unwrap();
        assert_eq!(opts.interval_ms, 5_000_000_000_000_000_000u64);

        let _ = fs::remove_dir_all(&base);
    }
}
