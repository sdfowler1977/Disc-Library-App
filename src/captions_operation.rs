//! The captions engine's file, media and remote-control surface.
//!
//! [`crate::captions_engine`] holds the algorithms: SRT, WebVTT, ASS/SSA,
//! TTML, SCC and MCC parsing and writing, the timecode conform between frame
//! rates and the quantisation of a track onto a target frame grid, track
//! shifting, the CEA-608 and CEA-708 decoders, overlap detection and repair,
//! and line wrapping and cue layout. This module is the product edge around
//! them. It reads real caption files and real media that carries CEA caption
//! data, performs the work the captions operation asks for and writes a real
//! caption file back. Every setting of the `captions.` group is read here,
//! and an output that already exists, is a symlink, matches the source, or
//! walks above its own directory is refused.

use std::collections::BTreeMap;
use std::fs::{File, OpenOptions};
use std::io::{BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

use crate::captions_engine::{
    conform_track, decode_cea608, decode_cea708, escape_ass_text, find_overlaps, format_ass_time,
    layout_cues, parse_ass, parse_mcc, parse_scc, parse_srt, parse_ttml, parse_vtt,
    resolve_overlaps, shift_track, snap_track, sort_cues, strip_ass_markup, try_write_mcc,
    try_write_scc, write_srt, write_ttml, write_vtt, AssDocument, AssEvent, Cue, FrameRate,
    LayoutSettings, OverlapPolicy, R,
};
use crate::media_pipeline::{mp4, transport};

/// The actions the captions operation answers.
pub const ACTIONS: [&str; 7] = [
    "report",
    "convert",
    "conform",
    "shift",
    "fix_overlaps",
    "layout",
    "decode_cea",
];

/// ITU-T T.35 country code for United States (ATSC / SCTE / CEA-708).
const T35_COUNTRY_USA: u8 = 0xB5;

/// ITU-T T.35 provider code for ATSC (ATSC A/53 Part 4).
const T35_PROVIDER_ATSC: u16 = 0x0031;

/// ITU-T T.35 provider code for DirecTV / legacy ATSC caption payloads.
const T35_PROVIDER_DIRECTV: u16 = 0x002F;

/// ATSC A/53 Part 4 `ATSC1_data()` user identifier (`"GA94"`).
const ATSC_USER_ID_GA94: &[u8; 4] = b"GA94";

/// ATSC A/53 `user_data_type_code` for `cc_data()` (`0x03`).
const ATSC_USER_DATA_TYPE_CC: u8 = 0x03;

/// SEI payload type for `user_data_registered_itu_t_t35`.
const SEI_USER_DATA_REGISTERED_ITU_T_T35: u8 = 4;

/// H.264 NAL unit type for supplemental enhancement information.
const H264_NAL_SEI: u8 = 6;

/// HEVC NAL unit types for prefix and suffix SEI messages.
const HEVC_NAL_PREFIX_SEI: u8 = 39;
const HEVC_NAL_SUFFIX_SEI: u8 = 40;

/// MPEG-2 video `user_data_start_code` (`00 00 01 B2`).
const MPEG2_USER_DATA_START_CODE: u8 = 0xB2;

/// Bounded container header sniff window (64 KiB).
const SNIFF_BYTES: usize = 64 * 1024;

/// Default streaming read chunk size for MPEG-TS scanning (256 KiB).
const DEFAULT_TS_CHUNK_BYTES: usize = 256 * 1024;

/// Counter for unique atomic temp-file suffixes.
static TEMP_FILE_SEQ: AtomicU64 = AtomicU64::new(0);

/// The reference picture the layout pass measures against when the source
/// document states no resolution of its own.
const REFERENCE_FRAME: (u32, u32) = (1920, 1080);

/// The frame-rate standards an operator may name in the frame-rate settings.
const FRAME_RATE_STANDARDS: [FrameRate; 5] = [
    FrameRate::RATE_23976,
    FrameRate::RATE_24,
    FrameRate::RATE_25,
    FrameRate::RATE_2997,
    FrameRate::RATE_30,
];

/// One frame rate as the operator sees it: the label the settings carry, the
/// exact rational pair every conform computation runs on, and the duration of
/// a single frame at that rate.
fn frame_rate_detail(rate: &FrameRate) -> Value {
    json!({
        "label": rate.label(),
        "numerator": rate.numerator(),
        "denominator": rate.denominator(),
        "frames_per_second": rate.frames_per_second(),
        "seconds_per_frame": rate.seconds_per_frame(),
    })
}

/// Run the captions operation.
///
/// The `action` field picks the work and defaults to a report; every writing
/// action reads the source, performs its work and writes a real caption file
/// to `output`.
pub fn operation(input: &Value) -> R<Value> {
    let action = match input.get("action").and_then(Value::as_str) {
        Some(action) if ACTIONS.contains(&action) => action,
        Some(action) => return Err(format!("Unknown captions action {action:?}")),
        None => "report",
    };
    match action {
        "report" => report(input),
        "convert" => convert(input),
        "conform" => conform(input),
        "shift" => shift(input),
        "fix_overlaps" => fix_overlaps(input),
        "layout" => layout(input),
        _ => decode_cea(input),
    }
}

// ---------------------------------------------------------------------------
// Caption documents
// ---------------------------------------------------------------------------

/// A caption document read from disk, kept in the format it arrived in so a
/// conversion never loses the source's own structure.
enum Document {
    Srt(Vec<Cue>),
    Vtt(Vec<Cue>),
    Ass(AssDocument),
    Ttml(Vec<Cue>),
    Scc(Vec<Cue>),
    Mcc(Vec<Cue>),
}

impl Document {
    /// The cues of the document, in display order.
    fn cues(&self) -> Vec<Cue> {
        match self {
            Document::Srt(cues)
            | Document::Vtt(cues)
            | Document::Ttml(cues)
            | Document::Scc(cues)
            | Document::Mcc(cues) => cues.clone(),
            Document::Ass(document) => document.to_cues(),
        }
    }

    /// The format the document was read as.
    fn format(&self) -> &'static str {
        match self {
            Document::Srt(_) => "srt",
            Document::Vtt(_) => "vtt",
            Document::Ass(_) => "ass",
            Document::Ttml(_) => "ttml",
            Document::Scc(_) => "scc",
            Document::Mcc(_) => "mcc",
        }
    }

    /// The document with its cues replaced.
    ///
    /// An ASS document keeps its header sections, style records, format lines
    /// and every non-dialogue record; only the timed dialogue records are
    /// rewritten.
    fn with_cues(&self, cues: &[Cue]) -> Document {
        match self {
            Document::Srt(_) => Document::Srt(cues.to_vec()),
            Document::Vtt(_) => Document::Vtt(cues.to_vec()),
            Document::Ass(document) => Document::Ass(ass_with_cues(document, cues)),
            Document::Ttml(_) => Document::Ttml(cues.to_vec()),
            Document::Scc(_) => Document::Scc(cues.to_vec()),
            Document::Mcc(_) => Document::Mcc(cues.to_vec()),
        }
    }

    /// The document rendered in its own format.
    ///
    /// The broadcast formats reject a cue their character grid or timing
    /// cannot carry, so the render is fallible and the refusal reaches the
    /// operator instead of a panic.
    fn render(&self) -> R<String> {
        match self {
            Document::Srt(cues) => Ok(write_srt(cues)),
            Document::Vtt(cues) => Ok(write_vtt(cues)),
            Document::Ass(document) => Ok(document.write()),
            Document::Ttml(cues) => Ok(write_ttml(cues)),
            Document::Scc(cues) => try_write_scc(cues),
            Document::Mcc(cues) => try_write_mcc(cues),
        }
    }

    /// The resolution the document states, when it states one.
    fn picture(&self) -> (u32, u32) {
        match self {
            Document::Ass(document) => {
                let width = document
                    .header_sections
                    .iter()
                    .find(|section| section.name.to_ascii_lowercase().contains("script info"))
                    .and_then(|section| section.get("PlayResX"))
                    .and_then(|value| value.parse::<f64>().ok())
                    .map(|value| (value.round() as u32).max(1));
                let height = document
                    .header_sections
                    .iter()
                    .find(|section| section.name.to_ascii_lowercase().contains("script info"))
                    .and_then(|section| section.get("PlayResY"))
                    .and_then(|value| value.parse::<f64>().ok())
                    .map(|value| (value.round() as u32).max(1));
                match (width, height) {
                    (Some(width), Some(height)) => (width, height),
                    _ => REFERENCE_FRAME,
                }
            }
            _ => REFERENCE_FRAME,
        }
    }
}

/// Replace an ASS document's timed dialogue records with `cues`, keeping every
/// other record of the document exactly as it was parsed.
///
/// Line breaks inside cue text are escaped as `\N` so every `Dialogue:` record
/// stays a single valid ASS line.
fn ass_with_cues(document: &AssDocument, cues: &[Cue]) -> AssDocument {
    let format = document.event_format.clone();
    let mut out = AssDocument {
        header_sections: document.header_sections.clone(),
        style_format: document.style_format.clone(),
        styles: document.styles.clone(),
        event_format: format.clone(),
        events: Vec::with_capacity(document.events.len()),
    };
    let start = format
        .iter()
        .position(|name| name.eq_ignore_ascii_case("Start"));
    let end = format.iter().position(|name| name.eq_ignore_ascii_case("End"));
    let text = format.iter().position(|name| name.eq_ignore_ascii_case("Text"));
    let (Some(start), Some(end), Some(text)) = (start, end, text) else {
        out.events = document.events.clone();
        return out;
    };
    let mut next = 0usize;
    for event in &document.events {
        if !event.is_dialogue() || event.to_cue().is_none() {
            out.events.push(event.clone());
            continue;
        }
        let Some(cue) = cues.get(next) else { continue };
        next += 1;
        let mut fields = event.fields.clone();
        if let Some(slot) = fields.get_mut(start) {
            *slot = format_ass_time(cue.start_ms);
        }
        if let Some(slot) = fields.get_mut(end) {
            *slot = format_ass_time(cue.end_ms);
        }
        if let Some(slot) = fields.get_mut(text) {
            *slot = escape_ass_text(&cue.text);
        }
        out.events.push(AssEvent {
            kind: event.kind.clone(),
            format: format.clone(),
            fields,
        });
    }
    while next < cues.len() {
        let cue = &cues[next];
        next += 1;
        let mut fields = vec![String::new(); format.len()];
        fields[start] = format_ass_time(cue.start_ms);
        fields[end] = format_ass_time(cue.end_ms);
        fields[text] = escape_ass_text(&cue.text);
        out.events.push(AssEvent {
            kind: "Dialogue".to_owned(),
            format: format.clone(),
            fields,
        });
    }
    out
}

/// Read a caption file, choosing the parser from its extension and falling
/// back to the content when the extension names no format.
fn read_document(path: &Path) -> R<Document> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let named = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase());
    let format = match named.as_deref() {
        Some("srt") => "srt",
        Some("vtt") => "vtt",
        Some("ass") | Some("ssa") => "ass",
        Some("ttml") => "ttml",
        Some("scc") => "scc",
        Some("mcc") => "mcc",
        _ => sniff_format(&text),
    };
    Ok(match format {
        "vtt" => Document::Vtt(parse_vtt(&text)?),
        "ass" => Document::Ass(parse_ass(&text)?),
        "ttml" => Document::Ttml(parse_ttml(&text)?),
        "scc" => Document::Scc(parse_scc(&text)?),
        "mcc" => Document::Mcc(parse_mcc(&text)?),
        _ => Document::Srt(parse_srt(&text)?),
    })
}

/// Name the format of caption text whose extension says nothing.
fn sniff_format(text: &str) -> &'static str {
    let head: String = text.chars().take(512).collect();
    let trimmed = head.trim_start();
    if trimmed.starts_with("<?xml") || trimmed.starts_with("<tt") {
        "ttml"
    } else if trimmed.starts_with("Scenarist_SCC") {
        "scc"
    } else if trimmed.starts_with("File Format=MacCaption_MCC") {
        "mcc"
    } else if head.contains("[Script Info]") || head.contains("[Events]") {
        "ass"
    } else if trimmed.starts_with("WEBVTT") {
        "vtt"
    } else {
        "srt"
    }
}

/// Write a caption document atomically (never following symlinks) and prove
/// the bytes that landed parse back.
fn write_document(path: &Path, document: &Document) -> R<u64> {
    let text = document.render()?;
    if let Ok(meta) = std::fs::symlink_metadata(path) {
        if meta.file_type().is_symlink() {
            return Err(format!(
                "the output {} is a symlink and cannot be overwritten",
                path.display()
            ));
        }
    }
    let parent = match path.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir,
        _ => Path::new("."),
    };
    let stem = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("captions");
    let pid = std::process::id();
    let mut temp_path = None;
    let mut temp_file = None;
    for _ in 0..32 {
        let seq = TEMP_FILE_SEQ.fetch_add(1, Ordering::Relaxed);
        let candidate = parent.join(format!(".{stem}.tmp.{pid}.{seq}"));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(file) => {
                temp_path = Some(candidate);
                temp_file = Some(file);
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("cannot write {}: {e}", path.display())),
        }
    }
    let (temp_path, mut file) = match (temp_path, temp_file) {
        (Some(p), Some(f)) => (p, f),
        _ => {
            return Err(format!(
                "cannot create temporary file for {}",
                path.display()
            ))
        }
    };
    let write_res = (|| -> std::io::Result<()> {
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        Ok(())
    })();
    drop(file);
    if let Err(e) = write_res {
        let _ = std::fs::remove_file(&temp_path);
        return Err(format!("cannot write {}: {e}", path.display()));
    }
    if let Err(e) = std::fs::rename(&temp_path, path) {
        let _ = std::fs::remove_file(&temp_path);
        return Err(format!("cannot write {}: {e}", path.display()));
    }
    let bytes = std::fs::read(path)
        .map_err(|e| format!("cannot read back {}: {e}", path.display()))?;
    let text = String::from_utf8(bytes)
        .map_err(|_| format!("{} is not valid UTF-8", path.display()))?;
    let cues = match document.format() {
        "vtt" => parse_vtt(&text)?,
        "ass" => parse_ass(&text)?.to_cues(),
        "ttml" => parse_ttml(&text)?,
        "scc" => parse_scc(&text)?,
        "mcc" => parse_mcc(&text)?,
        _ => parse_srt(&text)?,
    };
    Ok(cues.len() as u64)
}

/// The output format the operation writes.
///
/// The `format` field carries the `captions.format` setting. An output named
/// for a different caption format is refused rather than filled with another
/// format's bytes.
fn output_format(input: &Value, output: &Path) -> R<&'static str> {
    let wanted = input
        .get("format")
        .and_then(Value::as_str)
        .unwrap_or("srt")
        .trim()
        .to_ascii_lowercase();
    if !matches!(wanted.as_str(), "srt" | "vtt" | "ass" | "ttml" | "scc" | "mcc") {
        return Err(format!("Unknown caption format {wanted:?}"));
    }
    let extension = output
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase())
        .unwrap_or_default();
    let named = match extension.as_str() {
        "srt" => "srt",
        "vtt" => "vtt",
        "ass" | "ssa" => "ass",
        "ttml" | "xml" => "ttml",
        "scc" => "scc",
        "mcc" => "mcc",
        _ => "",
    };
    if !named.is_empty() && named != wanted {
        return Err(format!(
            "the output is named .{extension} but the caption format is {wanted}"
        ));
    }
    Ok(match wanted.as_str() {
        "vtt" => "vtt",
        "ass" => "ass",
        "ttml" => "ttml",
        "scc" => "scc",
        "mcc" => "mcc",
        _ => "srt",
    })
}

/// Whether the request carries an explicit overwrite.
///
/// Only a JSON `true` counts: a missing, null or non-boolean field leaves the
/// output protected.
fn overwrite_flag(input: &Value) -> bool {
    input.get("overwrite").and_then(Value::as_bool).unwrap_or(false)
}

/// Compare two filesystem paths semantically (resolving symlinks, `.`,
/// relative prefixes, parent directories, and Unix `(dev, ino)` identity).
fn same_path(left: &Path, right: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if let (Ok(a), Ok(b)) = (std::fs::metadata(left), std::fs::metadata(right)) {
            if a.dev() == b.dev() && a.ino() == b.ino() {
                return true;
            }
        }
    }
    fn resolve(path: &Path) -> PathBuf {
        if let Ok(canon) = std::fs::canonicalize(path) {
            return canon;
        }
        let abs = if path.is_absolute() {
            path.to_path_buf()
        } else {
            std::env::current_dir()
                .map(|cwd| cwd.join(path))
                .unwrap_or_else(|_| path.to_path_buf())
        };
        if let (Some(parent), Some(name)) = (abs.parent(), abs.file_name()) {
            if let Ok(canon_parent) = std::fs::canonicalize(parent) {
                return canon_parent.join(name);
            }
        }
        let mut normalized = PathBuf::new();
        for comp in abs.components() {
            match comp {
                Component::CurDir => {}
                Component::ParentDir => {
                    normalized.pop();
                }
                other => normalized.push(other.as_os_str()),
            }
        }
        normalized
    }
    resolve(left) == resolve(right)
}

/// Refuse an output the operator did not clearly choose.
///
/// A path that walks above its own directory with `..` is refused, an output
/// that resolves to the source itself is refused, any symlink output (live or
/// dangling) is refused even when `overwrite` is true so arbitrary symlink
/// targets are never clobbered, a directory output is refused, and an existing
/// regular file is refused unless the request carries an explicit overwrite.
fn check_output(output: &Path, source: &Path, overwrite: bool) -> R<()> {
    if output
        .components()
        .any(|component| component == Component::ParentDir)
    {
        return Err(format!(
            "the output {} walks above its own directory with ..",
            output.display()
        ));
    }
    if same_path(output, source) {
        return Err(format!(
            "the output {} is the source itself",
            output.display()
        ));
    }
    match std::fs::symlink_metadata(output) {
        Ok(meta) if meta.file_type().is_symlink() => Err(format!(
            "the output {} is a symlink and cannot be overwritten",
            output.display()
        )),
        Ok(meta) if meta.is_dir() => Err(format!(
            "the output {} is a directory",
            output.display()
        )),
        Ok(_) if !overwrite => Err(format!(
            "the output {} already exists; pass overwrite to replace it",
            output.display()
        )),
        Ok(_) | Err(_) => Ok(()),
    }
}

/// The document the operation writes for `cues` in `format`.
///
/// A conversion into the format the source already arrived in keeps the
/// source document itself, so a same-format rewrite never rebuilds an ASS
/// header the source carried. When converting out of ASS into a non-ASS
/// format, ASS override tags are stripped and `\N`/`\n` escapes become real
/// line breaks.
fn target(document: &Document, format: &str, cues: &[Cue]) -> Document {
    if format == document.format() {
        return document.with_cues(cues);
    }
    let converted: Vec<Cue> = if matches!(document, Document::Ass(_)) && format != "ass" {
        cues.iter()
            .map(|cue| Cue {
                text: strip_ass_markup(&cue.text),
                ..cue.clone()
            })
            .collect()
    } else {
        cues.to_vec()
    };
    match format {
        "vtt" => Document::Vtt(converted),
        "ass" => match document {
            Document::Ass(source) => Document::Ass(ass_with_cues(source, cues)),
            _ => Document::Ass(AssDocument::from_cues(&converted, "Default")),
        },
        "ttml" => Document::Ttml(converted),
        "scc" => Document::Scc(converted),
        "mcc" => Document::Mcc(converted),
        _ => Document::Srt(converted),
    }
}

// ---------------------------------------------------------------------------
// Settings
// ---------------------------------------------------------------------------

/// The path a request names, from any of `names`.
fn path_field(input: &Value, names: &[&str]) -> R<PathBuf> {
    for name in names {
        if let Some(text) = input.get(*name).and_then(Value::as_str) {
            if !text.trim().is_empty() {
                return Ok(PathBuf::from(text.trim()));
            }
        }
    }
    Err(format!("Missing {} field", names.join(" or ")))
}

/// A frame rate from the settings, defaulting to `fallback`.
fn frame_rate(input: &Value, key: &str, fallback: &str) -> R<FrameRate> {
    let label = input
        .get(key)
        .and_then(Value::as_str)
        .unwrap_or(fallback)
        .trim();
    FrameRate::from_label(label)
        .ok_or_else(|| format!("{key} is not a frame rate: {label:?}"))
}

/// The timing offset in milliseconds from the settings.
fn offset_ms(input: &Value) -> i64 {
    input
        .get("timing_offset_ms")
        .and_then(Value::as_i64)
        .unwrap_or(0)
}

/// The overlap policy from the settings.
///
/// The engine resolves a conflict, so `None` is the reporting policy: the
/// operator asked to be told about the overlaps and nothing more.
fn overlap_policy(input: &Value) -> Option<OverlapPolicy> {
    match input
        .get("overlap_policy")
        .and_then(Value::as_str)
        .unwrap_or("report")
        .trim()
    {
        "trim" => Some(OverlapPolicy::Trim),
        "merge" => Some(OverlapPolicy::Merge),
        "drop" => Some(OverlapPolicy::Drop),
        _ => None,
    }
}

/// The CEA-608 channel or CEA-708 service the settings select.
enum CeaSelection {
    /// A CEA-608 channel, one to four (CC1/CC2 on Field 1, CC3/CC4 on Field 2).
    Channel(u8),
    /// Every CEA-708 service the media carries.
    Services,
}

fn cea_selection(input: &Value) -> R<CeaSelection> {
    match input
        .get("cea_channel")
        .and_then(Value::as_str)
        .unwrap_or("cc1")
        .trim()
    {
        "cc1" => Ok(CeaSelection::Channel(1)),
        "cc2" => Ok(CeaSelection::Channel(2)),
        "cc3" => Ok(CeaSelection::Channel(3)),
        "cc4" => Ok(CeaSelection::Channel(4)),
        "708" => Ok(CeaSelection::Services),
        other => Err(format!("Unknown CEA channel or service {other:?}")),
    }
}

/// A positive whole number from the settings, at least `minimum`.
fn positive(input: &Value, key: &str, fallback: i64, minimum: i64) -> usize {
    let value = input
        .get(key)
        .and_then(Value::as_i64)
        .unwrap_or(fallback)
        .max(minimum);
    value as usize
}

// ---------------------------------------------------------------------------
// Layout
// ---------------------------------------------------------------------------

/// The layout settings the layout pass measures against.
///
/// The margins are five per cent of each side of the picture. The glyph width
/// is then chosen so the safe area holds exactly the operator's column count,
/// which is what makes `captions.max_chars_per_line` load-bearing rather than
/// advisory.
fn layout_settings(picture: (u32, u32), columns: usize) -> R<LayoutSettings> {
    let margin_x = picture.0 / 20;
    let margin_y = picture.1 / 20;
    let safe_width = picture.0.saturating_sub(margin_x * 2).max(1);
    let font_size = 48;
    let line_spacing = 1.2f32;
    let mut glyph = (safe_width as f64 / (columns.max(1) as f64 * font_size as f64)) as f32;
    let mut settings = LayoutSettings::new(
        picture.0,
        picture.1,
        margin_x,
        margin_y,
        font_size,
        glyph,
        line_spacing,
        0.0,
    )?;
    while settings.max_chars_per_line() < columns {
        glyph = f32::from_bits(glyph.to_bits().wrapping_sub(1));
        settings = LayoutSettings::new(
            picture.0,
            picture.1,
            margin_x,
            margin_y,
            font_size,
            glyph,
            line_spacing,
            0.0,
        )?;
    }
    while settings.max_chars_per_line() > columns {
        glyph = f32::from_bits(glyph.to_bits().wrapping_add(1));
        settings = LayoutSettings::new(
            picture.0,
            picture.1,
            margin_x,
            margin_y,
            font_size,
            glyph,
            line_spacing,
            0.0,
        )?;
    }
    Ok(settings)
}

/// Partition `cue`'s time interval proportionally across split text chunks so
/// split cues are monotonic, contiguous, and strictly non-overlapping.
fn split_cue_timing(cue: &Cue, chunks: &[String]) -> Vec<Cue> {
    let n = chunks.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        let mut only = cue.clone();
        only.text = chunks[0].clone();
        return vec![only];
    }
    let weights: Vec<u128> = chunks
        .iter()
        .map(|text| text.chars().filter(|c| !c.is_whitespace()).count().max(1) as u128)
        .collect();
    let total_weight: u128 = weights.iter().sum();
    let total_ms = cue.end_ms.saturating_sub(cue.start_ms);
    let mut boundaries = Vec::with_capacity(n + 1);
    boundaries.push(cue.start_ms);
    let mut cumulative = 0u128;
    for (idx, weight) in weights.iter().enumerate().take(n - 1) {
        cumulative += *weight;
        let offset = (u128::from(total_ms) * cumulative + total_weight / 2) / total_weight;
        let raw = cue.start_ms.saturating_add(offset as u64);
        let prev = *boundaries.last().unwrap_or(&cue.start_ms);
        let remaining = (n - 1 - idx) as u64;
        let clamped = if total_ms >= n as u64 {
            let min_t = prev.saturating_add(1);
            let max_t = cue.end_ms.saturating_sub(remaining);
            raw.clamp(min_t, max_t.max(min_t))
        } else {
            raw.clamp(prev, cue.end_ms)
        };
        boundaries.push(clamped);
    }
    boundaries.push(cue.end_ms);
    chunks
        .iter()
        .enumerate()
        .map(|(i, text)| {
            let mut part = cue.clone();
            part.start_ms = boundaries[i];
            part.end_ms = boundaries[i + 1];
            part.text = text.clone();
            part
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------

fn report(input: &Value) -> R<Value> {
    let source = path_field(input, &["source"])?;
    let document = read_document(&source)?;
    let cues = document.cues();
    let columns = positive(input, "max_chars_per_line", 42, 1);
    let max_lines = positive(input, "max_lines", 2, 1);
    let settings = layout_settings(document.picture(), columns)?;
    let layouts = layout_cues(&cues, &settings);
    let overlaps = find_overlaps(&cues);
    let characters: usize = cues
        .iter()
        .map(|cue| cue.text.chars().filter(|c| !c.is_whitespace()).count())
        .sum();
    Ok(json!({
        "action": "report",
        "format": document.format(),
        "source": source.display().to_string(),
        "cues": cues.len(),
        "first_start_ms": cues.first().map(|cue| cue.start_ms),
        "last_end_ms": cues.last().map(|cue| cue.end_ms),
        "characters": characters,
        "overlaps": overlaps.iter().map(|overlap| json!({
            "earlier": overlap.earlier,
            "later": overlap.later,
        })).collect::<Vec<_>>(),
        "frame_rates": {
            "source": frame_rate_detail(&frame_rate(input, "source_frame_rate", "29.97")?),
            "target": frame_rate_detail(&frame_rate(input, "target_frame_rate", "25")?),
            "standards": FRAME_RATE_STANDARDS
                .iter()
                .map(frame_rate_detail)
                .collect::<Vec<_>>(),
        },
        "layout": {
            "columns": settings.max_chars_per_line(),
            "max_lines": max_lines,
            "line_height_px": settings.line_height_px(),
            "widest_line_px": layouts.iter().map(|layout| layout.block_width_px).fold(0.0f32, f32::max),
            "over_max_lines": layouts.iter().filter(|layout| layout.lines.len() > max_lines).count(),
            "outside_safe_area": layouts.iter().filter(|layout| !layout.fits_safe_area).count(),
        },
    }))
}

/// Run one writing action and report what landed.
fn finish(input: &Value, action: &str, document: &Document, cues: &[Cue], extra: Value) -> R<Value> {
    let output = path_field(input, &["output"])?;
    let source = path_field(input, &["source"])?;
    let format = output_format(input, &output)?;
    check_output(&output, &source, overwrite_flag(input))?;
    let mut ordered = cues.to_vec();
    sort_cues(&mut ordered);
    let written = write_document(&output, &target(document, format, &ordered))?;
    Ok(json!({
        "action": action,
        "format": format,
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "cues": written,
        "extra": extra,
    }))
}

fn convert(input: &Value) -> R<Value> {
    let source = path_field(input, &["source"])?;
    let document = read_document(&source)?;
    let cues = document.cues();
    finish(input, "convert", &document, &cues, json!({}))
}

fn conform(input: &Value) -> R<Value> {
    let source = path_field(input, &["source"])?;
    let document = read_document(&source)?;
    let from = frame_rate(input, "source_frame_rate", "29.97")?;
    let to = frame_rate(input, "target_frame_rate", "25")?;
    let conformed = conform_track(&document.cues(), from, to);
    let snapped = snap_track(&conformed, to);
    finish(
        input,
        "conform",
        &document,
        &snapped,
        json!({ "from": frame_rate_detail(&from), "to": frame_rate_detail(&to) }),
    )
}

fn shift(input: &Value) -> R<Value> {
    let source = path_field(input, &["source"])?;
    let document = read_document(&source)?;
    let offset = offset_ms(input);
    let shifted = shift_track(&document.cues(), offset);
    finish(
        input,
        "shift",
        &document,
        &shifted,
        json!({ "offset_ms": offset }),
    )
}

fn fix_overlaps(input: &Value) -> R<Value> {
    let source = path_field(input, &["source"])?;
    let document = read_document(&source)?;
    let cues = document.cues();
    let overlaps = find_overlaps(&cues);
    let policy = overlap_policy(input);
    let resolved = match policy {
        Some(policy) => resolve_overlaps(&cues, policy),
        None => cues.clone(),
    };
    let label = match policy {
        Some(OverlapPolicy::Trim) => "trim",
        Some(OverlapPolicy::Merge) => "merge",
        Some(OverlapPolicy::Drop) => "drop",
        None => "report",
    };
    finish(
        input,
        "fix_overlaps",
        &document,
        &resolved,
        json!({
            "policy": label,
            "overlaps": overlaps.iter().map(|overlap| json!({
                "earlier": overlap.earlier,
                "later": overlap.later,
            })).collect::<Vec<_>>(),
            "resolved_to": resolved.len(),
        }),
    )
}

fn layout(input: &Value) -> R<Value> {
    let source = path_field(input, &["source"])?;
    let document = read_document(&source)?;
    let cues = document.cues();
    let columns = positive(input, "max_chars_per_line", 42, 1);
    let max_lines = positive(input, "max_lines", 2, 1);
    let settings = layout_settings(document.picture(), columns)?;
    let layouts = layout_cues(&cues, &settings);
    let mut laid_out: Vec<Cue> = Vec::with_capacity(cues.len());
    let mut splits = 0usize;
    for (cue, placement) in cues.iter().zip(layouts.iter()) {
        if placement.lines.len() <= max_lines {
            let mut next = cue.clone();
            next.text = placement.lines.join("\n");
            laid_out.push(next);
            continue;
        }
        let chunks: Vec<String> = placement
            .lines
            .chunks(max_lines)
            .map(|chunk| chunk.join("\n"))
            .collect();
        splits += chunks.len().saturating_sub(1);
        laid_out.extend(split_cue_timing(cue, &chunks));
    }
    finish(
        input,
        "layout",
        &document,
        &laid_out,
        json!({
            "columns": settings.max_chars_per_line(),
            "max_lines": max_lines,
            "split_cues": splits,
        }),
    )
}

fn decode_cea(input: &Value) -> R<Value> {
    let source = path_field(input, &["source"])?;
    let selection = cea_selection(input)?;
    let stream = extract_cea_stream(&source)?;
    let (cues, decoded) = match selection {
        CeaSelection::Channel(channel) => {
            // CEA-608 Field 1 carries CC1/CC2 (channels 1/2);
            // Field 2 carries CC3/CC4 (channels 1/2 of Field 2).
            let (packets, decoder_channel) = if channel <= 2 {
                (&stream.cea608_field1, channel)
            } else {
                (&stream.cea608_field2, channel - 2)
            };
            let found = decode_cea608(packets, decoder_channel);
            let cues = found
                .iter()
                .map(|cue| {
                    let mut out = Cue::new(cue.start_ms, cue.end_ms, cue.rows.join("\n"));
                    out.identifier = Some(format!("CC{channel}"));
                    out
                })
                .collect::<Vec<_>>();
            (
                cues,
                json!({ "cea": "608", "channel": channel, "packets": packets.len() }),
            )
        }
        CeaSelection::Services => {
            let found = decode_cea708(&stream.cea708);
            let cues = found
                .iter()
                .map(|cue| {
                    let mut out = Cue::new(cue.start_ms, cue.end_ms, cue.text.clone());
                    out.identifier = Some(format!("SERVICE{}", cue.service));
                    out
                })
                .collect::<Vec<_>>();
            (
                cues,
                json!({ "cea": "708", "services": stream.cea708.len() }),
            )
        }
    };
    let output = path_field(input, &["output"])?;
    let format = output_format(input, &output)?;
    check_output(&output, &source, overwrite_flag(input))?;
    let written = write_document(&output, &target(&Document::Srt(Vec::new()), format, &cues))?;
    Ok(json!({
        "action": "decode_cea",
        "format": format,
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "cues": written,
        "extra": decoded,
    }))
}

// ---------------------------------------------------------------------------
// Standards-compliant streaming CEA-608 / CEA-708 extraction
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VideoCodec {
    H264,
    Hevc,
    Mpeg2,
}

/// Extracted caption triplets for one presentation timestamp (no video pixels
/// or compressed picture slices are retained in memory).
struct RawCaptionFrame {
    at_ms: u64,
    triplets: Vec<[u8; 3]>,
}

/// Reassembled CEA-608 (Field 1 & Field 2) and CEA-708 service packets.
struct CeaStream {
    cea608_field1: Vec<(Vec<u8>, u64)>,
    cea608_field2: Vec<(Vec<u8>, u64)>,
    cea708: Vec<(Vec<u8>, u64, u8)>,
}

/// Extract CEA-608/708 packets from an MPEG-TS or MP4 file using bounded
/// streaming reads compliant with the active memory budget policy.
fn extract_cea_stream(path: &Path) -> R<CeaStream> {
    let mut file =
        File::open(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let mut sniff = vec![0u8; SNIFF_BYTES];
    let mut sniff_len = 0usize;
    while sniff_len < sniff.len() {
        let n = file
            .read(&mut sniff[sniff_len..])
            .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        sniff_len += n;
    }
    sniff.truncate(sniff_len);

    let raw_frames = if let Some((pkt_size, pkt_prefix)) = transport::packet_layout(&sniff) {
        file.seek(SeekFrom::Start(0))
            .map_err(|e| format!("cannot rewind {}: {e}", path.display()))?;
        extract_ts_cea(file, path, pkt_size, pkt_prefix)?
    } else {
        drop(file);
        extract_mp4_cea(path)?
    };

    Ok(assemble_cea_stream(raw_frames))
}

/// Stream an MPEG-TS (188-byte) or M2TS (192-byte) file in bounded chunks,
/// parsing PAT/PMT, assembling video PES packets for H.264, HEVC, and MPEG-2,
/// and extracting ATSC A/53 GA94, DirecTV, and SCTE-20 caption triplets on the
/// fly without buffering the whole file in RAM.
fn extract_ts_cea(
    file: File,
    path: &Path,
    pkt_size: usize,
    pkt_prefix: usize,
) -> R<Vec<RawCaptionFrame>> {
    let policy = crate::memory_budget::shared_system_policy();
    let raw_chunk = crate::memory_budget::delivery_chunk_bytes(&policy, DEFAULT_TS_CHUNK_BYTES);
    let chunk_packets = (raw_chunk / pkt_size).max(64);
    let chunk_bytes = chunk_packets * pkt_size;
    let max_pes_bytes: usize = if policy.bounded() {
        let quarter = (policy.system_ceiling() / 4).min(usize::MAX as u64) as usize;
        quarter.clamp(16 * 1024 * 1024, 256 * 1024 * 1024)
    } else {
        usize::MAX
    };

    let mut reader = BufReader::with_capacity(chunk_bytes, file);
    let mut buf = vec![0u8; chunk_bytes];
    let mut carry = 0usize;

    let mut pmt_pid: Option<u16> = None;
    let mut tables: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut video_tracks: BTreeMap<u16, VideoCodec> = BTreeMap::new();
    let mut pending_pes: BTreeMap<u16, Vec<u8>> = BTreeMap::new();
    let mut last_pts_ms: BTreeMap<u16, u64> = BTreeMap::new();
    let mut frames: Vec<RawCaptionFrame> = Vec::new();

    loop {
        let mut filled = carry;
        while filled < buf.len() {
            let n = reader
                .read(&mut buf[filled..])
                .map_err(|e| format!("cannot read {}: {e}", path.display()))?;
            if n == 0 {
                break;
            }
            filled += n;
        }
        if filled < pkt_size {
            break;
        }
        let usable = (filled / pkt_size) * pkt_size;
        for packet in buf[..usable].chunks_exact(pkt_size) {
            let p = &packet[pkt_prefix..pkt_prefix + 188];
            if p[0] != 0x47 || (p[1] & 0x80) != 0 {
                continue;
            }
            let pid = (u16::from(p[1] & 0x1F) << 8) | u16::from(p[2]);
            let start = (p[1] & 0x40) != 0;
            let control = (p[3] >> 4) & 3;
            if (control & 1) == 0 {
                continue;
            }
            let offset = if (control & 2) != 0 {
                5 + usize::from(p[4])
            } else {
                4
            };
            let Some(payload) = p.get(offset..) else {
                continue;
            };
            if payload.is_empty() {
                continue;
            }

            if pid == 0 {
                for table in ts_table_sections(pid, start, payload, &mut tables) {
                    if table[0] == 0 && table.len() >= 12 && (table[5] & 1) != 0 && pmt_pid.is_none()
                    {
                        for entry in table[8..table.len() - 4].chunks_exact(4) {
                            let program = u16::from_be_bytes([entry[0], entry[1]]);
                            if program != 0 {
                                pmt_pid = Some(
                                    (u16::from(entry[2] & 0x1F) << 8) | u16::from(entry[3]),
                                );
                                break;
                            }
                        }
                    }
                }
            } else if Some(pid) == pmt_pid {
                for table in ts_table_sections(pid, start, payload, &mut tables) {
                    if table[0] != 2 || table.len() < 16 || (table[5] & 1) == 0 {
                        continue;
                    }
                    let info_len =
                        (usize::from(table[10] & 0x0F) << 8) | usize::from(table[11]);
                    let mut pos = 12 + info_len;
                    while pos + 5 <= table.len() - 4 {
                        let kind = table[pos];
                        let stream_pid = (u16::from(table[pos + 1] & 0x1F) << 8)
                            | u16::from(table[pos + 2]);
                        let desc_len = (usize::from(table[pos + 3] & 0x0F) << 8)
                            | usize::from(table[pos + 4]);
                        let end = pos + 5 + desc_len;
                        if end > table.len() - 4 {
                            break;
                        }
                        let codec = match kind {
                            0x01 | 0x02 => Some(VideoCodec::Mpeg2),
                            0x1B => Some(VideoCodec::H264),
                            0x24 => Some(VideoCodec::Hevc),
                            _ => None,
                        };
                        if let Some(codec) = codec {
                            video_tracks.entry(stream_pid).or_insert(codec);
                        }
                        pos = end;
                    }
                }
            } else if let Some(&codec) = video_tracks.get(&pid) {
                if start {
                    if let Some(previous) = pending_pes.get_mut(&pid) {
                        if !previous.is_empty() {
                            flush_pes_captions(
                                pid,
                                codec,
                                previous,
                                &mut last_pts_ms,
                                &mut frames,
                            );
                            previous.clear();
                        }
                    }
                    pending_pes
                        .entry(pid)
                        .or_default()
                        .extend_from_slice(payload);
                } else if let Some(current) = pending_pes.get_mut(&pid) {
                    if !current.is_empty() {
                        if current.len().saturating_add(payload.len()) > max_pes_bytes {
                            return Err(format!(
                                "{} PES packet on PID {pid} exceeds active memory budget ({max_pes_bytes} bytes)",
                                path.display()
                            ));
                        }
                        current.extend_from_slice(payload);
                    }
                }
            }
        }
        carry = filled - usable;
        if carry > 0 {
            buf.copy_within(usable..filled, 0);
        }
        if filled < buf.len() {
            break;
        }
    }

    for (pid, mut previous) in pending_pes {
        if !previous.is_empty() {
            if let Some(&codec) = video_tracks.get(&pid) {
                flush_pes_captions(pid, codec, &previous, &mut last_pts_ms, &mut frames);
            }
            previous.clear();
        }
    }

    if video_tracks.is_empty() {
        return Err(format!("{} carries no picture track", path.display()));
    }
    Ok(frames)
}

fn flush_pes_captions(
    pid: u16,
    codec: VideoCodec,
    pes: &[u8],
    last_pts_ms: &mut BTreeMap<u16, u64>,
    out: &mut Vec<RawCaptionFrame>,
) {
    let pts = match pes_pts(pes) {
        Some(at_ms) => {
            last_pts_ms.insert(pid, at_ms);
            Some(at_ms)
        }
        None => last_pts_ms.get(&pid).copied(),
    };
    let Some(at_ms) = pts else {
        return;
    };
    let body = pes_body(pes);
    if body.is_empty() {
        return;
    }
    let triplets = match codec {
        VideoCodec::H264 => extract_annexb_sei_triplets(body, false),
        VideoCodec::Hevc => extract_annexb_sei_triplets(body, true),
        VideoCodec::Mpeg2 => extract_mpeg2_user_data_triplets(body),
    };
    if !triplets.is_empty() {
        out.push(RawCaptionFrame { at_ms, triplets });
    }
}

/// Extract PAT/PMT sections incrementally from transport stream packets.
fn ts_table_sections(
    pid: u16,
    start: bool,
    payload: &[u8],
    buffers: &mut BTreeMap<u16, Vec<u8>>,
) -> Vec<Vec<u8>> {
    fn drain_sections(buffer: &mut Vec<u8>, data: &[u8], out: &mut Vec<Vec<u8>>) {
        buffer.extend_from_slice(data);
        let mut pos = 0usize;
        while pos < buffer.len() {
            if buffer[pos] == 0xFF {
                pos = buffer.len();
                break;
            }
            let section = &buffer[pos..];
            if section.len() < 3 {
                break;
            }
            let length = (usize::from(section[1] & 0x0F) << 8) | usize::from(section[2]);
            if !(4..=1021).contains(&length) {
                pos = buffer.len();
                break;
            }
            let total = 3 + length;
            if section.len() < total {
                break;
            }
            out.push(section[..total].to_vec());
            pos += total;
        }
        buffer.drain(..pos);
    }

    let buffer = buffers.entry(pid).or_default();
    let mut out = Vec::new();
    if start {
        let Some(&pointer) = payload.first() else {
            return out;
        };
        let ptr = usize::from(pointer);
        if 1 + ptr > payload.len() {
            buffer.clear();
            return out;
        }
        if !buffer.is_empty() {
            drain_sections(buffer, &payload[1..1 + ptr], &mut out);
            buffer.clear();
        }
        drain_sections(buffer, &payload[1 + ptr..], &mut out);
    } else if !buffer.is_empty() {
        drain_sections(buffer, payload, &mut out);
    }
    out
}

/// Stream video samples from an MP4 file one sample at a time (reusing a
/// single sample buffer) and extract ATSC A/53 GA94 / DirecTV caption triplets
/// from H.264 or HEVC SEI NAL units, respecting `ctts` composition timestamps.
fn extract_mp4_cea(path: &Path) -> R<Vec<RawCaptionFrame>> {
    let policy = crate::memory_budget::shared_system_policy();
    let max_sample_bytes: usize = if policy.bounded() {
        let quarter = (policy.system_ceiling() / 4).min(usize::MAX as u64) as usize;
        quarter.clamp(16 * 1024 * 1024, 256 * 1024 * 1024)
    } else {
        usize::MAX
    };

    let mut file =
        File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let tracks = mp4::read_tracks(path)?;
    let mut saw_video = false;
    let mut sample_buf = Vec::new();
    let mut frames = Vec::new();

    for track in tracks.iter().filter(|track| track.is_video()) {
        saw_video = true;
        let is_hevc = track.codec.starts_with("hvc") || track.codec.starts_with("hev");
        let length_size = if is_hevc {
            track
                .avcc_record
                .get(21)
                .map(|byte| usize::from(byte & 0x03) + 1)
                .unwrap_or(4)
        } else {
            track
                .avcc_record
                .get(4)
                .map(|byte| usize::from(byte & 0x03) + 1)
                .unwrap_or(4)
        };
        let scale = u128::from(track.timescale.max(1));
        let mut ticks = track.media_start;
        for index in 0..track.sizes.len() {
            let sample_len = usize::try_from(track.sizes[index]).unwrap_or(usize::MAX);
            if sample_len > max_sample_bytes {
                return Err(format!(
                    "{} sample {index} ({sample_len} bytes) exceeds active memory budget",
                    path.display()
                ));
            }
            mp4::read_sample_into(&mut file, track, index, &mut sample_buf)?;
            let ctts = track.composition_offsets.get(index).copied().unwrap_or(0);
            let pts_ticks = (i128::from(ticks) + i128::from(ctts)).max(0) as u128;
            let at_ms = (pts_ticks * 1000 / scale).min(u128::from(u64::MAX)) as u64;
            let triplets =
                extract_length_prefixed_sei_triplets(&sample_buf, length_size, is_hevc);
            if !triplets.is_empty() {
                frames.push(RawCaptionFrame { at_ms, triplets });
            }
            ticks = ticks.saturating_add(u64::from(
                track
                    .sample_durations
                    .get(index)
                    .copied()
                    .unwrap_or(track.sample_delta),
            ));
        }
    }
    if !saw_video {
        return Err(format!("{} carries no picture track", path.display()));
    }
    Ok(frames)
}

/// Reorder picture caption triplets into presentation order, separate CEA-608
/// Field 1 (`cc_type == 0`) from Field 2 (`cc_type == 1`), and reassemble
/// multi-triplet / multi-picture CTA-708 DTVCC caption channel packets.
fn assemble_cea_stream(mut raw_frames: Vec<RawCaptionFrame>) -> CeaStream {
    raw_frames.sort_by_key(|frame| frame.at_ms);

    let mut cea608_field1: Vec<(Vec<u8>, u64)> = Vec::new();
    let mut cea608_field2: Vec<(Vec<u8>, u64)> = Vec::new();
    let mut cea708: Vec<(Vec<u8>, u64, u8)> = Vec::new();

    let mut dtv_buf: Vec<u8> = Vec::new();
    let mut dtv_expected: usize = 0;
    let mut dtv_pts_ms: u64 = 0;

    let flush_dtvcc = |buf: &mut Vec<u8>,
                       expected: &mut usize,
                       pts_ms: u64,
                       out: &mut Vec<(Vec<u8>, u64, u8)>| {
        if *expected == 0 || buf.len() < *expected {
            return;
        }
        buf.truncate(*expected);
        let mut pos = 0usize;
        while pos < buf.len() {
            let start = pos;
            let header = buf[pos];
            pos += 1;
            let mut service = (header >> 5) & 0x07;
            let block_len = usize::from(header & 0x1F);
            if service == 0 {
                // Null Service Block Header terminates active service blocks.
                break;
            }
            if service == 7 {
                let Some(&ext) = buf.get(pos) else {
                    break;
                };
                service = ext & 0x3F;
                pos += 1;
                if service < 7 {
                    break;
                }
            }
            let Some(end) = pos.checked_add(block_len).filter(|&end| end <= buf.len()) else {
                break;
            };
            if block_len > 0 {
                out.push((buf[start..end].to_vec(), pts_ms, service));
            }
            pos = end;
        }
        buf.clear();
        *expected = 0;
    };

    for frame in raw_frames {
        let mut f1 = Vec::new();
        let mut f2 = Vec::new();
        for [hdr, d1, d2] in frame.triplets {
            let valid = (hdr & 0x04) != 0;
            if !valid {
                continue;
            }
            match hdr & 0x03 {
                0 => {
                    f1.push(d1);
                    f1.push(d2);
                }
                1 => {
                    f2.push(d1);
                    f2.push(d2);
                }
                3 => {
                    // DTVCC_PACKET_START: d1 = (seq<<6) | packet_size_code, d2 = first payload byte.
                    let size_code = usize::from(d1 & 0x3F);
                    dtv_expected = if size_code == 0 { 127 } else { size_code * 2 - 1 };
                    dtv_buf.clear();
                    dtv_buf.push(d2);
                    dtv_pts_ms = frame.at_ms;
                    if dtv_buf.len() >= dtv_expected {
                        flush_dtvcc(&mut dtv_buf, &mut dtv_expected, dtv_pts_ms, &mut cea708);
                    }
                }
                2 => {
                    // DTVCC_PACKET_DATA: continuation bytes of the active DTVCC packet.
                    if dtv_expected > 0 && dtv_buf.len() < dtv_expected {
                        dtv_buf.push(d1);
                        if dtv_buf.len() < dtv_expected {
                            dtv_buf.push(d2);
                        }
                        if dtv_buf.len() >= dtv_expected {
                            flush_dtvcc(
                                &mut dtv_buf,
                                &mut dtv_expected,
                                dtv_pts_ms,
                                &mut cea708,
                            );
                        }
                    }
                }
                _ => {}
            }
        }
        if !f1.is_empty() {
            cea608_field1.push((f1, frame.at_ms));
        }
        if !f2.is_empty() {
            cea608_field2.push((f2, frame.at_ms));
        }
    }

    CeaStream {
        cea608_field1,
        cea608_field2,
        cea708,
    }
}

/// The body of an assembled PES packet, without its header.
fn pes_body(pes: &[u8]) -> &[u8] {
    if pes.len() < 9 || pes[..3] != [0, 0, 1] {
        return pes;
    }
    let length = usize::from(u16::from_be_bytes([pes[4], pes[5]]));
    let end = if length == 0 {
        pes.len()
    } else {
        (6 + length).min(pes.len())
    };
    let offset = 9 + usize::from(pes[8]);
    pes.get(offset..end).unwrap_or(&[])
}

/// The presentation time of an assembled PES packet in milliseconds.
///
/// Accepts both `PTS_DTS_flags == 0b10` (`0x80`, PTS only) and `0b11` (`0xC0`,
/// PTS followed by DTS) per ISO/IEC 13818-1 Table 2-21.
fn pes_pts(pes: &[u8]) -> Option<u64> {
    if pes.len() < 14 || pes[..3] != [0, 0, 1] {
        return None;
    }
    let pts_dts_flags = pes[7] & 0xC0;
    if pts_dts_flags != 0x80 && pts_dts_flags != 0xC0 {
        return None;
    }
    let min_header_len = if pts_dts_flags == 0xC0 { 10 } else { 5 };
    if pes[8] < min_header_len || pes.len() < 9 + usize::from(min_header_len) {
        return None;
    }
    let head = &pes[9..14];
    let ticks = ((u64::from(head[0]) >> 1) & 0x07) << 30
        | (u64::from(head[1]) << 22)
        | ((u64::from(head[2]) >> 1) & 0x7F) << 15
        | (u64::from(head[3]) << 7)
        | (u64::from(head[4]) >> 1);
    Some(ticks / 90)
}

/// Extract caption triplets from Annex B H.264 or HEVC SEI NAL units.
pub(crate) fn extract_annexb_sei_triplets(stream: &[u8], is_hevc: bool) -> Vec<[u8; 3]> {
    let mut out = Vec::new();
    for nal in annexb_nal_units(stream) {
        extract_sei_nal_triplets(nal, is_hevc, &mut out);
    }
    out
}

/// Extract caption triplets from length-prefixed (AVCC / HVCC) MP4 samples
/// without copying the whole picture into an Annex B buffer.
pub(crate) fn extract_length_prefixed_sei_triplets(
    sample: &[u8],
    length_size: usize,
    is_hevc: bool,
) -> Vec<[u8; 3]> {
    let mut out = Vec::new();
    let mut position = 0usize;
    while position + length_size <= sample.len() {
        let mut length = 0usize;
        for offset in 0..length_size {
            length = (length << 8) | usize::from(sample[position + offset]);
        }
        position += length_size;
        let end = position.saturating_add(length).min(sample.len());
        if length == 0 || end <= position {
            break;
        }
        extract_sei_nal_triplets(&sample[position..end], is_hevc, &mut out);
        position = end;
    }
    out
}

fn extract_sei_nal_triplets(nal: &[u8], is_hevc: bool, out: &mut Vec<[u8; 3]>) {
    let rbsp_offset = if is_hevc {
        if nal.len() < 2 {
            return;
        }
        let nal_type = (nal[0] >> 1) & 0x3F;
        if nal_type != HEVC_NAL_PREFIX_SEI && nal_type != HEVC_NAL_SUFFIX_SEI {
            return;
        }
        2
    } else {
        if nal.is_empty() || (nal[0] & 0x1F) != H264_NAL_SEI {
            return;
        }
        1
    };
    for (payload_type, payload) in sei_messages(&nal[rbsp_offset..]) {
        if payload_type == SEI_USER_DATA_REGISTERED_ITU_T_T35 {
            out.extend(t35_cc_triplets(&payload));
        }
    }
}

/// Extract caption triplets from MPEG-2 video `user_data_start_code` (`00 00 01 B2`).
///
/// Supports ATSC A/53 GA94 (`"GA94" 0x03 cc_data()`), wrapped ITU-T T.35
/// (`0xB5 0x00 0x31 "GA94" 0x03`), and ANSI/SCTE-20 (`0x03`).
fn extract_mpeg2_user_data_triplets(stream: &[u8]) -> Vec<[u8; 3]> {
    let mut out = Vec::new();
    let mut ud_start: Option<usize> = None;
    let mut index = 0usize;
    while index + 3 < stream.len() {
        if stream[index] == 0 && stream[index + 1] == 0 && stream[index + 2] == 1 {
            if let Some(start) = ud_start.take() {
                parse_mpeg2_user_data(&stream[start..index], &mut out);
            }
            let code = stream[index + 3];
            if code == MPEG2_USER_DATA_START_CODE {
                ud_start = Some(index + 4);
            }
            index += 4;
        } else {
            index += 1;
        }
    }
    if let Some(start) = ud_start {
        parse_mpeg2_user_data(&stream[start..], &mut out);
    }
    out
}

fn parse_mpeg2_user_data(payload: &[u8], out: &mut Vec<[u8; 3]>) {
    if payload.len() >= 5
        && &payload[..4] == ATSC_USER_ID_GA94
        && payload[4] == ATSC_USER_DATA_TYPE_CC
    {
        out.extend(parse_cc_data(&payload[5..]));
    } else if payload.first() == Some(&T35_COUNTRY_USA) {
        out.extend(t35_cc_triplets(payload));
    } else if payload.first() == Some(&ATSC_USER_DATA_TYPE_CC) {
        out.extend(parse_scte20_triplets(payload));
    }
}

/// The NAL units of an Annex B elementary stream.
fn annexb_nal_units(stream: &[u8]) -> Vec<&[u8]> {
    let mut out: Vec<&[u8]> = Vec::new();
    let mut start: Option<usize> = None;
    let mut index = 0usize;
    while index + 2 < stream.len() {
        if stream[index] != 0 || stream[index + 1] != 0 || stream[index + 2] != 1 {
            index += 1;
            continue;
        }
        let header = index + 3;
        if let Some(previous) = start {
            let mut end = index;
            while end > previous && stream[end - 1] == 0 {
                end -= 1;
            }
            if end > previous {
                out.push(&stream[previous..end]);
            }
        }
        start = Some(header);
        index = header;
    }
    if let Some(previous) = start {
        let mut end = stream.len();
        while end > previous && stream[end - 1] == 0 {
            end -= 1;
        }
        if end > previous {
            out.push(&stream[previous..end]);
        }
    }
    out
}

/// Parse SEI messages from an SEI NAL unit's RBSP bytes (after the 1-byte
/// H.264 or 2-byte HEVC NAL header).
fn sei_messages(ebsp_body: &[u8]) -> Vec<(u8, Vec<u8>)> {
    let mut out: Vec<(u8, Vec<u8>)> = Vec::new();
    if ebsp_body.is_empty() {
        return out;
    }
    let rbsp = de_emulate(ebsp_body);
    let mut position = 0usize;
    while position + 1 < rbsp.len() {
        let (payload_type, next) = match ff_byte(&rbsp, position) {
            Some(value) => value,
            None => break,
        };
        position = next;
        let (payload_size, next) = match ff_byte(&rbsp, position) {
            Some(value) => value,
            None => break,
        };
        position = next;
        let end = position.saturating_add(payload_size);
        if end > rbsp.len() {
            break;
        }
        if let Ok(payload_type) = u8::try_from(payload_type) {
            out.push((payload_type, rbsp[position..end].to_vec()));
        }
        position = end;
        if position >= rbsp.len() || rbsp[position] == 0x80 {
            break;
        }
    }
    out
}

/// Remove H.264/HEVC emulation prevention bytes (`00 00 03` -> `00 00`).
fn de_emulate(ebsp: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(ebsp.len());
    let mut index = 0usize;
    while index < ebsp.len() {
        if index + 2 < ebsp.len()
            && ebsp[index] == 0
            && ebsp[index + 1] == 0
            && ebsp[index + 2] == 3
        {
            out.push(0);
            out.push(0);
            index += 3;
        } else {
            out.push(ebsp[index]);
            index += 1;
        }
    }
    out
}

/// Read one `ff_byte` value: every `0xFF` byte adds 255 and the next byte ends
/// the value.
fn ff_byte(bytes: &[u8], mut position: usize) -> Option<(usize, usize)> {
    let mut value = 0usize;
    while position < bytes.len() && bytes[position] == 0xFF {
        value += 255;
        position += 1;
    }
    if position >= bytes.len() {
        return None;
    }
    value += usize::from(bytes[position]);
    Some((value, position + 1))
}

/// Parse ITU-T T.35 `user_data_registered_itu_t_t35` SEI payloads into
/// ATSC A/53 / CTA-708 `cc_data()` 3-byte triplets.
///
/// Per ITU-T T.35, `itu_t_t35_country_code = 0xB5` is 1 byte (an extension
/// byte follows ONLY when `country_code == 0xFF`), followed directly by the
/// 16-bit big-endian provider code:
/// - `0x0031` (ATSC A/53 Part 4): `"GA94"` + `0x03` + `cc_data()`
/// - `0x002F` (DirecTV / legacy ATSC): `0x03` + optional length byte + `cc_data()`
fn t35_cc_triplets(payload: &[u8]) -> Vec<[u8; 3]> {
    if payload.is_empty() {
        return Vec::new();
    }
    let country = payload[0];
    let mut pos = 1usize;
    if country == 0xFF {
        pos += 1;
    }
    if country != T35_COUNTRY_USA || payload.len() < pos + 2 {
        return Vec::new();
    }
    let provider = u16::from_be_bytes([payload[pos], payload[pos + 1]]);
    pos += 2;
    match provider {
        T35_PROVIDER_ATSC => {
            if payload.len() < pos + 5 {
                return Vec::new();
            }
            if &payload[pos..pos + 4] != ATSC_USER_ID_GA94 {
                return Vec::new();
            }
            if payload[pos + 4] != ATSC_USER_DATA_TYPE_CC {
                return Vec::new();
            }
            parse_cc_data(&payload[pos + 5..])
        }
        T35_PROVIDER_DIRECTV => {
            if payload.len() < pos + 2 || payload[pos] != ATSC_USER_DATA_TYPE_CC {
                return Vec::new();
            }
            let body = &payload[pos + 1..];
            if body.len() >= 3 && usize::from(body[0]) == body.len() - 1 {
                parse_cc_data(&body[1..])
            } else if body.len() >= 3 && (body[0] & 0x40) == 0 && (body[1] & 0x40) != 0 {
                parse_cc_data(&body[1..])
            } else {
                parse_cc_data(body)
            }
        }
        _ => Vec::new(),
    }
}

/// Parse an ATSC A/53 Part 4 `cc_data()` structure into 3-byte triplets.
fn parse_cc_data(data: &[u8]) -> Vec<[u8; 3]> {
    if data.len() < 2 {
        return Vec::new();
    }
    let flags = data[0];
    if (flags & 0x40) == 0 {
        // process_cc_data_flag == 0
        return Vec::new();
    }
    let cc_count = usize::from(flags & 0x1F);
    let body = &data[2..]; // skip flags + em_data
    let mut out = Vec::with_capacity(cc_count);
    for i in 0..cc_count {
        let off = i * 3;
        if off + 3 > body.len() {
            break;
        }
        out.push([body[off], body[off + 1], body[off + 2]]);
    }
    out
}

/// Parse an ANSI/SCTE-20 MPEG-2 `user_data` payload (`0x03`) into Field 1 and
/// Field 2 CEA-608 triplets.
fn parse_scte20_triplets(data: &[u8]) -> Vec<[u8; 3]> {
    if data.len() < 3 || data[0] != ATSC_USER_DATA_TYPE_CC || (data[1] & 0x01) == 0 {
        return Vec::new();
    }
    let read_bits = |bit_pos: usize, count: usize| -> Option<u32> {
        if bit_pos + count > data.len() * 8 {
            return None;
        }
        let mut val = 0u32;
        for k in 0..count {
            let idx = bit_pos + k;
            let bit = (data[idx / 8] >> (7 - (idx % 8))) & 1;
            val = (val << 1) | u32::from(bit);
        }
        Some(val)
    };
    let mut bit_pos = 16usize;
    let Some(cc_count) = read_bits(bit_pos, 5) else {
        return Vec::new();
    };
    bit_pos += 5;
    let mut out = Vec::with_capacity(cc_count as usize);
    for _ in 0..cc_count {
        let Some(_priority) = read_bits(bit_pos, 2) else {
            break;
        };
        let Some(field_number) = read_bits(bit_pos + 2, 2) else {
            break;
        };
        let Some(_line_offset) = read_bits(bit_pos + 4, 5) else {
            break;
        };
        let Some(raw1) = read_bits(bit_pos + 9, 8) else {
            break;
        };
        let Some(raw2) = read_bits(bit_pos + 17, 8) else {
            break;
        };
        let Some(_marker) = read_bits(bit_pos + 25, 1) else {
            break;
        };
        bit_pos += 26;
        let d1 = (raw1 as u8).reverse_bits();
        let d2 = (raw2 as u8).reverse_bits();
        match field_number {
            1 | 3 => out.push([0xFC, d1, d2]),
            2 => out.push([0xFD, d1, d2]),
            _ => {}
        }
    }
    out
}
