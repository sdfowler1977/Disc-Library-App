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
//! and an output that already exists, is a symlink or walks above its own
//! directory is refused unless the request carries an explicit overwrite.

use std::fs::File;
use std::path::{Component, Path, PathBuf};

use serde_json::{json, Value};

use crate::captions_engine::{
    conform_track, decode_cea608, decode_cea708, find_overlaps, format_ass_time, layout_cues,
    parse_ass, parse_mcc, parse_scc, parse_srt, parse_ttml, parse_vtt, resolve_overlaps,
    shift_track, snap_track, sort_cues, try_write_mcc, try_write_scc, write_srt, write_ttml,
    write_vtt, AssDocument, AssEvent, Cue, FrameRate, LayoutSettings, OverlapPolicy, R,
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

/// The ITU-T T.35 country code the ATSC and DVB caption services use.
const CAPTION_COUNTRY_CODE: u8 = 0xB5;

/// The ITU-T T.35 terminal provider code of the ATSC and DVB caption service.
const CAPTION_PROVIDER_CODE: u16 = 0x001A;

/// The SEI payload type of an ITU-T T.35 registered user data message.
const SEI_USER_DATA_REGISTERED_ITU_T_T35: u8 = 4;

/// The H.264 NAL unit type of a supplemental enhancement information message.
const NAL_SEI: u8 = 6;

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
/// A cue list longer than the document's timed dialogue gains the extra cues
/// as new dialogue records on the document's own format line; a shorter one
/// drops the trailing dialogue records and keeps the comments and the other
/// event kinds in place.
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
        // A document whose format line carries no timing keeps its own events.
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
            *slot = cue.text.clone();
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
        fields[text] = cue.text.clone();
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

/// Write a caption document and prove the bytes that landed parse back.
fn write_document(path: &Path, document: &Document) -> R<u64> {
    let text = document.render()?;
    std::fs::write(path, text.as_bytes())
        .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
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

/// Refuse an output the operator did not clearly choose.
///
/// A path that walks above its own directory with `..` is refused, an output
/// that is the source itself is refused, and an output that already exists -
/// a file, a directory or a symlink, live or dangling alike - is refused
/// unless the request carries an explicit overwrite. A dangling symlink counts
/// as existing because its target is a real place the write would land.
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
    if output == source {
        return Err(format!(
            "the output {} is the source itself",
            output.display()
        ));
    }
    match std::fs::symlink_metadata(output) {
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
/// header the source carried.
fn target(document: &Document, format: &str, cues: &[Cue]) -> Document {
    if format == document.format() {
        return document.with_cues(cues);
    }
    match format {
        "vtt" => Document::Vtt(cues.to_vec()),
        "ass" => match document {
            Document::Ass(source) => Document::Ass(ass_with_cues(source, cues)),
            _ => Document::Ass(AssDocument::from_cues(cues, "Default")),
        },
        "ttml" => Document::Ttml(cues.to_vec()),
        "scc" => Document::Scc(cues.to_vec()),
        "mcc" => Document::Mcc(cues.to_vec()),
        _ => Document::Srt(cues.to_vec()),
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
    /// A CEA-608 channel, one to four.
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
    // The column count the safe area holds falls as the glyph grows, so the
    // glyph is walked one step at a time until the count lands on the
    // operator's.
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

// ---------------------------------------------------------------------------
// Actions
// ---------------------------------------------------------------------------

fn report(input: &Value) -> R<Value> {
    let source = path_field(input, &["source", "source_path"])?;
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
    let source = path_field(input, &["source", "source_path"])?;
    let format = output_format(input, &output)?;
    check_output(&output, &source, overwrite_flag(input))?;
    // A caption reader plays cues in display order, so the track is put back
    // into it whatever order the action left the cues in. Cues that share a
    // start time keep the order the action gave them.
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
    let source = path_field(input, &["source", "source_path"])?;
    let document = read_document(&source)?;
    let cues = document.cues();
    finish(input, "convert", &document, &cues, json!({}))
}

fn conform(input: &Value) -> R<Value> {
    let source = path_field(input, &["source", "source_path"])?;
    let document = read_document(&source)?;
    let from = frame_rate(input, "source_frame_rate", "29.97")?;
    let to = frame_rate(input, "target_frame_rate", "25")?;
    let conformed = conform_track(&document.cues(), from, to);
    // A conform maps a cue onto the same frame index of the target timeline,
    // but a source timestamp that sat between frames conforms to a
    // millisecond value the target's clock never strikes. Every timestamp is
    // therefore validated onto the target frame grid before it is written.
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
    let source = path_field(input, &["source", "source_path"])?;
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
    let source = path_field(input, &["source", "source_path"])?;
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
    let source = path_field(input, &["source", "source_path"])?;
    let document = read_document(&source)?;
    let cues = document.cues();
    let columns = positive(input, "max_chars_per_line", 42, 1);
    let max_lines = positive(input, "max_lines", 2, 1);
    let settings = layout_settings(document.picture(), columns)?;
    let layouts = layout_cues(&cues, &settings);
    let mut laid_out: Vec<Cue> = Vec::with_capacity(cues.len());
    let mut splits = 0usize;
    for (cue, placement) in cues.iter().zip(layouts.iter()) {
        let mut next = cue.clone();
        if placement.lines.len() <= max_lines {
            next.text = placement.lines.join("\n");
            laid_out.push(next);
            continue;
        }
        for chunk in placement.lines.chunks(max_lines) {
            let mut part = next.clone();
            part.text = chunk.join("\n");
            laid_out.push(part);
        }
        splits += placement.lines.len().div_ceil(max_lines) - 1;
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
    let source = path_field(input, &["source", "source_path"])?;
    let selection = cea_selection(input)?;
    let segments = cea_segments(&source)?;
    let (cues, decoded) = match selection {
        CeaSelection::Channel(channel) => {
            let packets: Vec<(Vec<u8>, u64)> = segments
                .iter()
                .flat_map(|segment| {
                    segment
                        .cea608
                        .iter()
                        .map(|data| (data.clone(), segment.at_ms))
                        .collect::<Vec<_>>()
                })
                .collect();
            let found = decode_cea608(&packets, channel);
            let cues = found
                .iter()
                .map(|cue| {
                    // The channel the operator selected names the decoded
                    // track, so a conversion into SCC or MCC keeps the cue on
                    // the channel it was lifted from.
                    let mut cue = Cue::new(cue.start_ms, cue.end_ms, cue.rows.join("\n"));
                    cue.identifier = Some(format!("CC{channel}"));
                    cue
                })
                .collect::<Vec<_>>();
            (cues, json!({ "cea": "608", "channel": channel, "packets": packets.len() }))
        }
        CeaSelection::Services => {
            let packets: Vec<(Vec<u8>, u64, u8)> = segments
                .iter()
                .flat_map(|segment| {
                    segment
                        .cea708
                        .iter()
                        .map(|(data, service)| (data.clone(), segment.at_ms, *service))
                        .collect::<Vec<_>>()
                })
                .collect();
            let found = decode_cea708(&packets);
            let cues = found
                .iter()
                .map(|cue| Cue::new(cue.start_ms, cue.end_ms, cue.text.clone()))
                .collect::<Vec<_>>();
            (
                cues,
                json!({ "cea": "708", "services": packets.len() }),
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
// Media carrying CEA caption data
// ---------------------------------------------------------------------------

/// The CEA caption packets one picture of a media file carries.
struct CeaSegment {
    at_ms: u64,
    cea608: Vec<Vec<u8>>,
    cea708: Vec<(Vec<u8>, u8)>,
}

/// One picture of a media file: its presentation time and its Annex B bytes.
struct Picture {
    at_ms: u64,
    annexb: Vec<u8>,
}

/// Read the CEA caption packets a media file carries.
///
/// The media is read with the product's own demuxers: an MPEG transport stream
/// through [`transport::demux`] and an MP4 through [`mp4::read_tracks`]. The
/// caption bytes are the ITU-T T.35 user data of the picture's supplemental
/// enhancement information messages.
fn cea_segments(path: &Path) -> R<Vec<CeaSegment>> {
    let bytes =
        std::fs::read(path).map_err(|e| format!("cannot read {}: {e}", path.display()))?;
    let pictures = match transport::demux(&bytes) {
        Ok(tracks) => {
            let mut out = Vec::new();
            for track in tracks.iter().filter(|track| track.codec == transport::Codec::Video) {
                out.extend(picture_segments(&bytes, track.pid));
            }
            out
        }
        Err(_) => mp4_pictures(path)?,
    };
    if pictures.is_empty() {
        return Err(format!("{} carries no picture track", path.display()));
    }
    let mut out = Vec::new();
    for picture in pictures {
        let mut segment = CeaSegment {
            at_ms: picture.at_ms,
            cea608: Vec::new(),
            cea708: Vec::new(),
        };
        for nal in annexb_nal_units(&picture.annexb) {
            if nal.is_empty() || nal[0] & 0x1F != NAL_SEI {
                continue;
            }
            for (payload_type, payload) in sei_messages(&nal) {
                if payload_type != SEI_USER_DATA_REGISTERED_ITU_T_T35 {
                    continue;
                }
                let Some(user_data) = t35_caption_data(&payload) else {
                    continue;
                };
                for (service, data) in cc_capsules(user_data) {
                    match service {
                        0 => segment.cea608.push(data),
                        number => segment.cea708.push((data, number)),
                    }
                }
            }
        }
        if !segment.cea608.is_empty() || !segment.cea708.is_empty() {
            out.push(segment);
        }
    }
    Ok(out)
}

/// The pictures of an MP4 file, each with its presentation time.
fn mp4_pictures(path: &Path) -> R<Vec<Picture>> {
    let mut file = File::open(path)
        .map_err(|e| format!("cannot open {}: {e}", path.display()))?;
    let tracks = mp4::read_tracks(path)?;
    let mut out = Vec::new();
    for track in tracks.iter().filter(|track| track.is_video()) {
        let scale = u64::from(track.timescale.max(1));
        let mut ticks = track.media_start;
        for index in 0..track.sizes.len() {
            let sample = mp4::read_sample(&mut file, track, index)?;
            out.push(Picture {
                at_ms: ticks * 1000 / scale,
                annexb: avcc_to_annexb(&sample, &track.avcc_record),
            });
            ticks += u64::from(
                track
                    .sample_durations
                    .get(index)
                    .copied()
                    .unwrap_or(track.sample_delta),
            );
        }
    }
    Ok(out)
}

/// The pictures one transport stream's PID carries, each with the presentation
/// time its PES header states.
///
/// [`transport::demux`] concatenates the payload of every PES packet of a PID
/// and does not keep the timestamps, so the packets are re-assembled here to
/// time the caption data they carry.
fn picture_segments(bytes: &[u8], pid: u16) -> Vec<Picture> {
    let Some((size, prefix)) = transport::packet_layout(bytes) else {
        return Vec::new();
    };
    if bytes.len() % size != 0 {
        return Vec::new();
    }
    let mut out: Vec<Picture> = Vec::new();
    let mut pending: Vec<u8> = Vec::new();
    for packet in bytes.chunks_exact(size) {
        let p = &packet[prefix..prefix + 188];
        if p[0] != 0x47 {
            break;
        }
        if ((u16::from(p[1] & 0x1f) << 8) | u16::from(p[2])) != pid {
            continue;
        }
        let control = (p[3] >> 4) & 3;
        if control & 1 == 0 {
            continue;
        }
        let offset = if control & 2 != 0 {
            5 + usize::from(p[4])
        } else {
            4
        };
        let Some(payload) = p.get(offset..) else {
            continue;
        };
        if p[1] & 0x40 != 0 {
            if let Some(at_ms) = pes_pts(&pending) {
                out.push(Picture {
                    at_ms,
                    annexb: pes_body(&pending).to_vec(),
                });
                pending.clear();
            }
            pending.extend_from_slice(payload);
        } else {
            pending.extend_from_slice(payload);
        }
    }
    if let Some(at_ms) = pes_pts(&pending) {
        out.push(Picture {
            at_ms,
            annexb: pes_body(&pending).to_vec(),
        });
    }
    out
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
fn pes_pts(pes: &[u8]) -> Option<u64> {
    if pes.len() < 14 || pes[..3] != [0, 0, 1] {
        return None;
    }
    // The PTS flags sit in the first optional field byte; a set high bit means
    // a presentation timestamp follows the header data length.
    if pes[7] & 0xC0 != 0x80 {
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

/// The NAL units of an Annex B elementary stream.
///
/// A start code is the three byte `00 00 01` or the four byte `00 00 00 01`,
/// and the NAL unit of either begins after it. The zero bytes that belong to
/// the next start code are not part of the unit they precede.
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

/// The supplemental enhancement information messages of one SEI NAL unit.
///
/// The NAL header byte is skipped, the emulation prevention bytes are removed
/// and each message is read as its payload type, its payload size and its
/// payload.
fn sei_messages(nal: &[u8]) -> Vec<(u8, Vec<u8>)> {
    let mut out: Vec<(u8, Vec<u8>)> = Vec::new();
    if nal.is_empty() {
        return out;
    }
    let rbsp = de_emulate(&nal[1..]);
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
        let end = position + payload_size;
        if end > rbsp.len() {
            break;
        }
        let Ok(payload_type) = u8::try_from(payload_type) else {
            break;
        };
        out.push((payload_type, rbsp[position..end].to_vec()));
        position = end;
        // The RBSP trailing bits end the message list.
        if position >= rbsp.len() {
            break;
        }
        if rbsp[position] == 0x80 {
            break;
        }
    }
    out
}

/// Remove the emulation prevention bytes of an RBSP.
fn de_emulate(rbsp: &[u8]) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::with_capacity(rbsp.len());
    let mut index = 0usize;
    while index < rbsp.len() {
        if index + 2 < rbsp.len()
            && rbsp[index] == 0
            && rbsp[index + 1] == 0
            && rbsp[index + 2] == 3
        {
            out.push(0);
            out.push(0);
            index += 3;
        } else {
            out.push(rbsp[index]);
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

/// The user data of an ITU-T T.35 registered user data message, when the
/// message is the ATSC and DVB caption service.
///
/// The message opens with the country code 0xB5 and the extension byte that
/// follows it, then the sixteen bit provider code and the sixteen bit provider
/// oriented code that name the caption service, then a one byte user data
/// type. The caption packets follow.
fn t35_caption_data(payload: &[u8]) -> Option<&[u8]> {
    // The country code, its extension byte, the provider code, the provider
    // oriented code and the user data type.
    const HEADER: usize = 1 + 1 + 2 + 2 + 1;
    if payload.len() < HEADER || payload[0] != CAPTION_COUNTRY_CODE {
        return None;
    }
    if u16::from_be_bytes([payload[2], payload[3]]) != CAPTION_PROVIDER_CODE {
        return None;
    }
    payload.get(HEADER..)
}

/// The CC data capsules of a caption service's user data.
///
/// Each capsule carries one byte holding its length followed by that many CEA
/// caption bytes. A capsule whose first caption byte has its three high bits
/// set is a CEA-708 service packet whose low five bits name the service; every
/// other capsule carries CEA-608 data, whose bytes are control/character
/// pairs.
fn cc_capsules(user_data: &[u8]) -> Vec<(u8, Vec<u8>)> {
    let mut out: Vec<(u8, Vec<u8>)> = Vec::new();
    let mut position = 0usize;
    while position < user_data.len() {
        let length = usize::from(user_data[position]);
        position += 1;
        let end = position + length;
        if length == 0 || end > user_data.len() {
            break;
        }
        let capsule = &user_data[position..end];
        position = end;
        if capsule[0] & 0xE0 == 0xE0 {
            out.push((capsule[0] & 0x1F, capsule[1..].to_vec()));
        } else {
            out.push((0, capsule.to_vec()));
        }
    }
    out
}

/// One MP4 sample as an Annex B elementary stream.
fn avcc_to_annexb(sample: &[u8], avcc: &[u8]) -> Vec<u8> {
    let length_size = match avcc.get(4) {
        Some(byte) => usize::from(byte & 0x03) + 1,
        None => 4,
    };
    let mut out: Vec<u8> = Vec::with_capacity(sample.len() + sample.len() / 4);
    let mut position = 0usize;
    while position + length_size <= sample.len() {
        let mut length = 0usize;
        for offset in 0..length_size {
            length = (length << 8) | usize::from(sample[position + offset]);
        }
        position += length_size;
        let end = (position + length).min(sample.len());
        if length == 0 || end <= position {
            break;
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[position..end]);
        position = end;
    }
    out
}