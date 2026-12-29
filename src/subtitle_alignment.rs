//! Automatic alignment of text subtitle tracks and files to the speech the
//! product's own voice-activity detector finds in a media file's audio.
//!
//! The operation decodes the media's audio, detects speech onsets, and
//! matches them against the subtitle file's cue starts in order. It then fits
//! the timing relationship between the two: a constant offset, a framerate
//! drift scale, and — when the residuals step — multiple segments that model
//! inserted or deleted material. The fitted transform is previewed, adjustable
//! by a manual offset, and written either as a new subtitle file or as a new
//! media file carrying the aligned subtitles as a timed-text track. The
//! source is never modified.
//!
//! The text subtitle formats supported are the product's own: SubRip (SRT),
//! WebVTT, ASS/SSA, TTML, and the broadcast caption formats SCC and MCC.

use std::cmp::Ordering;
use std::path::{Path, PathBuf};

use serde_json::{json, Map, Value};

use crate::audio_io::{self, MediaProgram};
use crate::captions_engine::{
    self, escape_ass_text, format_ass_time, parse_ass, parse_mcc, parse_scc, parse_srt,
    parse_ttml, parse_vtt, try_write_mcc, try_write_scc, write_srt, write_ttml, write_vtt,
    AssDocument, AssEvent, Cue,
};
use crate::memory_budget::{BudgetPolicy, ResourceMode};
use crate::audio_mastering::Soundtrack;

type R<T> = Result<T, String>;

/// The action discriminator values the operation accepts.
pub const ACTIONS: &[&str] = &["analyze", "apply", "mux"];

/// Every field the operation reads.
pub const FIELDS: &[&str] = &[
    "action",
    "source",
    "sources",
    "subtitles",
    "output",
    "output_directory",
    "media_output",
    "name_template",
    "report",
    "offset_ms",
    "source_fps",
    "target_fps",
    "detect_drift",
    "detect_segments",
    "segment_gap_ms",
    "min_segment_cues",
    "max_offset_ms",
    "search_window_ms",
    "frame_ms",
    "speech_margin_db",
    "min_speech_ms",
    "min_gap_ms",
    "track",
    "format",
    "overwrite",
    "workers",
    "resource_mode",
];

/// The fields a saved operation default may carry. The request-specific
/// fields — the action, the paths and the replace switch — never persist.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "offset_ms",
    "source_fps",
    "target_fps",
    "detect_drift",
    "detect_segments",
    "segment_gap_ms",
    "min_segment_cues",
    "max_offset_ms",
    "search_window_ms",
    "frame_ms",
    "speech_margin_db",
    "min_speech_ms",
    "min_gap_ms",
    "format",
    "overwrite",
    "name_template",
    "workers",
    "resource_mode",
];

/// The number of cue previews one analysis document carries.
const PREVIEW_CUES: usize = 12;

/// The attack length of the voice-activity detector, in milliseconds. A run
/// of above-threshold frames this long starts a speech segment.
const ATTACK_MS: f64 = 40.0;

// ---------------------------------------------------------------------------
// Request field helpers
// ---------------------------------------------------------------------------

/// The field a request carries as text, when it carries one.
fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

/// The field a request carries as a path, when it carries one.
fn path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    Ok(text_of(input, key)?.map(PathBuf::from))
}

/// The field a request carries as a number, when it carries one.
fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{key} carries a number that is not finite")),
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The field a request carries as a whole number, when it carries one.
fn count_of(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_u64() {
                Ok(Some(value))
            } else if let Some(value) = number.as_i64() {
                if value < 0 {
                    Err(format!("{key} carries {value}, which is negative"))
                } else {
                    Ok(Some(value as u64))
                }
            } else if let Some(value) = number.as_f64() {
                if !value.is_finite() {
                    Err(format!("{key} carries a number that is not finite"))
                } else if value < 0.0 {
                    Err(format!("{key} carries {value}, which is negative"))
                } else if value.fract() != 0.0 {
                    Err(format!("{key} carries {value}, which is not a whole number"))
                } else {
                    Ok(Some(value as u64))
                }
            } else {
                Err(format!("{key} carries a number that is not finite"))
            }
        }
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The field a request carries as a flag, when it carries one.
fn flag_of(input: &Value, key: &str, fallback: bool) -> R<bool> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(value) => Err(format!("{key} carries {value}, which is not a flag")),
    }
}

/// Refuse any key the operation does not read, naming every offending key.
fn refuse_unknown_keys(input: &Value) -> R<()> {
    let Some(map) = input.as_object() else {
        return Err("the request is not a JSON object".to_string());
    };
    let mut unknown: Vec<&str> = Vec::new();
    for key in map.keys() {
        if !FIELDS.contains(&key.as_str()) {
            unknown.push(key.as_str());
        }
    }
    unknown.sort_unstable();
    unknown.dedup();
    if unknown.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "Unknown subtitle_alignment field(s) {}. It reads {}.",
            unknown.join(", "),
            FIELDS.join(", ")
        ))
    }
}

// ---------------------------------------------------------------------------
// The tuning configuration
// ---------------------------------------------------------------------------

/// The tuning fields of the operation, with their defaults and ranges.
#[derive(Clone, Debug)]
struct Config {
    /// A manual constant offset in milliseconds, added to every detected
    /// offset. Positive shifts the subtitles later.
    offset_ms: f64,
    /// The frame rate the subtitle file was authored for, when named.
    source_fps: Option<f64>,
    /// The media frame rate, when named. With `source_fps` this fixes the
    /// drift scale instead of fitting it.
    target_fps: Option<f64>,
    /// Fit the framerate drift scale from the data.
    detect_drift: bool,
    /// Fit multiple segments for inserted or deleted material.
    detect_segments: bool,
    /// The residual step, in milliseconds, a split needs.
    segment_gap_ms: f64,
    /// The matched pairs each side of a split needs.
    min_segment_cues: usize,
    /// The largest absolute offset the matcher accepts, in milliseconds.
    max_offset_ms: f64,
    /// The largest cue-to-speech distance the matcher accepts, in milliseconds.
    search_window_ms: f64,
    /// The voice-activity frame length, in milliseconds.
    frame_ms: usize,
    /// The decibels above the noise floor a frame needs to count as speech.
    speech_margin_db: f64,
    /// The shortest speech segment kept, in milliseconds.
    min_speech_ms: usize,
    /// The silence, in milliseconds, that ends a speech segment.
    min_gap_ms: usize,
    /// The output subtitle format override: srt, vtt, ass or ttml.
    format: Option<String>,
    /// The requested worker budget; zero means the policy decides.
    workers: usize,
    /// The per-request resource mode override.
    resource_mode: Option<ResourceMode>,
}

impl Default for Config {
    fn default() -> Config {
        Config {
            offset_ms: 0.0,
            source_fps: None,
            target_fps: None,
            detect_drift: true,
            detect_segments: true,
            segment_gap_ms: 750.0,
            min_segment_cues: 2,
            max_offset_ms: 600_000.0,
            search_window_ms: 30_000.0,
            frame_ms: 20,
            speech_margin_db: 12.0,
            min_speech_ms: 100,
            min_gap_ms: 250,
            format: None,
            workers: 0,
            resource_mode: None,
        }
    }
}

/// Read and validate the tuning fields of a request or a saved default.
fn config_of(input: &Value) -> R<Config> {
    let mut config = Config::default();
    config.offset_ms = number_of(input, "offset_ms")?.unwrap_or(0.0);
    if !config.offset_ms.is_finite() {
        return Err("offset_ms carries a number that is not finite".to_string());
    }
    config.source_fps = number_of(input, "source_fps")?;
    config.target_fps = number_of(input, "target_fps")?;
    for (key, value) in [
        ("source_fps", config.source_fps),
        ("target_fps", config.target_fps),
    ] {
        if let Some(value) = value {
            if !(1.0..=1_000.0).contains(&value) {
                return Err(format!(
                    "{key} carries {value}, which is outside 1..=1000 frames per second"
                ));
            }
        }
    }
    config.detect_drift = flag_of(input, "detect_drift", config.detect_drift)?;
    config.detect_segments = flag_of(input, "detect_segments", config.detect_segments)?;
    config.segment_gap_ms = number_of(input, "segment_gap_ms")?.unwrap_or(config.segment_gap_ms);
    if !(1.0..=600_000.0).contains(&config.segment_gap_ms) {
        return Err(format!(
            "segment_gap_ms carries {}, which is outside 1..=600000",
            config.segment_gap_ms
        ));
    }
    config.min_segment_cues = match count_of(input, "min_segment_cues")? {
        Some(value) => usize::try_from(value)
            .map_err(|_| format!("min_segment_cues carries {value}, which exceeds host addressable range"))?,
        None => config.min_segment_cues,
    };
    if !(1..=10_000).contains(&config.min_segment_cues) {
        return Err(format!(
            "min_segment_cues carries {}, which is outside 1..=10000",
            config.min_segment_cues
        ));
    }
    config.max_offset_ms = number_of(input, "max_offset_ms")?.unwrap_or(config.max_offset_ms);
    if !(1.0..=86_400_000.0).contains(&config.max_offset_ms) {
        return Err(format!(
            "max_offset_ms carries {}, which is outside 1..=86400000",
            config.max_offset_ms
        ));
    }
    config.search_window_ms =
        number_of(input, "search_window_ms")?.unwrap_or(config.search_window_ms);
    if !(1.0..=3_600_000.0).contains(&config.search_window_ms) {
        return Err(format!(
            "search_window_ms carries {}, which is outside 1..=3600000",
            config.search_window_ms
        ));
    }
    config.frame_ms = match count_of(input, "frame_ms")? {
        Some(value) => usize::try_from(value)
            .map_err(|_| format!("frame_ms carries {value}, which exceeds host addressable range"))?,
        None => config.frame_ms,
    };
    if !(5..=100).contains(&config.frame_ms) {
        return Err(format!(
            "frame_ms carries {}, which is outside 5..=100",
            config.frame_ms
        ));
    }
    config.speech_margin_db =
        number_of(input, "speech_margin_db")?.unwrap_or(config.speech_margin_db);
    if !(-60.0..=60.0).contains(&config.speech_margin_db) {
        return Err(format!(
            "speech_margin_db carries {}, which is outside -60..=60",
            config.speech_margin_db
        ));
    }
    config.min_speech_ms = match count_of(input, "min_speech_ms")? {
        Some(value) => usize::try_from(value)
            .map_err(|_| format!("min_speech_ms carries {value}, which exceeds host addressable range"))?,
        None => config.min_speech_ms,
    };
    if !(1..=10_000).contains(&config.min_speech_ms) {
        return Err(format!(
            "min_speech_ms carries {}, which is outside 1..=10000",
            config.min_speech_ms
        ));
    }
    config.min_gap_ms = match count_of(input, "min_gap_ms")? {
        Some(value) => usize::try_from(value)
            .map_err(|_| format!("min_gap_ms carries {value}, which exceeds host addressable range"))?,
        None => config.min_gap_ms,
    };
    if !(1..=10_000).contains(&config.min_gap_ms) {
        return Err(format!(
            "min_gap_ms carries {}, which is outside 1..=10000",
            config.min_gap_ms
        ));
    }
    if let Some(format) = text_of(input, "format")? {
        let trimmed = format.trim().to_ascii_lowercase();
        match trimmed.as_str() {
            "" | "auto" => config.format = None,
            "srt" | "vtt" | "ass" | "ttml" => config.format = Some(trimmed),
            other => {
                return Err(format!(
                    "Unknown format {other:?}. It reads auto, srt, vtt, ass, ttml."
                ))
            }
        }
    }
    config.workers = match count_of(input, "workers")? {
        Some(value) => usize::try_from(value)
            .map_err(|_| format!("workers carries {value}, which exceeds host addressable range"))?,
        None => 0,
    };
    if config.workers > 4_096 {
        return Err(format!(
            "workers carries {}, which is outside 0..=4096",
            config.workers
        ));
    }
    if let Some(raw) = text_of(input, "resource_mode")? {
        config.resource_mode = Some(match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => {
                return Err("resource_mode carries auto, which the CLI omits".to_string())
            }
            "standard" => ResourceMode::Standard,
            "performance" => ResourceMode::Performance,
            "yolo" => ResourceMode::Yolo,
            other => {
                return Err(format!(
                    "Unknown resource_mode {other:?}. It reads auto, standard, performance, yolo."
                ))
            }
        });
    }
    Ok(config)
}

// ---------------------------------------------------------------------------
// The subtitle document
// ---------------------------------------------------------------------------

/// A text subtitle document read from disk, kept in the format it arrived in
/// so an alignment never loses the source's own structure.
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

    /// The document rendered in the named format, converting when the named
    /// format is another one. The broadcast formats refuse a cue their
    /// character grid or timing cannot carry, so the render is fallible.
    fn render(&self, format: &str) -> R<String> {
        match format {
            "srt" => Ok(write_srt(&self.cues())),
            "vtt" => Ok(write_vtt(&self.cues())),
            "ttml" => Ok(write_ttml(&self.cues())),
            "ass" => match self {
                Document::Ass(document) => Ok(ass_with_cues(document, &self.cues()).write()),
                _ => Ok(AssDocument::from_cues(&self.cues(), "Default").write()),
            },
            own => match own {
                _ => match self {
                    Document::Srt(cues) => Ok(write_srt(cues)),
                    Document::Vtt(cues) => Ok(write_vtt(cues)),
                    Document::Ass(document) => Ok(document.write()),
                    Document::Ttml(cues) => Ok(write_ttml(cues)),
                    Document::Scc(cues) => try_write_scc(cues),
                    Document::Mcc(cues) => try_write_mcc(cues),
                },
            },
        }
    }
}

/// Replace an ASS document's timed dialogue records with `cues`, keeping
/// every other record of the document exactly as it was parsed.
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
    let end = format
        .iter()
        .position(|name| name.eq_ignore_ascii_case("End"));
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

/// Read a subtitle file, choosing the parser from its extension and falling
/// back to the content when the extension names no format.
fn read_document(path: &Path) -> R<Document> {
    let text =
        std::fs::read_to_string(path).map_err(|error| format!("cannot read {}: {error}", path.display()))?;
    let named = path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase());
    let format = match named.as_deref() {
        Some("srt") => "srt",
        Some("vtt") => "vtt",
        Some("ass") | Some("ssa") => "ass",
        Some("ttml") | Some("xml") | Some("dfxp") => "ttml",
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

/// Name the format of subtitle text whose extension says nothing.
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

// ---------------------------------------------------------------------------
// The voice-activity detector
// ---------------------------------------------------------------------------

/// One detected span of speech.
#[derive(Clone, Debug, PartialEq)]
pub struct SpeechSegment {
    /// The onset of the speech, in milliseconds from the start of the media.
    pub start_ms: u64,
    /// The offset of the speech, in milliseconds from the start of the media.
    pub end_ms: u64,
    /// The loudest frame energy of the segment, in decibels relative to full
    /// scale.
    pub peak_db: f64,
}

/// Fold a soundtrack into one channel of averaged samples.
fn to_mono(track: &Soundtrack) -> Vec<f32> {
    if track.channels <= 1 {
        return track.samples.clone();
    }
    let frames = track.frames();
    let channels = track.channels;
    (0..frames)
        .map(|frame| {
            let sum: f32 = (0..channels)
                .map(|channel| track.samples[frame * channels + channel])
                .sum();
            sum / channels as f32
        })
        .collect()
}

/// Detect the speech spans of one decoded soundtrack.
///
/// The detector is the product's own: frame energy in decibels relative to
/// full scale, a noise floor read from the quiet twentieth of the frames, a
/// threshold a fixed number of decibels above that floor, and a hysteresis
/// that opens a segment after a short attack and closes it after a longer
/// release. Segments shorter than the minimum are dropped.
pub fn detect_speech(samples: &[f32], sample_rate: u32, config: &Config) -> Vec<SpeechSegment> {
    if samples.is_empty() || sample_rate == 0 {
        return Vec::new();
    }
    let hop = ((f64::from(sample_rate)) * (config.frame_ms as f64) / 1000.0)
        .round()
        .max(1.0) as usize;
    let mut frame_db: Vec<f64> = Vec::with_capacity(samples.len() / hop + 1);
    let mut start = 0usize;
    while start + hop <= samples.len() {
        let mut sum = 0.0f64;
        for sample in &samples[start..start + hop] {
            sum += f64::from(*sample) * f64::from(*sample);
        }
        let rms = (sum / hop as f64).sqrt();
        frame_db.push(20.0 * rms.max(1.0e-9).log10());
        start += hop;
    }
    if frame_db.is_empty() {
        return Vec::new();
    }
    let mut sorted = frame_db.clone();
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let floor = sorted[(sorted.len() - 1) * 20 / 100];
    let threshold = floor + config.speech_margin_db;
    let attack_frames = (ATTACK_MS / config.frame_ms as f64).ceil().max(2.0) as usize;
    let mut segments: Vec<SpeechSegment> = Vec::new();
    let mut seg_start: Option<usize> = None;
    let mut seg_end: Option<usize> = None;
    let mut run_start: Option<usize> = None;
    let mut below_run = 0usize;
    for (index, &db) in frame_db.iter().enumerate() {
        if db > threshold {
            below_run = 0;
            if run_start.is_none() {
                run_start = Some(index);
            }
            if seg_start.is_none() {
                if index + 1 - run_start.unwrap() >= attack_frames {
                    seg_start = run_start;
                    seg_end = Some(index);
                }
            } else {
                seg_end = Some(index);
            }
        } else {
            run_start = None;
            if seg_start.is_some() {
                below_run += 1;
                if below_run * config.frame_ms >= config.min_gap_ms {
                    if let Some(segment) = close_segment(&frame_db, seg_start, seg_end, config) {
                        segments.push(segment);
                    }
                    seg_start = None;
                    seg_end = None;
                    below_run = 0;
                }
            }
        }
    }
    if let Some(segment) = close_segment(&frame_db, seg_start, seg_end, config) {
        segments.push(segment);
    }
    segments
}

/// Close one open speech span into a segment, dropping it when it is shorter
/// than the minimum.
fn close_segment(
    frame_db: &[f64],
    seg_start: Option<usize>,
    seg_end: Option<usize>,
    config: &Config,
) -> Option<SpeechSegment> {
    let (first, last) = (seg_start?, seg_end?);
    let start_ms = (first * config.frame_ms) as u64;
    let end_ms = ((last + 1) * config.frame_ms) as u64;
    if end_ms.saturating_sub(start_ms) < config.min_speech_ms as u64 {
        return None;
    }
    let peak_db = frame_db[first..=last]
        .iter()
        .cloned()
        .fold(f64::MIN, f64::max);
    Some(SpeechSegment {
        start_ms,
        end_ms,
        peak_db,
    })
}

// ---------------------------------------------------------------------------
// The alignment fit
// ---------------------------------------------------------------------------

/// One matched cue-to-speech pair.
#[derive(Clone, Copy, Debug)]
struct Pair {
    cue_index: usize,
    cue_ms: f64,
    seg_ms: f64,
}

/// One fitted piece of the timeline: a range of cues sharing one transform.
#[derive(Clone, Debug)]
struct SegmentFit {
    first_cue: usize,
    last_cue: usize,
    offset_ms: f64,
    scale: f64,
    pairs: usize,
}

/// The fitted timing relationship between the subtitle file and the detected
/// speech.
#[derive(Clone, Debug)]
struct AlignmentFit {
    /// The piecewise fits, in cue order.
    segments: Vec<SegmentFit>,
    /// The detected constant offset of the whole file, in milliseconds.
    offset_ms: f64,
    /// The detected framerate drift scale of the whole file.
    scale: f64,
    /// Whether the fitted scale departs from one by more than half a percent.
    drift_detected: bool,
    /// The manual offset the request added, in milliseconds.
    manual_offset_ms: f64,
    /// The number of matched pairs.
    matched: usize,
    /// The median residual of the final piecewise model, in milliseconds.
    residual_median_ms: f64,
    /// The median absolute deviation of the final model, in milliseconds.
    residual_mad_ms: f64,
}

/// The median of a series.
fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap_or(Ordering::Equal));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 1 {
        sorted[middle]
    } else {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    }
}

/// The mean of a series.
fn mean(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.iter().sum::<f64>() / values.len() as f64
}

/// The median absolute deviation of a series around its median.
fn median_absolute_deviation(values: &[f64]) -> f64 {
    let center = median(values);
    let deviations: Vec<f64> = values.iter().map(|value| (value - center).abs()).collect();
    median(&deviations)
}

/// A robust least-squares fit of speech onset on cue start: one ordinary
/// least-squares pass, then one refit over the pairs whose residual stays
/// inside three median absolute deviations (and at least 25 ms) of the median.
fn robust_linear_fit(pairs: &[Pair]) -> Option<(f64, f64)> {
    if pairs.len() < 3 {
        return None;
    }
    let fit = |selected: &[Pair]| -> Option<(f64, f64)> {
        let n = selected.len() as f64;
        let mean_x = selected.iter().map(|pair| pair.cue_ms).sum::<f64>() / n;
        let mean_y = selected.iter().map(|pair| pair.seg_ms).sum::<f64>() / n;
        let mut covariance = 0.0;
        let mut variance = 0.0;
        for pair in selected {
            let dx = pair.cue_ms - mean_x;
            covariance += dx * (pair.seg_ms - mean_y);
            variance += dx * dx;
        }
        if variance <= 1.0e-9 {
            return None;
        }
        let scale = covariance / variance;
        Some((scale, mean_y - scale * mean_x))
    };
    let (scale, offset) = fit(pairs)?;
    let residuals: Vec<f64> = pairs
        .iter()
        .map(|pair| pair.seg_ms - (scale * pair.cue_ms + offset))
        .collect();
    let center = median(&residuals);
    let mad = median_absolute_deviation(&residuals);
    let cutoff = (3.0 * mad).max(25.0);
    let inliers: Vec<Pair> = pairs
        .iter()
        .zip(residuals.iter())
        .filter(|(_, residual)| (*residual - center).abs() <= cutoff)
        .map(|(pair, _)| *pair)
        .collect();
    if inliers.len() >= 3 {
        if let Some((scale, offset)) = fit(&inliers) {
            return Some((scale, offset));
        }
    }
    Some((scale, offset))
}

/// Match cue starts to detected speech onsets in order.
///
/// Every cue takes the closest speech onset within the search window, and no
/// two cues take the same onset: a later cue can only match a later onset.
/// Cues that find no onset stay unmatched and keep their timing through the
/// transform of their nearest matched neighbour.
fn match_cues(cues: &[Cue], segments: &[SpeechSegment], window_ms: f64) -> Vec<Option<usize>> {
    let mut matches = vec![None; cues.len()];
    let mut earliest = 0usize;
    for (index, cue) in cues.iter().enumerate() {
        let mut best: Option<(usize, f64)> = None;
        let mut cursor = earliest;
        while cursor < segments.len() {
            let delta = (segments[cursor].start_ms as f64) - (cue.start_ms as f64);
            if delta > window_ms {
                break;
            }
            if delta.abs() <= window_ms {
                match best {
                    None => best = Some((cursor, delta.abs())),
                    Some((_, best_delta)) if delta.abs() < best_delta => {
                        best = Some((cursor, delta.abs()))
                    }
                    _ => {}
                }
            }
            cursor += 1;
        }
        if let Some((cursor, _)) = best {
            matches[index] = Some(cursor);
            earliest = cursor + 1;
        }
    }
    matches
}

/// Fit the alignment of the matched pairs: a constant offset, an optional
/// framerate drift scale, and optional piecewise segments for inserted or
/// deleted material.
fn fit_alignment(pairs: &[Pair], config: &Config) -> R<AlignmentFit> {
    if pairs.is_empty() {
        return Err("no subtitle cue matched a detected speech segment".to_string());
    }
    let deltas: Vec<f64> = pairs.iter().map(|pair| pair.seg_ms - pair.cue_ms).collect();
    let mut scale = 1.0;
    let mut offset = median(&deltas);
    let mut drift_detected = false;

    // An explicit source/target frame-rate pair fixes the drift scale instead
    // of fitting it.
    if let (Some(source), Some(target)) = (config.source_fps, config.target_fps) {
        scale = source / target;
        let residuals: Vec<f64> = pairs
            .iter()
            .map(|pair| pair.seg_ms - (scale * pair.cue_ms))
            .collect();
        offset = median(&residuals);
        drift_detected = (scale - 1.0).abs() > 0.005;
    } else if config.detect_drift {
        if let Some((fitted_scale, fitted_offset)) = robust_linear_fit(pairs) {
            scale = fitted_scale;
            offset = fitted_offset;
            drift_detected = (scale - 1.0).abs() > 0.005;
        }
    }

    // Detect the segment boundaries where the residual steps, then refit each
    // side on its own.
    let mut segments: Vec<SegmentFit> = Vec::new();
    if config.detect_segments && pairs.len() >= 2 * config.min_segment_cues {
        let residuals: Vec<f64> = pairs
            .iter()
            .map(|pair| pair.seg_ms - (scale * pair.cue_ms + offset))
            .collect();
        let bounds = find_boundaries(&residuals, config, 0);
        if !bounds.is_empty() {
            let mut start = 0usize;
            for &bound in bounds.iter().chain(std::iter::once(&pairs.len())) {
                let piece = &pairs[start..bound];
                let (piece_offset, piece_scale) = fit_piece(piece, config);
                segments.push(SegmentFit {
                    first_cue: piece.iter().map(|pair| pair.cue_index).min().unwrap_or(0),
                    last_cue: piece.iter().map(|pair| pair.cue_index).max().unwrap_or(0),
                    offset_ms: piece_offset,
                    scale: piece_scale,
                    pairs: piece.len(),
                });
                start = bound;
            }
        }
    }
    if segments.is_empty() {
        segments.push(SegmentFit {
            first_cue: pairs.iter().map(|pair| pair.cue_index).min().unwrap_or(0),
            last_cue: pairs.iter().map(|pair| pair.cue_index).max().unwrap_or(0),
            offset_ms: offset,
            scale,
            pairs: pairs.len(),
        });
    }

    // The manual offset adjusts every piece of the timeline.
    for segment in &mut segments {
        segment.offset_ms += config.offset_ms;
    }

    // The residuals of the final piecewise model measure the fit.
    let pair_segments = assign_segments(pairs.len(), &segments, pairs);
    let residuals: Vec<f64> = pairs
        .iter()
        .enumerate()
        .map(|(index, pair)| {
            let segment = &segments[pair_segments[index]];
            pair.seg_ms - (segment.scale * pair.cue_ms + segment.offset_ms)
        })
        .collect();

    Ok(AlignmentFit {
        offset_ms: offset,
        scale,
        drift_detected,
        manual_offset_ms: config.offset_ms,
        matched: pairs.len(),
        residual_median_ms: median(&residuals),
        residual_mad_ms: median_absolute_deviation(&residuals),
        segments,
    })
}

/// Fit one piece of the timeline: a constant offset, or a drift scale when
/// the request asks for one and the piece carries enough varied pairs.
fn fit_piece(pairs: &[Pair], config: &Config) -> (f64, f64) {
    if let (Some(source), Some(target)) = (config.source_fps, config.target_fps) {
        let scale = source / target;
        let residuals: Vec<f64> = pairs
            .iter()
            .map(|pair| pair.seg_ms - (scale * pair.cue_ms))
            .collect();
        return (median(&residuals), scale);
    }
    if config.detect_drift {
        if let Some((scale, offset)) = robust_linear_fit(pairs) {
            return (offset, scale);
        }
    }
    let deltas: Vec<f64> = pairs.iter().map(|pair| pair.seg_ms - pair.cue_ms).collect();
    (median(&deltas), 1.0)
}

/// Find the residual boundaries that split the timeline into segments: the
/// split with the largest residual step wins, and each side splits again
/// until no side steps by at least `segment_gap_ms`. At most eight segments.
fn find_boundaries(residuals: &[f64], config: &Config, depth: usize) -> Vec<usize> {
    if depth >= 3 {
        return Vec::new();
    }
    let count = residuals.len();
    let min_side = config.min_segment_cues;
    if count < 2 * min_side {
        return Vec::new();
    }
    let mut best: Option<(f64, usize)> = None;
    for split in min_side..(count - min_side) {
        let step = (mean(&residuals[split..]) - mean(&residuals[..split])).abs();
        if step >= config.segment_gap_ms && best.map_or(true, |(best_step, _)| step > best_step) {
            best = Some((step, split));
        }
    }
    let Some((_, split)) = best else {
        return Vec::new();
    };
    let mut bounds = find_boundaries(&residuals[..split], config, depth + 1);
    bounds.push(split);
    bounds.extend(
        find_boundaries(&residuals[split..], config, depth + 1)
            .into_iter()
            .map(|bound| bound + split),
    );
    bounds
}

/// The segment index of every pair, in pair order.
fn assign_segments(pair_count: usize, segments: &[SegmentFit], pairs: &[Pair]) -> Vec<usize> {
    let mut assignment = vec![0usize; pair_count];
    // Pairs are in cue order and every segment covers a contiguous range of
    // pair indices, so the segments tile the pairs in order.
    let mut cursor = 0usize;
    for segment in segments {
        let end = (cursor + segment.pairs).min(pair_count);
        for slot in assignment[cursor..end].iter_mut() {
            let index = segments
                .iter()
                .position(|candidate| std::ptr::eq(candidate, segment))
                .unwrap_or(0);
            *slot = index;
        }
        cursor = end;
    }
    let _ = pairs;
    assignment
}

// ---------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------

/// The whole request.
struct Request {
    action: String,
    sources: Vec<PathBuf>,
    subtitles: PathBuf,
    output: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    media_output: Option<PathBuf>,
    name_template: String,
    report: Option<PathBuf>,
    overwrite: bool,
    track: Option<usize>,
    config: Config,
}

/// Read the whole request.
fn request_of(input: &Value) -> R<Request> {
    refuse_unknown_keys(input)?;
    let config = config_of(input)?;

    let action = text_of(input, "action")?.unwrap_or_else(|| "analyze".to_owned());
    let action = action.trim().to_ascii_lowercase();
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!(
            "Unknown subtitle_alignment action {action:?}. It reads analyze, apply, mux."
        ));
    }

    let subtitles = path_of(input, "subtitles")?
        .ok_or_else(|| "the request carries no subtitle file".to_string())?;

    let mut sources = Vec::new();
    if let Some(text) = text_of(input, "source")? {
        sources.push(PathBuf::from(text));
    }
    if let Some(Value::Array(entries)) = input.get("sources") {
        for entry in entries {
            let text = entry.as_str().ok_or_else(|| {
                "the sources list carries an entry that is not a path".to_string()
            })?;
            sources.push(PathBuf::from(text));
        }
    }
    if sources.is_empty() {
        return Err("the request carries no source".to_string());
    }

    let output = path_of(input, "output")?;
    let output_directory = path_of(input, "output_directory")?;
    let media_output = path_of(input, "media_output")?;
    if output.is_some() && output_directory.is_some() {
        return Err("the request carries both output and output_directory".to_string());
    }
    if media_output.is_some() && output_directory.is_some() {
        return Err("the request carries both media_output and output_directory".to_string());
    }
    if output.is_none() && output_directory.is_none() && sources.len() > 1 && action == "apply" {
        return Err(
            "a batch of several sources needs output_directory, or one output for one source"
                .to_string(),
        );
    }
    match action.as_str() {
        "apply" if output.is_none() && output_directory.is_none() => {
            return Err(
                "the apply action needs an output file or an output_directory".to_string(),
            )
        }
        "mux" if media_output.is_none() && output_directory.is_none() => {
            return Err(
                "the mux action needs a media_output file or an output_directory".to_string(),
            )
        }
        _ => {}
    }

    let track = match count_of(input, "track")? {
        Some(value) => Some(
            usize::try_from(value)
                .map_err(|_| format!("track carries {value}, which exceeds host addressable range"))?,
        ),
        None => None,
    };

    Ok(Request {
        action,
        sources,
        subtitles,
        output,
        output_directory,
        media_output,
        name_template: text_of(input, "name_template")?.unwrap_or_else(|| "{name}".to_owned()),
        report: path_of(input, "report")?,
        overwrite: flag_of(input, "overwrite", false)?,
        track,
        config,
    })
}

// ---------------------------------------------------------------------------
// The analysis
// ---------------------------------------------------------------------------

/// The full alignment of one source: the detected speech, the matched cues,
/// the fitted transform and the aligned cues.
struct Analysis {
    source: PathBuf,
    subtitles: PathBuf,
    format: &'static str,
    document: Document,
    cues: Vec<Cue>,
    segments: Vec<SpeechSegment>,
    matches: Vec<Option<usize>>,
    fit: AlignmentFit,
    aligned: Vec<Cue>,
    media_fps: Option<f64>,
}

/// The transform one cue takes: `start' = scale * start + offset`, with the
/// end kept at least one millisecond past the new start.
fn transform_cue(cue: &Cue, segment: &SegmentFit) -> Cue {
    let start = (segment.scale * cue.start_ms as f64 + segment.offset_ms)
        .round()
        .max(0.0);
    let end = (segment.scale * cue.end_ms as f64 + segment.offset_ms)
        .round()
        .max(start + 1.0);
    Cue {
        start_ms: start as u64,
        end_ms: end as u64,
        ..cue.clone()
    }
}

/// Analyse one source: decode its audio, detect the speech, match the cues,
/// fit the transform and build the aligned cues.
fn analyse_source(request: &Request, source: &Path) -> R<Analysis> {
    let document = read_document(&request.subtitles)?;
    let format = document.format();
    let cues = document.cues();
    if cues.is_empty() {
        return Err(format!(
            "The subtitle file {} carries no cues",
            request.subtitles.display()
        ));
    }

    let program = audio_io::read_media(source)?;
    if program.audio.is_empty() {
        return Err(format!(
            "The media {} carries no audio track",
            source.display()
        ));
    }
    let track_index = request.track.unwrap_or(0);
    let track = program
        .audio
        .get(track_index)
        .ok_or_else(|| {
            format!(
                "The media {} carries no audio track {track_index}; it has {}",
                source.display(),
                program.audio.len()
            )
        })?;
    let media_fps = program
        .video_compressed
        .as_ref()
        .map(|video| f64::from(video.fps.0.max(1)) / f64::from(video.fps.1.max(1)));

    let speech = detect_speech(&to_mono(track), track.sample_rate, &request.config);
    if speech.is_empty() {
        return Err(format!(
            "The media {} carries no detectable speech at the requested sensitivity",
            source.display()
        ));
    }

    let matches = match_cues(&cues, &speech, request.config.search_window_ms);
    let pairs: Vec<Pair> = matches
        .iter()
        .enumerate()
        .filter_map(|(index, segment)| {
            segment.map(|segment| Pair {
                cue_index: index,
                cue_ms: cues[index].start_ms as f64,
                seg_ms: speech[segment].start_ms as f64,
            })
        })
        .collect();
    if pairs.is_empty() {
        return Err(format!(
            "No subtitle cue matched a detected speech segment within {} ms",
            request.config.search_window_ms
        ));
    }
    // The matcher never accepts an offset wider than the bound.
    let widest = pairs
        .iter()
        .map(|pair| (pair.seg_ms - pair.cue_ms).abs())
        .fold(0.0f64, f64::max);
    if widest > request.config.max_offset_ms {
        return Err(format!(
            "The subtitle timing departs from the speech by {:.0} ms, beyond the {} ms bound",
            widest, request.config.max_offset_ms
        ));
    }

    let fit = fit_alignment(&pairs, &request.config)?;
    let assignment = cue_segment_assignment(cues.len(), &fit, &pairs);
    let aligned: Vec<Cue> = cues
        .iter()
        .enumerate()
        .map(|(index, cue)| transform_cue(cue, &fit.segments[assignment[index]]))
        .collect();

    Ok(Analysis {
        source: source.to_path_buf(),
        subtitles: request.subtitles.clone(),
        format,
        document,
        cues,
        segments: speech,
        matches,
        fit,
        aligned,
        media_fps,
    })
}

/// The segment index of every cue: a matched cue takes the segment of its
/// pair, and an unmatched cue takes the segment of its nearest matched
/// neighbour, so no cue is ever left behind.
fn cue_segment_assignment(cue_count: usize, fit: &AlignmentFit, pairs: &[Pair]) -> Vec<usize> {
    let mut assignment: Vec<Option<usize>> = vec![None; cue_count];
    for (pair_index, pair) in pairs.iter().enumerate() {
        // The segments tile the pairs in order, so the pair's segment is the
        // one whose pair range contains it.
        let mut cursor = 0usize;
        for (segment_index, segment) in fit.segments.iter().enumerate() {
            if pair_index < cursor + segment.pairs {
                assignment[pair.cue_index] = Some(segment_index);
                break;
            }
            cursor += segment.pairs;
        }
    }
    for index in 0..cue_count {
        if assignment[index].is_some() {
            continue;
        }
        let left = (0..index).rev().find(|other| assignment[*other].is_some());
        let right = (index + 1..cue_count).find(|other| assignment[*other].is_some());
        assignment[index] = Some(match (left, right) {
            (Some(left), Some(right)) => {
                if index - left <= right - index {
                    assignment[left].unwrap_or(0)
                } else {
                    assignment[right].unwrap_or(0)
                }
            }
            (Some(left), None) => assignment[left].unwrap_or(0),
            (None, Some(right)) => assignment[right].unwrap_or(0),
            (None, None) => 0,
        });
    }
    assignment.into_iter().map(|entry| entry.unwrap_or(0)).collect()
}

/// The confidence the match and the residual carry.
fn confidence(matched: usize, cue_count: usize, residual_mad_ms: f64) -> &'static str {
    let ratio = if cue_count == 0 {
        0.0
    } else {
        matched as f64 / cue_count as f64
    };
    if ratio >= 0.9 && residual_mad_ms <= 50.0 {
        "high"
    } else if ratio >= 0.6 && residual_mad_ms <= 250.0 {
        "medium"
    } else {
        "low"
    }
}

/// The preview rows of one analysis: the first cues, their original and their
/// proposed timing.
fn preview_rows(analysis: &Analysis, assignment: &[usize]) -> Vec<Value> {
    analysis
        .cues
        .iter()
        .zip(analysis.aligned.iter())
        .enumerate()
        .take(PREVIEW_CUES)
        .map(|(index, (cue, aligned))| {
            json!({
                "index": index + 1,
                "start_ms": cue.start_ms,
                "end_ms": cue.end_ms,
                "new_start_ms": aligned.start_ms,
                "new_end_ms": aligned.end_ms,
                "matched": analysis.matches[index].is_some(),
                "segment": assignment.get(index).copied(),
            })
        })
        .collect()
}

/// The analysis document of one source, before any write.
fn analysis_document(analysis: &Analysis) -> Value {
    let assignment = cue_segment_assignment(analysis.cues.len(), &analysis.fit, &matched_pairs(analysis));
    let unmatched = analysis.cues.len() - analysis.fit.matched;
    json!({
        "action": null,
        "source": analysis.source.display().to_string(),
        "subtitles": analysis.subtitles.display().to_string(),
        "format": analysis.format,
        "speech_segments": analysis.segments.len(),
        "speech_segment_list": analysis.segments.iter().take(64).map(|segment| json!({
            "start_ms": segment.start_ms,
            "end_ms": segment.end_ms,
            "peak_db": (segment.peak_db * 10.0).round() / 10.0,
        })).collect::<Vec<_>>(),
        "cues": analysis.cues.len(),
        "matched": analysis.fit.matched,
        "unmatched": unmatched,
        "offset_ms": analysis.fit.offset_ms,
        "scale": analysis.fit.scale,
        "drift_detected": analysis.fit.drift_detected,
        "manual_offset_ms": analysis.fit.manual_offset_ms,
        "media_fps": analysis.media_fps,
        "segments": analysis.fit.segments.iter().map(|segment| json!({
            "first_cue": segment.first_cue + 1,
            "last_cue": segment.last_cue + 1,
            "offset_ms": segment.offset_ms,
            "scale": segment.scale,
            "pairs": segment.pairs,
        })).collect::<Vec<_>>(),
        "residual_ms": {
            "median": analysis.fit.residual_median_ms,
            "mad": analysis.fit.residual_mad_ms,
        },
        "confidence": confidence(analysis.fit.matched, analysis.cues.len(), analysis.fit.residual_mad_ms),
        "preview": preview_rows(analysis, &assignment),
    })
}

/// The matched pairs of an analysis, in cue order.
fn matched_pairs(analysis: &Analysis) -> Vec<Pair> {
    analysis
        .matches
        .iter()
        .enumerate()
        .filter_map(|(index, segment)| {
            segment.map(|segment| Pair {
                cue_index: index,
                cue_ms: analysis.cues[index].start_ms as f64,
                seg_ms: analysis.segments[segment].start_ms as f64,
            })
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The writes
// ---------------------------------------------------------------------------

/// The destination of one aligned subtitle file.
fn subtitle_destination(analysis: &Analysis, request: &Request) -> R<PathBuf> {
    let format = request
        .config
        .format
        .clone()
        .unwrap_or_else(|| destination_format(request, &analysis.subtitles));
    if let Some(output) = &request.output {
        return Ok(output.clone());
    }
    let directory = request
        .output_directory
        .as_ref()
        .ok_or_else(|| "the request carries no output_directory".to_string())?;
    let stem = analysis
        .source
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("subtitles");
    let name = request.name_template.replace("{name}", stem);
    Ok(directory.join(format!("{name}.{format}")))
}

/// The format a destination's extension names, when it names a supported one.
fn destination_format(request: &Request, subtitles: &Path) -> String {
    if let Some(format) = &request.config.format {
        return format.clone();
    }
    let named = subtitles
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    match named.as_str() {
        "vtt" => "vtt".to_owned(),
        "ass" | "ssa" => "ass".to_owned(),
        "ttml" | "xml" | "dfxp" => "ttml".to_owned(),
        "scc" => "scc".to_owned(),
        "mcc" => "mcc".to_owned(),
        _ => "srt".to_owned(),
    }
}

/// Write one aligned subtitle file, staging it and publishing it atomically.
/// The source subtitle file is never touched.
fn write_aligned_subtitle(
    analysis: &Analysis,
    request: &Request,
    destination: &Path,
) -> R<u64> {
    if destination.exists() && !request.overwrite {
        return Err(format!(
            "The output {} already exists; set overwrite to replace it",
            destination.display()
        ));
    }
    let format = request
        .config
        .format
        .clone()
        .unwrap_or_else(|| {
            let named = destination
                .extension()
                .and_then(|value| value.to_str())
                .map(|value| value.to_ascii_lowercase())
                .unwrap_or_default();
            match named.as_str() {
                "vtt" => "vtt".to_owned(),
                "ass" | "ssa" => "ass".to_owned(),
                "ttml" | "xml" | "dfxp" => "ttml".to_owned(),
                "scc" => "scc".to_owned(),
                "mcc" => "mcc".to_owned(),
                _ => analysis.format.to_owned(),
            }
        });
    let text = analysis.document.with_cues(&analysis.aligned).render(&format)?;
    if let Some(parent) = destination.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create {}: {error}", destination.display()))?;
        }
    }
    let staging = destination.with_extension(format!(
        "{}.alignment-staging",
        destination
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("srt")
    ));
    std::fs::write(&staging, text.as_bytes())
        .map_err(|error| format!("Cannot stage {}: {error}", staging.display()))?;
    if let Err(error) = std::fs::rename(&staging, destination) {
        let _ = std::fs::remove_file(&staging);
        return Err(format!(
            "Cannot publish {}: {error}",
            destination.display()
        ));
    }
    let bytes = std::fs::metadata(destination)
        .map_err(|error| format!("Cannot stat {}: {error}", destination.display()))?
        .len();
    Ok(bytes)
}

/// The destination of one muxed media file.
fn media_destination(analysis: &Analysis, request: &Request) -> R<PathBuf> {
    if let Some(media_output) = &request.media_output {
        return Ok(media_output.clone());
    }
    let directory = request
        .output_directory
        .as_ref()
        .ok_or_else(|| "the request carries no output_directory".to_string())?;
    let stem = analysis
        .source
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("subtitles");
    let name = request.name_template.replace("{name}", stem);
    Ok(directory.join(format!("{name}.mp4")))
}

/// Write one new media file carrying the aligned subtitles as a timed-text
/// track, with the source's pictures and sound carried through. The source
/// media file is never touched.
fn write_muxed_media(
    analysis: &Analysis,
    request: &Request,
    destination: &Path,
    program: &MediaProgram,
) -> R<u64> {
    let extension = destination
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    if extension != "mp4" && extension != "mov" {
        return Err(format!(
            "The aligned subtitle mux writes MP4 or MOV; the media_output {} carries the {extension} extension",
            destination.display()
        ));
    }
    if destination.exists() && !request.overwrite {
        return Err(format!(
            "The media output {} already exists; set overwrite to replace it",
            destination.display()
        ));
    }
    let cues: Vec<(u64, u64, String)> = analysis
        .aligned
        .iter()
        .map(|cue| (cue.start_ms, cue.end_ms, cue.text.clone()))
        .collect();
    let name = match request.track {
        Some(track) => format!("Aligned {}", track + 1),
        None => "Aligned".to_owned(),
    };
    let staging = if destination.exists() {
        let stem = destination
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("subtitles");
        let mut staging = destination.to_path_buf();
        staging.set_file_name(format!(".{stem}.alignment-staging.{extension}"));
        Some(staging)
    } else {
        None
    };
    let target = staging.as_deref().unwrap_or(destination);
    audio_io::write_media_with_subtitles(target, program, &name, &cues, None)?;
    if let Some(staging) = &staging {
        std::fs::rename(staging, destination).map_err(|error| {
            format!(
                "Cannot move the finished mux into {}: {error}",
                destination.display()
            )
        })?;
    }
    let bytes = std::fs::metadata(destination)
        .map_err(|error| format!("Cannot stat {}: {error}", destination.display()))?
        .len();
    Ok(bytes)
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Resolve an optional per-request `resource_mode` into a `BudgetPolicy`
/// without mutating global `memory_budget` state.
pub fn resolve_resource_policy(resource_mode: Option<ResourceMode>) -> BudgetPolicy {
    match resource_mode {
        Some(mode) => crate::memory_budget::system_policy_for(mode),
        None => crate::memory_budget::shared_system_policy(),
    }
}

/// The effective worker budget of the request.
fn effective_workers(requested: usize, policy: &BudgetPolicy) -> usize {
    if requested > 0 {
        requested
    } else {
        policy.runtime_limits().parallel_encodes.max(1)
    }
}

/// Process every source the request names, in parallel across `workers`
/// threads when the budget allows it, assembling the results in source order.
fn run_batch(request: &Request) -> R<(Vec<Value>, usize)> {
    let policy = resolve_resource_policy(request.config.resource_mode);
    let total_workers = effective_workers(request.config.workers, &policy);
    let total = request.sources.len();
    let batch_workers = total_workers.clamp(1, total);

    if batch_workers <= 1 || total == 1 {
        let mut documents = Vec::with_capacity(total);
        for source in &request.sources {
            documents.push(process_source(request, source)?);
        }
        return Ok((documents, total_workers));
    }

    let next = std::sync::atomic::AtomicUsize::new(0);
    let batches: Vec<Vec<(usize, R<Value>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..batch_workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                        if index >= total {
                            break;
                        }
                        mine.push((index, process_source(request, &request.sources[index])));
                    }
                    mine
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or_default())
            .collect()
    });

    let mut ordered: Vec<Option<Value>> = vec![None; total];
    for batch in batches {
        for (index, outcome) in batch {
            ordered[index] = Some(outcome?);
        }
    }
    Ok((
        ordered
            .into_iter()
            .map(|entry| entry.expect("every source produced a delivery"))
            .collect(),
        total_workers,
    ))
}

/// Align one source and, for the write actions, publish its output.
fn process_source(request: &Request, source: &Path) -> R<Value> {
    let analysis = analyse_source(request, source)?;
    let mut document = analysis_document(&analysis);
    document["action"] = json!(request.action);

    match request.action.as_str() {
        "analyze" => {}
        "apply" => {
            let destination = subtitle_destination(&analysis, request)?;
            let bytes = write_aligned_subtitle(&analysis, request, &destination)?;
            document["output"] = json!(destination.display().to_string());
            document["bytes"] = json!(bytes);
        }
        "mux" => {
            let destination = media_destination(&analysis, request)?;
            let program = audio_io::read_media(source)?;
            let bytes = write_muxed_media(&analysis, request, &destination, &program)?;
            document["media_output"] = json!(destination.display().to_string());
            document["media_bytes"] = json!(bytes);
            document["subtitle_samples"] = json!(analysis.aligned.len());
        }
        other => {
            return Err(format!("Unknown subtitle_alignment action {other:?}"));
        }
    }
    Ok(document)
}

/// The operation the command line, the RPC surface and the settings panel
/// all call.
pub fn operation(input: &Value) -> R<Value> {
    let request = request_of(input)?;
    let (documents, workers) = run_batch(&request)?;

    let summary = json!({
        "action": request.action,
        "processed": documents.len(),
        "resource_mode": resolve_resource_policy(request.config.resource_mode).mode.key(),
        "workers": workers,
        "files": documents,
    });
    if let Some(path) = &request.report {
        write_report(path, &summary)?;
    }
    Ok(summary)
}

/// Write the operation report as pretty JSON.
fn write_report(path: &Path, summary: &Value) -> R<()> {
    let text = serde_json::to_string_pretty(summary)
        .map_err(|error| format!("Cannot render the report: {error}"))?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create {}: {error}", parent.display()))?;
        }
    }
    std::fs::write(path, format!("{text}\n"))
        .map_err(|error| format!("Cannot write the report: {error}"))
}

// ---------------------------------------------------------------------------
// The saved defaults
// ---------------------------------------------------------------------------

/// Check the saved defaults of the operation against the engine.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in values.keys() {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "Unknown subtitle_alignment saved default field {key:?}. It reads {}.",
                SAVED_DEFAULT_FIELDS.join(", ")
            ));
        }
    }
    config_of(&Value::Object(values.clone()))?;
    Ok(())
}