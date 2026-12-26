//! NLE project interchange export, validation, and import.
//!
//! A Disc Library sequence exchanges with editing and finishing tools through
//! pure-Rust writers, readers, and semantic verifiers across nine interchange
//! formats: CMX 3600 EDL, XMEML, FCPXML 1.15 (with legacy 1.14/1.13/1.12/1.11
//! support), binary AAF (AMWA AAF over MS-CFB), binary OMF (OMFI 2.1 Bento
//! 1.0d5), DRT timeline archive, OpenTimelineIO (OTIO), ALE metadata table,
//! and ASC CDL 1.2.
//!
//! Every linked reel is probed directly from its container header (MP4, MOV,
//! M4A, MKV, WebM, AVI, MXF, WAV, AIFF, ASF) on the shared bounded CPU pool,
//! preserving exact rational source frame rates, per-reel source timecode
//! clocks, sequence timebases, retime curves, multi-lane track placement,
//! transitions, markers, and ASC CDL color decisions.

mod binary_formats;
mod probe;
mod text_formats;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::media_pipeline::compute::{parallel_map, ComputeTopology};
use crate::media_pipeline::types::MemoryPolicy;
use crate::memory_budget::{shared_policy, ResourceMode};
use crate::timeline_edl::{Rational, Timebase, Timecode};

type R<T> = Result<T, String>;

/// The interchange formats this module writes and imports.
pub const FORMATS: [&str; 9] = [
    "edl", "xmeml", "fcpxml", "aaf", "omf", "drt", "otio", "ale", "cdl",
];

/// The format an export uses when the request names none.
pub const DEFAULT_FORMAT: &str = "xmeml";

/// The sequence frame rate an export uses when the request names none, written
/// as an exact fraction.
pub const DEFAULT_TIMEBASE: &str = "30000/1001";

/// Whether a sequence drops frame numbers when the request says nothing.
///
/// A dropping clock exists only on a 30 or a 60 grid, so the wish a request
/// carries is intersected with the grid's own clock. On any other rate the
/// sequence runs non-drop, because there is no dropped frame number to skip.
pub const DEFAULT_DROP_FRAME: bool = true;

/// Whether chapter and cue markers travel with the sequence.
pub const DEFAULT_INCLUDE_MARKERS: bool = true;

/// The text put in front of every reel name when the request names none.
pub const DEFAULT_REEL_PREFIX: &str = "";

/// Whether the text/XML/JSON documents are indented for a person to read.
pub const DEFAULT_PRETTY_PRINT: bool = true;

/// Default FCPXML schema emitted when the request does not select a legacy tag.
pub const DEFAULT_FCPXML_VERSION: &str = "1.15";

/// Supported FCPXML export schema tags (newest ceiling first).
pub const SUPPORTED_FCPXML_VERSIONS: [&str; 5] = ["1.15", "1.14", "1.13", "1.12", "1.11"];

/// The file extension one format is written with.
pub fn extension(format: &str) -> Option<&'static str> {
    match format {
        "edl" => Some("edl"),
        "xmeml" => Some("xml"),
        "fcpxml" => Some("fcpxml"),
        "aaf" => Some("aaf"),
        "omf" => Some("omf"),
        "drt" => Some("drt"),
        "otio" => Some("otio"),
        "ale" => Some("ale"),
        "cdl" => Some("cdl"),
        _ => None,
    }
}

/// The document one format produces, in the words a person reads.
fn description(format: &str) -> &'static str {
    match format {
        "edl" => "CMX 3600 edit decision list",
        "xmeml" => "XMEML sequence",
        "fcpxml" => "FCPXML 1.15 project",
        "aaf" => "Advanced Authoring Format (MS-CFB binary)",
        "omf" => "Open Media Framework Interchange (OMFI 2.1 Bento)",
        "drt" => "DRT timeline archive",
        "otio" => "OpenTimelineIO timeline",
        "ale" => "ALE metadata table",
        "cdl" => "ASC CDL 1.2 color decision list",
        _ => "unknown format",
    }
}

/// What one format carries out of a sequence.
fn carries(format: &str) -> &'static [&'static str] {
    match format {
        "edl" => &[
            "title",
            "frame count mode",
            "single video track and up to four audio channels (A, A2, AA, AUD 3 4)",
            "source reel clocks and record timecodes",
            "constant speed M2 motion effects",
            "clip name, source rate, conform strategy, and location comments",
        ],
        "xmeml" => &[
            "sequence name, duration, rate, and timecode",
            "multi-track video and audio tracks with channel mapping",
            "linked video/audio clip items with native file rates",
            "Time Remap speed curves and keyframes",
            "transitions, chapter and cue markers, and ASC CDL metadata",
        ],
        "fcpxml" => &[
            "FCPXML 1.15 project (with optional 1.14/1.13/1.12/1.11 compatibility)",
            "sequence and per-reel format resources with linked/offline status",
            "primary storyline spine with anchored multi-lane video and audio clips",
            "mixed-rate conform-rate (including 90/100/119.88/120 fps) and exact rational timeMap retiming",
            "audio channel sources, transitions, chapter markers, and cues",
        ],
        "aaf" => &[
            "MS-CFB structured storage container with AMWA AAF root CLSID",
            "CompositionMob and per-reel SourceMobs with NetworkLocators",
            "multi-track TimelineMobSlots, SourceClips, Fillers, and speed OperationGroups",
            "mixed-rate source edit rates, transitions, EventMobSlot markers, and CDL metadata",
        ],
        "omf" => &[
            "Bento 1.0d5 binary container with compressed TOC stream and 24-byte container label",
            "OMFI 2.1 Header, ClassDictionary, DataDefinitions, CompositionMob, and SourceMobs",
            "multi-track MobSlots, TrackDescriptions, Sequences, SourceClips, Fillers, transitions, and attributes",
        ],
        "drt" => &[
            "ZIP timeline archive with project manifest, MediaPool, and SeqContainer XML",
            "multi-track video/audio clips, mixed-rate media, retimes, transitions, markers, and CDL",
            "embedded OpenTimelineIO companion",
        ],
        "otio" => &[
            "OpenTimelineIO Timeline.1 stack and multi-track video/audio tracks",
            "Clip.2 source ranges in reel native rate with ExternalReference/MissingReference",
            "LinearTimeWarp and variable speed effects, transitions, markers, and CDL metadata",
        ],
        "ale" => &[
            "ALE Heading, Column, and Data sections",
            "per-clip reel, source and record timecodes, frame rates, track map, speed, and paths",
            "inline ASC CDL SOP and saturation columns",
        ],
        "cdl" => &[
            "ASC CDL 1.2 ColorDecisionList XML (urn:ASC:CDL:v1.2)",
            "per-clip SOPNode (Slope, Offset, Power) and SatNode (Saturation)",
        ],
        _ => &[],
    }
}

/// The formats, their extensions and what each one carries.
pub fn formats() -> R<Value> {
    let mut list = Vec::new();
    for format in FORMATS {
        let mut entry = Map::new();
        entry.insert("format".to_owned(), Value::String((*format).to_owned()));
        entry.insert(
            "extension".to_owned(),
            Value::String(extension(format).unwrap_or("txt").to_owned()),
        );
        entry.insert(
            "description".to_owned(),
            Value::String(description(format).to_owned()),
        );
        entry.insert(
            "binary".to_owned(),
            Value::Bool(matches!(format, "aaf" | "omf" | "drt")),
        );
        entry.insert("importable".to_owned(), Value::Bool(true));
        entry.insert(
            "carries".to_owned(),
            Value::Array(
                carries(format)
                    .iter()
                    .map(|text| Value::String((*text).to_owned()))
                    .collect(),
            ),
        );
        list.push(Value::Object(entry));
    }
    let mut out = Map::new();
    out.insert("action".to_owned(), Value::String("formats".to_owned()));
    out.insert("formats".to_owned(), Value::Array(list));
    out.insert(
        "default_format".to_owned(),
        Value::String(DEFAULT_FORMAT.to_owned()),
    );
    out.insert(
        "fcpxml_default_schema".to_owned(),
        Value::String(DEFAULT_FCPXML_VERSION.to_owned()),
    );
    Ok(Value::Object(out))
}

// ---------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------

/// The sequence one export writes: its grid, its cuts, transitions and markers.
#[derive(Clone, Debug)]
pub struct Spec {
    /// The name of the sequence, also the document title.
    pub title: String,
    /// The frame grid every record position is measured on.
    pub timebase: Timebase,
    /// Whether the sequence clock skips frame numbers.
    pub drop_frame: bool,
    /// The reels the sequence cuts, keyed by the name the document carries.
    pub reels: BTreeMap<String, ReelSpec>,
    /// The cuts, in the order they are written.
    pub clips: Vec<ClipSpec>,
    /// The transitions over the sequence.
    pub transitions: Vec<TransitionSpec>,
    /// The chapter and cue markers over the sequence.
    pub markers: Vec<MarkerSpec>,
    /// Whether markers travel with the sequence.
    pub include_markers: bool,
    /// The text put in front of every reel name in the document.
    pub reel_prefix: String,
    /// Whether the text/XML/JSON documents are indented.
    pub pretty_print: bool,
    /// FCPXML schema tag ("1.15" default, or legacy "1.14", "1.13", "1.12", "1.11").
    pub fcpxml_version: String,
    /// Optional explicit CMX 3600 EDL track selection conform strategy.
    pub edl_tracks: Option<EdlTrackSelection>,
}

/// Explicit CMX 3600 EDL track selection (for conforming multi-track timelines).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdlTrackSelection {
    pub video_track: Option<u32>,
    pub audio_tracks: Vec<u32>,
}

/// One reel the sequence cuts.
#[derive(Clone, Debug, Default)]
pub struct ReelSpec {
    /// The real media file behind the reel, when one is named.
    pub path: Option<PathBuf>,
    /// The picture width, required when no file is named (unless audio-only).
    pub width: Option<u32>,
    /// The picture height, required when no file is named (unless audio-only).
    pub height: Option<u32>,
    /// The picture frame rate, required when no file is named (unless audio-only).
    pub frame_rate: Option<String>,
    /// Optional explicit source timecode rate (defaults to `frame_rate`).
    pub timecode_rate: Option<String>,
    /// Optional explicit source timecode drop-frame flag.
    pub drop_frame: Option<bool>,
    /// Optional media start timecode (defaults to 00:00:00:00).
    pub start_timecode: Option<Timecode>,
    /// The running length in seconds, required when no file is named.
    pub duration: Option<String>,
    /// The sound tracks, required when no file is named.
    pub audio: Vec<AudioSpec>,
}

/// One sound track of a reel.
#[derive(Clone, Debug)]
pub struct AudioSpec {
    /// The number of channels the track carries.
    pub channels: u32,
    /// The sound sample rate in hertz.
    pub sample_rate: u32,
    /// The number of bits per sound sample, when it is known.
    pub bit_depth: Option<u32>,
}

/// One retime mapping point requested on a clip.
#[derive(Clone, Debug)]
pub struct RetimePointSpec {
    pub record_offset: String,
    pub source_time: String,
    pub interp: String,
}

/// Optional explicit retime specification on a clip.
#[derive(Clone, Debug)]
pub struct RetimeSpec {
    pub speed: Option<Rational>,
    pub frame_sampling: String,
    pub preserves_pitch: bool,
    pub keyframes: Vec<RetimePointSpec>,
}

/// Optional ASC CDL 1.2 color decision parameters on a clip.
#[derive(Clone, Debug, PartialEq)]
pub struct ColorGrade {
    pub slope: [f64; 3],
    pub offset: [f64; 3],
    pub power: [f64; 3],
    pub saturation: f64,
    pub description: Option<String>,
}

impl Default for ColorGrade {
    fn default() -> Self {
        Self {
            slope: [1.0, 1.0, 1.0],
            offset: [0.0, 0.0, 0.0],
            power: [1.0, 1.0, 1.0],
            saturation: 1.0,
            description: None,
        }
    }
}

/// One cut in the sequence.
#[derive(Clone, Debug)]
pub struct ClipSpec {
    /// The name the document gives the cut.
    pub name: String,
    /// The reel the cut comes from.
    pub reel: String,
    /// The one-based video track the cut lands on, when it carries picture.
    pub video_track: Option<u32>,
    /// The one-based audio track the cut lands on, when it carries sound.
    pub audio_track: Option<u32>,
    /// The one-based sound channels the cut uses.
    pub channels: Vec<u32>,
    /// The first frame taken from the source (measured on the reel's source clock).
    pub source_in: Timecode,
    /// Whether source_in used drop-frame semicolon notation.
    pub source_in_df_sep: bool,
    /// The first frame after the last frame taken from the source (on the reel's source clock).
    pub source_out: Timecode,
    /// Whether source_out used drop-frame semicolon notation.
    pub source_out_df_sep: bool,
    /// The first frame the cut occupies on the sequence.
    pub record_in: Timecode,
    /// The first frame after the last frame the cut occupies, derived from the
    /// source span and speed when the request does not name it.
    pub record_out: Option<Timecode>,
    /// Optional explicit speed or retime specification.
    pub retime: Option<RetimeSpec>,
    /// Mixed-rate conform policy: `"real_time"` (default) or `"rate_scale"`.
    pub conform: String,
    /// Optional ASC CDL grade on this clip.
    pub cdl: Option<ColorGrade>,
    /// Optional clip comment/note.
    pub comment: Option<String>,
}

/// One transition requested on a track.
#[derive(Clone, Debug)]
pub struct TransitionSpec {
    pub kind: String,
    pub track_kind: String,
    pub track: u32,
    pub at: Timecode,
    pub duration: Timecode,
    pub alignment: String,
}

/// One chapter or cue marker over the sequence.
#[derive(Clone, Debug)]
pub struct MarkerSpec {
    /// The name the document gives the marker.
    pub name: String,
    /// Whether the marker is a chapter or a cue.
    pub kind: String,
    /// The first frame the marker sits on.
    pub record_in: Timecode,
    /// The length of the marker, written as a clock reading.
    pub duration: Option<Timecode>,
    /// The note carried with the marker.
    pub comment: Option<String>,
}

/// The name of a JSON value's kind, for a refusal that says what arrived.
fn kind_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "nothing",
        Value::Bool(_) => "a switch",
        Value::Number(_) => "a number",
        Value::String(_) => "a name",
        Value::Array(_) => "a list",
        Value::Object(_) => "an object",
    }
}

/// Reads one field of a request object, or reports what was expected.
fn field<'a>(value: &'a Value, key: &str) -> R<&'a Value> {
    value
        .get(key)
        .filter(|found| !found.is_null())
        .ok_or_else(|| format!("the request carries no {key:?}"))
}

/// Reads a required string field.
fn want_text(value: &Value, key: &str) -> R<String> {
    let found = field(value, key)?;
    found
        .as_str()
        .map(str::to_owned)
        .ok_or_else(|| format!("{key:?} must be a name or a path, not {}", kind_of(found)))
}

/// Reads an optional string field.
fn optional_text(value: &Value, key: &str) -> R<Option<String>> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(other) => Err(format!(
            "{key:?} must be a name or a path, not {}",
            kind_of(other)
        )),
    }
}

/// Reads a required whole number field.
fn want_count(value: &Value, key: &str) -> R<u64> {
    let found = field(value, key)?;
    found
        .as_u64()
        .ok_or_else(|| format!("{key:?} must be a whole number, not {}", kind_of(found)))
}

/// Reads an optional whole number field.
fn optional_count(value: &Value, key: &str) -> R<Option<u64>> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(found) => found
            .as_u64()
            .map(Some)
            .ok_or_else(|| format!("{key:?} must be a whole number, not {}", kind_of(found))),
    }
}

/// Reads an optional switch field.
fn optional_flag(value: &Value, key: &str) -> R<Option<bool>> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(found) => found
            .as_bool()
            .map(Some)
            .ok_or_else(|| format!("{key:?} must be a switch, not {}", kind_of(found))),
    }
}

/// Reads an optional field that names a track, a channel or a bit depth.
fn optional_small(value: &Value, key: &str) -> R<Option<u32>> {
    match optional_count(value, key)? {
        None => Ok(None),
        Some(count) => u32::try_from(count)
            .map(Some)
            .map_err(|_| format!("{key:?} names {count}, which does not fit the document")),
    }
}

/// Reads a required list of objects.
fn want_list(value: &Value, key: &str) -> R<Vec<Value>> {
    let found = field(value, key)?;
    found
        .as_array()
        .cloned()
        .ok_or_else(|| format!("{key:?} must be a list, not {}", kind_of(found)))
}

/// Reads a whole number out of a field of a frame rate.
fn parse_whole(text: &str, what: &str) -> R<i64> {
    if text.is_empty() || !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("{what} {text:?} is not a whole number"));
    }
    text.parse::<i64>()
        .map_err(|_| format!("{what} {text:?} is not a whole number"))
}

/// Reads one frame rate, written as an exact fraction or as a decimal.
///
/// The SMPTE labels 23.976, 23.98, 29.97 and 59.94 name the rates that divide a
/// whole number by 1001, so they resolve to those exact fractions rather than
/// to the decimal they are printed with.
pub fn parse_rate(text: &str) -> R<Rational> {
    parse_quantity(text, true)
}

pub(crate) fn parse_quantity(text: &str, rate_label: bool) -> R<Rational> {
    let text = text.trim();
    if text.is_empty() {
        return Err("the frame rate is empty".to_owned());
    }
    if let Some((numerator, denominator)) = text.split_once('/') {
        let numerator = parse_whole(numerator.trim(), "the frame rate numerator")?;
        let denominator = parse_whole(denominator.trim(), "the frame rate denominator")?;
        if denominator == 0 {
            return Err("the frame rate denominator is zero".to_owned());
        }
        let rate = Rational::checked_new(numerator, denominator)
            .ok_or_else(|| format!("the frame rate {text:?} does not fit"))?;
        if rate.is_zero() || rate.is_negative() {
            return Err(format!("the frame rate {text:?} is not above zero"));
        }
        return Ok(rate);
    }
    let (whole, fraction) = match text.split_once('.') {
        Some((whole, fraction)) => (whole, fraction.trim_end_matches('0')),
        None => (text, ""),
    };
    if fraction.is_empty() {
        let rate = Rational::from_int(parse_whole(whole, "the frame rate")?);
        if rate.is_zero() {
            return Err(format!("the frame rate {text:?} is not above zero"));
        }
        return Ok(rate);
    }
    let labelled = match whole {
        "23" if fraction == "976" || fraction == "98" => Some((24000, 1001)),
        "29" if fraction == "97" => Some((30000, 1001)),
        "59" if fraction == "94" => Some((60000, 1001)),
        _ => None,
    };
    if let Some((numerator, denominator)) = labelled.filter(|_| rate_label) {
        return Ok(Rational::new(numerator, denominator));
    }
    let scale = 10_i64.checked_pow(fraction.len() as u32).ok_or_else(|| {
        format!("the frame rate {text:?} carries more decimal places than the grid holds")
    })?;
    let digits = format!("{whole}{fraction}");
    let numerator = parse_whole(&digits, "the frame rate")?;
    let rate = Rational::checked_new(numerator, scale)
        .ok_or_else(|| format!("the frame rate {text:?} does not fit"))?;
    if rate.is_zero() || rate.is_negative() {
        return Err(format!("the frame rate {text:?} is not above zero"));
    }
    Ok(rate)
}

/// Parses a non-negative rational value (allowing 0, fractions, decimals, or trailing `s`).
pub(crate) fn parse_non_negative_rational(text: &str) -> R<Rational> {
    let t = text.trim().trim_end_matches('s').trim();
    if t == "0" || t == "0.0" {
        return Ok(Rational::from_int(0));
    }
    if let Some((n, d)) = t.split_once('/') {
        let num = parse_whole(n.trim(), "numerator")?;
        let den = parse_whole(d.trim(), "denominator")?;
        if den == 0 {
            return Err(format!("{text:?} divides by zero"));
        }
        return Rational::checked_new(num, den).ok_or_else(|| format!("{text:?} does not fit"));
    }
    parse_quantity(t, false)
}

/// Parses a playback speed ratio from a JSON string (`"50%"`, `"0.5"`, `"1/2"`, `"2"`) or number.
fn parse_speed_value(value: &Value) -> R<Rational> {
    match value {
        Value::String(s) => {
            let trimmed = s.trim();
            if let Some(pct) = trimmed.strip_suffix('%') {
                let raw = parse_quantity(pct.trim(), false)?;
                raw.checked_div(&Rational::from_int(100))
                    .ok_or_else(|| format!("speed {s:?} does not fit"))
            } else {
                parse_quantity(trimmed, false)
            }
        }
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                if u == 0 {
                    return Err("speed must be above zero".to_owned());
                }
                Ok(Rational::from_int(
                    i64::try_from(u).map_err(|_| "speed does not fit")?,
                ))
            } else if let Some(f) = n.as_f64() {
                if !f.is_finite() || f <= 0.0 {
                    return Err("speed must be a finite number above zero".to_owned());
                }
                let formatted = format!("{f:.6}");
                parse_quantity(&formatted, false)
            } else {
                Err("speed must be above zero".to_owned())
            }
        }
        other => Err(format!(
            "speed must be a number or ratio string, not {}",
            kind_of(other)
        )),
    }
}

/// Builds the frame grid one frame rate names.
pub fn parse_timebase(text: &str) -> R<Timebase> {
    let rate = parse_rate(text)?;
    let timebase = Timebase::new(rate);
    if rate.den().checked_mul(60).is_none() || timebase.nominal_rate().is_none() {
        return Err(format!("No sequence clock for frame rate {text:?}"));
    }
    Ok(timebase)
}

/// Only standing preferences belong to the settings document. A saved
/// operation must never supply a destination, media or an action.
pub fn validate_defaults(fields: &Map<String, Value>) -> R<()> {
    for (key, value) in fields {
        match key.as_str() {
            "format" if value.as_str().is_some_and(|s| FORMATS.contains(&s)) => {}
            "timebase" => {
                parse_timebase(value.as_str().ok_or("Expected a sequence frame rate")?)?;
            }
            "drop_frame" | "include_markers" | "pretty_print" if value.is_boolean() => {}
            "reel_prefix" if value.is_string() => {}
            "fcpxml_version"
                if value
                    .as_str()
                    .is_some_and(|s| SUPPORTED_FCPXML_VERSIONS.contains(&s)) => {}
            _ => return Err(format!("Invalid nle_export default {key:?}: {value}")),
        }
    }
    Ok(())
}

fn optional_list<'a>(value: &'a Value, key: &str) -> R<&'a [Value]> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(&[]),
        Some(Value::Array(list)) => Ok(list),
        Some(other) => Err(format!("{key:?} must be a list, not {}", kind_of(other))),
    }
}

/// Reads one clock reading out of a request, also reporting whether semicolon drop-frame
/// notation was used.
fn read_timecode_with_sep(value: &Value, key: &str) -> R<(Timecode, bool)> {
    let found = field(value, key)?;
    let text = found
        .as_str()
        .ok_or_else(|| format!("{key:?} must be a clock reading, not {}", kind_of(found)))?;
    let tc = Timecode::parse(text).map_err(|e| format!("{key:?} {text:?}: {e}"))?;
    Ok((tc, text.contains(';')))
}

/// Reads one clock reading out of a request.
fn read_timecode(value: &Value, key: &str) -> R<Timecode> {
    read_timecode_with_sep(value, key).map(|(tc, _)| tc)
}

/// Reads one clock reading out of an optional field.
fn optional_timecode(value: &Value, key: &str) -> R<Option<Timecode>> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(found) => {
            let text = found.as_str().ok_or_else(|| {
                format!("{key:?} must be a clock reading, not {}", kind_of(found))
            })?;
            Timecode::parse(text)
                .map(Some)
                .map_err(|e| format!("{key:?} {text:?}: {e}"))
        }
    }
}

fn check_clock_on(timebase: Timebase, drop_frame: bool, reading: Timecode) -> R<i64> {
    let nominal = timebase.nominal_rate().ok_or("No clock for frame rate")?;
    if reading.frames >= nominal {
        return Err(format!(
            "{} exceeds the {nominal} fps clock",
            reading.to_text(drop_frame)
        ));
    }
    let index = timebase
        .index_with(reading, drop_frame)
        .map_err(|e| e.to_string())?;
    index
        .checked_mul(timebase.fps().den())
        .and_then(|n| n.checked_mul(2))
        .ok_or("The clock reading exceeds the document time range")?;
    Ok(index)
}

/// Builds a sequence from a request, refusing everything the document cannot
/// carry.
pub fn spec(value: &Value) -> R<Spec> {
    let title = optional_text(value, "title")?
        .filter(|text| !text.trim().is_empty())
        .unwrap_or_else(|| "Sequence".to_owned());
    let timebase_text =
        optional_text(value, "timebase")?.unwrap_or_else(|| DEFAULT_TIMEBASE.to_owned());
    let timebase = parse_timebase(&timebase_text)
        .map_err(|e| format!("the sequence frame rate {timebase_text:?}: {e}"))?;
    let drop_frame =
        optional_flag(value, "drop_frame")?.unwrap_or(DEFAULT_DROP_FRAME) && timebase.drop_frame();
    let include_markers =
        optional_flag(value, "include_markers")?.unwrap_or(DEFAULT_INCLUDE_MARKERS);
    let reel_prefix =
        optional_text(value, "reel_prefix")?.unwrap_or_else(|| DEFAULT_REEL_PREFIX.to_owned());
    let pretty_print = optional_flag(value, "pretty_print")?.unwrap_or(DEFAULT_PRETTY_PRINT);
    let fcpxml_version =
        optional_text(value, "fcpxml_version")?.unwrap_or_else(|| DEFAULT_FCPXML_VERSION.to_owned());
    if !SUPPORTED_FCPXML_VERSIONS.contains(&fcpxml_version.as_str()) {
        return Err(format!(
            "unsupported fcpxml_version {fcpxml_version:?}; use one of {}",
            SUPPORTED_FCPXML_VERSIONS.join(", ")
        ));
    }
    let edl_tracks = match value.get("edl_tracks") {
        None | Some(Value::Null) => None,
        Some(obj) if obj.is_object() => {
            let video_track = optional_small(obj, "video_track")?;
            if video_track == Some(0) {
                return Err("edl_tracks.video_track must be at least 1".to_owned());
            }
            let mut audio_tracks = Vec::new();
            for item in optional_list(obj, "audio_tracks")? {
                let t = item
                    .as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .filter(|&v| v > 0)
                    .ok_or("edl_tracks.audio_tracks entries must be positive integers")?;
                if !audio_tracks.contains(&t) {
                    audio_tracks.push(t);
                }
            }
            if video_track.is_none() && audio_tracks.is_empty() {
                return Err("edl_tracks must select at least one video or audio track".to_owned());
            }
            Some(EdlTrackSelection {
                video_track,
                audio_tracks,
            })
        }
        Some(other) => {
            return Err(format!(
                "edl_tracks must be an object, not {}",
                kind_of(other)
            ))
        }
    };

    let mut reels = BTreeMap::new();
    let mut insert = |name: &str, entry: &Value| -> R<()> {
        if name.trim().is_empty() || !entry.is_object() {
            return Err("Every reel needs a name and a media description".into());
        }
        if reels.insert(name.to_owned(), reel_spec(entry)?).is_some() {
            return Err(format!("Duplicate reel {name:?}"));
        }
        Ok(())
    };
    match value.get("reels") {
        Some(Value::Object(entries)) => {
            for (name, entry) in entries {
                insert(name, entry)?;
            }
        }
        Some(Value::Array(rows)) => {
            for entry in rows {
                insert(&want_text(entry, "reel")?, entry)?;
            }
        }
        None | Some(Value::Null) => {}
        _ => return Err("Expected a reel map or list of named reels".into()),
    }

    let mut clips = Vec::new();
    for entry in want_list(value, "clips")? {
        let clip = clip_spec(&entry)?;
        // Record points are validated immediately against the sequence clock;
        // source points are validated against each reel's resolved source clock in `resolve`.
        check_clock_on(timebase, drop_frame, clip.record_in)?;
        if let Some(rec_out) = clip.record_out {
            check_clock_on(timebase, drop_frame, rec_out)?;
        }
        clips.push(clip);
    }
    if clips.is_empty() {
        return Err("the sequence carries no cuts".to_owned());
    }

    let mut transitions = Vec::new();
    for entry in optional_list(value, "transitions")? {
        let tr = transition_spec(entry)?;
        check_clock_on(timebase, drop_frame, tr.at)?;
        check_clock_on(timebase, drop_frame, tr.duration)?;
        transitions.push(tr);
    }

    let mut markers = Vec::new();
    for entry in optional_list(value, "markers")? {
        let marker = marker_spec(entry)?;
        if include_markers {
            check_clock_on(timebase, drop_frame, marker.record_in)?;
            if let Some(duration) = marker.duration {
                check_clock_on(timebase, drop_frame, duration)?;
            }
        }
        markers.push(marker);
    }

    Ok(Spec {
        title,
        timebase,
        drop_frame,
        reels,
        clips,
        transitions,
        markers,
        include_markers,
        reel_prefix,
        pretty_print,
        fcpxml_version,
        edl_tracks,
    })
}

/// Reads one reel.
fn reel_spec(value: &Value) -> R<ReelSpec> {
    let path = optional_text(value, "path")?.map(PathBuf::from);
    let width = optional_small(value, "width")?;
    let height = optional_small(value, "height")?;
    let frame_rate = optional_text(value, "frame_rate")?;
    let timecode_rate = optional_text(value, "timecode_rate")?;
    let drop_frame = optional_flag(value, "drop_frame")?;
    let start_timecode = optional_timecode(value, "start_timecode")?;
    let duration = optional_text(value, "duration")?;
    let mut audio = Vec::new();
    for entry in optional_list(value, "audio")? {
        if !entry.is_object() {
            return Err(format!(
                "a sound track must be an object, not {}",
                kind_of(entry)
            ));
        }
        let channels = want_count(entry, "channels")?;
        if channels == 0 {
            return Err("a sound track carries no channels".to_owned());
        }
        let sample_rate = want_count(entry, "sample_rate")?;
        if sample_rate == 0 {
            return Err("a sound track carries no sample rate".to_owned());
        }
        audio.push(AudioSpec {
            channels: u32::try_from(channels)
                .map_err(|_| "a sound track carries more channels than the grid holds")?,
            sample_rate: u32::try_from(sample_rate)
                .map_err(|_| "a sound sample rate does not fit the grid")?,
            bit_depth: optional_small(entry, "bit_depth")?,
        });
    }
    Ok(ReelSpec {
        path,
        width,
        height,
        frame_rate,
        timecode_rate,
        drop_frame,
        start_timecode,
        duration,
        audio,
    })
}

fn parse_triple(value: &Value, key: &str, default: [f64; 3], positive: bool) -> R<[f64; 3]> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Array(items)) if items.len() == 3 => {
            let mut out = [0.0; 3];
            for (i, item) in items.iter().enumerate() {
                let v = item
                    .as_f64()
                    .filter(|v| v.is_finite())
                    .ok_or_else(|| format!("cdl.{key}[{i}] must be a finite number"))?;
                if positive && v <= 0.0 {
                    return Err(format!("cdl.{key}[{i}] must be greater than zero"));
                }
                out[i] = v;
            }
            Ok(out)
        }
        _ => Err(format!("cdl.{key} must be a 3-element array [R, G, B]")),
    }
}

fn parse_cdl_spec(value: &Value) -> R<ColorGrade> {
    if !value.is_object() {
        return Err(format!("cdl must be an object, not {}", kind_of(value)));
    }
    let slope = parse_triple(value, "slope", [1.0, 1.0, 1.0], true)?;
    let offset = parse_triple(value, "offset", [0.0, 0.0, 0.0], false)?;
    let power = parse_triple(value, "power", [1.0, 1.0, 1.0], true)?;
    let saturation = match value.get("saturation") {
        None | Some(Value::Null) => 1.0,
        Some(v) => v
            .as_f64()
            .filter(|n| n.is_finite() && *n >= 0.0)
            .ok_or("cdl.saturation must be a finite number of zero or more")?,
    };
    let description = optional_text(value, "description")?;
    Ok(ColorGrade {
        slope,
        offset,
        power,
        saturation,
        description,
    })
}

fn parse_retime_spec(clip_val: &Value) -> R<Option<RetimeSpec>> {
    let top_speed = match clip_val.get("speed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_speed_value(v)?),
    };
    let Some(retime_val) = clip_val.get("retime").filter(|v| !v.is_null()) else {
        return Ok(top_speed.map(|speed| RetimeSpec {
            speed: Some(speed),
            frame_sampling: "floor".to_owned(),
            preserves_pitch: true,
            keyframes: Vec::new(),
        }));
    };
    if !retime_val.is_object() {
        return Err(format!(
            "retime must be an object, not {}",
            kind_of(retime_val)
        ));
    }
    let inner_speed = match retime_val.get("speed") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_speed_value(v)?),
    };
    if let (Some(a), Some(b)) = (top_speed, inner_speed) {
        if a != b {
            return Err(format!(
                "clip speed ({a}) contradicts retime.speed ({b})"
            ));
        }
    }
    let speed = top_speed.or(inner_speed);
    let frame_sampling =
        optional_text(retime_val, "frame_sampling")?.unwrap_or_else(|| "floor".to_owned());
    if !matches!(
        frame_sampling.as_str(),
        "floor"
            | "nearest-neighbor"
            | "frame-blending"
            | "optical-flow"
            | "optical-flow-frc"
            | "vsa-motion-blur"
    ) {
        return Err(format!("unsupported frame_sampling {frame_sampling:?}"));
    }
    let preserves_pitch = optional_flag(retime_val, "preserves_pitch")?.unwrap_or(true);
    let mut keyframes = Vec::new();
    for entry in optional_list(retime_val, "keyframes")? {
        if !entry.is_object() {
            return Err("each retime keyframe must be an object".to_owned());
        }
        let record_offset = want_text(entry, "record_offset")?;
        let source_time = want_text(entry, "source_time")?;
        let interp = optional_text(entry, "interp")?.unwrap_or_else(|| "linear".to_owned());
        if !matches!(
            interp.as_str(),
            "linear" | "smooth" | "smooth2" | "hold" | "bezier" | "passthrough"
        ) {
            return Err(format!("unsupported retime interpolation {interp:?}"));
        }
        keyframes.push(RetimePointSpec {
            record_offset,
            source_time,
            interp,
        });
    }
    if !keyframes.is_empty() && keyframes.len() < 2 {
        return Err("retime.keyframes requires at least two mapping points".to_owned());
    }
    Ok(Some(RetimeSpec {
        speed,
        frame_sampling,
        preserves_pitch,
        keyframes,
    }))
}

/// Reads one cut.
fn clip_spec(value: &Value) -> R<ClipSpec> {
    let name = want_text(value, "name")?;
    let reel = want_text(value, "reel")?;
    let video_track = optional_small(value, "video_track")?;
    let audio_track = optional_small(value, "audio_track")?;
    if video_track.is_none() && audio_track.is_none() {
        return Err(format!(
            "the cut {name:?} lands on neither a video nor an audio track"
        ));
    }
    if video_track == Some(0) {
        return Err(format!(
            "the cut {name:?} lands on video track 0, and tracks start at one"
        ));
    }
    if audio_track == Some(0) {
        return Err(format!(
            "the cut {name:?} lands on audio track 0, and tracks start at one"
        ));
    }
    let mut channels = Vec::new();
    for entry in optional_list(value, "channels")? {
        let channel = entry
            .as_u64()
            .ok_or_else(|| format!("a channel must be a whole number, not {}", kind_of(entry)))?;
        if channel == 0 {
            return Err(format!(
                "the cut {name:?} names channel 0, and channels start at one"
            ));
        }
        channels.push(u32::try_from(channel).map_err(|_| "Channel number is too large")?);
    }
    let (source_in, source_in_df_sep) = read_timecode_with_sep(value, "source_in")?;
    let (source_out, source_out_df_sep) = read_timecode_with_sep(value, "source_out")?;
    let record_in = read_timecode(value, "record_in")?;
    let record_out = optional_timecode(value, "record_out")?;
    let retime = parse_retime_spec(value)?;
    let conform = optional_text(value, "conform")?.unwrap_or_else(|| "real_time".to_owned());
    if !matches!(conform.as_str(), "real_time" | "rate_scale") {
        return Err(format!(
            "unsupported conform mode {conform:?}; use \"real_time\" or \"rate_scale\""
        ));
    }
    let cdl = match value.get("cdl") {
        None | Some(Value::Null) => None,
        Some(v) => Some(parse_cdl_spec(v)?),
    };
    let comment = optional_text(value, "comment")?;
    Ok(ClipSpec {
        name,
        reel,
        video_track,
        audio_track,
        channels,
        source_in,
        source_in_df_sep,
        source_out,
        source_out_df_sep,
        record_in,
        record_out,
        retime,
        conform,
        cdl,
        comment,
    })
}

fn transition_spec(value: &Value) -> R<TransitionSpec> {
    if !value.is_object() {
        return Err(format!(
            "a transition must be an object, not {}",
            kind_of(value)
        ));
    }
    let kind = optional_text(value, "kind")?.unwrap_or_else(|| "cross_dissolve".to_owned());
    if !matches!(
        kind.as_str(),
        "cross_dissolve" | "dip_to_black" | "audio_crossfade"
    ) {
        return Err(format!("unsupported transition kind {kind:?}"));
    }
    let track_kind = optional_text(value, "track_kind")?.unwrap_or_else(|| {
        if kind == "audio_crossfade" {
            "audio".to_owned()
        } else {
            "video".to_owned()
        }
    });
    if !matches!(track_kind.as_str(), "video" | "audio") {
        return Err(format!("transition track_kind must be video or audio, not {track_kind:?}"));
    }
    let track = optional_small(value, "track")?.unwrap_or(1);
    if track == 0 {
        return Err("transition track must start at one".to_owned());
    }
    let alignment = optional_text(value, "alignment")?.unwrap_or_else(|| "center".to_owned());
    if !matches!(alignment.as_str(), "center" | "start" | "end") {
        return Err(format!("unsupported transition alignment {alignment:?}"));
    }
    Ok(TransitionSpec {
        kind,
        track_kind,
        track,
        at: read_timecode(value, "at")?,
        duration: read_timecode(value, "duration")?,
        alignment,
    })
}

/// Reads one marker.
fn marker_spec(value: &Value) -> R<MarkerSpec> {
    let name = want_text(value, "name")?;
    let kind = optional_text(value, "kind")?.unwrap_or_else(|| "cue".to_owned());
    if kind != "chapter" && kind != "cue" {
        return Err(format!(
            "the marker {name:?} is neither a chapter nor a cue: {kind:?}"
        ));
    }
    Ok(MarkerSpec {
        name,
        kind,
        record_in: read_timecode(value, "time")?,
        duration: optional_timecode(value, "duration")?,
        comment: optional_text(value, "comment")?,
    })
}

// ---------------------------------------------------------------------------
// The real media behind a reel
// ---------------------------------------------------------------------------

/// The real media behind one reel, read from the file itself or declared offline.
#[derive(Clone, Debug)]
pub struct Reel {
    /// The reel name the document carries.
    pub name: String,
    /// The file the reel was read from, when there is one.
    pub path: Option<PathBuf>,
    /// The picture width (0 for audio-only reels).
    pub width: u32,
    /// The picture height (0 for audio-only reels).
    pub height: u32,
    /// The picture frame rate (or sequence rate for audio-only reels).
    pub frame_rate: Rational,
    /// The source timecode grid for this reel.
    pub source_timebase: Timebase,
    /// Whether this reel's source clock skips frame numbers.
    pub source_drop_frame: bool,
    /// Media start timecode frame index on `source_timebase`.
    pub start_timecode: i64,
    /// The running length of the reel, in seconds.
    pub duration: Rational,
    /// The sound tracks the reel carries.
    pub audio: Vec<AudioTrack>,
    /// Whether the numbers came out of the file.
    pub probed: bool,
    /// Probed container name ("mp4", "mov", "mkv", "webm", "avi", "mxf", "wav", "aiff", "asf")
    /// or "offline" when no file is linked.
    pub container: String,
}

impl Reel {
    pub fn is_linked(&self) -> bool {
        self.path.is_some()
    }

    pub fn is_offline(&self) -> bool {
        self.path.is_none()
    }

    pub fn frame_duration(&self) -> Rational {
        self.source_timebase.frame_duration()
    }

    pub fn start_seconds(&self) -> Rational {
        Rational::from_int(self.start_timecode) * self.frame_duration()
    }

    pub fn clock(&self, frame: i64) -> String {
        self.source_timebase
            .timecode_with(frame, self.source_drop_frame)
            .map(|reading| reading.to_text(self.source_drop_frame))
            .unwrap_or_else(|_| format!("{frame} frames"))
    }
}

/// One sound track of a reel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct AudioTrack {
    /// The number of channels the track carries.
    pub channels: u32,
    /// The sound sample rate in hertz.
    pub sample_rate: u32,
    /// The number of bits per sound sample, when it is known.
    pub bit_depth: Option<u32>,
}

/// Reads the media behind one reel across all supported container formats.
///
/// A reel that names a file is measured from that file: the picture size, the
/// frame rate, the running length and every sound track come out of the
/// container (ISO-BMFF MP4/MOV/M4A, Matroska/WebM, AVI, SMPTE ST 377 MXF,
/// WAVE/BWF, AIFF, ASF). A reel that names no file is marked offline and must
/// state its properties explicitly. Any stated number that contradicts a probed
/// file is refused rather than silently reconciled.
fn read_reel(
    name: &str,
    requested: &ReelSpec,
    seq_timebase: Timebase,
    seq_drop_frame: bool,
) -> R<Reel> {
    let mut probed_width = None;
    let mut probed_height = None;
    let mut probed_rate = None;
    let mut probed_duration = None;
    let mut probed_audio: Vec<AudioTrack> = Vec::new();
    let mut probed_start_tc = None;
    let mut probed_tc_df = None;
    let mut container = "offline".to_owned();

    if let Some(path) = &requested.path {
        let info = probe::probe_media(path)
            .map_err(|e| format!("reel {name:?}: {} could not be read: {e}", path.display()))?;
        container = info.container.to_owned();
        probed_width = info.width;
        probed_height = info.height;
        probed_rate = info.frame_rate;
        probed_duration = info.duration;
        probed_audio = info.audio;
        probed_start_tc = info.start_timecode;
        probed_tc_df = info.timecode_drop_frame;
    }

    let stated_rate = match &requested.frame_rate {
        Some(text) => Some(
            parse_rate(text)
                .map_err(|e| format!("reel {name:?}: the stated frame rate {text:?}: {e}"))?,
        ),
        None => None,
    };
    let stated_duration = match &requested.duration {
        Some(text) => Some(
            parse_quantity(text, false)
                .map_err(|e| format!("reel {name:?}: the stated running length {text:?}: {e}"))?,
        ),
        None => None,
    };

    let audio_only_file = requested.path.is_some()
        && probed_width.is_none()
        && probed_height.is_none()
        && !probed_audio.is_empty();
    let audio_only_offline = requested.path.is_none()
        && requested.width.is_none()
        && requested.height.is_none()
        && !requested.audio.is_empty();
    let is_audio_only = audio_only_file || audio_only_offline;

    let (width, height) = if is_audio_only {
        if requested.width.is_some() || requested.height.is_some() {
            return Err(format!(
                "reel {name:?}: stated picture dimensions on an audio-only reel"
            ));
        }
        (0, 0)
    } else {
        (
            agree(name, "the picture width", requested.width, probed_width)?,
            agree(name, "the picture height", requested.height, probed_height)?,
        )
    };

    let frame_rate = if is_audio_only {
        match (stated_rate, probed_rate) {
            (Some(s), Some(p)) if s != p => {
                return Err(format!(
                    "reel {name:?}: the frame rate is stated as {s:?} and the file carries {p:?}"
                ));
            }
            (Some(s), _) => s,
            (None, Some(p)) => p,
            (None, None) => seq_timebase.fps(),
        }
    } else {
        agree(name, "the frame rate", stated_rate, probed_rate)?
    };
    let duration = agree(name, "the running length", stated_duration, probed_duration)?;

    if (!is_audio_only && (width == 0 || height == 0)) || duration.checked_mul(&frame_rate).is_none()
    {
        return Err(format!("Reel {name:?} has invalid geometry or frame count"));
    }

    let source_timebase = match &requested.timecode_rate {
        Some(text) => parse_timebase(text)
            .map_err(|e| format!("reel {name:?}: timecode_rate {text:?}: {e}"))?,
        None => {
            let tb = Timebase::new(frame_rate);
            if frame_rate.den().checked_mul(60).is_some() && tb.nominal_rate().is_some() {
                tb
            } else {
                seq_timebase
            }
        }
    };
    let source_drop_frame = match requested.drop_frame.or(probed_tc_df) {
        Some(flag) => flag && source_timebase.drop_frame(),
        None => {
            if source_timebase.fps() == seq_timebase.fps() {
                seq_drop_frame && source_timebase.drop_frame()
            } else {
                source_timebase.drop_frame()
            }
        }
    };
    let start_tc_reading = requested.start_timecode.or(probed_start_tc);
    let start_timecode = match start_tc_reading {
        Some(tc) => check_clock_on(source_timebase, source_drop_frame, tc)
            .map_err(|e| format!("reel {name:?}: start_timecode: {e}"))?,
        None => 0,
    };

    let audio = match (probed_audio.is_empty(), requested.audio.is_empty()) {
        (false, true) => probed_audio.clone(),
        (false, false) => {
            for stated in &requested.audio {
                let matched = probed_audio.iter().any(|found| {
                    found.channels == stated.channels
                        && found.sample_rate == stated.sample_rate
                        && (stated.bit_depth.is_none()
                            || found.bit_depth.is_none()
                            || found.bit_depth == stated.bit_depth)
                });
                if !matched {
                    return Err(format!(
                        "reel {name:?}: the file carries no sound track of {} channels at {} hertz",
                        stated.channels, stated.sample_rate
                    ));
                }
            }
            probed_audio.clone()
        }
        (true, false) => requested
            .audio
            .iter()
            .map(|stated| AudioTrack {
                channels: stated.channels,
                sample_rate: stated.sample_rate,
                bit_depth: stated.bit_depth,
            })
            .collect(),
        (true, true) => Vec::new(),
    };

    Ok(Reel {
        name: name.to_owned(),
        path: requested.path.clone(),
        width,
        height,
        frame_rate,
        source_timebase,
        source_drop_frame,
        start_timecode,
        duration,
        audio,
        probed: requested.path.is_some(),
        container,
    })
}

/// Takes the one number a reel states and the file agrees with.
fn agree<T: PartialEq + std::fmt::Debug>(
    reel: &str,
    what: &str,
    stated: Option<T>,
    probed: Option<T>,
) -> R<T> {
    match (stated, probed) {
        (Some(stated), Some(probed)) if stated != probed => Err(format!(
            "reel {reel:?}: {what} is stated as {stated:?} and the file carries {probed:?}"
        )),
        (Some(stated), Some(_)) => Ok(stated),
        (Some(stated), None) => Ok(stated),
        (None, Some(probed)) => Ok(probed),
        (None, None) => Err(format!(
            "reel {reel:?}: {what} is neither stated nor carried by a file"
        )),
    }
}

// ---------------------------------------------------------------------------
// The resolved sequence every writer works from
// ---------------------------------------------------------------------------

/// One resolved point in a clip's retime map.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RetimePoint {
    /// Offset from the start of the clip on the sequence timeline, in exact seconds.
    pub record_offset: Rational,
    /// Exact timestamp inside the source media, in seconds.
    pub source_time: Rational,
    /// Interpolation curve ("linear", "smooth", "smooth2").
    pub interp: String,
}

/// Resolved retime curve mapping clip timeline `[0, record_duration]` to
/// `[source_in_time, source_out_time]`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Retime {
    /// Constant playback speed ratio (`source_span / record_span`) when uniform.
    pub constant_speed: Option<Rational>,
    /// Frame sampling strategy.
    pub frame_sampling: String,
    /// Whether pitch is preserved on retimed audio.
    pub preserves_pitch: bool,
    /// Ordered retime mapping points.
    pub points: Vec<RetimePoint>,
}

/// One cut with every derived number filled in: source points on the reel's
/// native clock and record points on the sequence grid.
#[derive(Clone, Debug)]
pub struct Cut {
    /// The name the document gives the cut.
    pub name: String,
    /// The reel the cut comes from, carrying the reel prefix.
    pub reel: String,
    /// The one-based video track the cut lands on, when it carries picture.
    pub video_track: Option<u32>,
    /// The one-based audio track the cut lands on, when it carries sound.
    pub audio_track: Option<u32>,
    /// The one-based sound channels the cut uses, as the request named them.
    pub channels: Vec<u32>,
    /// The first frame taken from the source, on the reel's source clock.
    pub source_in: i64,
    /// The first frame after the last frame taken from the source, on the reel's source clock.
    pub source_out: i64,
    /// Exact source in timestamp in seconds (`source_in * reel.frame_duration()`).
    pub source_in_time: Rational,
    /// Exact source out timestamp in seconds (`source_out * reel.frame_duration()`).
    pub source_out_time: Rational,
    /// The first frame the cut occupies on the sequence grid.
    pub record_in: i64,
    /// The first frame after the last frame the cut occupies on the sequence grid.
    pub record_out: i64,
    /// Resolved retime curve whenever source time span differs from record time span
    /// or explicit retime keyframes were requested.
    pub retime: Option<Retime>,
    /// Mixed-rate conform policy: `"real_time"` or `"rate_scale"`.
    pub conform: String,
    /// Optional ASC CDL color decision parameters.
    pub cdl: Option<ColorGrade>,
    /// Optional clip comment/note.
    pub comment: Option<String>,
}

impl Cut {
    pub fn record_frames(&self) -> i64 {
        self.record_out - self.record_in
    }

    pub fn source_frames(&self) -> i64 {
        self.source_out - self.source_in
    }

    pub fn source_duration_time(&self) -> Rational {
        self.source_out_time - self.source_in_time
    }
}

/// One resolved transition over the sequence.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Transition {
    pub kind: String,
    pub track_kind: String,
    pub track: u32,
    pub record_in: i64,
    pub duration: i64,
    pub alignment: String,
}

/// One marker with every derived number filled in, in frames on the grid.
#[derive(Clone, Debug)]
pub struct Mark {
    /// The name the document gives the marker.
    pub name: String,
    /// Whether the marker is a chapter rather than a cue.
    pub chapter: bool,
    /// The first frame the marker sits on.
    pub record_in: i64,
    /// The first frame after the last frame the marker covers.
    pub record_out: i64,
    /// The note carried with the marker.
    pub comment: Option<String>,
}

/// The sequence every document is built from, with every number resolved.
#[derive(Clone, Debug)]
pub struct Sequence {
    /// The name of the sequence, also the document title.
    pub title: String,
    /// The frame grid every record position is measured on.
    pub timebase: Timebase,
    /// Whether the sequence clock skips frame numbers.
    pub drop_frame: bool,
    /// Whether text/XML/JSON documents are indented.
    pub pretty: bool,
    /// FCPXML schema tag ("1.15" default, or legacy "1.14", "1.13", "1.12", "1.11").
    pub fcpxml_version: String,
    /// Optional explicit CMX 3600 EDL track selection.
    pub edl_tracks: Option<EdlTrackSelection>,
    /// The reels the sequence cuts, keyed by the name the document carries.
    pub reels: BTreeMap<String, Reel>,
    /// The cuts, in the order they are written.
    pub cuts: Vec<Cut>,
    /// The transitions over the sequence.
    pub transitions: Vec<Transition>,
    /// The chapter and cue markers over the sequence.
    pub marks: Vec<Mark>,
    /// The first frame the sequence occupies.
    pub start: i64,
    /// The first frame after the last frame the sequence occupies.
    pub end: i64,
}

impl Sequence {
    /// The clock reading of one frame index on the sequence grid.
    pub(crate) fn clock(&self, index: i64) -> String {
        self.timebase
            .timecode_with(index, self.drop_frame)
            .map(|reading| reading.to_text(self.drop_frame))
            .unwrap_or_else(|_| format!("{index} frames"))
    }

    /// The number of sound channels one cut carries.
    pub(crate) fn channels(&self, cut: &Cut) -> usize {
        if cut.audio_track.is_none() {
            return 0;
        }
        if !cut.channels.is_empty() {
            return cut.channels.len();
        }
        self.reels
            .get(&cut.reel)
            .and_then(|reel| reel.audio.first())
            .map(|track| track.channels as usize)
            .unwrap_or(0)
    }

    /// The one-based channel numbers one cut carries in a document.
    pub(crate) fn channel_numbers(&self, cut: &Cut) -> Vec<u32> {
        if cut.audio_track.is_none() {
            return Vec::new();
        }
        if !cut.channels.is_empty() {
            return cut.channels.clone();
        }
        let count = self.channels(cut).max(1) as u32;
        (1..=count).collect()
    }
}

fn parse_retime_coord(text: &str, tb: Timebase, df: bool) -> R<Rational> {
    if text.contains(':') || text.contains(';') {
        let tc = Timecode::parse(text).map_err(|e| format!("retime timecode {text:?}: {e}"))?;
        let idx = check_clock_on(tb, df, tc)?;
        Ok(Rational::from_int(idx) * tb.frame_duration())
    } else {
        parse_non_negative_rational(text)
    }
}

/// Builds the sequence every document is written from.
fn resolve(value: &Value) -> R<Sequence> {
    let requested = spec(value)?;
    let policy = shared_policy();
    let memory = match policy.mode {
        ResourceMode::Standard => MemoryPolicy::Standard,
        ResourceMode::Performance => MemoryPolicy::Performance,
        ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    let topology = ComputeTopology::discover_with_memory(
        policy.capacity.system_total,
        Some(policy.system_ceiling()),
        memory,
        false,
    );
    let inputs: Vec<_> = requested.reels.iter().collect();
    let (measured, _) = parallel_map(&topology, "reel measurements", &inputs, |(name, reel)| {
        let written = format!("{}{name}", requested.reel_prefix);
        read_reel(&written, reel, requested.timebase, requested.drop_frame)
            .map(|media| (written, media))
    });
    let reels = measured.into_iter().collect::<R<BTreeMap<_, _>>>()?;

    let seq_frame_dur = requested.timebase.frame_duration();
    let mut cuts = Vec::new();
    for clip in &requested.clips {
        let reel = if requested.reel_prefix.is_empty() {
            clip.reel.clone()
        } else {
            format!("{}{}", requested.reel_prefix, clip.reel)
        };
        let media = reels.get(&reel).ok_or_else(|| {
            format!(
                "the cut {:?} comes from reel {reel:?}, which the request does not describe",
                clip.name
            )
        })?;
        if clip.video_track.is_some() && (media.width == 0 || media.height == 0) {
            return Err(format!(
                "the cut {:?} places audio-only reel {reel:?} on a video track",
                clip.name
            ));
        }
        // Validate source timecodes against the reel's OWN source clock (P1-04).
        let source_df = if media.source_timebase.drop_frame() {
            if requested.reels.get(&clip.reel).and_then(|r| r.drop_frame).is_some() {
                media.source_drop_frame
            } else if clip.source_in_df_sep || clip.source_out_df_sep {
                true
            } else {
                media.source_drop_frame
            }
        } else {
            false
        };
        let source_in = check_clock_on(media.source_timebase, source_df, clip.source_in)
            .map_err(|e| format!("source_in of {:?}: {e}", clip.name))?;
        let source_out = check_clock_on(media.source_timebase, source_df, clip.source_out)
            .map_err(|e| format!("source_out of {:?}: {e}", clip.name))?;
        if source_out <= source_in {
            return Err(format!(
                "the cut {:?} takes {} frames from the source, which is not above zero",
                clip.name,
                source_out - source_in
            ));
        }
        if source_in < media.start_timecode {
            return Err(format!(
                "the cut {:?} starts before reel {reel:?} start timecode",
                clip.name
            ));
        }
        let source_in_time = Rational::from_int(source_in) * media.frame_duration();
        let source_out_time = Rational::from_int(source_out) * media.frame_duration();
        let source_span_time = source_out_time - source_in_time;
        let media_end_time = media.start_seconds() + media.duration;
        if source_out_time > media_end_time {
            return Err(format!(
                "the cut {:?} ends at {source_out_time} seconds on a reel that runs {}",
                clip.name, media_end_time
            ));
        }

        let record_in = check_clock_on(requested.timebase, requested.drop_frame, clip.record_in)
            .map_err(|e| format!("record_in of {:?}: {e}", clip.name))?;
        let explicit_speed = clip.retime.as_ref().and_then(|r| r.speed);
        let record_out = match clip.record_out {
            Some(reading) => {
                check_clock_on(requested.timebase, requested.drop_frame, reading)
                    .map_err(|e| format!("record_out of {:?}: {e}", clip.name))?
            }
            None => {
                let target_dur = if let Some(speed) = explicit_speed {
                    source_span_time
                        .checked_div(&speed)
                        .ok_or("retime speed overflows sequence range")?
                } else if clip.conform == "rate_scale" {
                    Rational::from_int(source_out - source_in) * seq_frame_dur
                } else {
                    source_span_time
                };
                let frames = (target_dur * requested.timebase.fps()).round().max(1);
                record_in + frames
            }
        };
        if record_out <= record_in {
            return Err(format!(
                "the cut {:?} occupies {} frames on the sequence, which is not above zero",
                clip.name,
                record_out - record_in
            ));
        }
        let record_span_time = Rational::from_int(record_out - record_in) * seq_frame_dur;

        // Validate explicit speed against record span when both were given.
        if let Some(speed) = explicit_speed {
            let expected_rec_time = source_span_time
                .checked_div(&speed)
                .ok_or("retime speed overflows sequence range")?;
            let diff_frames = ((expected_rec_time - record_span_time).abs()
                * requested.timebase.fps())
            .to_f64();
            if diff_frames > 0.5001 {
                return Err(format!(
                    "the cut {:?} requests speed {speed} for a {source_span_time}s source range, which contradicts its {record_span_time}s record range",
                    clip.name
                ));
            }
        }

        // Resolve retime mapping whenever source span != record span or keyframes were provided.
        let retime = resolve_cut_retime(
            &clip.name,
            clip.retime.as_ref(),
            source_in_time,
            source_out_time,
            record_span_time,
            requested.timebase,
            requested.drop_frame,
            media.source_timebase,
            source_df,
        )?;

        let carried: u64 = media
            .audio
            .iter()
            .map(|track| u64::from(track.channels))
            .sum();
        for channel in &clip.channels {
            if u64::from(*channel) > carried {
                return Err(format!(
                    "the cut {:?} names channel {channel} and its reel carries {carried}",
                    clip.name
                ));
            }
        }
        cuts.push(Cut {
            name: clip.name.clone(),
            reel,
            video_track: clip.video_track,
            audio_track: clip.audio_track,
            channels: clip.channels.clone(),
            source_in,
            source_out,
            source_in_time,
            source_out_time,
            record_in,
            record_out,
            retime,
            conform: clip.conform.clone(),
            cdl: clip.cdl.clone(),
            comment: clip.comment.clone(),
        });
    }

    // Two cuts on the same track may not overlap.
    for (position, left) in cuts.iter().enumerate() {
        for right in cuts.iter().skip(position + 1) {
            let same = left.video_track.is_some() && left.video_track == right.video_track
                || left.audio_track.is_some() && left.audio_track == right.audio_track;
            if same && left.record_in < right.record_out && right.record_in < left.record_out {
                return Err(format!(
                    "the cuts {:?} and {:?} overlap on the same track",
                    left.name, right.name
                ));
            }
        }
    }

    let start = cuts.iter().map(|cut| cut.record_in).min().unwrap_or(0);
    let end = cuts.iter().map(|cut| cut.record_out).max().unwrap_or(0);

    let mut transitions = Vec::new();
    for tr in &requested.transitions {
        let at = check_clock_on(requested.timebase, requested.drop_frame, tr.at)?;
        let dur = check_clock_on(requested.timebase, requested.drop_frame, tr.duration)?;
        if dur <= 0 {
            return Err("transition duration must be above zero".to_owned());
        }
        let rec_in = match tr.alignment.as_str() {
            "center" => at - dur / 2,
            "end" => at - dur,
            _ => at,
        };
        if rec_in < start || rec_in + dur > end {
            return Err("transition sits outside the sequence range".to_owned());
        }
        transitions.push(Transition {
            kind: tr.kind.clone(),
            track_kind: tr.track_kind.clone(),
            track: tr.track,
            record_in: rec_in,
            duration: dur,
            alignment: tr.alignment.clone(),
        });
    }

    let mut marks = Vec::new();
    if requested.include_markers {
        for marker in &requested.markers {
            let record_in =
                check_clock_on(requested.timebase, requested.drop_frame, marker.record_in)
                    .map_err(|e| format!("the marker {:?}: {e}", marker.name))?;
            if record_in < start || record_in > end {
                return Err(format!(
                    "the marker {:?} sits outside the sequence",
                    marker.name
                ));
            }
            let record_out = match marker.duration {
                Some(covered) => {
                    let frames =
                        check_clock_on(requested.timebase, requested.drop_frame, covered)
                            .map_err(|e| format!("the duration of {:?}: {e}", marker.name))?;
                    if frames <= 0 {
                        return Err(format!(
                            "the marker {:?} covers {} frames, which is not above zero",
                            marker.name, frames
                        ));
                    }
                    record_in + frames
                }
                None => record_in + 1,
            };
            if record_out > end {
                return Err(format!(
                    "the marker {:?} runs past the end of the sequence",
                    marker.name
                ));
            }
            marks.push(Mark {
                name: marker.name.clone(),
                chapter: marker.kind == "chapter",
                record_in,
                record_out,
                comment: marker.comment.clone(),
            });
        }
    }

    Ok(Sequence {
        title: requested.title,
        timebase: requested.timebase,
        drop_frame: requested.drop_frame,
        pretty: requested.pretty_print,
        fcpxml_version: requested.fcpxml_version,
        edl_tracks: requested.edl_tracks,
        reels,
        cuts,
        transitions,
        marks,
        start,
        end,
    })
}

#[allow(clippy::too_many_arguments)]
fn resolve_cut_retime(
    clip_name: &str,
    spec: Option<&RetimeSpec>,
    source_in_time: Rational,
    source_out_time: Rational,
    record_span_time: Rational,
    seq_tb: Timebase,
    seq_df: bool,
    src_tb: Timebase,
    src_df: bool,
) -> R<Option<Retime>> {
    let source_span_time = source_out_time - source_in_time;
    if let Some(rs) = spec {
        if !rs.keyframes.is_empty() {
            let mut points = Vec::with_capacity(rs.keyframes.len());
            for kf in &rs.keyframes {
                let rec_off = parse_retime_coord(&kf.record_offset, seq_tb, seq_df)?;
                let src_t = parse_retime_coord(&kf.source_time, src_tb, src_df)?;
                if rec_off < Rational::from_int(0) || rec_off > record_span_time {
                    return Err(format!(
                        "retime keyframe record_offset {rec_off} on {clip_name:?} sits outside [0, {record_span_time}]"
                    ));
                }
                if src_t < source_in_time || src_t > source_out_time {
                    return Err(format!(
                        "retime keyframe source_time {src_t} on {clip_name:?} sits outside [{source_in_time}, {source_out_time}]"
                    ));
                }
                if let Some(prev) = points.last() {
                    let prev: &RetimePoint = prev;
                    if rec_off <= prev.record_offset {
                        return Err(format!(
                            "retime keyframes on {clip_name:?} must strictly increase in record_offset"
                        ));
                    }
                }
                points.push(RetimePoint {
                    record_offset: rec_off,
                    source_time: src_t,
                    interp: kf.interp.clone(),
                });
            }
            if points[0].record_offset != Rational::from_int(0)
                || points[0].source_time != source_in_time
            {
                return Err(format!(
                    "first retime keyframe on {clip_name:?} must anchor 0s to source_in ({source_in_time}s)"
                ));
            }
            let last = points.last().unwrap();
            if last.record_offset != record_span_time || last.source_time != source_out_time {
                return Err(format!(
                    "last retime keyframe on {clip_name:?} must anchor {record_span_time}s to source_out ({source_out_time}s)"
                ));
            }
            let constant_speed = if points.len() == 2 {
                source_span_time.checked_div(&record_span_time)
            } else {
                // Check whether all segments share one identical slope.
                let first_slope = (points[1].source_time - points[0].source_time)
                    .checked_div(&(points[1].record_offset - points[0].record_offset));
                let uniform = first_slope.is_some_and(|s| {
                    points.windows(2).all(|w| {
                        (w[1].source_time - w[0].source_time)
                            .checked_div(&(w[1].record_offset - w[0].record_offset))
                            == Some(s)
                    })
                });
                if uniform { first_slope } else { None }
            };
            return Ok(Some(Retime {
                constant_speed,
                frame_sampling: rs.frame_sampling.clone(),
                preserves_pitch: rs.preserves_pitch,
                points,
            }));
        }
    }

    if source_span_time != record_span_time {
        let speed = source_span_time
            .checked_div(&record_span_time)
            .ok_or("retime speed overflows")?;
        let frame_sampling = spec
            .map(|r| r.frame_sampling.clone())
            .unwrap_or_else(|| "floor".to_owned());
        let preserves_pitch = spec.map(|r| r.preserves_pitch).unwrap_or(true);
        return Ok(Some(Retime {
            constant_speed: Some(speed),
            frame_sampling,
            preserves_pitch,
            points: vec![
                RetimePoint {
                    record_offset: Rational::from_int(0),
                    source_time: source_in_time,
                    interp: "linear".to_owned(),
                },
                RetimePoint {
                    record_offset: record_span_time,
                    source_time: source_out_time,
                    interp: "linear".to_owned(),
                },
            ],
        }));
    }

    Ok(None)
}

// ---------------------------------------------------------------------------
// A minimal, real XML writer
// ---------------------------------------------------------------------------

pub(crate) struct Doc {
    text: String,
    pretty: bool,
}

impl Doc {
    pub(crate) fn new(pretty: bool) -> Doc {
        Doc {
            text: String::new(),
            pretty,
        }
    }

    pub(crate) fn line(&mut self, depth: usize, fragment: &str) {
        if self.pretty {
            for _ in 0..depth {
                self.text.push_str("  ");
            }
        }
        self.text.push_str(fragment);
        self.text.push('\n');
    }

    pub(crate) fn finish(self) -> Vec<u8> {
        self.text.into_bytes()
    }
}

pub(crate) fn escape_text(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            _ => out.push(character),
        }
    }
    out
}

pub(crate) fn escape_attribute(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            _ => out.push(character),
        }
    }
    out
}

pub(crate) fn attribute(out: &mut String, name: &str, value: &str) {
    let _ = write!(out, " {name}=\"{}\"", escape_attribute(value));
}

pub(crate) fn file_url(path: &Path) -> String {
    let mut out = String::from("file://");
    let path = path.to_string_lossy();
    #[cfg(windows)]
    let path = path.replace('\\', "/");
    let tail: &str = path.as_ref();
    #[cfg(windows)]
    let tail = if let Some(server) = path.strip_prefix("//") {
        server
    } else if path.as_bytes().get(1) == Some(&b':') && path.as_bytes()[0].is_ascii_alphabetic() {
        out.push('/');
        out.push_str(&path[..2]);
        &path[2..]
    } else {
        tail
    };
    for byte in tail.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~' | b'/') {
            out.push(*byte as char);
        } else {
            let _ = write!(out, "%{byte:02X}");
        }
    }
    out
}

pub(crate) fn decode_file_url(url: &str) -> R<String> {
    let rest = url
        .strip_prefix("file://")
        .ok_or_else(|| format!("{url:?} is not a file URL"))?;
    let rest = rest.strip_prefix("localhost").unwrap_or(rest);
    let bytes = rest.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] == b'%' {
            if index + 2 >= bytes.len() {
                return Err(format!("{url:?} ends inside an escape"));
            }
            let high = (bytes[index + 1] as char).to_digit(16);
            let low = (bytes[index + 2] as char).to_digit(16);
            let (Some(high), Some(low)) = (high, low) else {
                return Err(format!("{url:?} carries an escape that is not hexadecimal"));
            };
            out.push((high * 16 + low) as u8);
            index += 3;
        } else {
            out.push(bytes[index]);
            index += 1;
        }
    }
    let decoded = String::from_utf8(out).map_err(|e| format!("{url:?} is not UTF-8: {e}"))?;
    #[cfg(windows)]
    let decoded = if decoded.starts_with('/') && decoded.as_bytes().get(2) == Some(&b':') {
        decoded[1..].replace('/', "\\")
    } else if !decoded.starts_with('/') && decoded.contains('/') {
        format!("\\\\{}", decoded.replace('/', "\\"))
    } else {
        decoded
    };
    Ok(decoded)
}

pub(crate) fn frames_to_seconds(frames: i64, frame_duration: Rational) -> String {
    let seconds = Rational::new(frames, 1)
        .checked_mul(&frame_duration)
        .expect("the frame count fits the document");
    format!("{seconds}s")
}

pub(crate) fn rational_seconds(seconds: Rational) -> String {
    format!("{seconds}s")
}

pub(crate) fn rate_frame_duration(rate: Rational) -> String {
    format!("{}", Rational::new(rate.den(), rate.num()))
}

// ---------------------------------------------------------------------------
// CMX 3600 (P1-02: strict track mapping, AUD 3 4, M2 speed, overlap refusal)
// ---------------------------------------------------------------------------

/// One resolved CMX 3600 EDL event derived from a `Cut`.
#[derive(Clone, Debug)]
struct PlannedEdlEvent {
    cut_index: usize,
    has_video: bool,
    audio_slots: Vec<u32>, // 1-based CMX channels in 1..=4
    primary_track: String, // V, A, A2, AA, A/V, A2/V, AA/V, NONE
    aud_ext: Vec<u32>,     // channels 3 and/or 4 carried via `AUD 3 4`
    m2_speed_fps: Option<f64>,
}

/// Complete CMX 3600 conform plan for a sequence.
#[derive(Clone, Debug)]
pub(crate) struct EdlPlan {
    events: Vec<PlannedEdlEvent>,
    omitted_cuts: usize,
    conform_comment: Option<String>,
}

fn plan_edl(sequence: &Sequence) -> R<EdlPlan> {
    let mut events = Vec::new();
    let mut omitted_cuts = 0usize;
    let conform_comment = sequence.edl_tracks.as_ref().map(|sel| {
        let mut parts = Vec::new();
        if let Some(v) = sel.video_track {
            parts.push(format!("VIDEO V{v}"));
        }
        if !sel.audio_tracks.is_empty() {
            let a = sel
                .audio_tracks
                .iter()
                .map(|t| format!("A{t}"))
                .collect::<Vec<_>>()
                .join(",");
            parts.push(format!("AUDIO {a}"));
        }
        format!("SELECTED_TRACKS {}", parts.join(" "))
    });

    for (cut_index, cut) in sequence.cuts.iter().enumerate() {
        if let Some(retime) = &cut.retime {
            if retime.constant_speed.is_none() {
                return Err(format!(
                    "CMX 3600 EDL cannot represent variable speed ramp on cut {:?}; use xmeml, fcpxml, aaf, drt, or otio",
                    cut.name
                ));
            }
        }

        let (has_video, audio_slots) = if let Some(sel) = &sequence.edl_tracks {
            let has_v = sel.video_track.is_some() && cut.video_track == sel.video_track;
            let mut slots = Vec::new();
            if let Some(at) = cut.audio_track {
                if let Some(pos) = sel.audio_tracks.iter().position(|&t| t == at) {
                    let ch_count = sequence.channels(cut).max(1) as u32;
                    let base = (pos as u32) + 1;
                    for offset in 0..ch_count {
                        let slot = base + offset;
                        if slot > 4 {
                            return Err(format!(
                                "CMX 3600 EDL supports at most 4 audio channels (A1-A4); cut {:?} exceeds channel 4",
                                cut.name
                            ));
                        }
                        slots.push(slot);
                    }
                }
            }
            if !has_v && slots.is_empty() {
                omitted_cuts += 1;
                continue;
            }
            (has_v, slots)
        } else {
            if let Some(v) = cut.video_track {
                if v > 1 {
                    return Err(format!(
                        "CMX 3600 EDL supports only one video track (V1); cut {:?} is on V{v}. Set edl_tracks to choose one track or export as xmeml, fcpxml, aaf, drt, or otio",
                        cut.name
                    ));
                }
            }
            let has_v = cut.video_track == Some(1);
            let mut slots = Vec::new();
            if let Some(at) = cut.audio_track {
                if at > 4 {
                    return Err(format!(
                        "CMX 3600 EDL supports at most 4 audio tracks/channels (A1-A4); cut {:?} is on A{at}. Set edl_tracks or export to a multi-track format",
                        cut.name
                    ));
                }
                let ch_count = sequence.channels(cut).max(1) as u32;
                if at == 1 && !cut.channels.is_empty() {
                    for &ch in &cut.channels {
                        if ch > 4 {
                            return Err(format!(
                                "CMX 3600 EDL supports at most 4 audio channels; cut {:?} names channel {ch}",
                                cut.name
                            ));
                        }
                        if !slots.contains(&ch) {
                            slots.push(ch);
                        }
                    }
                } else {
                    for offset in 0..ch_count {
                        let slot = at + offset;
                        if slot > 4 {
                            return Err(format!(
                                "CMX 3600 EDL supports at most 4 audio channels (A1-A4); cut {:?} on A{at} with {ch_count} channels exceeds A4",
                                cut.name
                            ));
                        }
                        slots.push(slot);
                    }
                }
                slots.sort_unstable();
            }
            (has_v, slots)
        };

        let mut base_a1 = false;
        let mut base_a2 = false;
        let mut aud_ext = Vec::new();
        for &slot in &audio_slots {
            match slot {
                1 => base_a1 = true,
                2 => base_a2 = true,
                3 | 4 => aud_ext.push(slot),
                _ => {
                    return Err(format!(
                        "CMX 3600 EDL cannot address audio channel {slot}"
                    ))
                }
            }
        }
        let primary_track = match (has_video, base_a1, base_a2) {
            (true, false, false) => "V",
            (false, true, false) => "A",
            (false, false, true) => "A2",
            (false, true, true) => "AA",
            (true, true, false) => "A/V",
            (true, false, true) => "A2/V",
            (true, true, true) => "AA/V",
            (false, false, false) => "NONE",
        }
        .to_owned();

        let reel = &sequence.reels[&cut.reel];
        let m2_speed_fps = cut
            .retime
            .as_ref()
            .and_then(|r| r.constant_speed)
            .map(|speed| (speed * reel.frame_rate).to_f64());

        events.push(PlannedEdlEvent {
            cut_index,
            has_video,
            audio_slots,
            primary_track,
            aud_ext,
            m2_speed_fps,
        });
    }

    if events.is_empty() {
        return Err("edl_tracks selected no cuts from the sequence".to_owned());
    }

    // Refuse any CMX 3600 track/channel record-time overlap (V or A1..A4).
    for (i, left) in events.iter().enumerate() {
        let lc = &sequence.cuts[left.cut_index];
        for right in events.iter().skip(i + 1) {
            let rc = &sequence.cuts[right.cut_index];
            let overlaps_time = lc.record_in < rc.record_out && rc.record_in < lc.record_out;
            if !overlaps_time {
                continue;
            }
            if left.has_video && right.has_video {
                return Err(format!(
                    "CMX 3600 EDL cannot represent overlapping video cuts {:?} and {:?}",
                    lc.name, rc.name
                ));
            }
            for &slot in &left.audio_slots {
                if right.audio_slots.contains(&slot) {
                    return Err(format!(
                        "CMX 3600 EDL cannot represent overlapping cuts {:?} and {:?} on audio channel A{slot}",
                        lc.name, rc.name
                    ));
                }
            }
        }
    }

    Ok(EdlPlan {
        events,
        omitted_cuts,
        conform_comment,
    })
}

/// Writes the sequence as a CMX 3600 edit decision list, refusing timelines
/// that CMX 3600 cannot faithfully represent.
pub fn write_edl(sequence: &Sequence) -> R<Vec<u8>> {
    let plan = plan_edl(sequence)?;
    let mut doc = Doc::new(false);
    doc.line(0, &format!("TITLE: {}", sequence.title));
    doc.line(
        0,
        &format!(
            "FCM: {}",
            if sequence.drop_frame {
                "DROP FRAME"
            } else {
                "NON-DROP FRAME"
            }
        ),
    );
    if let Some(conform) = &plan.conform_comment {
        doc.line(0, &format!("* CONFORM: {conform}"));
    }
    doc.line(0, "");

    for (position, ev) in plan.events.iter().enumerate() {
        let cut = &sequence.cuts[ev.cut_index];
        let reel = &sequence.reels[&cut.reel];
        if !ev.aud_ext.is_empty() {
            let ext = ev
                .aud_ext
                .iter()
                .map(|c| c.to_string())
                .collect::<Vec<_>>()
                .join("  ");
            doc.line(0, &format!("AUD  {ext}"));
        }
        doc.line(
            0,
            &format!(
                "{:03}  {:<8}  {:<5} C  {} {} {} {}",
                position + 1,
                cut.reel,
                ev.primary_track,
                reel.clock(cut.source_in),
                reel.clock(cut.source_out),
                sequence.clock(cut.record_in),
                sequence.clock(cut.record_out),
            ),
        );
        if let Some(speed_fps) = ev.m2_speed_fps {
            doc.line(
                0,
                &format!(
                    "M2   {:<8}  {:05.1}                  {}",
                    cut.reel,
                    speed_fps,
                    reel.clock(cut.source_in)
                ),
            );
        }
        doc.line(0, &format!("* FROM CLIP NAME: {}", cut.name));
        if reel.frame_rate != sequence.timebase.fps() {
            doc.line(
                0,
                &format!(
                    "* SOURCE RATE: {} {}",
                    reel.frame_rate,
                    if reel.source_drop_frame { "DF" } else { "NDF" }
                ),
            );
        }
        for mark in sequence.marks.iter().filter(|mark| {
            holds(mark, cut)
                && !plan.events[..position]
                    .iter()
                    .any(|earlier| holds(mark, &sequence.cuts[earlier.cut_index]))
        }) {
            doc.line(
                0,
                &format!("* LOC: {} {}", sequence.clock(mark.record_in), mark.name),
            );
        }
        if position + 1 < plan.events.len() {
            doc.line(0, "");
        }
    }
    for mark in sequence.marks.iter().filter(|mark| {
        !plan
            .events
            .iter()
            .any(|ev| holds(mark, &sequence.cuts[ev.cut_index]))
    }) {
        doc.line(
            0,
            &format!("* LOC: {} {}", sequence.clock(mark.record_in), mark.name),
        );
    }
    Ok(doc.finish())
}

/// True when a marker sits inside one cut's record span.
fn holds(mark: &Mark, cut: &Cut) -> bool {
    mark.record_in >= cut.record_in && mark.record_in < cut.record_out
}

/// One event read back out of an edit decision list.
#[derive(Clone, Debug, PartialEq)]
pub struct EdlEvent {
    pub number: u32,
    pub reel: String,
    pub track: String,
    pub aud_ext: Vec<u32>,
    pub source_in: String,
    pub source_out: String,
    pub record_in: String,
    pub record_out: String,
    pub m2_speed_fps: Option<f64>,
    pub source_rate: Option<(String, bool)>,
}

/// Parsed edit decision list structure.
#[derive(Clone, Debug)]
pub struct ParsedEdl {
    pub title: String,
    pub drop_frame: bool,
    pub conform: Option<String>,
    pub events: Vec<EdlEvent>,
    pub names: Vec<(u32, String)>,
    pub comments: Vec<(String, String)>,
}

/// Reads an edit decision list back, refusing anything CMX 3600 does not allow.
pub fn read_edl(text: &str) -> R<ParsedEdl> {
    let mut title = String::new();
    let mut drop_frame = false;
    let mut saw_fcm = false;
    let mut conform = None;
    let mut events: Vec<EdlEvent> = Vec::new();
    let mut names = Vec::new();
    let mut comments = Vec::new();
    let mut pending_aud: Vec<u32> = Vec::new();

    for (number, line) in text.lines().enumerate() {
        let line = line.trim_end();
        if line.trim().is_empty() {
            continue;
        }
        let at = number + 1;
        if let Some(rest) = line.strip_prefix("TITLE:") {
            if !title.is_empty() {
                return Err(format!("line {at}: the list carries two titles"));
            }
            title = rest.trim().to_owned();
            continue;
        }
        if let Some(rest) = line.strip_prefix("FCM:") {
            if saw_fcm {
                return Err(format!("line {at}: the list carries two frame count modes"));
            }
            saw_fcm = true;
            drop_frame = match rest.trim() {
                "DROP FRAME" => true,
                "NON-DROP FRAME" => false,
                other => return Err(format!("line {at}: {other:?} is not a frame count mode")),
            };
            continue;
        }
        if let Some(rest) = line.strip_prefix("AUD") {
            if rest.starts_with(char::is_whitespace) {
                pending_aud.clear();
                for tok in rest.split_whitespace() {
                    let ch: u32 = tok
                        .parse()
                        .ok()
                        .filter(|&c| c == 3 || c == 4)
                        .ok_or_else(|| format!("line {at}: invalid AUD channel {tok:?}"))?;
                    pending_aud.push(ch);
                }
                continue;
            }
        }
        if let Some(rest) = line.strip_prefix("M2") {
            if rest.starts_with(char::is_whitespace) {
                let last = events
                    .last_mut()
                    .ok_or_else(|| format!("line {at}: M2 speed line without preceding event"))?;
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if parts.len() < 3 {
                    return Err(format!("line {at}: malformed M2 motion line"));
                }
                if parts[0] != last.reel {
                    return Err(format!("line {at}: M2 reel does not match preceding event"));
                }
                let fps: f64 = parts[1]
                    .parse()
                    .map_err(|_| format!("line {at}: invalid M2 speed {:?}", parts[1]))?;
                Timecode::parse(parts[2])
                    .map_err(|e| format!("line {at}: invalid M2 source timecode: {e}"))?;
                last.m2_speed_fps = Some(fps);
                continue;
            }
        }
        if line.starts_with('*') {
            let body = line[1..].trim();
            if let Some(rest) = body.strip_prefix("FROM CLIP NAME:") {
                names.push((events.len() as u32, rest.trim().to_owned()));
            } else if let Some(rest) = body.strip_prefix("SOURCE RATE:") {
                let parts: Vec<&str> = rest.split_whitespace().collect();
                if let (Some(last), Some(&rate_str)) = (events.last_mut(), parts.first()) {
                    let df = parts.get(1).is_some_and(|&s| s == "DF");
                    last.source_rate = Some((rate_str.to_owned(), df));
                }
            } else if let Some(rest) = body.strip_prefix("CONFORM:") {
                conform = Some(rest.trim().to_owned());
            } else if let Some(rest) = body.strip_prefix("LOC:") {
                let mut parts = rest.trim().splitn(2, ' ');
                let reading = parts
                    .next()
                    .filter(|part| !part.is_empty())
                    .ok_or_else(|| format!("line {at}: the location comment names no time"))?;
                Timecode::parse(reading)
                    .map_err(|e| format!("line {at}: the location comment: {e}"))?;
                comments.push((reading.to_owned(), parts.next().unwrap_or("").to_owned()));
            } else {
                return Err(format!(
                    "line {at}: {body:?} is not a comment this module reads"
                ));
            }
            continue;
        }
        let mut parts = line.split_whitespace();
        let count: u32 = parts
            .next()
            .and_then(|part| part.parse().ok())
            .ok_or_else(|| format!("line {at}: the event is not numbered"))?;
        if count != events.len() as u32 + 1 {
            return Err(format!(
                "line {at}: the event is numbered {count}, expected {}",
                events.len() + 1
            ));
        }
        let reel = parts
            .next()
            .ok_or_else(|| format!("line {at}: the event names no reel"))?;
        let track = parts
            .next()
            .ok_or_else(|| format!("line {at}: the event names no track"))?;
        if !valid_track(track) {
            return Err(format!("line {at}: {track:?} is not a track designation"));
        }
        let mut parts = parts.peekable();
        if parts.peek().is_some_and(|t| matches!(*t, "C" | "D" | "W")) {
            let trans = parts.next().unwrap();
            if trans != "C" {
                // Dissolve/wipe carries a frame duration token before the four clocks.
                let _ = parts.next();
            }
        }
        let mut reading = Vec::new();
        for _ in 0..4 {
            let value = parts
                .next()
                .ok_or_else(|| format!("line {at}: the event carries fewer than four clocks"))?;
            Timecode::parse(value).map_err(|e| format!("line {at}: {value:?}: {e}"))?;
            reading.push(value.to_owned());
        }
        if parts.next().is_some() {
            return Err(format!(
                "line {at}: the event carries more than four clocks"
            ));
        }
        events.push(EdlEvent {
            number: count,
            reel: reel.to_owned(),
            track: track.to_owned(),
            aud_ext: std::mem::take(&mut pending_aud),
            source_in: reading[0].clone(),
            source_out: reading[1].clone(),
            record_in: reading[2].clone(),
            record_out: reading[3].clone(),
            m2_speed_fps: None,
            source_rate: None,
        });
    }
    if !saw_fcm {
        return Err("the list carries no frame count mode".to_owned());
    }
    Ok(ParsedEdl {
        title,
        drop_frame,
        conform,
        events,
        names,
        comments,
    })
}

/// True when a track designation is one CMX 3600 allows.
fn valid_track(track: &str) -> bool {
    if matches!(track, "V" | "NONE") {
        return true;
    }
    if track.is_empty() {
        return false;
    }
    let (sound, picture) = match track.split_once('/') {
        Some((sound, picture)) => (sound, Some(picture)),
        None => (track, None),
    };
    if !matches!(picture, None | Some("V") | Some("CB") | Some("DATA")) {
        return false;
    }
    matches!(sound, "A" | "A1" | "A2" | "A3" | "A4" | "AA" | "B")
        || (!sound.is_empty() && sound.chars().all(|c| c == 'A' || c.is_ascii_digit()))
}

// ---------------------------------------------------------------------------
// XMEML v5 (multi-track, native reel clocks, timeremap, links, transitions, CDL)
// ---------------------------------------------------------------------------

/// Writes the sequence as an XMEML v5 document.
pub fn write_xmeml(sequence: &Sequence) -> Vec<u8> {
    let mut doc = Doc::new(sequence.pretty);
    doc.line(0, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    doc.line(0, "<!DOCTYPE xmeml>");
    doc.line(0, "<xmeml version=\"5\">");
    doc.line(1, "<sequence id=\"sequence-1\">");
    doc.line(2, &format!("<name>{}</name>", escape_text(&sequence.title)));
    doc.line(
        2,
        &format!("<duration>{}</duration>", sequence.end - sequence.start),
    );
    rate(&mut doc, 2, &sequence.timebase);
    doc.line(2, "<timecode>");
    rate(&mut doc, 3, &sequence.timebase);
    doc.line(3, &format!("<frame>{}</frame>", sequence.start));
    doc.line(
        3,
        &format!("<string>{}</string>", sequence.clock(sequence.start)),
    );
    doc.line(
        3,
        if sequence.drop_frame {
            "<displayformat>DF</displayformat>"
        } else {
            "<displayformat>NDF</displayformat>"
        },
    );
    doc.line(2, "</timecode>");

    doc.line(2, "<media>");
    let video_tracks = tracks(&sequence.cuts, true);
    let audio_tracks = tracks(&sequence.cuts, false);

    if !video_tracks.is_empty() {
        doc.line(3, "<video>");
        if let Some(reel) = picture_reference(sequence) {
            doc.line(4, "<format>");
            doc.line(5, "<samplecharacteristics>");
            doc.line(6, &format!("<width>{}</width>", reel.width));
            doc.line(6, &format!("<height>{}</height>", reel.height));
            doc.line(6, "<pixelaspectratio>square</pixelaspectratio>");
            rate(&mut doc, 6, &sequence.timebase);
            doc.line(5, "</samplecharacteristics>");
            doc.line(4, "</format>");
        }
        for track in &video_tracks {
            doc.line(4, &format!("<track id=\"video-track-{track}\">"));
            doc.line(5, "<enabled>TRUE</enabled>");
            doc.line(5, "<locked>FALSE</locked>");
            for cut in sequence
                .cuts
                .iter()
                .filter(|cut| cut.video_track == Some(*track))
            {
                clip_item(&mut doc, sequence, cut, 5, false);
            }
            for tr in sequence
                .transitions
                .iter()
                .filter(|t| t.track_kind == "video" && t.track == *track)
            {
                xmeml_transition(&mut doc, sequence, tr, 5);
            }
            doc.line(4, "</track>");
        }
        doc.line(3, "</video>");
    }

    if !audio_tracks.is_empty() {
        doc.line(3, "<audio>");
        if let Some(reel) = picture_reference(sequence).or_else(|| sequence.reels.values().next()) {
            doc.line(4, "<format>");
            doc.line(5, "<samplecharacteristics>");
            if let Some(track) = reel.audio.first() {
                if let Some(depth) = track.bit_depth {
                    doc.line(6, &format!("<depth>{depth}</depth>"));
                }
                doc.line(
                    6,
                    &format!("<samplerate>{}</samplerate>", track.sample_rate),
                );
            }
            doc.line(5, "</samplecharacteristics>");
            doc.line(4, "</format>");
        }
        for track in &audio_tracks {
            doc.line(4, &format!("<track id=\"audio-track-{track}\">"));
            doc.line(5, "<enabled>TRUE</enabled>");
            doc.line(5, "<locked>FALSE</locked>");
            for cut in sequence
                .cuts
                .iter()
                .filter(|cut| cut.audio_track == Some(*track))
            {
                clip_item(&mut doc, sequence, cut, 5, true);
            }
            for tr in sequence
                .transitions
                .iter()
                .filter(|t| t.track_kind == "audio" && t.track == *track)
            {
                xmeml_transition(&mut doc, sequence, tr, 5);
            }
            doc.line(4, "</track>");
        }
        doc.line(3, "</audio>");
    }

    doc.line(2, "</media>");
    for mark in &sequence.marks {
        doc.line(3, "<marker>");
        doc.line(4, &format!("<name>{}</name>", escape_text(&mark.name)));
        doc.line(4, &format!("<in>{}</in>", mark.record_in - sequence.start));
        doc.line(
            4,
            &format!("<out>{}</out>", mark.record_out - sequence.start),
        );
        if mark.chapter {
            doc.line(4, "<chapter>TRUE</chapter>");
        }
        if let Some(comment) = &mark.comment {
            doc.line(4, &format!("<comment>{}</comment>", escape_text(comment)));
        }
        doc.line(3, "</marker>");
    }
    doc.line(1, "</sequence>");
    doc.line(0, "</xmeml>");
    doc.finish()
}

fn xmeml_transition(doc: &mut Doc, sequence: &Sequence, tr: &Transition, depth: usize) {
    doc.line(depth, "<transitionitem>");
    doc.line(depth + 1, &format!("<start>{}</start>", tr.record_in - sequence.start));
    doc.line(
        depth + 1,
        &format!("<end>{}</end>", tr.record_in + tr.duration - sequence.start),
    );
    doc.line(depth + 1, &format!("<alignment>{}</alignment>", escape_text(&tr.alignment)));
    rate(doc, depth + 1, &sequence.timebase);
    doc.line(depth + 1, "<effect>");
    doc.line(depth + 2, &format!("<name>{}</name>", escape_text(&tr.kind)));
    doc.line(depth + 2, &format!("<effectid>{}</effectid>", escape_text(&tr.kind)));
    doc.line(depth + 1, "</effect>");
    doc.line(depth, "</transitionitem>");
}

/// Writes one clip item with exact native source frames, retime filter, links, and CDL.
fn clip_item(doc: &mut Doc, sequence: &Sequence, cut: &Cut, depth: usize, sound: bool) {
    let inner = depth + 1;
    let reel = &sequence.reels[&cut.reel];
    doc.line(
        depth,
        &format!(
            "<clipitem id=\"clipitem-{}\">",
            clip_id(sequence, cut, sound)
        ),
    );
    doc.line(inner, &format!("<name>{}</name>", escape_text(&cut.name)));
    doc.line(
        inner,
        &format!("<duration>{}</duration>", cut.record_out - cut.record_in),
    );
    // Clipitem rate uses the source reel's clock for in/out while start/end are on sequence frames.
    write_rate(doc, inner, reel.source_timebase.fps());
    doc.line(
        inner,
        &format!("<start>{}</start>", cut.record_in - sequence.start),
    );
    doc.line(
        inner,
        &format!("<end>{}</end>", cut.record_out - sequence.start),
    );
    doc.line(inner, &format!("<in>{}</in>", cut.source_in));
    doc.line(inner, &format!("<out>{}</out>", cut.source_out));
    if let Some(comment) = &cut.comment {
        doc.line(inner, "<comments>");
        doc.line(
            inner + 1,
            &format!("<mastercomment1>{}</mastercomment1>", escape_text(comment)),
        );
        doc.line(inner, "</comments>");
    }
    media_file(doc, sequence, cut, inner);
    if let Some(retime) = &cut.retime {
        doc.line(inner, "<filter>");
        doc.line(inner + 1, "<effect>");
        doc.line(inner + 2, "<name>Time Remap</name>");
        doc.line(inner + 2, "<effectid>timeremap</effectid>");
        doc.line(inner + 2, "<parameter>");
        doc.line(inner + 3, "<parameterid>variablespeed</parameterid>");
        doc.line(
            inner + 3,
            if retime.constant_speed.is_some() {
                "<value>FALSE</value>"
            } else {
                "<value>TRUE</value>"
            },
        );
        doc.line(inner + 2, "</parameter>");
        if let Some(speed) = retime.constant_speed {
            doc.line(inner + 2, "<parameter>");
            doc.line(inner + 3, "<parameterid>speed</parameterid>");
            doc.line(
                inner + 3,
                &format!("<value>{}</value>", speed * Rational::from_int(100)),
            );
            doc.line(inner + 2, "</parameter>");
        }
        doc.line(inner + 2, "<parameter>");
        doc.line(inner + 3, "<parameterid>graphdict</parameterid>");
        doc.line(inner + 3, "<name>Graph</name>");
        for pt in &retime.points {
            doc.line(inner + 4, "<keyframe>");
            doc.line(
                inner + 5,
                &format!("<when>{}</when>", rational_seconds(pt.record_offset)),
            );
            doc.line(
                inner + 5,
                &format!("<value>{}</value>", rational_seconds(pt.source_time)),
            );
            doc.line(
                inner + 5,
                &format!("<interpolation>{}</interpolation>", escape_text(&pt.interp)),
            );
            doc.line(inner + 4, "</keyframe>");
        }
        doc.line(inner + 2, "</parameter>");
        doc.line(inner + 1, "</effect>");
        doc.line(inner, "</filter>");
    }
    if let Some(cdl) = &cut.cdl {
        doc.line(inner, "<filter>");
        doc.line(inner + 1, "<effect>");
        doc.line(inner + 2, "<name>ASC CDL</name>");
        doc.line(inner + 2, "<effectid>asccdl</effectid>");
        doc.line(
            inner + 2,
            &format!(
                "<slope>{:.6} {:.6} {:.6}</slope>",
                cdl.slope[0], cdl.slope[1], cdl.slope[2]
            ),
        );
        doc.line(
            inner + 2,
            &format!(
                "<offset>{:.6} {:.6} {:.6}</offset>",
                cdl.offset[0], cdl.offset[1], cdl.offset[2]
            ),
        );
        doc.line(
            inner + 2,
            &format!(
                "<power>{:.6} {:.6} {:.6}</power>",
                cdl.power[0], cdl.power[1], cdl.power[2]
            ),
        );
        doc.line(
            inner + 2,
            &format!("<saturation>{:.6}</saturation>", cdl.saturation),
        );
        doc.line(inner + 1, "</effect>");
        doc.line(inner, "</filter>");
    }
    if cut.video_track.is_some() && cut.audio_track.is_some() {
        for (is_aud, mediatype, track_idx) in [
            (false, "video", cut.video_track.unwrap()),
            (true, "audio", cut.audio_track.unwrap()),
        ] {
            doc.line(inner, "<link>");
            doc.line(
                inner + 1,
                &format!(
                    "<linkclipref>clipitem-{}</linkclipref>",
                    clip_id(sequence, cut, is_aud)
                ),
            );
            doc.line(inner + 1, &format!("<mediatype>{mediatype}</mediatype>"));
            doc.line(inner + 1, &format!("<trackindex>{track_idx}</trackindex>"));
            doc.line(inner, "</link>");
        }
    }
    if sound {
        doc.line(inner, "<audio>");
        doc.line(inner + 1, "<channelgroup>");
        doc.line(
            inner + 2,
            &format!(
                "<name>{}</name>",
                sequence
                    .channel_numbers(cut)
                    .iter()
                    .map(|channel| channel.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            ),
        );
        doc.line(inner + 1, "</channelgroup>");
        doc.line(inner, "</audio>");
    }
    doc.line(depth, "</clipitem>");
}

/// Writes the media file one clip points at.
fn media_file(doc: &mut Doc, sequence: &Sequence, cut: &Cut, depth: usize) {
    let reel = &sequence.reels[&cut.reel];
    doc.line(
        depth,
        &format!("<file id=\"file-{}\">", reel_id(sequence, &cut.reel)),
    );
    doc.line(
        depth + 1,
        &format!("<name>{}</name>", escape_text(&reel.name)),
    );
    let path = reel_path(reel);
    doc.line(
        depth + 1,
        &format!("<pathurl>{}</pathurl>", escape_text(&file_url(&path))),
    );
    write_rate(doc, depth + 1, reel.frame_rate);
    doc.line(
        depth + 1,
        &format!(
            "<duration>{}</duration>",
            (reel.duration * reel.frame_rate).floor()
        ),
    );
    doc.line(depth + 1, "<timecode>");
    write_rate(doc, depth + 2, reel.source_timebase.fps());
    doc.line(depth + 2, &format!("<frame>{}</frame>", reel.start_timecode));
    doc.line(
        depth + 2,
        &format!("<string>{}</string>", reel.clock(reel.start_timecode)),
    );
    doc.line(
        depth + 2,
        if reel.source_drop_frame {
            "<displayformat>DF</displayformat>"
        } else {
            "<displayformat>NDF</displayformat>"
        },
    );
    doc.line(depth + 1, "</timecode>");
    doc.line(depth + 1, "<media>");
    if reel.width > 0 && reel.height > 0 {
        doc.line(depth + 2, "<video>");
        doc.line(depth + 3, "<samplecharacteristics>");
        doc.line(depth + 4, &format!("<width>{}</width>", reel.width));
        doc.line(depth + 4, &format!("<height>{}</height>", reel.height));
        doc.line(depth + 4, "<pixelaspectratio>square</pixelaspectratio>");
        write_rate(doc, depth + 4, reel.frame_rate);
        doc.line(depth + 3, "</samplecharacteristics>");
        doc.line(depth + 2, "</video>");
    }
    if let Some(track) = reel.audio.first() {
        doc.line(depth + 2, "<audio>");
        doc.line(
            depth + 3,
            &format!("<numChannels>{}</numChannels>", track.channels),
        );
        doc.line(depth + 3, "<samplecharacteristics>");
        if let Some(depth_bits) = track.bit_depth {
            doc.line(depth + 4, &format!("<depth>{depth_bits}</depth>"));
        }
        doc.line(
            depth + 4,
            &format!("<samplerate>{}</samplerate>", track.sample_rate),
        );
        doc.line(depth + 3, "</samplecharacteristics>");
        doc.line(depth + 2, "</audio>");
    }
    doc.line(depth + 1, "</media>");
    doc.line(depth, "</file>");
}

pub(crate) fn reel_id(sequence: &Sequence, reel: &str) -> usize {
    sequence
        .reels
        .keys()
        .position(|name| name == reel)
        .unwrap_or(0)
        + 1
}

fn clip_id(sequence: &Sequence, cut: &Cut, sound: bool) -> usize {
    let position = sequence
        .cuts
        .iter()
        .position(|found| std::ptr::eq(found, cut))
        .unwrap_or(0);
    position * 2 + usize::from(sound) + 1
}

pub(crate) fn reel_path(reel: &Reel) -> PathBuf {
    reel.path
        .as_ref()
        .map(|path| std::path::absolute(path).unwrap_or_else(|_| path.clone()))
        .unwrap_or_else(|| PathBuf::from(format!("{}.mp4", reel.name)))
}

pub(crate) fn tracks(cuts: &[Cut], video: bool) -> Vec<u32> {
    let mut found = Vec::new();
    for cut in cuts {
        let track = if video {
            cut.video_track
        } else {
            cut.audio_track
        };
        if let Some(track) = track {
            if !found.contains(&track) {
                found.push(track);
            }
        }
    }
    found.sort_unstable();
    found
}

pub(crate) fn picture_reference(sequence: &Sequence) -> Option<&Reel> {
    sequence
        .cuts
        .iter()
        .find(|cut| cut.video_track.is_some())
        .and_then(|cut| sequence.reels.get(&cut.reel))
}

fn write_rate(doc: &mut Doc, depth: usize, rate: Rational) {
    doc.line(depth, "<rate>");
    doc.line(
        depth + 1,
        &format!("<timebase>{}</timebase>", xmeml_timebase(rate)),
    );
    doc.line(depth + 1, &format!("<ntsc>{}</ntsc>", ntsc_flag(rate)));
    doc.line(depth, "</rate>");
}

fn rate(doc: &mut Doc, depth: usize, timebase: &Timebase) {
    write_rate(doc, depth, timebase.fps());
}

pub(crate) fn xmeml_timebase(rate: Rational) -> i64 {
    if rate.den() == 1001 {
        rate.num() / 1000
    } else {
        rate.num() / rate.den()
    }
}

pub(crate) fn ntsc_flag(rate: Rational) -> &'static str {
    if rate.den() == 1001 {
        "TRUE"
    } else {
        "FALSE"
    }
}

// ---------------------------------------------------------------------------
// FCPXML 1.15 (with legacy 1.14/1.13/1.12/1.11 compatibility)
// ---------------------------------------------------------------------------

/// One item on the FCPXML primary storyline (`<spine>`, lane 0).
enum PrimaryItem {
    Clip {
        cut_index: usize,
        record_in: i64,
        record_out: i64,
        local_start: Rational,
    },
    Gap {
        record_in: i64,
        record_out: i64,
    },
}

/// One anchored clip attached to a primary storyline element at a non-zero lane.
struct AnchoredClip {
    cut_index: usize,
    lane: i32,
    is_audio_only: bool,
    disable_audio: bool,
}

fn build_fcpxml_formats(
    sequence: &Sequence,
) -> (Vec<(String, u32, u32, Rational)>, BTreeMap<String, String>) {
    let reference = picture_reference(sequence).or_else(|| sequence.reels.values().next());
    let (seq_w, seq_h) = reference
        .map(|reel| (reel.width, reel.height))
        .unwrap_or((1920, 1080));
    let mut formats = vec![("r1".to_owned(), seq_w, seq_h, sequence.timebase.fps())];
    let mut reel_format = BTreeMap::new();
    for (name, reel) in &sequence.reels {
        let (w, h) = if reel.width > 0 && reel.height > 0 {
            (reel.width, reel.height)
        } else {
            (seq_w, seq_h)
        };
        let key = (w, h, reel.frame_rate);
        if let Some((id, _, _, _)) = formats.iter().find(|(_, fw, fh, fr)| (*fw, *fh, *fr) == key) {
            reel_format.insert(name.clone(), id.clone());
        } else {
            let id = format!("r{}", formats.len() + 1);
            formats.push((id.clone(), w, h, reel.frame_rate));
            reel_format.insert(name.clone(), id);
        }
    }
    (formats, reel_format)
}

fn conform_rate_label(rate: Rational) -> String {
    match (rate.num(), rate.den()) {
        (24000, 1001) => "23.98".to_owned(),
        (24, 1) => "24".to_owned(),
        (25, 1) => "25".to_owned(),
        (30000, 1001) => "29.97".to_owned(),
        (30, 1) => "30".to_owned(),
        (48, 1) => "48".to_owned(),
        (50, 1) => "50".to_owned(),
        (60000, 1001) => "59.94".to_owned(),
        (60, 1) => "60".to_owned(),
        (90, 1) => "90".to_owned(),
        (100, 1) => "100".to_owned(),
        (120000, 1001) => "119.88".to_owned(),
        (120, 1) => "120".to_owned(),
        _ => format!("{rate}"),
    }
}

fn fcpxml_minor(version: &str) -> u32 {
    version
        .split_once('.')
        .and_then(|(_, minor)| minor.parse::<u32>().ok())
        .unwrap_or(15)
}

fn fcpxml_frame_sampling_for_schema<'a>(sampling: &'a str, schema_version: &str) -> &'a str {
    if sampling == "vsa-motion-blur" && fcpxml_minor(schema_version) < 15 {
        "optical-flow"
    } else {
        sampling
    }
}

fn fcpxml_interp_for_schema<'a>(interp: &'a str, schema_version: &str) -> &'a str {
    if matches!(interp, "hold" | "bezier" | "passthrough") && fcpxml_minor(schema_version) < 15 {
        match interp {
            "bezier" => "smooth2",
            _ => "linear",
        }
    } else {
        interp
    }
}

/// Writes the sequence as an FCPXML 1.15 project (or legacy 1.14/1.13/1.12/1.11 when requested).
pub fn write_fcpxml(sequence: &Sequence) -> Vec<u8> {
    let frame_duration = sequence.timebase.frame_duration();
    let mut doc = Doc::new(sequence.pretty);
    doc.line(0, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    doc.line(0, "<!DOCTYPE fcpxml>");
    doc.line(
        0,
        &format!("<fcpxml version=\"{}\">", sequence.fcpxml_version),
    );

    let (formats, reel_format) = build_fcpxml_formats(sequence);
    let reference = picture_reference(sequence).or_else(|| sequence.reels.values().next());

    doc.line(1, "<resources>");
    for (id, width, height, fps) in &formats {
        let mut opening = format!("<format id=\"{id}\"");
        if let Some(name) = fcp_format_name(*width, *height, *fps) {
            attribute(&mut opening, "name", &name);
        }
        attribute(
            &mut opening,
            "frameDuration",
            &format!("{}s", rate_frame_duration(*fps)),
        );
        attribute(&mut opening, "width", &width.to_string());
        attribute(&mut opening, "height", &height.to_string());
        doc.line(2, &format!("{opening}/>"));
    }

    for (name, reel) in sequence.reels.iter() {
        let id = format!("a{}", reel_id(sequence, name));
        let fmt_id = &reel_format[name];
        let mut opening = String::from("<asset");
        attribute(&mut opening, "id", &id);
        attribute(&mut opening, "name", name);
        attribute(&mut opening, "start", &rational_seconds(reel.start_seconds()));
        attribute(&mut opening, "duration", &rational_seconds(reel.duration));
        attribute(
            &mut opening,
            "hasVideo",
            if reel.width > 0 { "1" } else { "0" },
        );
        attribute(
            &mut opening,
            "hasAudio",
            if reel.audio.is_empty() { "0" } else { "1" },
        );
        attribute(&mut opening, "format", fmt_id);
        if let Some(track) = reel.audio.first() {
            let channels: u64 = reel
                .audio
                .iter()
                .map(|track| u64::from(track.channels))
                .sum();
            attribute(&mut opening, "audioSources", &reel.audio.len().to_string());
            attribute(&mut opening, "audioChannels", &channels.to_string());
            attribute(&mut opening, "audioRate", &track.sample_rate.to_string());
        }
        doc.line(2, &format!("{opening}>"));
        doc.line(
            3,
            &format!(
                "<media-rep kind=\"original-media\" src=\"{}\"/>",
                escape_attribute(&file_url(&reel_path(reel)))
            ),
        );
        if reel.is_offline() {
            doc.line(3, "<metadata>");
            doc.line(
                4,
                "<md key=\"com.disc-library.mediaStatus\" value=\"offline\"/>",
            );
            doc.line(3, "</metadata>");
        }
        doc.line(2, "</asset>");
    }
    doc.line(1, "</resources>");

    doc.line(1, "<library>");
    doc.line(
        2,
        &format!("<event name=\"{}\">", escape_attribute(&sequence.title)),
    );
    doc.line(
        3,
        &format!("<project name=\"{}\">", escape_attribute(&sequence.title)),
    );
    let mut opening = String::from("<sequence");
    attribute(
        &mut opening,
        "duration",
        &frames_to_seconds(sequence.end - sequence.start, frame_duration),
    );
    attribute(&mut opening, "format", "r1");
    attribute(
        &mut opening,
        "tcStart",
        &frames_to_seconds(sequence.start, frame_duration),
    );
    attribute(
        &mut opening,
        "tcFormat",
        if sequence.drop_frame { "DF" } else { "NDF" },
    );
    if let Some(reel) = reference {
        if let Some(track) = reel.audio.first() {
            attribute(&mut opening, "audioLayout", audio_layout(track.channels));
            if let Some(name) = audio_rate_name(track.sample_rate) {
                attribute(&mut opening, "audioRate", name);
            }
        }
    }
    doc.line(4, &format!("{opening}>"));
    doc.line(5, "<spine>");

    // 1. Build contiguous primary storyline from V1 cuts + gaps.
    let mut v1_cuts: Vec<usize> = sequence
        .cuts
        .iter()
        .enumerate()
        .filter(|(_, cut)| cut.video_track == Some(1))
        .map(|(i, _)| i)
        .collect();
    v1_cuts.sort_by_key(|&i| sequence.cuts[i].record_in);

    let mut primary: Vec<PrimaryItem> = Vec::new();
    let mut cursor = sequence.start;
    for cut_index in v1_cuts {
        let cut = &sequence.cuts[cut_index];
        if cut.record_in > cursor {
            primary.push(PrimaryItem::Gap {
                record_in: cursor,
                record_out: cut.record_in,
            });
        }
        let local_start = if cut.retime.is_some() {
            Rational::from_int(0)
        } else {
            cut.source_in_time
        };
        primary.push(PrimaryItem::Clip {
            cut_index,
            record_in: cut.record_in,
            record_out: cut.record_out,
            local_start,
        });
        cursor = cut.record_out;
    }
    if cursor < sequence.end {
        primary.push(PrimaryItem::Gap {
            record_in: cursor,
            record_out: sequence.end,
        });
    }

    // 2. Assign every non-primary video lane (V2+ => lane 1+) and split/audio-only
    //    lane (A1+ => lane -1, -2, ...) to the primary item covering its record_in.
    let mut anchored: Vec<Vec<AnchoredClip>> = (0..primary.len()).map(|_| Vec::new()).collect();
    let find_host = |rec_in: i64| -> usize {
        primary
            .iter()
            .position(|item| match *item {
                PrimaryItem::Clip {
                    record_in,
                    record_out,
                    ..
                }
                | PrimaryItem::Gap {
                    record_in,
                    record_out,
                } => rec_in >= record_in && rec_in < record_out,
            })
            .unwrap_or(0)
    };

    for (cut_index, cut) in sequence.cuts.iter().enumerate() {
        match (cut.video_track, cut.audio_track) {
            (Some(1), Some(1)) | (Some(1), None) => {
                // Handled directly on the primary spine element.
            }
            (Some(1), Some(a)) => {
                // Picture sits on primary spine; split audio anchors on lane -a.
                let host = find_host(cut.record_in);
                anchored[host].push(AnchoredClip {
                    cut_index,
                    lane: -(a as i32),
                    is_audio_only: true,
                    disable_audio: false,
                });
            }
            (Some(v), audio_track) => {
                // Secondary video track V2 -> lane 1, V3 -> lane 2, ...
                let host = find_host(cut.record_in);
                let reel = &sequence.reels[&cut.reel];
                anchored[host].push(AnchoredClip {
                    cut_index,
                    lane: (v as i32) - 1,
                    is_audio_only: false,
                    disable_audio: !reel.audio.is_empty(),
                });
                if let Some(a) = audio_track {
                    anchored[host].push(AnchoredClip {
                        cut_index,
                        lane: -(a as i32),
                        is_audio_only: true,
                        disable_audio: false,
                    });
                }
            }
            (None, Some(a)) => {
                let host = find_host(cut.record_in);
                anchored[host].push(AnchoredClip {
                    cut_index,
                    lane: -(a as i32),
                    is_audio_only: true,
                    disable_audio: false,
                });
            }
            (None, None) => {}
        }
    }

    // 3. Emit primary storyline elements with anchored clips, transitions, and markers.
    for (idx, item) in primary.iter().enumerate() {
        let (item_in, item_out, item_local_start) = match *item {
            PrimaryItem::Clip {
                record_in,
                record_out,
                local_start,
                ..
            } => (record_in, record_out, local_start),
            PrimaryItem::Gap {
                record_in,
                record_out,
            } => (record_in, record_out, Rational::from_int(0)),
        };

        // Emit V1 transitions anchored at this boundary.
        for tr in sequence
            .transitions
            .iter()
            .filter(|t| t.track_kind == "video" && t.track == 1 && t.record_in == item_in)
        {
            let mut tag = String::from("<transition");
            attribute(&mut tag, "name", &tr.kind);
            attribute(
                &mut tag,
                "offset",
                &frames_to_seconds(tr.record_in - sequence.start, frame_duration),
            );
            attribute(
                &mut tag,
                "duration",
                &frames_to_seconds(tr.duration, frame_duration),
            );
            doc.line(6, &format!("{tag}/>"));
        }

        let marks: Vec<&Mark> = sequence
            .marks
            .iter()
            .filter(|m| m.record_in >= item_in && m.record_in < item_out)
            .collect();
        let children = &anchored[idx];

        match *item {
            PrimaryItem::Gap {
                record_in,
                record_out,
            } => {
                let mut tag = String::from("<gap name=\" \"");
                attribute(
                    &mut tag,
                    "offset",
                    &frames_to_seconds(record_in - sequence.start, frame_duration),
                );
                attribute(
                    &mut tag,
                    "duration",
                    &frames_to_seconds(record_out - record_in, frame_duration),
                );
                attribute(&mut tag, "start", "0s");
                if children.is_empty() && marks.is_empty() {
                    doc.line(6, &format!("{tag}/>"));
                } else {
                    doc.line(6, &format!("{tag}>"));
                    for child in children {
                        write_fcpxml_anchored_clip(
                            &mut doc,
                            sequence,
                            &reel_format,
                            child,
                            record_in,
                            Rational::from_int(0),
                            frame_duration,
                            7,
                        );
                    }
                    for mark in &marks {
                        story_marker_rational(
                            &mut doc,
                            mark,
                            item_local_start
                                + Rational::from_int(mark.record_in - record_in) * frame_duration,
                            frame_duration,
                            7,
                        );
                    }
                    doc.line(6, "</gap>");
                }
            }
            PrimaryItem::Clip {
                cut_index,
                record_in,
                local_start,
                ..
            } => {
                let cut = &sequence.cuts[cut_index];
                let reel = &sequence.reels[&cut.reel];
                let carry_audio_here = cut.audio_track == Some(1);
                let disable_audio = !carry_audio_here && !reel.audio.is_empty();
                write_fcpxml_asset_clip(
                    &mut doc,
                    sequence,
                    &reel_format,
                    cut,
                    None,
                    Rational::from_int(cut.record_in - sequence.start) * frame_duration,
                    local_start,
                    false,
                    carry_audio_here,
                    disable_audio,
                    children,
                    &marks,
                    record_in,
                    frame_duration,
                    6,
                );
            }
        }
    }

    doc.line(5, "</spine>");
    doc.line(4, "</sequence>");
    doc.line(3, "</project>");
    doc.line(2, "</event>");
    doc.line(1, "</library>");
    doc.line(0, "</fcpxml>");
    doc.finish()
}

#[allow(clippy::too_many_arguments)]
fn write_fcpxml_anchored_clip(
    doc: &mut Doc,
    sequence: &Sequence,
    reel_format: &BTreeMap<String, String>,
    child: &AnchoredClip,
    parent_record_in: i64,
    parent_local_start: Rational,
    frame_duration: Rational,
    depth: usize,
) {
    let cut = &sequence.cuts[child.cut_index];
    let local_start = if cut.retime.is_some() {
        Rational::from_int(0)
    } else {
        cut.source_in_time
    };
    let offset = parent_local_start
        + Rational::from_int(cut.record_in - parent_record_in) * frame_duration;
    write_fcpxml_asset_clip(
        doc,
        sequence,
        reel_format,
        cut,
        Some(child.lane),
        offset,
        local_start,
        child.is_audio_only,
        child.is_audio_only,
        child.disable_audio,
        &[],
        &[],
        cut.record_in,
        frame_duration,
        depth,
    );
}

#[allow(clippy::too_many_arguments)]
fn write_fcpxml_asset_clip(
    doc: &mut Doc,
    sequence: &Sequence,
    reel_format: &BTreeMap<String, String>,
    cut: &Cut,
    lane: Option<i32>,
    offset: Rational,
    local_start: Rational,
    is_audio_only: bool,
    carry_audio: bool,
    disable_audio: bool,
    children: &[AnchoredClip],
    marks: &[&Mark],
    host_record_in: i64,
    frame_duration: Rational,
    depth: usize,
) {
    let reel = &sequence.reels[&cut.reel];
    let mut opening = String::from("<asset-clip");
    attribute(
        &mut opening,
        "ref",
        &format!("a{}", reel_id(sequence, &cut.reel)),
    );
    if let Some(l) = lane {
        attribute(&mut opening, "lane", &l.to_string());
    }
    attribute(&mut opening, "offset", &rational_seconds(offset));
    attribute(&mut opening, "name", &cut.name);
    attribute(
        &mut opening,
        "duration",
        &frames_to_seconds(cut.record_frames(), frame_duration),
    );
    attribute(&mut opening, "start", &rational_seconds(local_start));
    let fmt_id = &reel_format[&cut.reel];
    if fmt_id != "r1" {
        attribute(&mut opening, "format", fmt_id);
    }
    if reel.source_drop_frame != sequence.drop_frame {
        attribute(
            &mut opening,
            "tcFormat",
            if reel.source_drop_frame { "DF" } else { "NDF" },
        );
    }
    if is_audio_only {
        let a_track = cut.audio_track.unwrap_or(1);
        attribute(&mut opening, "audioRole", &format!("dialogue.A{a_track}"));
    } else if let Some(v) = cut.video_track {
        attribute(&mut opening, "videoRole", &format!("video.V{v}"));
        if carry_audio {
            let a_track = cut.audio_track.unwrap_or(1);
            attribute(&mut opening, "audioRole", &format!("dialogue.A{a_track}"));
        }
    }

    let needs_conform = reel.frame_rate != sequence.timebase.fps();
    let needs_audio_src = carry_audio || disable_audio;
    let has_children = cut.comment.is_some()
        || needs_conform
        || cut.retime.is_some()
        || !children.is_empty()
        || !marks.is_empty()
        || needs_audio_src
        || cut.cdl.is_some();

    if !has_children {
        doc.line(depth, &format!("{opening}/>"));
        return;
    }

    doc.line(depth, &format!("{opening}>"));
    let inner = depth + 1;

    // Strict FCPXML 1.15 DTD child order:
    // 1. note
    if let Some(note) = &cut.comment {
        doc.line(inner, &format!("<note>{}</note>", escape_text(note)));
    }
    // 2. timing params: conform-rate, timeMap
    if needs_conform {
        let mut cr = String::from("<conform-rate");
        attribute(&mut cr, "srcFrameRate", &conform_rate_label(reel.frame_rate));
        attribute(
            &mut cr,
            "scaleEnabled",
            if cut.conform == "rate_scale" { "1" } else { "0" },
        );
        let raw_sampling = cut
            .retime
            .as_ref()
            .map(|r| r.frame_sampling.as_str())
            .unwrap_or("floor");
        let sampling = fcpxml_frame_sampling_for_schema(raw_sampling, &sequence.fcpxml_version);
        attribute(&mut cr, "frameSampling", sampling);
        doc.line(inner, &format!("{cr}/>"));
    }
    if let Some(retime) = &cut.retime {
        let mut tm = String::from("<timeMap");
        let sampling =
            fcpxml_frame_sampling_for_schema(&retime.frame_sampling, &sequence.fcpxml_version);
        attribute(&mut tm, "frameSampling", sampling);
        attribute(
            &mut tm,
            "preservesPitch",
            if retime.preserves_pitch { "1" } else { "0" },
        );
        doc.line(inner, &format!("{tm}>"));
        for pt in &retime.points {
            let mut tp = String::from("<timept");
            attribute(
                &mut tp,
                "time",
                &rational_seconds(local_start + pt.record_offset),
            );
            attribute(&mut tp, "value", &rational_seconds(pt.source_time));
            let interp = fcpxml_interp_for_schema(&pt.interp, &sequence.fcpxml_version);
            attribute(&mut tp, "interp", interp);
            doc.line(inner + 1, &format!("{tp}/>"));
        }
        doc.line(inner, "</timeMap>");
    }
    // 3. anchored clips (on primary spine elements)
    for child in children {
        write_fcpxml_anchored_clip(
            doc,
            sequence,
            reel_format,
            child,
            host_record_in,
            local_start,
            frame_duration,
            inner,
        );
    }
    // 4. markers & chapter-markers
    for mark in marks {
        story_marker_rational(
            doc,
            mark,
            local_start + Rational::from_int(mark.record_in - host_record_in) * frame_duration,
            frame_duration,
            inner,
        );
    }
    // 5. audio-channel-source
    if carry_audio {
        let channels = sequence
            .channel_numbers(cut)
            .iter()
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let a_track = cut.audio_track.unwrap_or(1);
        let mut acs = String::from("<audio-channel-source");
        attribute(&mut acs, "srcCh", &channels);
        attribute(&mut acs, "role", &format!("dialogue.A{a_track}"));
        attribute(&mut acs, "active", "1");
        doc.line(inner, &format!("{acs}/>"));
    } else if disable_audio {
        let all_ch: u64 = reel.audio.iter().map(|t| u64::from(t.channels)).sum();
        let channels = (1..=all_ch.max(1))
            .map(|c| c.to_string())
            .collect::<Vec<_>>()
            .join(",");
        let mut acs = String::from("<audio-channel-source");
        attribute(&mut acs, "srcCh", &channels);
        attribute(&mut acs, "active", "0");
        doc.line(inner, &format!("{acs}/>"));
    }
    // 6. metadata (ASC CDL color decision)
    if let Some(cdl) = &cut.cdl {
        doc.line(inner, "<metadata>");
        doc.line(
            inner + 1,
            &format!(
                "<md key=\"com.disc-library.cdl.slope\" value=\"{:.6} {:.6} {:.6}\"/>",
                cdl.slope[0], cdl.slope[1], cdl.slope[2]
            ),
        );
        doc.line(
            inner + 1,
            &format!(
                "<md key=\"com.disc-library.cdl.offset\" value=\"{:.6} {:.6} {:.6}\"/>",
                cdl.offset[0], cdl.offset[1], cdl.offset[2]
            ),
        );
        doc.line(
            inner + 1,
            &format!(
                "<md key=\"com.disc-library.cdl.power\" value=\"{:.6} {:.6} {:.6}\"/>",
                cdl.power[0], cdl.power[1], cdl.power[2]
            ),
        );
        doc.line(
            inner + 1,
            &format!(
                "<md key=\"com.disc-library.cdl.saturation\" value=\"{:.6}\"/>",
                cdl.saturation
            ),
        );
        doc.line(inner, "</metadata>");
    }

    doc.line(depth, "</asset-clip>");
}

fn story_marker_rational(
    doc: &mut Doc,
    mark: &Mark,
    start_time: Rational,
    frame_duration: Rational,
    depth: usize,
) {
    let element = if mark.chapter {
        "chapter-marker"
    } else {
        "marker"
    };
    let mut marker = String::new();
    attribute(&mut marker, "start", &rational_seconds(start_time));
    attribute(
        &mut marker,
        "duration",
        &frames_to_seconds(mark.record_out - mark.record_in, frame_duration),
    );
    attribute(&mut marker, "value", &mark.name);
    if let Some(note) = &mark.comment {
        attribute(&mut marker, "note", note);
    }
    doc.line(depth, &format!("<{element}{marker}/>"));
}

fn fcp_format_name(width: u32, height: u32, rate: Rational) -> Option<String> {
    let code = match (rate.num(), rate.den()) {
        (24000, 1001) => "2398",
        (24, 1) => "24",
        (25, 1) => "25",
        (30000, 1001) => "2997",
        (30, 1) => "30",
        (50, 1) => "50",
        (60000, 1001) => "5994",
        (60, 1) => "60",
        (90, 1) => "90",
        (100, 1) => "100",
        (120000, 1001) => "11988",
        (120, 1) => "120",
        _ => return None,
    };
    let stem = match (width, height) {
        (1920, 1080) => "FFVideoFormat1080p",
        (1280, 720) => "FFVideoFormat720p",
        (3840, 2160) => "FFVideoFormatRateUHD2160p",
        (4096, 2160) => "FFVideoFormatRate4096x2160p",
        _ => return None,
    };
    Some(format!("{stem}{code}"))
}

fn audio_layout(channels: u32) -> &'static str {
    match channels {
        1 => "mono",
        2 => "stereo",
        _ => "surround",
    }
}

fn audio_rate_name(sample_rate: u32) -> Option<&'static str> {
    match sample_rate {
        44100 => Some("44.1k"),
        48000 => Some("48k"),
        96000 => Some("96k"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The XML parser
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub struct Node {
    pub name: String,
    pub attributes: Vec<(String, String)>,
    pub children: Vec<Node>,
    pub text: String,
}

impl Node {
    pub fn attribute(&self, name: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    pub fn child(&self, name: &str) -> Option<&Node> {
        self.children.iter().find(|found| found.name == name)
    }

    pub fn children_of(&self, name: &str) -> Vec<&Node> {
        self.children
            .iter()
            .filter(|found| found.name == name)
            .collect()
    }

    pub fn child_text(&self, name: &str) -> Option<&str> {
        self.child(name).map(|found| found.text.as_str())
    }
}

pub fn parse_xml(text: &str) -> R<Node> {
    if text.chars().any(|c| {
        matches!(
            c,
            '\u{0}'..='\u{8}' | '\u{b}' | '\u{c}' | '\u{e}'..='\u{1f}' | '\u{fffe}' | '\u{ffff}'
        )
    }) {
        return Err("The project contains an invalid XML character".into());
    }
    let bytes = text.as_bytes();
    let mut position = if text.starts_with('\u{feff}') { 3 } else { 0 };
    let mut stack: Vec<Node> = Vec::new();
    let mut root: Option<Node> = None;
    loop {
        skip_space(bytes, &mut position);
        if position >= bytes.len() {
            break;
        }
        if bytes[position] != b'<' {
            let start = position;
            while position < bytes.len() && bytes[position] != b'<' {
                position += 1;
            }
            let decoded = decode_entities(&text[start..position])?;
            match stack.last_mut() {
                Some(node) => node.text.push_str(&decoded),
                None => {
                    if !decoded.trim().is_empty() {
                        return Err("the document carries text outside its root element".to_owned());
                    }
                }
            }
            continue;
        }
        if text[position..].starts_with("<?") {
            let end = find(text, position, "?>")
                .ok_or_else(|| "a processing instruction is never closed".to_owned())?;
            position = end + 2;
            continue;
        }
        if text[position..].starts_with("<!--") {
            let end = find(text, position, "-->")
                .ok_or_else(|| "a comment is never closed".to_owned())?;
            position = end + 3;
            continue;
        }
        if text[position..].starts_with("<![CDATA[") {
            let end = find(text, position, "]]>")
                .ok_or_else(|| "a character data section is never closed".to_owned())?;
            let body = &text[position + 9..end];
            match stack.last_mut() {
                Some(node) => node.text.push_str(body),
                None => return Err("character data sits outside the root element".to_owned()),
            }
            position = end + 3;
            continue;
        }
        if text[position..].starts_with("<!") {
            position = find_doctype_end(bytes, position)?;
            continue;
        }
        if text[position..].starts_with("</") {
            let end =
                find(text, position, ">").ok_or_else(|| "an end tag is never closed".to_owned())?;
            let name = text[position + 2..end].trim();
            if name.is_empty() {
                return Err("an end tag carries no name".to_owned());
            }
            let node = stack
                .pop()
                .ok_or_else(|| format!("{name:?} closes an element that was never opened"))?;
            if node.name != name {
                return Err(format!(
                    "{name:?} closes {:?}, which was opened earlier",
                    node.name
                ));
            }
            close(&mut stack, &mut root, node)?;
            position = end + 1;
            continue;
        }
        let end = find_tag_end(bytes, position)?;
        let body = &text[position + 1..end];
        let self_closing = body.ends_with('/');
        let body = body.trim_end_matches('/').trim_end();
        let mut parts = body.splitn(2, char::is_whitespace);
        let name = parts
            .next()
            .filter(|part| !part.is_empty())
            .ok_or_else(|| "an opening tag carries no name".to_owned())?;
        let mut node = Node {
            name: name.to_owned(),
            attributes: Vec::new(),
            children: Vec::new(),
            text: String::new(),
        };
        if let Some(rest) = parts.next() {
            for (key, value) in parse_attributes(rest)? {
                if node.attributes.iter().any(|(found, _)| *found == key) {
                    return Err(format!("the element {name:?} carries {key:?} twice"));
                }
                node.attributes.push((key, value));
            }
        }
        if self_closing {
            close(&mut stack, &mut root, node)?;
        } else {
            stack.push(node);
        }
        position = end + 1;
    }
    if let Some(open) = stack.last() {
        return Err(format!("{:?} is never closed", open.name));
    }
    root.ok_or_else(|| "the document carries no root element".to_owned())
}

fn close(stack: &mut Vec<Node>, root: &mut Option<Node>, node: Node) -> R<()> {
    match stack.last_mut() {
        Some(parent) => parent.children.push(node),
        None => {
            if root.is_some() {
                return Err("the document carries more than one root element".to_owned());
            }
            *root = Some(node);
        }
    }
    Ok(())
}

fn skip_space(bytes: &[u8], position: &mut usize) {
    while *position < bytes.len() && bytes[*position].is_ascii_whitespace() {
        *position += 1;
    }
}

fn find_tag_end(bytes: &[u8], start: usize) -> R<usize> {
    let mut position = start + 1;
    let mut quote: Option<u8> = None;
    while position < bytes.len() {
        let byte = bytes[position];
        match quote {
            Some(expected) if byte == expected => quote = None,
            Some(_) => {}
            None if byte == b'"' || byte == b'\'' => quote = Some(byte),
            None if byte == b'>' => return Ok(position),
            None => {}
        }
        position += 1;
    }
    Err("an element is never closed".to_owned())
}

fn find_doctype_end(bytes: &[u8], start: usize) -> R<usize> {
    let mut position = start + 2;
    let mut depth: usize = 0;
    while position < bytes.len() {
        match bytes[position] {
            b'[' => depth += 1,
            b']' => depth = depth.saturating_sub(1),
            b'>' if depth == 0 => return Ok(position + 1),
            _ => {}
        }
        position += 1;
    }
    Err("a document type declaration is never closed".to_owned())
}

fn find(text: &str, from: usize, marker: &str) -> Option<usize> {
    text[from..].find(marker).map(|found| from + found)
}

fn parse_attributes(text: &str) -> R<Vec<(String, String)>> {
    let bytes = text.as_bytes();
    let mut position = 0;
    let mut out = Vec::new();
    while position < bytes.len() {
        skip_space(bytes, &mut position);
        if position >= bytes.len() {
            break;
        }
        let start = position;
        while position < bytes.len()
            && bytes[position] != b'='
            && !bytes[position].is_ascii_whitespace()
        {
            position += 1;
        }
        let key = &text[start..position];
        if key.is_empty() {
            return Err("an attribute carries no name".to_owned());
        }
        skip_space(bytes, &mut position);
        if bytes.get(position) != Some(&b'=') {
            return Err(format!("the attribute {key:?} carries no value"));
        }
        position += 1;
        skip_space(bytes, &mut position);
        let quote = *bytes
            .get(position)
            .ok_or_else(|| format!("the attribute {key:?} carries no value"))?;
        if quote != b'"' && quote != b'\'' {
            return Err(format!("the attribute {key:?} is not quoted"));
        }
        position += 1;
        let value_start = position;
        while position < bytes.len() && bytes[position] != quote {
            position += 1;
        }
        if position >= bytes.len() {
            return Err(format!("the attribute {key:?} is never closed"));
        }
        let value = decode_entities(&text[value_start..position])?;
        out.push((key.to_owned(), value));
        position += 1;
    }
    Ok(out)
}

fn decode_entities(text: &str) -> R<String> {
    if !text.contains('&') {
        return Ok(text.to_owned());
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(position) = rest.find('&') {
        out.push_str(&rest[..position]);
        let after = &rest[position + 1..];
        let end = after
            .find(';')
            .ok_or_else(|| "a character reference is never closed".to_owned())?;
        let body = &after[..end];
        let decoded = match body {
            "amp" => "&".to_owned(),
            "lt" => "<".to_owned(),
            "gt" => ">".to_owned(),
            "quot" => "\"".to_owned(),
            "apos" => "'".to_owned(),
            _ if body.starts_with("#x") || body.starts_with("#X") => {
                let code = u32::from_str_radix(&body[2..], 16)
                    .map_err(|_| format!("{body:?} is not a hexadecimal reference"))?;
                char::from_u32(code)
                    .ok_or_else(|| format!("{body:?} is not a character"))?
                    .to_string()
            }
            _ if body.starts_with('#') => {
                let code = u32::from_str_radix(&body[1..], 10)
                    .map_err(|_| format!("{body:?} is not a decimal reference"))?;
                char::from_u32(code)
                    .ok_or_else(|| format!("{body:?} is not a character"))?
                    .to_string()
            }
            other => return Err(format!("{other:?} is not a character reference")),
        };
        out.push_str(&decoded);
        rest = &after[end + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

// ---------------------------------------------------------------------------
// The receipt
// ---------------------------------------------------------------------------

fn receipt(
    action: &str,
    sequence: &Sequence,
    format: &str,
    output: Option<&Path>,
    bytes: &[u8],
    edl_conform: Option<Value>,
) -> Value {
    let mut timecode = Map::new();
    timecode.insert(
        "start".to_owned(),
        Value::String(sequence.clock(sequence.start)),
    );
    timecode.insert(
        "end".to_owned(),
        Value::String(sequence.clock(sequence.end)),
    );
    timecode.insert(
        "duration".to_owned(),
        Value::String(sequence.clock(sequence.end - sequence.start)),
    );
    timecode.insert(
        "frames".to_owned(),
        Value::from(sequence.end - sequence.start),
    );
    timecode.insert(
        "timebase".to_owned(),
        Value::String(format!("{}", sequence.timebase.fps())),
    );
    timecode.insert("drop_frame".to_owned(), Value::from(sequence.drop_frame));

    let mut reels = Vec::new();
    let mut linked_reels = 0usize;
    let mut offline_reels = 0usize;
    for reel in sequence.reels.values() {
        if reel.is_linked() {
            linked_reels += 1;
        } else {
            offline_reels += 1;
        }
        let mut entry = Map::new();
        entry.insert("reel".to_owned(), Value::String(reel.name.clone()));
        entry.insert(
            "path".to_owned(),
            match &reel.path {
                Some(path) => Value::String(path.display().to_string()),
                None => Value::Null,
            },
        );
        entry.insert("width".to_owned(), Value::from(reel.width));
        entry.insert("height".to_owned(), Value::from(reel.height));
        entry.insert(
            "frame_rate".to_owned(),
            Value::String(format!("{}", reel.frame_rate)),
        );
        entry.insert(
            "timecode_rate".to_owned(),
            Value::String(format!("{}", reel.source_timebase.fps())),
        );
        entry.insert(
            "drop_frame".to_owned(),
            Value::from(reel.source_drop_frame),
        );
        entry.insert(
            "start_timecode".to_owned(),
            Value::String(reel.clock(reel.start_timecode)),
        );
        entry.insert(
            "frame_duration".to_owned(),
            Value::String(rate_frame_duration(reel.frame_rate)),
        );
        entry.insert(
            "duration".to_owned(),
            Value::String(format!("{}", reel.duration)),
        );
        entry.insert(
            "audio_tracks".to_owned(),
            Value::Array(
                reel.audio
                    .iter()
                    .map(|track| {
                        let mut audio = Map::new();
                        audio.insert("channels".to_owned(), Value::from(track.channels));
                        audio.insert("sample_rate".to_owned(), Value::from(track.sample_rate));
                        audio.insert(
                            "bit_depth".to_owned(),
                            match track.bit_depth {
                                Some(depth) => Value::from(depth),
                                None => Value::Null,
                            },
                        );
                        Value::Object(audio)
                    })
                    .collect(),
            ),
        );
        entry.insert("probed".to_owned(), Value::from(reel.probed));
        entry.insert("linked".to_owned(), Value::from(reel.is_linked()));
        entry.insert("offline".to_owned(), Value::from(reel.is_offline()));
        entry.insert(
            "container".to_owned(),
            Value::String(reel.container.clone()),
        );
        reels.push(Value::Object(entry));
    }

    let mut video = 0;
    let mut audio = 0;
    let mut retimed_clips = 0;
    for cut in &sequence.cuts {
        if cut.video_track.is_some() {
            video += 1;
        }
        if cut.audio_track.is_some() {
            audio += 1;
        }
        if cut.retime.is_some() {
            retimed_clips += 1;
        }
    }

    let media_status = if offline_reels == 0 {
        "all_linked"
    } else if linked_reels == 0 {
        "offline_only"
    } else {
        "mixed_linked_and_offline"
    };

    let mut out = Map::new();
    out.insert("action".to_owned(), Value::String(action.to_owned()));
    out.insert("format".to_owned(), Value::String(format.to_owned()));
    if format == "fcpxml" {
        out.insert(
            "fcpxml_version".to_owned(),
            Value::String(sequence.fcpxml_version.clone()),
        );
    }
    out.insert(
        "output".to_owned(),
        match output {
            Some(path) => Value::String(path.display().to_string()),
            None => Value::Null,
        },
    );
    out.insert("bytes".to_owned(), Value::from(bytes.len() as u64));
    out.insert("clips".to_owned(), Value::from(sequence.cuts.len()));
    out.insert("retimed_clips".to_owned(), Value::from(retimed_clips));
    out.insert(
        "transitions".to_owned(),
        Value::from(sequence.transitions.len()),
    );
    out.insert("markers".to_owned(), Value::from(sequence.marks.len()));
    out.insert(
        "track_counts".to_owned(),
        serde_json::json!({ "video": video, "audio": audio }),
    );
    out.insert("linked_reels".to_owned(), Value::from(linked_reels));
    out.insert("offline_reels".to_owned(), Value::from(offline_reels));
    out.insert(
        "media_status".to_owned(),
        Value::String(media_status.to_owned()),
    );
    out.insert("timecode".to_owned(), Value::Object(timecode));
    out.insert("reels".to_owned(), Value::Array(reels));
    if let Some(conform) = edl_conform {
        out.insert("edl_conform".to_owned(), conform);
    }
    out.insert("validation".to_owned(), Value::String("passed".to_owned()));
    Value::Object(out)
}

// ---------------------------------------------------------------------------
// The entry point
// ---------------------------------------------------------------------------

/// Runs one NLE interchange action.
pub fn operation(request: &Value) -> R<Value> {
    for key in request
        .as_object()
        .ok_or("Expected an NLE request object")?
        .keys()
    {
        if !matches!(
            key.as_str(),
            "action"
                | "format"
                | "output"
                | "source"
                | "content"
                | "title"
                | "timebase"
                | "drop_frame"
                | "include_markers"
                | "reel_prefix"
                | "pretty_print"
                | "fcpxml_version"
                | "edl_tracks"
                | "reels"
                | "clips"
                | "transitions"
                | "markers"
        ) {
            return Err(format!("Unknown nle_export field {key:?}"));
        }
    }
    let action = match request.get("action") {
        None => "export",
        Some(Value::String(text)) => text.as_str(),
        Some(other) => return Err(format!("action must be a name, not {}", kind_of(other))),
    };
    match action {
        "export" => export(request),
        "validate" => validate(request),
        "import" => import_project(request),
        "status" => status(request),
        "formats" => formats(),
        other => Err(format!(
            "{other:?} is not an NLE interchange action; use export, validate, import, status or formats"
        )),
    }
}

/// Writes the sequence and proves the bytes that landed on the disk.
fn export(request: &Value) -> R<Value> {
    let format = format_of(request)?;
    let output = output_path(request)?;
    let sequence = resolve(request)?;
    if output.is_symlink() {
        return Err("The export destination must not be a symbolic link".into());
    }
    if let Ok(destination) = output.canonicalize() {
        for path in sequence
            .reels
            .values()
            .filter_map(|reel| reel.path.as_ref())
        {
            if path
                .canonicalize()
                .is_ok_and(|source| source == destination)
            {
                return Err(format!(
                    "The export would overwrite reel {}",
                    path.display()
                ));
            }
        }
    }
    let edl_conform = edl_conform_summary(&format, &sequence)?;
    let bytes = generate(&format, &sequence)?;
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("{} could not be created: {e}", parent.display()))?;
        }
    }
    use std::io::Write;
    let nonce = getrandom::u64().map_err(|e| e.to_string())?;
    let stage = output.with_file_name(format!(".interchange-{nonce:016x}.tmp"));
    let mut file = fs::File::create_new(&stage)
        .map_err(|e| format!("{} could not be staged: {e}", output.display()))?;
    let publish = (|| -> R<()> {
        file.write_all(&bytes)
            .and_then(|_| file.sync_all())
            .map_err(|e| format!("{} could not be written: {e}", output.display()))?;
        drop(file);
        let landed = fs::read(&stage).map_err(|e| format!("Project readback failed: {e}"))?;
        if landed != bytes {
            return Err("The staged project differs from the export".into());
        }
        verify_bytes(&format, &sequence, &landed)?;
        fs::rename(&stage, &output)
            .map_err(|e| format!("{} could not be published: {e}", output.display()))
    })();
    if let Err(error) = publish {
        let _ = fs::remove_file(stage);
        return Err(error);
    }
    Ok(receipt(
        "export",
        &sequence,
        &format,
        Some(&output),
        &bytes,
        edl_conform,
    ))
}

/// Proves a sequence round-trips through its document without writing one.
fn validate(request: &Value) -> R<Value> {
    let sequence = resolve(request)?;
    let format = format_of(request)?;
    let edl_conform = edl_conform_summary(&format, &sequence)?;
    let bytes = generate(&format, &sequence)?;
    verify_bytes(&format, &sequence, &bytes)?;
    Ok(receipt(
        "validate",
        &sequence,
        &format,
        None,
        &bytes,
        edl_conform,
    ))
}

fn edl_conform_summary(format: &str, sequence: &Sequence) -> R<Option<Value>> {
    if format != "edl" {
        return Ok(None);
    }
    let plan = plan_edl(sequence)?;
    Ok(sequence.edl_tracks.as_ref().map(|sel| {
        serde_json::json!({
            "strategy": "selected_tracks",
            "video_track": sel.video_track,
            "audio_tracks": sel.audio_tracks,
            "exported_events": plan.events.len(),
            "omitted_cuts": plan.omitted_cuts,
        })
    }))
}

/// Conservative working-set multiplier for in-memory interchange parsing
/// (raw file buffer + DOM / archive member expansion).
const IMPORT_WORKING_SET_MULTIPLIER: u64 = 4;

/// Enforce the active R16 resource-mode memory ceiling (`Standard` = 50% RAM
/// default, `Performance` = usable max minus reserve, `YOLO` = uncapped) before
/// allocating input buffers or extracting binary archive members.
pub(crate) fn check_import_memory_budget(
    payload_bytes: u64,
    multiplier: u64,
    context: &str,
) -> R<()> {
    let policy = shared_policy();
    if policy.mode == ResourceMode::Yolo {
        return Ok(());
    }
    let ceiling = policy.system_ceiling();
    if ceiling == crate::memory_budget::UNBOUNDED_CEILING {
        return Ok(());
    }
    let required = payload_bytes.saturating_mul(multiplier.max(1));
    if required > ceiling {
        return Err(format!(
            "{context} requires ~{required} bytes ({payload_bytes} byte payload x {multiplier}), \
             exceeding the active {} memory budget ceiling of {ceiling} bytes; \
             switch resource mode to Performance or YOLO, or raise the memory ceiling",
            policy.mode.label()
        ));
    }
    Ok(())
}

/// Imports an NLE interchange document (any of the 9 supported formats) into a
/// canonical Disc Library sequence payload ready for inspection or re-export.
fn import_project(request: &Value) -> R<Value> {
    let source = optional_text(request, "source")?;
    let inline = optional_text(request, "content")?;
    let (bytes, source_path) = match (source, inline) {
        (Some(path_text), None) => {
            if path_text.trim().is_empty() {
                return Err("the import source path is empty".to_owned());
            }
            let path = PathBuf::from(&path_text);
            let meta = fs::metadata(&path)
                .map_err(|e| format!("{} could not be inspected: {e}", path.display()))?;
            if !meta.is_file() {
                return Err(format!("{} is not a regular file", path.display()));
            }
            let file_len = meta.len();
            check_import_memory_budget(
                file_len,
                IMPORT_WORKING_SET_MULTIPLIER,
                &format!("NLE import of {}", path.display()),
            )?;
            let data =
                fs::read(&path).map_err(|e| format!("{} could not be read: {e}", path.display()))?;
            (data, Some(path))
        }
        (None, Some(text)) => {
            check_import_memory_budget(
                text.len() as u64,
                IMPORT_WORKING_SET_MULTIPLIER,
                "NLE inline import",
            )?;
            (text.into_bytes(), None)
        }
        (Some(_), Some(_)) => {
            return Err("provide either source or content for import, not both".to_owned());
        }
        (None, None) => {
            return Err("import requires a source file path or inline content".to_owned());
        }
    };

    let format = match optional_text(request, "format")? {
        Some(f) => {
            if !FORMATS.contains(&f.as_str()) {
                return Err(format!(
                    "{f:?} is not an NLE interchange format; use one of {}",
                    FORMATS.join(", ")
                ));
            }
            f
        }
        None => detect_import_format(&bytes, source_path.as_deref())?,
    };

    let default_tb = optional_text(request, "timebase")?;
    let mut imported = match format.as_str() {
        "edl" => text_formats::import_edl(&bytes, default_tb.as_deref())?,
        "xmeml" => text_formats::import_xmeml(&bytes)?,
        "fcpxml" => text_formats::import_fcpxml(&bytes)?,
        "aaf" => binary_formats::import_aaf(&bytes)?,
        "omf" => binary_formats::import_omf(&bytes)?,
        "drt" => binary_formats::import_drt(&bytes)?,
        "otio" => text_formats::import_otio(&bytes)?,
        "ale" => text_formats::import_ale(&bytes, default_tb.as_deref())?,
        "cdl" => text_formats::import_cdl(&bytes)?,
        other => return Err(format!("unsupported import format {other:?}")),
    };

    if let Some(obj) = imported.as_object_mut() {
        obj.insert("action".to_owned(), Value::String("import".to_owned()));
        obj.insert("source_format".to_owned(), Value::String(format));
        obj.insert(
            "source".to_owned(),
            match source_path {
                Some(p) => Value::String(p.display().to_string()),
                None => Value::Null,
            },
        );
        obj.insert("bytes".to_owned(), Value::from(bytes.len() as u64));
    }
    Ok(imported)
}

fn detect_import_format(bytes: &[u8], path: Option<&Path>) -> R<String> {
    if bytes.len() >= 8 && bytes[0..8] == [0xD0, 0xCF, 0x11, 0xE0, 0xA1, 0xB1, 0x1A, 0xE1] {
        return Ok("aaf".to_owned());
    }
    if bytes.len() >= 24
        && bytes[bytes.len() - 24..bytes.len() - 16]
            == [0xA4, 0x43, 0x4D, 0xA5, 0x48, 0x64, 0x72, 0xD7]
    {
        return Ok("omf".to_owned());
    }
    if bytes.len() >= 4 && &bytes[0..4] == b"PK\x03\x04" {
        return Ok("drt".to_owned());
    }
    if let Ok(text) = std::str::from_utf8(bytes) {
        let trimmed = text.trim_start_matches('\u{feff}').trim_start();
        if trimmed.starts_with('{') && trimmed.contains("\"OTIO_SCHEMA\"") {
            return Ok("otio".to_owned());
        }
        if trimmed.contains("<fcpxml") {
            return Ok("fcpxml".to_owned());
        }
        if trimmed.contains("<xmeml") {
            return Ok("xmeml".to_owned());
        }
        if trimmed.contains("<ColorDecisionList") {
            return Ok("cdl".to_owned());
        }
        if trimmed.starts_with("Heading") && trimmed.contains("\nColumn") {
            return Ok("ale".to_owned());
        }
        if trimmed.starts_with("TITLE:") || trimmed.contains("FCM:") {
            return Ok("edl".to_owned());
        }
    }
    if let Some(ext) = path.and_then(|p| p.extension()).and_then(|s| s.to_str()) {
        let ext = ext.to_ascii_lowercase();
        let guess = match ext.as_str() {
            "edl" => Some("edl"),
            "xml" | "xmeml" => Some("xmeml"),
            "fcpxml" => Some("fcpxml"),
            "aaf" => Some("aaf"),
            "omf" => Some("omf"),
            "drt" => Some("drt"),
            "otio" => Some("otio"),
            "ale" => Some("ale"),
            "cdl" | "cc" | "ccc" => Some("cdl"),
            _ => None,
        };
        if let Some(fmt) = guess {
            return Ok(fmt.to_owned());
        }
    }
    Err("could not detect NLE interchange format; specify \"format\" explicitly".to_owned())
}

/// Reports the configuration an export runs with.
fn status(request: &Value) -> R<Value> {
    let timebase_text =
        optional_text(request, "timebase")?.unwrap_or_else(|| DEFAULT_TIMEBASE.to_owned());
    let timebase = parse_timebase(&timebase_text)
        .map_err(|e| format!("the sequence frame rate {timebase_text:?}: {e}"))?;
    let drop_frame = optional_flag(request, "drop_frame")?.unwrap_or(DEFAULT_DROP_FRAME)
        && timebase.drop_frame();
    let format = format_of(request)?;
    let mut out = Map::new();
    out.insert("action".to_owned(), Value::String("status".to_owned()));
    out.insert("format".to_owned(), Value::String(format.clone()));
    out.insert(
        "extension".to_owned(),
        Value::String(extension(&format).unwrap_or("txt").to_owned()),
    );
    out.insert(
        "timebase".to_owned(),
        Value::String(format!("{}", timebase.fps())),
    );
    out.insert("drop_frame".to_owned(), Value::from(drop_frame));
    out.insert(
        "include_markers".to_owned(),
        Value::from(optional_flag(request, "include_markers")?.unwrap_or(DEFAULT_INCLUDE_MARKERS)),
    );
    out.insert(
        "reel_prefix".to_owned(),
        Value::String(
            optional_text(request, "reel_prefix")?
                .unwrap_or_else(|| DEFAULT_REEL_PREFIX.to_owned()),
        ),
    );
    out.insert(
        "pretty_print".to_owned(),
        Value::from(optional_flag(request, "pretty_print")?.unwrap_or(DEFAULT_PRETTY_PRINT)),
    );
    out.insert(
        "fcpxml_version".to_owned(),
        Value::String(
            optional_text(request, "fcpxml_version")?
                .unwrap_or_else(|| DEFAULT_FCPXML_VERSION.to_owned()),
        ),
    );
    out.insert(
        "formats".to_owned(),
        formats()?
            .get("formats")
            .cloned()
            .unwrap_or(Value::Array(Vec::new())),
    );
    Ok(Value::Object(out))
}

fn format_of(request: &Value) -> R<String> {
    let format = optional_text(request, "format")?.unwrap_or_else(|| DEFAULT_FORMAT.to_owned());
    if FORMATS.contains(&format.as_str()) {
        Ok(format)
    } else {
        Err(format!(
            "{format:?} is not an NLE interchange format; use one of {}",
            FORMATS.join(", ")
        ))
    }
}

fn output_path(request: &Value) -> R<PathBuf> {
    let text = want_text(request, "output")?;
    if text.trim().is_empty() {
        return Err("the output path is empty".to_owned());
    }
    Ok(PathBuf::from(text))
}

fn generate(format: &str, sequence: &Sequence) -> R<Vec<u8>> {
    match format {
        "edl" => write_edl(sequence),
        "xmeml" => Ok(write_xmeml(sequence)),
        "fcpxml" => Ok(write_fcpxml(sequence)),
        "aaf" => binary_formats::write_aaf(sequence),
        "omf" => binary_formats::write_omf(sequence),
        "drt" => binary_formats::write_drt(sequence),
        "otio" => Ok(text_formats::write_otio(sequence)),
        "ale" => Ok(text_formats::write_ale(sequence)),
        "cdl" => Ok(text_formats::write_cdl(sequence)),
        other => Err(format!("unsupported format {other:?}")),
    }
}

fn verify_bytes(format: &str, sequence: &Sequence, bytes: &[u8]) -> R<()> {
    match format {
        "aaf" => binary_formats::verify_aaf(sequence, bytes),
        "omf" => binary_formats::verify_omf(sequence, bytes),
        "drt" => binary_formats::verify_drt(sequence, bytes),
        _ => {
            let text =
                std::str::from_utf8(bytes).map_err(|e| format!("the document is not UTF-8: {e}"))?;
            match format {
                "edl" => verify_edl(sequence, text),
                "xmeml" => verify_xmeml(sequence, text),
                "fcpxml" => verify_fcpxml(sequence, text),
                "otio" => text_formats::verify_otio(sequence, text),
                "ale" => text_formats::verify_ale(sequence, text),
                "cdl" => text_formats::verify_cdl(sequence, text),
                other => Err(format!("unsupported format {other:?}")),
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Strict semantic verifiers for EDL, XMEML, and FCPXML
// ---------------------------------------------------------------------------

fn verify_edl(sequence: &Sequence, text: &str) -> R<()> {
    let plan = plan_edl(sequence)?;
    let parsed = read_edl(text)?;
    if parsed.title != sequence.title {
        return Err(format!(
            "the list is titled {:?}, the sequence is titled {:?}",
            parsed.title, sequence.title
        ));
    }
    if parsed.drop_frame != sequence.drop_frame {
        return Err("the list carries the wrong frame count mode".to_owned());
    }
    if parsed.conform != plan.conform_comment {
        return Err("the list carries a mismatched conform header".to_owned());
    }
    if parsed.events.len() != plan.events.len() {
        return Err(format!(
            "the list carries {} events, the planned EDL carries {} events",
            parsed.events.len(),
            plan.events.len()
        ));
    }
    for (position, (event, planned)) in parsed.events.iter().zip(plan.events.iter()).enumerate() {
        let cut = &sequence.cuts[planned.cut_index];
        let reel = &sequence.reels[&cut.reel];
        if event.number as usize != position + 1 {
            return Err(format!(
                "event {} is numbered {}, expected {}",
                position + 1,
                event.number,
                position + 1
            ));
        }
        let source_in = reel.clock(cut.source_in);
        let source_out = reel.clock(cut.source_out);
        let record_in = sequence.clock(cut.record_in);
        let record_out = sequence.clock(cut.record_out);
        if event.reel != cut.reel
            || event.track != planned.primary_track
            || event.aud_ext != planned.aud_ext
            || event.source_in != source_in
            || event.source_out != source_out
            || event.record_in != record_in
            || event.record_out != record_out
        {
            return Err(format!(
                "event {} does not match planned cut {:?}",
                event.number, cut.name
            ));
        }
        match (event.m2_speed_fps, planned.m2_speed_fps) {
            (Some(got), Some(want)) if (got - want).abs() <= 0.15 => {}
            (None, None) => {}
            _ => {
                return Err(format!(
                    "event {} M2 speed mismatch for {:?}",
                    event.number, cut.name
                ))
            }
        }
        if reel.frame_rate != sequence.timebase.fps() {
            let want_sr = (format!("{}", reel.frame_rate), reel.source_drop_frame);
            if event.source_rate.as_ref() != Some(&want_sr) {
                return Err(format!(
                    "event {} is missing mixed-rate SOURCE RATE comment",
                    event.number
                ));
            }
        }
    }
    for (number, name) in &parsed.names {
        if *number == 0 || *number as usize > plan.events.len() {
            return Err(format!("clip name past end of EDL event {number}"));
        }
        let cut = &sequence.cuts[plan.events[*number as usize - 1].cut_index];
        if &cut.name != name {
            return Err(format!(
                "event {number} is named {name:?}, expected {:?}",
                cut.name
            ));
        }
    }
    let mut want: Vec<(String, String)> = sequence
        .marks
        .iter()
        .map(|mark| (sequence.clock(mark.record_in), mark.name.clone()))
        .collect();
    want.sort();
    let mut got = parsed.comments;
    got.sort();
    if got != want {
        return Err(format!(
            "the list carries location comments {got:?}, expected {want:?}"
        ));
    }
    Ok(())
}

fn verify_xmeml(sequence: &Sequence, text: &str) -> R<()> {
    let document = parse_xml(text)?;
    if document.name != "xmeml" {
        return Err(format!(
            "the document root is {:?}, not \"xmeml\"",
            document.name
        ));
    }
    if document.attribute("version") != Some("5") {
        return Err("the document is not XMEML schema 5".to_owned());
    }
    let sequence_node = document
        .child("sequence")
        .ok_or_else(|| "the document carries no sequence".to_owned())?;
    let name = sequence_node
        .child_text("name")
        .ok_or_else(|| "the sequence carries no name".to_owned())?;
    if name != sequence.title {
        return Err(format!(
            "the sequence is named {name:?}, expected {:?}",
            sequence.title
        ));
    }
    let duration: i64 = sequence_node
        .child_text("duration")
        .and_then(|text| text.parse().ok())
        .ok_or_else(|| "the sequence carries no duration".to_owned())?;
    if duration != sequence.end - sequence.start {
        return Err(format!(
            "the sequence runs {duration} frames, expected {}",
            sequence.end - sequence.start
        ));
    }
    let rate_node = sequence_node
        .child("rate")
        .ok_or_else(|| "the sequence carries no rate".to_owned())?;
    let timebase: i64 = rate_node
        .child_text("timebase")
        .and_then(|text| text.parse().ok())
        .ok_or_else(|| "the sequence rate carries no timebase".to_owned())?;
    let ntsc = rate_node
        .child_text("ntsc")
        .map(|text| text == "TRUE")
        .ok_or_else(|| "the sequence rate carries no NTSC flag".to_owned())?;
    let rate = sequence.timebase.fps();
    let want_label = xmeml_timebase(rate);
    let want_ntsc = ntsc_flag(rate) == "TRUE";
    let clock = sequence_node
        .child("timecode")
        .ok_or("Missing sequence timecode")?;
    if clock
        .child_text("frame")
        .and_then(|s| s.parse::<i64>().ok())
        != Some(sequence.start)
        || clock.child_text("displayformat") != Some(if sequence.drop_frame { "DF" } else { "NDF" })
    {
        return Err("Incorrect sequence clock".into());
    }
    if timebase != want_label || ntsc != want_ntsc {
        return Err(format!(
            "the sequence rate reads {timebase}/{ntsc}, expected {want_label}/{want_ntsc}"
        ));
    }

    let media = sequence_node
        .child("media")
        .ok_or_else(|| "the sequence carries no media".to_owned())?;
    let mut seen = BTreeSet::new();
    let mut seen_transitions = 0usize;
    for kind in ["video", "audio"] {
        let Some(section) = media.child(kind) else {
            continue;
        };
        for track in section.children_of("track") {
            seen_transitions += track.children_of("transitionitem").len();
            for item in track.children_of("clipitem") {
                let item_name = item
                    .child_text("name")
                    .ok_or_else(|| "a clip item carries no name".to_owned())?;
                let id = item
                    .attribute("id")
                    .and_then(|id| id.strip_prefix("clipitem-"))
                    .and_then(|id| id.parse::<usize>().ok())
                    .and_then(|id| id.checked_sub(1))
                    .ok_or("Missing or invalid clip item id")?;
                let cut = sequence.cuts.get(id / 2).ok_or("Unknown clip item id")?;
                let stream = if kind == "video" {
                    cut.video_track
                } else {
                    cut.audio_track
                }
                .ok_or("Missing clip track")?;
                if id % 2 != usize::from(kind == "audio")
                    || !seen.insert(id)
                    || cut.name != item_name
                    || track.attribute("id") != Some(format!("{kind}-track-{stream}").as_str())
                {
                    return Err(format!(
                        "Unexpected or repeated {kind} clip item {item_name:?}"
                    ));
                }
                let reel = &sequence.reels[&cut.reel];
                // Verify clipitem source rate matches reel source clock.
                let item_rate = item.child("rate").ok_or("Missing clipitem rate")?;
                if item_rate
                    .child_text("timebase")
                    .and_then(|s| s.parse::<i64>().ok())
                    != Some(xmeml_timebase(reel.source_timebase.fps()))
                    || item_rate.child_text("ntsc") != Some(ntsc_flag(reel.source_timebase.fps()))
                {
                    return Err(format!("Wrong source rate on clip item {item_name:?}"));
                }
                for (key, frame) in [("in", cut.source_in), ("out", cut.source_out)] {
                    if item.child_text(key).and_then(|s| s.parse::<i64>().ok()) != Some(frame) {
                        return Err(format!("Wrong source {key} for {item_name:?}"));
                    }
                }
                let start: i64 = item
                    .child_text("start")
                    .and_then(|text| text.parse().ok())
                    .ok_or_else(|| "a clip item carries no start".to_owned())?;
                if start != cut.record_in - sequence.start {
                    return Err(format!(
                        "clip item {item_name:?} starts at {start}, expected {}",
                        cut.record_in - sequence.start
                    ));
                }
                let end: i64 = item
                    .child_text("end")
                    .and_then(|text| text.parse().ok())
                    .ok_or_else(|| "a clip item carries no end".to_owned())?;
                if end != cut.record_out - sequence.start {
                    return Err(format!(
                        "clip item {item_name:?} ends at {end}, expected {}",
                        cut.record_out - sequence.start
                    ));
                }
                // Verify timeremap filter matches cut.retime.
                let remap = item.children_of("filter").into_iter().find(|f| {
                    f.child("effect")
                        .and_then(|e| e.child_text("effectid"))
                        == Some("timeremap")
                });
                match (&cut.retime, remap) {
                    (Some(expected_retime), Some(filter)) => {
                        let effect = filter.child("effect").ok_or("missing timeremap effect")?;
                        let graph = effect
                            .children_of("parameter")
                            .into_iter()
                            .find(|p| p.child_text("parameterid") == Some("graphdict"))
                            .ok_or("missing timeremap graphdict")?;
                        let kfs = graph.children_of("keyframe");
                        if kfs.len() != expected_retime.points.len() {
                            return Err(format!(
                                "timeremap keyframe count mismatch on {item_name:?}"
                            ));
                        }
                        for (kf, want) in kfs.iter().zip(expected_retime.points.iter()) {
                            let when = parse_rational_seconds(
                                kf.child_text("when").ok_or("missing keyframe when")?,
                            )?;
                            let val = parse_rational_seconds(
                                kf.child_text("value").ok_or("missing keyframe value")?,
                            )?;
                            if when != want.record_offset || val != want.source_time {
                                return Err(format!(
                                    "timeremap keyframe mismatch on {item_name:?}"
                                ));
                            }
                        }
                    }
                    (Some(_), None) => {
                        return Err(format!(
                            "retimed clip item {item_name:?} is missing timeremap filter"
                        ));
                    }
                    (None, Some(_)) => {
                        return Err(format!(
                            "unretimed clip item {item_name:?} carries unexpected timeremap"
                        ));
                    }
                    (None, None) => {}
                }
                let file = item
                    .child("file")
                    .ok_or_else(|| "a clip item carries no file".to_owned())?;
                if file.child_text("name") != Some(reel.name.as_str()) {
                    return Err(format!("clip item {item_name:?} points at the wrong reel"));
                }
                let url = file
                    .child_text("pathurl")
                    .ok_or_else(|| "a file carries no path URL".to_owned())?;
                let path = decode_file_url(url)?;
                let want = reel_path(reel).display().to_string();
                if Path::new(&path) != Path::new(&want) {
                    return Err(format!(
                        "the file path URL reads {path:?}, the reel is at {want:?}"
                    ));
                }
            }
        }
    }
    let want_items = sequence
        .cuts
        .iter()
        .filter(|cut| cut.video_track.is_some())
        .count()
        + sequence
            .cuts
            .iter()
            .filter(|cut| cut.audio_track.is_some())
            .count();
    if seen.len() != want_items {
        return Err(format!(
            "the document carries {} clip items, expected {want_items}",
            seen.len()
        ));
    }
    if seen_transitions != sequence.transitions.len() {
        return Err(format!(
            "the document carries {seen_transitions} transitions, expected {}",
            sequence.transitions.len()
        ));
    }
    let marks = sequence_node.children_of("marker");
    if marks.len() != sequence.marks.len() {
        return Err(format!(
            "the document carries {} markers, expected {}",
            marks.len(),
            sequence.marks.len()
        ));
    }
    for (mark, wanted) in marks.iter().zip(sequence.marks.iter()) {
        let name = mark
            .child_text("name")
            .ok_or_else(|| "a marker carries no name".to_owned())?;
        if name != wanted.name {
            return Err(format!(
                "the marker is named {name:?}, expected {:?}",
                wanted.name
            ));
        }
        let start: i64 = mark
            .child_text("in")
            .and_then(|text| text.parse().ok())
            .ok_or_else(|| "a marker carries no start".to_owned())?;
        if start != wanted.record_in - sequence.start {
            return Err(format!(
                "the marker {name:?} starts at {start}, expected {}",
                wanted.record_in - sequence.start
            ));
        }
    }
    Ok(())
}

/// Extracted clip placement read back from an FCPXML document for semantic proof.
#[derive(Clone, Debug)]
struct ExtractedFcpPlacement {
    name: String,
    reel: String,
    lane: i32,
    video_track: Option<u32>,
    audio_track: Option<u32>,
    channels: Vec<u32>,
    record_in: i64,
    record_out: i64,
    source_in_time: Rational,
    source_out_time: Rational,
    retime_points: Option<Vec<(Rational, Rational, String)>>,
    conform_src_rate: Option<String>,
}

/// Checks an FCPXML 1.15 (or legacy 1.14/1.13/1.12/1.11) document semantically against every cut, lane,
/// source range, timeMap, conform-rate, per-reel format, transition, and marker.
fn verify_fcpxml(sequence: &Sequence, text: &str) -> R<()> {
    let frame_duration = sequence.timebase.frame_duration();
    let document = parse_xml(text)?;
    if document.name != "fcpxml" {
        return Err(format!(
            "the document root is {:?}, not \"fcpxml\"",
            document.name
        ));
    }
    if document.attribute("version") != Some(sequence.fcpxml_version.as_str()) {
        return Err(format!(
            "the document FCPXML schema is {:?}, expected {:?}",
            document.attribute("version"),
            sequence.fcpxml_version
        ));
    }
    let resources = document
        .child("resources")
        .ok_or_else(|| "the document carries no resources".to_owned())?;

    let mut format_map: BTreeMap<String, (u32, u32, Rational)> = BTreeMap::new();
    for fmt in resources.children_of("format") {
        let id = fmt.attribute("id").ok_or("format resource carries no id")?;
        let fd = parse_rational_seconds(
            fmt.attribute("frameDuration")
                .ok_or("format resource carries no frameDuration")?,
        )?;
        let w: u32 = fmt
            .attribute("width")
            .and_then(|s| s.parse().ok())
            .ok_or("format resource carries invalid width")?;
        let h: u32 = fmt
            .attribute("height")
            .and_then(|s| s.parse().ok())
            .ok_or("format resource carries invalid height")?;
        format_map.insert(id.to_owned(), (w, h, fd));
    }
    let seq_fmt = format_map
        .get("r1")
        .ok_or("resources carry no sequence format r1")?;
    if seq_fmt.2 != frame_duration {
        return Err(format!(
            "sequence format r1 frameDuration is {}, expected {frame_duration}",
            seq_fmt.2
        ));
    }

    let assets = resources.children_of("asset");
    if assets.len() != sequence.reels.len() {
        return Err(format!(
            "the document carries {} assets, the sequence cuts {} reels",
            assets.len(),
            sequence.reels.len()
        ));
    }
    let mut asset_reels: BTreeMap<String, String> = BTreeMap::new();
    for asset in &assets {
        let name = asset
            .attribute("name")
            .ok_or_else(|| "an asset carries no name".to_owned())?;
        let reel = sequence
            .reels
            .get(name)
            .ok_or_else(|| format!("the asset {name:?} is not a reel of the sequence"))?;
        let asset_dur = parse_rational_seconds(
            asset
                .attribute("duration")
                .ok_or("asset carries no duration")?,
        )?;
        if asset_dur != reel.duration {
            return Err(format!("The asset {name:?} has an incorrect duration"));
        }
        let fmt_ref = asset.attribute("format").ok_or("asset carries no format")?;
        let afmt = format_map
            .get(fmt_ref)
            .ok_or_else(|| format!("asset {name:?} references unknown format {fmt_ref:?}"))?;
        if afmt.2 != Rational::new(reel.frame_rate.den(), reel.frame_rate.num()) {
            return Err(format!(
                "asset {name:?} format {fmt_ref:?} frameDuration {} does not match reel rate {}",
                afmt.2, reel.frame_rate
            ));
        }
        asset_reels.insert(
            asset
                .attribute("id")
                .ok_or_else(|| format!("the asset {name:?} carries no id"))?
                .to_owned(),
            name.to_owned(),
        );
        let representation = asset
            .child("media-rep")
            .ok_or_else(|| format!("the asset {name:?} carries no media representation"))?;
        let url = representation
            .attribute("src")
            .ok_or_else(|| "a media representation carries no source".to_owned())?;
        let path = decode_file_url(url)?;
        let want = reel_path(reel).display().to_string();
        if Path::new(&path) != Path::new(&want) {
            return Err(format!(
                "the asset {name:?} points at {path:?}, the reel is at {want:?}"
            ));
        }
    }

    let library = document
        .child("library")
        .ok_or_else(|| "the document carries no library".to_owned())?;
    let event = library
        .child("event")
        .ok_or_else(|| "the library carries no event".to_owned())?;
    let project = event
        .child("project")
        .ok_or_else(|| "the event carries no project".to_owned())?;
    let sequence_node = project
        .child("sequence")
        .ok_or_else(|| "the project carries no sequence".to_owned())?;
    if sequence_node.attribute("tcFormat") != Some(if sequence.drop_frame { "DF" } else { "NDF" }) {
        return Err("the sequence carries the wrong timecode format".to_owned());
    }
    if sequence_node.attribute("duration")
        != Some(frames_to_seconds(sequence.end - sequence.start, frame_duration).as_str())
    {
        return Err("Incorrect project duration".into());
    }
    let want_start = frames_to_seconds(sequence.start, frame_duration);
    if sequence_node.attribute("tcStart") != Some(want_start.as_str()) {
        return Err(format!(
            "the sequence starts at {:?}, expected {want_start:?}",
            sequence_node.attribute("tcStart")
        ));
    }
    let spine = sequence_node
        .child("spine")
        .ok_or_else(|| "the sequence carries no spine".to_owned())?;

    let mut placements: Vec<ExtractedFcpPlacement> = Vec::new();
    let mut markers_found: Vec<usize> = Vec::new();
    let mut expected_cursor: i64 = 0;

    for element in &spine.children {
        if element.name == "transition" {
            continue;
        }
        let offset_frames =
            parse_frames(element.attribute("offset").unwrap_or("0s"), frame_duration)?;
        let dur_frames =
            parse_frames(element.attribute("duration").unwrap_or("0s"), frame_duration)?;
        if offset_frames != expected_cursor {
            return Err(format!(
                "primary spine discontinuity at {offset_frames} frames (expected {expected_cursor})"
            ));
        }
        expected_cursor += dur_frames;
        let elem_local_start =
            parse_rational_seconds(element.attribute("start").unwrap_or("0s"))?;
        let elem_record_in = sequence.start + offset_frames;

        // Verify markers on this primary spine element.
        for marker in element
            .children
            .iter()
            .filter(|child| matches!(child.name.as_str(), "marker" | "chapter-marker"))
        {
            let at_sec =
                parse_rational_seconds(marker.attribute("start").ok_or("Missing marker start")?)?;
            let rel_sec = at_sec - elem_local_start;
            let rel_frames_rat = rel_sec
                .checked_div(&frame_duration)
                .ok_or("Marker start does not fit frame grid")?;
            if rel_frames_rat.den() != 1 {
                return Err("Marker start is not aligned to sequence frame grid".to_owned());
            }
            let mark_record_in = elem_record_in + rel_frames_rat.num();
            let duration = parse_frames(
                marker
                    .attribute("duration")
                    .ok_or("Missing marker duration")?,
                frame_duration,
            )?;
            let value = marker.attribute("value").ok_or("Missing marker name")?;
            let matched = sequence
                .marks
                .iter()
                .enumerate()
                .find(|(idx, mark)| {
                    !markers_found.contains(idx)
                        && mark.name == value
                        && mark.record_in == mark_record_in
                        && mark.record_out - mark.record_in == duration
                        && mark.chapter == (marker.name == "chapter-marker")
                        && mark.comment.as_deref() == marker.attribute("note")
                })
                .map(|(idx, _)| idx)
                .ok_or_else(|| format!("Unexpected project marker {value:?}"))?;
            markers_found.push(matched);
        }

        match element.name.as_str() {
            "gap" => {}
            "asset-clip" => {
                placements.push(extract_fcpxml_clip(
                    element,
                    &asset_reels,
                    elem_record_in,
                    dur_frames,
                    0,
                    frame_duration,
                )?);
            }
            other => return Err(format!("{other:?} is not a valid primary spine element")),
        }

        // Extract every anchored secondary lane clip inside this primary element.
        for child in element.children_of("asset-clip") {
            let lane: i32 = child
                .attribute("lane")
                .and_then(|s| s.parse().ok())
                .filter(|&l| l != 0)
                .ok_or("anchored asset-clip carries missing or zero lane")?;
            let child_offset_sec = parse_rational_seconds(
                child
                    .attribute("offset")
                    .ok_or("anchored asset-clip carries no offset")?,
            )?;
            let rel_sec = child_offset_sec - elem_local_start;
            let rel_frames_rat = rel_sec
                .checked_div(&frame_duration)
                .ok_or("anchored clip offset overflow")?;
            if rel_frames_rat.den() != 1 {
                return Err("anchored clip offset is not frame-aligned".to_owned());
            }
            let child_rec_in = elem_record_in + rel_frames_rat.num();
            let child_dur_frames = parse_frames(
                child
                    .attribute("duration")
                    .ok_or("anchored asset-clip carries no duration")?,
                frame_duration,
            )?;
            placements.push(extract_fcpxml_clip(
                child,
                &asset_reels,
                child_rec_in,
                child_dur_frames,
                lane,
                frame_duration,
            )?);
        }
    }

    if expected_cursor != sequence.end - sequence.start {
        return Err(format!(
            "primary spine ends at {expected_cursor} frames, expected {}",
            sequence.end - sequence.start
        ));
    }
    if markers_found.len() != sequence.marks.len() {
        return Err(format!(
            "the spine carries {} markers, expected {}",
            markers_found.len(),
            sequence.marks.len()
        ));
    }

    // Reconstruct expected placements (one per video cut + one per split/audio-only lane)
    // and prove a 1-to-1 semantic bijection on reel, name, track, channels, record range,
    // source range, timeMap, and conform-rate!
    let mut used = vec![false; placements.len()];
    for cut in &sequence.cuts {
        let reel = &sequence.reels[&cut.reel];
        let want_conform = if reel.frame_rate != sequence.timebase.fps() {
            Some(conform_rate_label(reel.frame_rate))
        } else {
            None
        };
        let want_retime: Option<Vec<(Rational, Rational, String)>> = cut.retime.as_ref().map(|r| {
            r.points
                .iter()
                .map(|p| {
                    (
                        p.record_offset,
                        p.source_time,
                        fcpxml_interp_for_schema(&p.interp, &sequence.fcpxml_version).to_owned(),
                    )
                })
                .collect()
        });
        let want_channels = sequence.channel_numbers(cut);

        // Expected video placement (if cut has video_track)
        if let Some(vt) = cut.video_track {
            let expected_lane = if vt == 1 { 0 } else { (vt as i32) - 1 };
            let audio_bundled = vt == 1 && cut.audio_track == Some(1);
            let want_at = if audio_bundled { Some(1) } else { None };
            let want_ch = if audio_bundled {
                want_channels.clone()
            } else {
                Vec::new()
            };
            let pos = placements
                .iter()
                .enumerate()
                .position(|(i, p)| {
                    !used[i]
                        && p.name == cut.name
                        && p.reel == cut.reel
                        && p.lane == expected_lane
                        && p.video_track == Some(vt)
                        && p.audio_track == want_at
                        && p.channels == want_ch
                        && p.record_in == cut.record_in
                        && p.record_out == cut.record_out
                        && p.source_in_time == cut.source_in_time
                        && p.source_out_time == cut.source_out_time
                        && p.retime_points == want_retime
                        && p.conform_src_rate == want_conform
                })
                .ok_or_else(|| {
                    format!(
                        "FCPXML does not preserve video cut {:?} (reel {}, V{}, record {}..{}, source {}s..{}s)",
                        cut.name,
                        cut.reel,
                        vt,
                        cut.record_in,
                        cut.record_out,
                        cut.source_in_time,
                        cut.source_out_time
                    )
                })?;
            used[pos] = true;
        }

        // Expected separate audio placement (if audio_track is set and not bundled on V1+A1)
        if let Some(at) = cut.audio_track {
            let bundled = cut.video_track == Some(1) && at == 1;
            if !bundled {
                let expected_lane = -(at as i32);
                let pos = placements
                    .iter()
                    .enumerate()
                    .position(|(i, p)| {
                        !used[i]
                            && p.name == cut.name
                            && p.reel == cut.reel
                            && p.lane == expected_lane
                            && p.video_track.is_none()
                            && p.audio_track == Some(at)
                            && p.channels == want_channels
                            && p.record_in == cut.record_in
                            && p.record_out == cut.record_out
                            && p.source_in_time == cut.source_in_time
                            && p.source_out_time == cut.source_out_time
                            && p.retime_points == want_retime
                            && p.conform_src_rate == want_conform
                    })
                    .ok_or_else(|| {
                        format!(
                            "FCPXML does not preserve audio cut {:?} (reel {}, A{}, record {}..{}, source {}s..{}s)",
                            cut.name,
                            cut.reel,
                            at,
                            cut.record_in,
                            cut.record_out,
                            cut.source_in_time,
                            cut.source_out_time
                        )
                    })?;
                used[pos] = true;
            }
        }
    }

    if let Some((extra_idx, _)) = used.iter().enumerate().find(|(_, &matched)| !matched) {
        return Err(format!(
            "FCPXML contains an unexpected extra story element {:?}",
            placements[extra_idx].name
        ));
    }

    Ok(())
}

fn extract_fcpxml_clip(
    element: &Node,
    asset_reels: &BTreeMap<String, String>,
    record_in: i64,
    dur_frames: i64,
    lane: i32,
    frame_duration: Rational,
) -> R<ExtractedFcpPlacement> {
    let reference = element
        .attribute("ref")
        .ok_or_else(|| "an asset clip carries no reference".to_owned())?;
    let reel = asset_reels
        .get(reference)
        .ok_or_else(|| format!("the asset clip points at {reference:?}, which is not an asset"))?
        .clone();
    let name = element
        .attribute("name")
        .ok_or_else(|| "an asset clip carries no name".to_owned())?
        .to_owned();
    let local_start = parse_rational_seconds(element.attribute("start").unwrap_or("0s"))?;
    let record_dur_sec = Rational::from_int(dur_frames) * frame_duration;

    let (source_in_time, source_out_time, retime_points) = if let Some(tm) =
        element.child("timeMap")
    {
        let pts = tm.children_of("timept");
        if pts.len() < 2 {
            return Err(format!("timeMap on {name:?} carries fewer than 2 timepts"));
        }
        let mut parsed_pts = Vec::with_capacity(pts.len());
        for pt in pts {
            let t = parse_rational_seconds(pt.attribute("time").ok_or("timept missing time")?)?;
            let v = parse_rational_seconds(pt.attribute("value").ok_or("timept missing value")?)?;
            let interp = pt.attribute("interp").unwrap_or("linear").to_owned();
            parsed_pts.push((t - local_start, v, interp));
        }
        if parsed_pts[0].0 != Rational::from_int(0) {
            return Err(format!(
                "timeMap on {name:?} does not begin at clip start"
            ));
        }
        if parsed_pts.last().unwrap().0 != record_dur_sec {
            return Err(format!(
                "timeMap on {name:?} ends at {}s, expected clip duration {record_dur_sec}s",
                parsed_pts.last().unwrap().0
            ));
        }
        let src_in = parsed_pts[0].1;
        let src_out = parsed_pts.last().unwrap().1;
        (src_in, src_out, Some(parsed_pts))
    } else {
        (local_start, local_start + record_dur_sec, None)
    };

    let conform_src_rate = element
        .child("conform-rate")
        .and_then(|c| c.attribute("srcFrameRate"))
        .map(str::to_owned);

    let active_acs = element
        .children_of("audio-channel-source")
        .into_iter()
        .find(|n| n.attribute("active") != Some("0"));
    let channels: Vec<u32> = active_acs
        .and_then(|n| n.attribute("srcCh"))
        .map(|s| {
            s.split(',')
                .filter_map(|p| p.trim().parse::<u32>().ok())
                .collect()
        })
        .unwrap_or_default();

    let (video_track, audio_track) = if lane < 0 {
        (None, Some((-lane) as u32))
    } else if lane > 0 {
        (Some((lane + 1) as u32), None)
    } else {
        // Primary spine (lane 0) carries V1, plus A1 if audio is active here.
        let at = if active_acs.is_some()
            || element
                .attribute("audioRole")
                .is_some_and(|r| !r.is_empty())
        {
            Some(1)
        } else {
            None
        };
        (Some(1), at)
    };

    Ok(ExtractedFcpPlacement {
        name,
        reel,
        lane,
        video_track,
        audio_track,
        channels,
        record_in,
        record_out: record_in + dur_frames,
        source_in_time,
        source_out_time,
        retime_points,
        conform_src_rate,
    })
}

/// Parses an exact rational seconds string written as `Ns` or `N/Ds` (allowing negative).
pub(crate) fn parse_rational_seconds(text: &str) -> R<Rational> {
    let text = text
        .trim()
        .strip_suffix('s')
        .ok_or_else(|| format!("{text:?} is not a seconds value"))?;
    let (numerator, denominator) = match text.split_once('/') {
        Some((numerator, denominator)) => (
            numerator
                .parse::<i64>()
                .map_err(|_| format!("{text:?} is not a rational number"))?,
            denominator
                .parse::<i64>()
                .map_err(|_| format!("{text:?} is not a rational number"))?,
        ),
        None => (
            text.parse::<i64>()
                .map_err(|_| format!("{text:?} is not a rational number"))?,
            1,
        ),
    };
    if denominator == 0 {
        return Err(format!("{text:?} divides by zero"));
    }
    Rational::checked_new(numerator, denominator)
        .ok_or_else(|| format!("{text:?} does not fit"))
}

/// Reads one rational seconds value written as `Ns` or `N/Ds` and returns the
/// whole number of frames it names on one grid.
pub(crate) fn parse_frames(text: &str, frame_duration: Rational) -> R<i64> {
    let seconds = parse_rational_seconds(text)?;
    let frames = seconds
        .checked_div(&frame_duration)
        .ok_or_else(|| format!("{text:?} does not fit the document"))?;
    if frames.den() != 1 {
        return Err(format!(
            "{text:?} is not a whole number of frames on this grid"
        ));
    }
    Ok(frames.num())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn project() -> Value {
        json!({
            "action":"validate","timebase":"25",
            "reels":{
                "B":{"width":720,"height":576,"frame_rate":"25","duration":"29.97"},
                "A":{"width":720,"height":576,"frame_rate":"25","duration":"12"}
            },
            "clips":[
                {"name":"Take","reel":"A","video_track":1,"source_in":"00:00:03:00","source_out":"00:00:04:00","record_in":"00:00:00:00"},
                {"name":"Take","reel":"B","video_track":1,"source_in":"00:00:01:00","source_out":"00:00:02:00","record_in":"00:00:02:00"},
                {"name":"Take","reel":"A","video_track":2,"source_in":"00:00:05:00","source_out":"00:00:06:00","record_in":"00:00:02:00"}
            ],
            "markers":[
                {"name":"Opening","time":"00:00:00:00","comment":"Start & cue"},
                {"name":"Break","time":"00:00:01:05","kind":"chapter"},
                {"name":"Overlap","time":"00:00:02:05"}
            ]
        })
    }

    #[test]
    fn repeated_names_parallel_tracks_and_gap_markers_round_trip() {
        let mut request = project();
        // Multi-track V1+V2 timelines succeed on all multi-track formats.
        for format in FORMATS {
            request["format"] = json!(format);
            if format == "edl" {
                // CMX 3600 refuses parallel V1+V2 overlap without explicit track selection (P1-02).
                assert!(operation(&request).is_err(), "EDL must refuse V2 overlap");
                let mut conformed = request.clone();
                conformed["edl_tracks"] = json!({"video_track": 1});
                let receipt = operation(&conformed).unwrap();
                assert_eq!(receipt["edl_conform"]["omitted_cuts"], 1);
                assert_eq!(receipt["edl_conform"]["exported_events"], 2);
                continue;
            }
            let receipt = operation(&request).unwrap();
            assert_eq!(receipt["markers"], 3);
            assert_eq!(receipt["reels"][0]["reel"], "A");
            assert_eq!(receipt["reels"][1]["duration"], "2997/100");
            assert_eq!(receipt["offline_reels"], 2);
            assert_eq!(receipt["media_status"], "offline_only");
        }
        let sequence = resolve(&request).unwrap();
        let fcpxml = String::from_utf8(write_fcpxml(&sequence)).unwrap();
        assert!(fcpxml.contains("<fcpxml version=\"1.15\">"), "{fcpxml}");
        assert!(fcpxml.contains("lane=\"1\""), "{fcpxml}");
        assert!(fcpxml.contains("<marker start=\"3s\""), "{fcpxml}");
        assert!(fcpxml.contains("note=\"Start &amp; cue\""), "{fcpxml}");
        assert!(fcpxml.contains("<chapter-marker start=\"1/5s\""), "{fcpxml}");
        assert!(verify_fcpxml(&sequence, &fcpxml.replace("start=\"3s\"", "start=\"4s\"")).is_err());
        // Tampering with lane or secondary source range must fail semantic verification.
        assert!(verify_fcpxml(&sequence, &fcpxml.replace("lane=\"1\"", "lane=\"2\"")).is_err());
        assert!(verify_fcpxml(&sequence, &fcpxml.replace("start=\"5s\"", "start=\"6s\"")).is_err());

        // Single-track EDL still accepts legacy lists omitting 'C'.
        let mut single_track = project();
        single_track["clips"].as_array_mut().unwrap().pop();
        single_track["format"] = json!("edl");
        let single_seq = resolve(&single_track).unwrap();
        let list = String::from_utf8(write_edl(&single_seq).unwrap()).unwrap();
        assert!(list.contains("V     C  "), "{list}");
        verify_edl(&single_seq, &list.replace(" C  ", " ")).unwrap();
    }

    #[test]
    fn fcpxml_retime_preserves_source_range_and_rejects_unmapped_stretch() {
        let request = json!({
            "action": "validate",
            "format": "fcpxml",
            "timebase": "25",
            "reels": {"A": {"width": 1920, "height": 1080, "frame_rate": "25", "duration": "10"}},
            "clips": [{
                "name": "HalfSpeed",
                "reel": "A",
                "video_track": 1,
                "source_in": "00:00:01:00",
                "source_out": "00:00:02:00",
                "record_in": "00:00:00:00",
                "record_out": "00:00:02:00"
            }]
        });
        let receipt = operation(&request).unwrap();
        assert_eq!(receipt["retimed_clips"], 1);
        let seq = resolve(&request).unwrap();
        let xml = String::from_utf8(write_fcpxml(&seq)).unwrap();
        assert!(xml.contains("<timeMap"), "{xml}");
        assert!(xml.contains("value=\"1s\""), "{xml}");
        assert!(xml.contains("value=\"2s\""), "{xml}");
        assert!(verify_fcpxml(&seq, &xml).is_ok());

        // Stripping timeMap or altering source_out in timeMap must FAIL verify_fcpxml (P1-01).
        let stripped = format!(
            "{}{}",
            &xml[..xml.find("<timeMap").unwrap()],
            &xml[xml.find("</timeMap>").unwrap() + "</timeMap>".len()..]
        );
        assert!(verify_fcpxml(&seq, &stripped).is_err());
        assert!(verify_fcpxml(&seq, &xml.replace("value=\"2s\"", "value=\"3s\"")).is_err());
    }

    #[test]
    fn mixed_rate_source_timecode_and_conform_round_trip() {
        // 24 fps source reel cut inside a 29.97 DF sequence with explicit 24 fps source timecodes.
        let request = json!({
            "action": "validate",
            "format": "fcpxml",
            "timebase": "30000/1001",
            "drop_frame": true,
            "reels": {
                "Film": {"width": 1920, "height": 1080, "frame_rate": "24", "duration": "30"}
            },
            "clips": [{
                "name": "CinemaShot",
                "reel": "Film",
                "video_track": 1,
                "source_in": "00:00:01:23",
                "source_out": "00:00:03:23",
                "record_in": "00:00:00;00"
            }]
        });
        let receipt = operation(&request).unwrap();
        assert_eq!(receipt["reels"][0]["timecode_rate"], "24");
        assert_eq!(receipt["reels"][0]["drop_frame"], false);
        let seq = resolve(&request).unwrap();
        // Frame 00:00:01:23 at 24 fps is frame index 47 = 47/24s (NOT 53/30s on 29.97!).
        assert_eq!(seq.cuts[0].source_in, 47);
        assert_eq!(seq.cuts[0].source_out, 95);
        assert_eq!(seq.cuts[0].source_in_time, Rational::new(47, 24));
        assert_eq!(seq.cuts[0].source_out_time, Rational::new(95, 24));

        // Frame 24 does not exist on a 24 fps reel even inside a 30 fps sequence.
        let mut bad = request.clone();
        bad["clips"][0]["source_in"] = json!("00:00:01:24");
        assert!(operation(&bad).is_err());

        let xml = String::from_utf8(write_fcpxml(&seq)).unwrap();
        assert!(xml.contains("<conform-rate srcFrameRate=\"24\""), "{xml}");
        assert!(xml.contains("frameDuration=\"1/24s\""), "{xml}");
    }

    #[test]
    fn clock_bounds_and_reel_limits_reject_bad_input_locally() {
        let mut request = project();
        for bad in ["00:00:00:25", "00:00:00:99"] {
            request["clips"][0]["source_in"] = json!(bad);
            assert!(operation(&request).is_err());
        }
        request["clips"][0]["source_in"] = json!("00:00:03:00");
        request["reels"]["A"]["duration"] = json!("3");
        assert!(operation(&request).unwrap_err().contains("ends at"));
        let mut ok = project();
        ok["format"] = json!("xmeml");
        assert!(operation(&ok).is_ok());
        for (rate, nominal) in [("23.976", 24), ("29.97", 30), ("59.94", 60)] {
            let fps = parse_timebase(rate).unwrap().fps();
            assert_eq!(xmeml_timebase(fps), nominal);
            assert_eq!(ntsc_flag(fps), "TRUE");
        }
    }
}
