//! NLE project interchange export.
//!
//! A Disc Library sequence leaves the product as one of three documents: a
//! CMX 3600 edit decision list, an XMEML sequence, or a
//! FCPXML project. Each one is written by a pure Rust generator that reads the
//! real media behind the sequence, and every document is read back and checked
//! against the sequence it came from before the export is called finished.
//!
//! The module holds:
//!
//! * [`FORMATS`] and [`extension`] — the documents this module writes.
//! * [`Spec`] — the sequence, the reels it cuts and the markers over it.
//! * [`Reel`] — the real media behind a reel, read from the file itself.
//! * the three writers and the three readers that prove them.
//! * [`operation`] — the one entry point the command line and the service
//!   server both call.
//!
//! Every position is an exact number of frames on the sequence's own frame
//! grid, so a 29.97 sequence keeps its dropping clock and a 25 sequence keeps
//! its own. Independent reels are measured on the shared CPU pool.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

use crate::media_pipeline::compute::{parallel_map, ComputeTopology};
use crate::media_pipeline::mp4::{read_tracks, Mp4Track};
use crate::media_pipeline::types::MemoryPolicy;
use crate::memory_budget::{shared_policy, ResourceMode};
use crate::timeline_edl::{Rational, Timebase, Timecode};

type R<T> = Result<T, String>;

/// The interchange formats this module writes.
pub const FORMATS: [&str; 3] = ["edl", "xmeml", "fcpxml"];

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

/// Whether the XML documents are indented for a person to read.
pub const DEFAULT_PRETTY_PRINT: bool = true;

/// The file extension one format is written with.
pub fn extension(format: &str) -> Option<&'static str> {
    match format {
        "edl" => Some("edl"),
        "xmeml" => Some("xml"),
        "fcpxml" => Some("fcpxml"),
        _ => None,
    }
}

/// The document one format produces, in the words a person reads.
fn description(format: &str) -> &'static str {
    match format {
        "edl" => "CMX 3600 edit decision list",
        "xmeml" => "XMEML sequence",
        "fcpxml" => "FCPXML project",
        _ => "unknown format",
    }
}

/// What one format carries out of a sequence.
fn carries(format: &str) -> &'static [&'static str] {
    match format {
        "edl" => &[
            "title",
            "frame count mode",
            "numbered edit events",
            "reel names",
            "track designations",
            "source and record timecodes",
            "clip name and location comments",
        ],
        "xmeml" => &[
            "sequence name and duration",
            "sequence rate",
            "video and audio tracks",
            "clip items with source and record frames",
            "media files with their real path URLs",
            "chapter and cue markers",
        ],
        "fcpxml" => &[
            "sequence duration and timecode format",
            "format and asset resources",
            "spine of asset clips and gaps",
            "chapter markers and cues",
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
    Ok(Value::Object(out))
}

// ---------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------

/// The sequence one export writes: its grid, its cuts and its markers.
#[derive(Clone, Debug)]
pub struct Spec {
    /// The name of the sequence, also the document title.
    pub title: String,
    /// The frame grid every position is measured on.
    pub timebase: Timebase,
    /// Whether the sequence clock skips frame numbers.
    pub drop_frame: bool,
    /// The reels the sequence cuts, keyed by the name the document carries.
    pub reels: BTreeMap<String, ReelSpec>,
    /// The cuts, in the order they are written.
    pub clips: Vec<ClipSpec>,
    /// The chapter and cue markers over the sequence.
    pub markers: Vec<MarkerSpec>,
    /// Whether markers travel with the sequence.
    pub include_markers: bool,
    /// The text put in front of every reel name in the document.
    pub reel_prefix: String,
    /// Whether the XML documents are indented.
    pub pretty_print: bool,
}

/// One reel the sequence cuts.
#[derive(Clone, Debug, Default)]
pub struct ReelSpec {
    /// The real media file behind the reel, when one is named.
    pub path: Option<PathBuf>,
    /// The picture width, required when no file is named.
    pub width: Option<u32>,
    /// The picture height, required when no file is named.
    pub height: Option<u32>,
    /// The picture frame rate, required when no file is named.
    pub frame_rate: Option<String>,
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
    /// The first frame taken from the source.
    pub source_in: Timecode,
    /// The first frame after the last frame taken from the source.
    pub source_out: Timecode,
    /// The first frame the cut occupies on the sequence.
    pub record_in: Timecode,
    /// The first frame after the last frame the cut occupies, derived from the
    /// source span when the request does not name it.
    pub record_out: Option<Timecode>,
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
    if !text.bytes().all(|b| b.is_ascii_digit()) {
        return Err(format!("{what} {text:?} is not a whole number"));
    }
    text.parse::<i64>()
        .map_err(|_| format!("{what} {text:?} is not a whole number"))
}

/// Reads one frame rate, written as an exact fraction or as a decimal.
///
/// The SMPTE labels 23.976, 29.97 and 59.94 name the rates that divide a whole
/// number by 1001, so they resolve to those exact fractions rather than to the
/// decimal they are printed with.
pub fn parse_rate(text: &str) -> R<Rational> {
    parse_quantity(text, true)
}

fn parse_quantity(text: &str, rate_label: bool) -> R<Rational> {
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
        let rate = Rational::new(numerator, denominator);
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
        let rate = Rational::new(parse_whole(whole, "the frame rate")?, 1);
        if rate.is_zero() {
            return Err(format!("the frame rate {text:?} is not above zero"));
        }
        return Ok(rate);
    }
    let labelled = match whole {
        "23" if fraction == "976" => Some((24000, 1001)),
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
    let rate = Rational::new(numerator, scale);
    if rate.is_zero() || rate.is_negative() {
        return Err(format!("the frame rate {text:?} is not above zero"));
    }
    Ok(rate)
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

/// Reads one clock reading out of a request.
fn read_timecode(value: &Value, key: &str) -> R<Timecode> {
    let found = field(value, key)?;
    let text = found
        .as_str()
        .ok_or_else(|| format!("{key:?} must be a clock reading, not {}", kind_of(found)))?;
    Timecode::parse(text).map_err(|e| format!("{key:?} {text:?}: {e}"))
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

    let nominal = timebase.nominal_rate().ok_or("No sequence clock")?;
    let check_clock = |reading: Timecode| -> R<()> {
        if reading.frames >= nominal {
            return Err(format!(
                "{} exceeds the {nominal} fps clock",
                reading.to_text(drop_frame)
            ));
        }
        let index = timebase
            .index_with(reading, drop_frame)
            .map_err(|e| e.to_string())?;
        // Leave space for an inferred out point and for marker offsets.
        index
            .checked_mul(timebase.fps().den())
            .and_then(|n| n.checked_mul(2))
            .ok_or("The clock reading exceeds the document time range")?;
        Ok(())
    };
    let mut clips = Vec::new();
    for entry in want_list(value, "clips")? {
        let clip = clip_spec(&entry)?;
        for reading in [clip.source_in, clip.source_out, clip.record_in]
            .into_iter()
            .chain(clip.record_out)
        {
            check_clock(reading)?;
        }
        clips.push(clip);
    }
    if clips.is_empty() {
        return Err("the sequence carries no cuts".to_owned());
    }

    let mut markers = Vec::new();
    for entry in optional_list(value, "markers")? {
        let marker = marker_spec(entry)?;
        if include_markers {
            check_clock(marker.record_in)?;
            if let Some(duration) = marker.duration {
                check_clock(duration)?;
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
        markers,
        include_markers,
        reel_prefix,
        pretty_print,
    })
}

/// Reads one reel.
fn reel_spec(value: &Value) -> R<ReelSpec> {
    let path = optional_text(value, "path")?.map(PathBuf::from);
    let width = optional_small(value, "width")?;
    let height = optional_small(value, "height")?;
    let frame_rate = optional_text(value, "frame_rate")?;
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
        duration,
        audio,
    })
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
    Ok(ClipSpec {
        name,
        reel,
        video_track,
        audio_track,
        channels,
        source_in: read_timecode(value, "source_in")?,
        source_out: read_timecode(value, "source_out")?,
        record_in: read_timecode(value, "record_in")?,
        record_out: optional_timecode(value, "record_out")?,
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

/// The real media behind one reel, read from the file itself.
#[derive(Clone, Debug)]
pub struct Reel {
    /// The reel name the document carries.
    pub name: String,
    /// The file the reel was read from, when there is one.
    pub path: Option<PathBuf>,
    /// The picture width.
    pub width: u32,
    /// The picture height.
    pub height: u32,
    /// The picture frame rate.
    pub frame_rate: Rational,
    /// The running length of the reel, in seconds.
    pub duration: Rational,
    /// The sound tracks the reel carries.
    pub audio: Vec<AudioTrack>,
    /// Whether the numbers came out of the file.
    pub probed: bool,
}

/// One sound track of a reel.
#[derive(Clone, Debug)]
pub struct AudioTrack {
    /// The number of channels the track carries.
    pub channels: u32,
    /// The sound sample rate in hertz.
    pub sample_rate: u32,
    /// The number of bits per sound sample, when it is known.
    pub bit_depth: Option<u32>,
}

/// Reads the media behind one reel.
///
/// A reel that names a file is measured from that file: the picture size, the
/// frame rate, the running length and every sound track come out of the
/// container. A reel that names no file must state all of them, and a stated
/// number that contradicts the file is refused rather than reconciled.
fn read_reel(name: &str, requested: &ReelSpec) -> R<Reel> {
    let mut probed_width = None;
    let mut probed_height = None;
    let mut probed_rate = None;
    let mut probed_duration = None;
    let mut probed_audio: Vec<AudioTrack> = Vec::new();
    if let Some(path) = &requested.path {
        let tracks = read_tracks(path)
            .map_err(|e| format!("reel {name:?}: {} could not be read: {e}", path.display()))?;
        let picture = tracks
            .iter()
            .filter(|track| track.enabled && track.is_video())
            .collect::<Vec<_>>();
        if picture.len() > 1 {
            return Err(format!(
                "reel {name:?}: {} carries more than one picture track",
                path.display()
            ));
        }
        let track = picture
            .first()
            .ok_or_else(|| format!("reel {name:?}: {} carries no picture track", path.display()))?;
        probed_width = Some(track.width);
        probed_height = Some(track.height);
        probed_rate = Some(picture_rate(track).ok_or_else(|| {
            format!(
                "reel {name:?}: the picture track of {} carries no frame rate",
                path.display()
            )
        })?);
        let mut longest = Rational::default();
        for track in tracks.iter().filter(|track| track.enabled) {
            if track.timescale == 0 {
                continue;
            }
            let seconds = Rational::new(track.duration_ticks as i64, track.timescale as i64);
            if seconds > longest {
                longest = seconds;
            }
            if track.handler == *b"soun" {
                probed_audio.push(AudioTrack {
                    channels: u32::from(track.channels),
                    sample_rate: track.sample_rate,
                    bit_depth: None,
                });
            }
        }
        if longest.is_zero() {
            return Err(format!(
                "reel {name:?}: {} carries no running length",
                path.display()
            ));
        }
        probed_duration = Some(longest);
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

    let width = agree(name, "the picture width", requested.width, probed_width)?;
    let height = agree(name, "the picture height", requested.height, probed_height)?;
    let frame_rate = agree(name, "the frame rate", stated_rate, probed_rate)?;
    let duration = agree(name, "the running length", stated_duration, probed_duration)?;
    if width == 0 || height == 0 || duration.checked_mul(&frame_rate).is_none() {
        return Err(format!("Reel {name:?} has invalid geometry or frame count"));
    }
    let audio = match (probed_audio.is_empty(), requested.audio.is_empty()) {
        (false, true) => probed_audio.clone(),
        (false, false) => {
            for stated in &requested.audio {
                let matched = probed_audio.iter().any(|found| {
                    found.channels == stated.channels && found.sample_rate == stated.sample_rate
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
        duration,
        audio,
        probed: requested.path.is_some(),
    })
}

/// The exact frame rate a picture track runs at.
fn picture_rate(track: &Mp4Track) -> Option<Rational> {
    if track.sample_delta == 0 || track.timescale == 0 {
        return None;
    }
    Some(Rational::new(
        i64::from(track.timescale),
        i64::from(track.sample_delta),
    ))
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

/// One cut with every derived number filled in, in frames on the sequence grid.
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
    /// The first frame taken from the source.
    pub source_in: i64,
    /// The first frame after the last frame taken from the source.
    pub source_out: i64,
    /// The first frame the cut occupies on the sequence.
    pub record_in: i64,
    /// The first frame after the last frame the cut occupies.
    pub record_out: i64,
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
    /// The frame grid every position is measured on.
    pub timebase: Timebase,
    /// Whether the sequence clock skips frame numbers.
    pub drop_frame: bool,
    /// Whether the XML documents are indented.
    pub pretty: bool,
    /// The reels the sequence cuts, keyed by the name the document carries.
    pub reels: BTreeMap<String, Reel>,
    /// The cuts, in the order they are written.
    pub cuts: Vec<Cut>,
    /// The chapter and cue markers over the sequence.
    pub marks: Vec<Mark>,
    /// The first frame the sequence occupies.
    pub start: i64,
    /// The first frame after the last frame the sequence occupies.
    pub end: i64,
}

impl Sequence {
    /// The clock reading of one frame index.
    fn clock(&self, index: i64) -> String {
        self.timebase
            .timecode_with(index, self.drop_frame)
            .map(|reading| reading.to_text(self.drop_frame))
            .unwrap_or_else(|_| format!("{index} frames"))
    }

    /// The number of sound channels one cut carries.
    fn channels(&self, cut: &Cut) -> usize {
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
    fn channel_numbers(&self, cut: &Cut) -> Vec<u32> {
        if !cut.channels.is_empty() {
            return cut.channels.clone();
        }
        (1..=self.channels(cut) as u32).collect()
    }

    /// The track designation one cut carries in an edit decision list.
    fn designation(&self, cut: &Cut) -> String {
        let mut sound = self.channels(cut);
        if cut.audio_track.is_some() && sound == 0 {
            sound = 1;
        }
        let mut text = String::new();
        for _ in 0..sound {
            text.push('A');
        }
        if cut.video_track.is_some() {
            if !text.is_empty() {
                text.push('/');
            }
            text.push('V');
        }
        if text.is_empty() {
            text.push('V');
        }
        text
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
        read_reel(&written, reel).map(|media| (written, media))
    });
    let reels = measured.into_iter().collect::<R<BTreeMap<_, _>>>()?;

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
        let source_in = requested
            .timebase
            .index_with(clip.source_in, requested.drop_frame)
            .map_err(|e| format!("source_in of {:?}: {e}", clip.name))?;
        let source_out = requested
            .timebase
            .index_with(clip.source_out, requested.drop_frame)
            .map_err(|e| format!("source_out of {:?}: {e}", clip.name))?;
        let record_in = requested
            .timebase
            .index_with(clip.record_in, requested.drop_frame)
            .map_err(|e| format!("record_in of {:?}: {e}", clip.name))?;
        if source_out <= source_in {
            return Err(format!(
                "the cut {:?} takes {} frames from the source, which is not above zero",
                clip.name,
                source_out - source_in
            ));
        }
        let record_out = match clip.record_out {
            Some(reading) => requested
                .timebase
                .index_with(reading, requested.drop_frame)
                .map_err(|e| format!("record_out of {:?}: {e}", clip.name))?,
            None => record_in + (source_out - source_in),
        };
        if record_out <= record_in {
            return Err(format!(
                "the cut {:?} occupies {} frames on the sequence, which is not above zero",
                clip.name,
                record_out - record_in
            ));
        }
        let span = Rational::new(source_out, 1)
            .checked_div(&requested.timebase.fps())
            .ok_or("The source time does not fit the sequence clock")?;
        if span > media.duration {
            return Err(format!(
                "the cut {:?} ends at {span} seconds on a reel that runs {}",
                clip.name, media.duration
            ));
        }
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
            record_in,
            record_out,
        });
    }

    // Two cuts on one track may not overlap.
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

    let mut marks = Vec::new();
    if requested.include_markers {
        for marker in &requested.markers {
            let record_in = requested
                .timebase
                .index_with(marker.record_in, requested.drop_frame)
                .map_err(|e| format!("the marker {:?}: {e}", marker.name))?;
            if record_in < start || record_in > end {
                return Err(format!(
                    "the marker {:?} sits outside the sequence",
                    marker.name
                ));
            }
            let record_out = match marker.duration {
                Some(covered) => {
                    let frames = requested
                        .timebase
                        .index_with(covered, requested.drop_frame)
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
        reels,
        cuts,
        marks,
        start,
        end,
    })
}

// ---------------------------------------------------------------------------
// A minimal, real XML writer
// ---------------------------------------------------------------------------

/// Builds an XML document. Every element lands on a line of its own, because
/// an edit decision list is a line format and an XML document stays readable
/// either way; [`Doc::new`] only decides whether those lines are indented.
struct Doc {
    text: String,
    pretty: bool,
}

impl Doc {
    fn new(pretty: bool) -> Doc {
        Doc {
            text: String::new(),
            pretty,
        }
    }

    /// Writes one line of the document.
    fn line(&mut self, depth: usize, fragment: &str) {
        if self.pretty {
            for _ in 0..depth {
                self.text.push_str("  ");
            }
        }
        self.text.push_str(fragment);
        self.text.push('\n');
    }

    fn finish(self) -> Vec<u8> {
        self.text.into_bytes()
    }
}

/// Escapes the characters an XML text node may not carry bare.
fn escape_text(text: &str) -> String {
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

/// Escapes the characters an XML attribute value may not carry bare.
fn escape_attribute(text: &str) -> String {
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

/// Writes one attribute of an opening tag.
fn attribute(out: &mut String, name: &str, value: &str) {
    let _ = write!(out, " {name}=\"{}\"", escape_attribute(value));
}

/// The `file://` URL one path carries in an interchange document.
///
/// Keep drive letters and UNC authorities distinct from escaped path data.
fn file_url(path: &Path) -> String {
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

/// Reads one `file://` URL back into the path it names.
fn decode_file_url(url: &str) -> R<String> {
    let rest = url
        .strip_prefix("file://")
        .ok_or_else(|| format!("{url:?} is not a file URL"))?;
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

/// An exact number of frames written as the rational seconds a document uses.
fn frames_to_seconds(frames: i64, frame_duration: Rational) -> String {
    let seconds = Rational::new(frames, 1)
        .checked_mul(&frame_duration)
        .expect("the frame count fits the document");
    format!("{seconds}s")
}

/// The length of one frame of one frame rate, as a document writes it.
fn rate_frame_duration(rate: Rational) -> String {
    format!("{}", Rational::new(rate.den(), rate.num()))
}

// ---------------------------------------------------------------------------
// CMX 3600
// ---------------------------------------------------------------------------

/// Writes the sequence as a CMX 3600 edit decision list.
pub fn write_edl(sequence: &Sequence) -> Vec<u8> {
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
    doc.line(0, "");
    // Place each cue only once even when multiple tracks cover it.
    for (position, cut) in sequence.cuts.iter().enumerate() {
        doc.line(0, &event_line(sequence, position + 1, cut));
        doc.line(0, &format!("* FROM CLIP NAME: {}", cut.name));
        for mark in sequence.marks.iter().filter(|mark| {
            holds(mark, cut)
                && !sequence.cuts[..position]
                    .iter()
                    .any(|earlier| holds(mark, earlier))
        }) {
            doc.line(
                0,
                &format!("* LOC: {} {}", sequence.clock(mark.record_in), mark.name),
            );
        }
        if position + 1 < sequence.cuts.len() {
            doc.line(0, "");
        }
    }
    // A marker that sits in no cut still has to travel with the list.
    for mark in sequence
        .marks
        .iter()
        .filter(|mark| !sequence.cuts.iter().any(|cut| holds(mark, cut)))
    {
        doc.line(
            0,
            &format!("* LOC: {} {}", sequence.clock(mark.record_in), mark.name),
        );
    }
    doc.finish()
}

/// True when a marker sits inside one cut's record span.
fn holds(mark: &Mark, cut: &Cut) -> bool {
    mark.record_in >= cut.record_in && mark.record_in < cut.record_out
}

/// Lays one cut out as an edit decision list event.
fn event_line(sequence: &Sequence, number: usize, cut: &Cut) -> String {
    format!(
        "{number:03}  {:<8}  {:<5} C  {} {} {} {}",
        cut.reel,
        sequence.designation(cut),
        sequence.clock(cut.source_in),
        sequence.clock(cut.source_out),
        sequence.clock(cut.record_in),
        sequence.clock(cut.record_out),
    )
}

/// One event read back out of an edit decision list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EdlEvent {
    /// The one-based number CMX 3600 gives the event.
    pub number: u32,
    /// The reel the event cuts.
    pub reel: String,
    /// The track designation the event carries.
    pub track: String,
    /// The source in point, as a clock reading.
    pub source_in: String,
    /// The source out point, as a clock reading.
    pub source_out: String,
    /// The record in point, as a clock reading.
    pub record_in: String,
    /// The record out point, as a clock reading.
    pub record_out: String,
}

/// Reads an edit decision list back, refusing anything CMX 3600 does not allow.
pub fn read_edl(
    text: &str,
) -> R<(
    String,
    bool,
    Vec<EdlEvent>,
    Vec<(u32, String)>,
    Vec<(String, String)>,
)> {
    let mut title = String::new();
    let mut drop_frame = false;
    let mut saw_fcm = false;
    let mut events = Vec::new();
    let mut names = Vec::new();
    let mut comments = Vec::new();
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
        if line.starts_with('*') {
            let body = line[1..].trim();
            if let Some(rest) = body.strip_prefix("FROM CLIP NAME:") {
                // The comment follows the event it names, so the count of
                // events already read is that event's one-based number.
                names.push((events.len() as u32, rest.trim().to_owned()));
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
        // Earlier lists omitted the explicit straight-cut transition.
        let mut parts = parts.peekable();
        if parts.peek() == Some(&"C") {
            parts.next();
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
            source_in: reading[0].clone(),
            source_out: reading[1].clone(),
            record_in: reading[2].clone(),
            record_out: reading[3].clone(),
        });
    }
    if !saw_fcm {
        return Err("the list carries no frame count mode".to_owned());
    }
    Ok((title, drop_frame, events, names, comments))
}

/// True when a track designation is one CMX 3600 allows.
fn valid_track(track: &str) -> bool {
    if track == "V" {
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
    !sound.is_empty() && sound.chars().all(|c| c == 'A' || c.is_ascii_digit())
}

// ---------------------------------------------------------------------------
// XMEML
// ---------------------------------------------------------------------------

/// Writes the sequence as an XMEML document.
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
            doc.line(4, "</track>");
        }
        doc.line(3, "</video>");
    }

    if !audio_tracks.is_empty() {
        doc.line(3, "<audio>");
        if let Some(reel) = picture_reference(sequence) {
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
        if let Some(comment) = &mark.comment {
            doc.line(4, &format!("<comment>{}</comment>", escape_text(comment)));
        }
        doc.line(3, "</marker>");
    }
    doc.line(1, "</sequence>");
    doc.line(0, "</xmeml>");
    doc.finish()
}

/// Writes one clip item, picture and sound together.
fn clip_item(doc: &mut Doc, sequence: &Sequence, cut: &Cut, depth: usize, sound: bool) {
    let inner = depth + 1;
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
    rate(doc, inner, &sequence.timebase);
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
    media_file(doc, sequence, cut, inner);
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
    doc.line(depth + 1, "<media>");
    doc.line(depth + 2, "<video>");
    doc.line(depth + 3, "<samplecharacteristics>");
    doc.line(depth + 4, &format!("<width>{}</width>", reel.width));
    doc.line(depth + 4, &format!("<height>{}</height>", reel.height));
    doc.line(depth + 4, "<pixelaspectratio>square</pixelaspectratio>");
    write_rate(doc, depth + 4, reel.frame_rate);
    doc.line(depth + 3, "</samplecharacteristics>");
    doc.line(depth + 2, "</video>");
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

/// The one-based index of the file one reel carries.
fn reel_id(sequence: &Sequence, reel: &str) -> usize {
    sequence
        .reels
        .keys()
        .position(|name| name == reel)
        .unwrap_or(0)
        + 1
}

/// The one-based index of the clip item one cut carries on one kind of track.
///
/// A cut that carries both picture and sound lands on two tracks, so it is one
/// clip item on each and the two need their own index.
fn clip_id(sequence: &Sequence, cut: &Cut, sound: bool) -> usize {
    let position = sequence
        .cuts
        .iter()
        .position(|found| std::ptr::eq(found, cut))
        .unwrap_or(0);
    position * 2 + usize::from(sound) + 1
}

/// The file one reel points at.
fn reel_path(reel: &Reel) -> PathBuf {
    reel.path
        .as_ref()
        .map(|path| std::path::absolute(path).unwrap_or_else(|_| path.clone()))
        .unwrap_or_else(|| PathBuf::from(format!("{}.mp4", reel.name)))
}

/// The one-based track indices one set of cuts uses, in order.
fn tracks(cuts: &[Cut], video: bool) -> Vec<u32> {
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

/// The first reel that carries picture in the sequence.
fn picture_reference(sequence: &Sequence) -> Option<&Reel> {
    sequence
        .cuts
        .iter()
        .find(|cut| cut.video_track.is_some())
        .and_then(|cut| sequence.reels.get(&cut.reel))
}

/// Writes one `<rate>` element carrying one exact frame rate.
fn write_rate(doc: &mut Doc, depth: usize, rate: Rational) {
    doc.line(depth, "<rate>");
    doc.line(
        depth + 1,
        &format!("<timebase>{}</timebase>", xmeml_timebase(rate)),
    );
    doc.line(depth + 1, &format!("<ntsc>{}</ntsc>", ntsc_flag(rate)));
    doc.line(depth, "</rate>");
}

/// Writes one `<rate>` element on the sequence grid.
fn rate(doc: &mut Doc, depth: usize, timebase: &Timebase) {
    write_rate(doc, depth, timebase.fps());
}

/// The XMEML timebase label one frame rate carries.
///
/// The NTSC flag supplies the 1000/1001 multiplier on the nominal clock.
fn xmeml_timebase(rate: Rational) -> i64 {
    if rate.den() == 1001 {
        rate.num() / 1000
    } else {
        rate.num() / rate.den()
    }
}

/// Whether one frame rate divides a whole number by 1001.
fn ntsc_flag(rate: Rational) -> &'static str {
    if rate.den() == 1001 {
        "TRUE"
    } else {
        "FALSE"
    }
}

// ---------------------------------------------------------------------------
// FCPXML
// ---------------------------------------------------------------------------

/// Writes the sequence as an FCPXML project.
pub fn write_fcpxml(sequence: &Sequence) -> Vec<u8> {
    let frame_duration = sequence.timebase.frame_duration();
    let mut doc = Doc::new(sequence.pretty);
    doc.line(0, r#"<?xml version="1.0" encoding="UTF-8"?>"#);
    doc.line(0, "<!DOCTYPE fcpxml>");
    doc.line(0, "<fcpxml version=\"1.11\">");

    // One format resource describes the picture the sequence is cut on, and one
    // asset resource describes every reel.
    let reference = picture_reference(sequence).or_else(|| sequence.reels.values().next());
    let (width, height) = reference
        .map(|reel| (reel.width, reel.height))
        .unwrap_or((0, 0));
    doc.line(1, "<resources>");
    let mut opening = String::from("<format id=\"r1\"");
    if let Some(name) = fcp_format_name(width, height, sequence.timebase.fps()) {
        attribute(&mut opening, "name", &name);
    }
    attribute(
        &mut opening,
        "frameDuration",
        &format!("{}s", rate_frame_duration(sequence.timebase.fps())),
    );
    attribute(&mut opening, "width", &width.to_string());
    attribute(&mut opening, "height", &height.to_string());
    doc.line(2, &format!("{opening}/>"));

    for (name, reel) in sequence.reels.iter() {
        let id = format!("a{}", reel_id(sequence, name));
        let mut opening = String::from("<asset");
        attribute(&mut opening, "id", &id);
        attribute(&mut opening, "name", name);
        attribute(&mut opening, "start", "0s");
        attribute(&mut opening, "duration", &format!("{}s", reel.duration));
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
        attribute(&mut opening, "format", "r1");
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
    let mut groups = BTreeMap::<i64, Vec<&Cut>>::new();
    for cut in &sequence.cuts {
        groups.entry(cut.record_in).or_default().push(cut);
    }
    let mut cursor = sequence.start;
    for (position, group) in groups {
        if position > cursor {
            let opening = format!(
                "<gap name=\" \" offset=\"{}\" duration=\"{}\"",
                frames_to_seconds(cursor - sequence.start, frame_duration),
                frames_to_seconds(position - cursor, frame_duration)
            );
            let marks = sequence
                .marks
                .iter()
                .filter(|mark| (cursor..position).contains(&mark.record_in));
            story_with_markers(&mut doc, &opening, "gap", marks, cursor, frame_duration);
        }
        let end = group
            .iter()
            .map(|cut| cut.record_out)
            .max()
            .unwrap_or(position);
        // Only the first covering story element carries a sequence marker.
        let marks = sequence
            .marks
            .iter()
            .filter(|mark| (cursor.max(position)..end).contains(&mark.record_in));
        story_element(&mut doc, sequence, &group, marks, frame_duration);
        cursor = cursor.max(end);
    }
    doc.line(5, "</spine>");
    doc.line(4, "</sequence>");
    doc.line(3, "</project>");
    doc.line(2, "</event>");
    doc.line(1, "</library>");
    doc.line(0, "</fcpxml>");
    doc.finish()
}

fn story_marker(doc: &mut Doc, mark: &Mark, origin: i64, frame_duration: Rational) {
    let element = if mark.chapter {
        "chapter-marker"
    } else {
        "marker"
    };
    let mut marker = String::new();
    attribute(
        &mut marker,
        "start",
        &frames_to_seconds(mark.record_in - origin, frame_duration),
    );
    attribute(
        &mut marker,
        "duration",
        &frames_to_seconds(mark.record_out - mark.record_in, frame_duration),
    );
    attribute(&mut marker, "value", &mark.name);
    if let Some(note) = &mark.comment {
        attribute(&mut marker, "note", note);
    }
    doc.line(7, &format!("<{element}{marker}/>"));
}

fn story_with_markers<'a>(
    doc: &mut Doc,
    opening: &str,
    element: &str,
    marks: impl Iterator<Item = &'a Mark>,
    origin: i64,
    frame_duration: Rational,
) {
    let mut marks = marks.peekable();
    if marks.peek().is_none() {
        doc.line(6, &format!("{opening}/>"));
    } else {
        doc.line(6, &format!("{opening}>"));
        for mark in marks {
            story_marker(doc, mark, origin, frame_duration);
        }
        doc.line(6, &format!("</{element}>"));
    }
}

/// Writes one story element for every cut that starts at one frame.
fn story_element<'a>(
    doc: &mut Doc,
    sequence: &Sequence,
    group: &[&Cut],
    marks: impl Iterator<Item = &'a Mark>,
    frame_duration: Rational,
) {
    let depth = 6;
    if group.len() == 1 {
        let cut = group[0];
        let mut opening = String::from("<asset-clip");
        attribute(
            &mut opening,
            "ref",
            &format!("a{}", reel_id(sequence, &cut.reel)),
        );
        attribute(
            &mut opening,
            "offset",
            &frames_to_seconds(cut.record_in - sequence.start, frame_duration),
        );
        attribute(
            &mut opening,
            "duration",
            &frames_to_seconds(cut.record_out - cut.record_in, frame_duration),
        );
        attribute(
            &mut opening,
            "start",
            &frames_to_seconds(cut.source_in, frame_duration),
        );
        attribute(&mut opening, "name", &cut.name);
        story_with_markers(
            doc,
            &opening,
            "asset-clip",
            marks,
            cut.record_in - cut.source_in,
            frame_duration,
        );
        return;
    }
    let span = group
        .iter()
        .map(|cut| cut.record_out - cut.record_in)
        .max()
        .unwrap_or(0);
    let mut opening = String::from("<clip");
    attribute(&mut opening, "name", &group[0].name);
    attribute(
        &mut opening,
        "offset",
        &frames_to_seconds(group[0].record_in - sequence.start, frame_duration),
    );
    attribute(
        &mut opening,
        "duration",
        &frames_to_seconds(span, frame_duration),
    );
    doc.line(depth, &format!("{opening}>"));
    for cut in group {
        let mut inner = String::new();
        attribute(
            &mut inner,
            "ref",
            &format!("a{}", reel_id(sequence, &cut.reel)),
        );
        attribute(&mut inner, "offset", "0s");
        attribute(
            &mut inner,
            "start",
            &frames_to_seconds(cut.source_in, frame_duration),
        );
        attribute(
            &mut inner,
            "duration",
            &frames_to_seconds(cut.record_out - cut.record_in, frame_duration),
        );
        if cut.video_track.is_some() {
            doc.line(depth + 1, &format!("<video{inner}/>"));
        } else {
            attribute(&mut inner, "role", "dialogue");
            doc.line(depth + 1, &format!("<audio{inner}/>"));
        }
    }
    for mark in marks {
        story_marker(doc, mark, group[0].record_in, frame_duration);
    }
    doc.line(depth, "</clip>");
}

/// The FCP name one picture format carries, when it has one.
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

/// The audio layout one channel count names.
fn audio_layout(channels: u32) -> &'static str {
    match channels {
        1 => "mono",
        2 => "stereo",
        _ => "surround",
    }
}

/// The audio rate name one sample rate carries.
fn audio_rate_name(sample_rate: u32) -> Option<&'static str> {
    match sample_rate {
        44100 => Some("44.1k"),
        48000 => Some("48k"),
        96000 => Some("96k"),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The readers that prove the writers
// ---------------------------------------------------------------------------

/// One element of a parsed XML document.
#[derive(Clone, Debug)]
pub struct Node {
    /// The element name.
    pub name: String,
    /// The attributes, in document order.
    pub attributes: Vec<(String, String)>,
    /// The child elements, in document order.
    pub children: Vec<Node>,
    /// The text the element carries.
    pub text: String,
}

impl Node {
    /// The value of one attribute.
    pub fn attribute(&self, name: &str) -> Option<&str> {
        self.attributes
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    }

    /// The first child with one name.
    pub fn child(&self, name: &str) -> Option<&Node> {
        self.children.iter().find(|found| found.name == name)
    }

    /// Every child with one name.
    pub fn children_of(&self, name: &str) -> Vec<&Node> {
        self.children
            .iter()
            .filter(|found| found.name == name)
            .collect()
    }

    /// The text of one child element.
    pub fn child_text(&self, name: &str) -> Option<&str> {
        self.child(name).map(|found| found.text.as_str())
    }
}

/// Parses an XML document, refusing anything that is not well formed.
pub fn parse_xml(text: &str) -> R<Node> {
    if text.chars().any(|c| matches!(c, '\u{0}'..='\u{8}' | '\u{b}' | '\u{c}' | '\u{e}'..='\u{1f}' | '\u{fffe}' | '\u{ffff}')) {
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

/// Puts one finished element into its parent, or into the root slot.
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

/// Skips whitespace in front of the next token.
fn skip_space(bytes: &[u8], position: &mut usize) {
    while *position < bytes.len() && bytes[*position].is_ascii_whitespace() {
        *position += 1;
    }
}

/// Finds the end of a tag, honouring quoted attribute values.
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

/// Finds the end of a document type declaration, honouring its internal subset.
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

/// Finds the first occurrence of a closing marker.
fn find(text: &str, from: usize, marker: &str) -> Option<usize> {
    text[from..].find(marker).map(|found| from + found)
}

/// Reads the attributes of an opening tag.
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

/// Resolves the character references one piece of text carries.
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

/// The receipt one export returns.
fn receipt(
    action: &str,
    sequence: &Sequence,
    format: &str,
    output: Option<&Path>,
    bytes: &[u8],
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
    for reel in sequence.reels.values() {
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
        reels.push(Value::Object(entry));
    }

    let mut video = 0;
    let mut audio = 0;
    for cut in &sequence.cuts {
        if cut.video_track.is_some() {
            video += 1;
        }
        if cut.audio_track.is_some() {
            audio += 1;
        }
    }

    let mut out = Map::new();
    out.insert("action".to_owned(), Value::String(action.to_owned()));
    out.insert("format".to_owned(), Value::String(format.to_owned()));
    out.insert(
        "output".to_owned(),
        match output {
            Some(path) => Value::String(path.display().to_string()),
            None => Value::Null,
        },
    );
    out.insert("bytes".to_owned(), Value::from(bytes.len() as u64));
    out.insert("clips".to_owned(), Value::from(sequence.cuts.len()));
    out.insert("markers".to_owned(), Value::from(sequence.marks.len()));
    out.insert(
        "track_counts".to_owned(),
        serde_json::json!({ "video": video, "audio": audio }),
    );
    out.insert("timecode".to_owned(), Value::Object(timecode));
    out.insert("reels".to_owned(), Value::Array(reels));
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
                | "title"
                | "timebase"
                | "drop_frame"
                | "include_markers"
                | "reel_prefix"
                | "pretty_print"
                | "reels"
                | "clips"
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
        "status" => status(request),
        "formats" => formats(),
        other => Err(format!(
            "{other:?} is not an NLE interchange action; use export, validate, status or formats"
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
    let bytes = generate(&format, &sequence);
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("{} could not be created: {e}", parent.display()))?;
        }
    }
    // Stage beside the destination. A failed readback or invalid document
    // leaves an existing project intact, including on replacement.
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
        verify(
            &format,
            &sequence,
            std::str::from_utf8(&landed).map_err(|e| e.to_string())?,
        )?;
        fs::rename(&stage, &output)
            .map_err(|e| format!("{} could not be published: {e}", output.display()))
    })();
    if let Err(error) = publish {
        let _ = fs::remove_file(stage);
        return Err(error);
    }
    Ok(receipt("export", &sequence, &format, Some(&output), &bytes))
}

/// Proves a sequence round-trips through its document without writing one.
fn validate(request: &Value) -> R<Value> {
    let sequence = resolve(request)?;
    let format = format_of(request)?;
    let bytes = generate(&format, &sequence);
    let text =
        std::str::from_utf8(&bytes).map_err(|e| format!("the document is not UTF-8: {e}"))?;
    verify(&format, &sequence, text)?;
    Ok(receipt("validate", &sequence, &format, None, &bytes))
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
        "formats".to_owned(),
        formats()?
            .get("formats")
            .cloned()
            .unwrap_or(Value::Array(Vec::new())),
    );
    Ok(Value::Object(out))
}

/// The format one request names.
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

/// The file one export writes.
fn output_path(request: &Value) -> R<PathBuf> {
    let text = want_text(request, "output")?;
    if text.trim().is_empty() {
        return Err("the output path is empty".to_owned());
    }
    Ok(PathBuf::from(text))
}

/// Writes one sequence in one format.
fn generate(format: &str, sequence: &Sequence) -> Vec<u8> {
    match format {
        "edl" => write_edl(sequence),
        "xmeml" => write_xmeml(sequence),
        _ => write_fcpxml(sequence),
    }
}

/// Reads one document back and checks it against the sequence it came from.
fn verify(format: &str, sequence: &Sequence, text: &str) -> R<()> {
    match format {
        "edl" => verify_edl(sequence, text),
        "xmeml" => verify_xmeml(sequence, text),
        _ => verify_fcpxml(sequence, text),
    }
}

/// Checks an edit decision list against the sequence.
fn verify_edl(sequence: &Sequence, text: &str) -> R<()> {
    let (title, drop_frame, events, names, comments) = read_edl(text)?;
    if title != sequence.title {
        return Err(format!(
            "the list is titled {title:?}, the sequence is titled {:?}",
            sequence.title
        ));
    }
    if drop_frame != sequence.drop_frame {
        return Err("the list carries the wrong frame count mode".to_owned());
    }
    if events.len() != sequence.cuts.len() {
        return Err(format!(
            "the list carries {} events, the sequence carries {} cuts",
            events.len(),
            sequence.cuts.len()
        ));
    }
    for (position, (event, cut)) in events.iter().zip(sequence.cuts.iter()).enumerate() {
        if event.number as usize != position + 1 {
            return Err(format!(
                "event {} is numbered {}, the sequence puts it at {}",
                position + 1,
                event.number,
                position + 1
            ));
        }
        let designation = sequence.designation(cut);
        let source_in = sequence.clock(cut.source_in);
        let source_out = sequence.clock(cut.source_out);
        let record_in = sequence.clock(cut.record_in);
        let record_out = sequence.clock(cut.record_out);
        let expected = [
            cut.reel.as_str(),
            designation.as_str(),
            source_in.as_str(),
            source_out.as_str(),
            record_in.as_str(),
            record_out.as_str(),
        ];
        let got = [
            event.reel.as_str(),
            event.track.as_str(),
            event.source_in.as_str(),
            event.source_out.as_str(),
            event.record_in.as_str(),
            event.record_out.as_str(),
        ];
        if expected != got {
            return Err(format!(
                "event {} reads {got:?}, the sequence writes {expected:?}",
                event.number
            ));
        }
    }
    for (number, name) in &names {
        if *number == 0 || *number as usize > sequence.cuts.len() {
            return Err(format!(
                "the list names {:?} after event {number}, past the last of {} cuts",
                name,
                sequence.cuts.len()
            ));
        }
        let cut = &sequence.cuts[*number as usize - 1];
        if &cut.name != name {
            return Err(format!(
                "event {number} is named {name:?}, the sequence names it {:?}",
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
    let mut got = comments;
    got.sort();
    if got != want {
        return Err(format!(
            "the list carries the location comments {got:?}, the sequence carries {want:?}"
        ));
    }
    Ok(())
}

/// Checks an XMEML document against the sequence.
fn verify_xmeml(sequence: &Sequence, text: &str) -> R<()> {
    let document = parse_xml(text)?;
    if document.name != "xmeml" {
        return Err(format!(
            "the document root is {:?}, not \"xmeml\"",
            document.name
        ));
    }
    if document.attribute("version") != Some("5") {
        return Err(
            "the document is not an XMEML sequence of the version this module writes".to_owned(),
        );
    }
    let sequence_node = document
        .child("sequence")
        .ok_or_else(|| "the document carries no sequence".to_owned())?;
    let name = sequence_node
        .child_text("name")
        .ok_or_else(|| "the sequence carries no name".to_owned())?;
    if name != sequence.title {
        return Err(format!(
            "the sequence is named {name:?}, the document asks for {:?}",
            sequence.title
        ));
    }
    let duration: i64 = sequence_node
        .child_text("duration")
        .and_then(|text| text.parse().ok())
        .ok_or_else(|| "the sequence carries no duration".to_owned())?;
    if duration != sequence.end - sequence.start {
        return Err(format!(
            "the sequence runs {duration} frames, the document says {}",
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
            "the sequence rate reads {timebase}/{ntsc}, the document writes {want_label}/{want_ntsc}"
        ));
    }

    let media = sequence_node
        .child("media")
        .ok_or_else(|| "the sequence carries no media".to_owned())?;
    let mut seen = BTreeSet::new();
    for kind in ["video", "audio"] {
        let Some(section) = media.child(kind) else {
            continue;
        };
        for track in section.children_of("track") {
            for item in track.children_of("clipitem") {
                let item_name = item
                    .child_text("name")
                    .ok_or_else(|| "a clip item carries no name".to_owned())?;
                // Clip names can repeat. The document id identifies the cut and stream.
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
                        "the clip item {item_name:?} starts at {start}, the sequence puts it at {}",
                        cut.record_in - sequence.start
                    ));
                }
                let end: i64 = item
                    .child_text("end")
                    .and_then(|text| text.parse().ok())
                    .ok_or_else(|| "a clip item carries no end".to_owned())?;
                if end != cut.record_out - sequence.start {
                    return Err(format!(
                        "the clip item {item_name:?} ends at {end}, the sequence ends it at {}",
                        cut.record_out - sequence.start
                    ));
                }
                let file = item
                    .child("file")
                    .ok_or_else(|| "a clip item carries no file".to_owned())?;
                let reel = &sequence.reels[&cut.reel];
                if file.child_text("name") != Some(reel.name.as_str()) {
                    return Err(format!(
                        "the clip item {item_name:?} points at the wrong reel"
                    ));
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
    // A cut that carries picture lands on the video track and a cut that
    // carries sound lands on the audio track, so one cut can be two items.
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
            "the document carries {} clip items, the sequence carries {want_items}",
            seen.len()
        ));
    }
    let marks = sequence_node.children_of("marker");
    if marks.len() != sequence.marks.len() {
        return Err(format!(
            "the document carries {} markers, the sequence carries {}",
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
                "the marker is named {name:?}, the sequence names it {:?}",
                wanted.name
            ));
        }
        let start: i64 = mark
            .child_text("in")
            .and_then(|text| text.parse().ok())
            .ok_or_else(|| "a marker carries no start".to_owned())?;
        if start != wanted.record_in - sequence.start {
            return Err(format!(
                "the marker {name:?} starts at {start}, the sequence puts it at {}",
                wanted.record_in - sequence.start
            ));
        }
    }
    Ok(())
}

/// Checks an FCPXML document against the sequence.
fn verify_fcpxml(sequence: &Sequence, text: &str) -> R<()> {
    let frame_duration = sequence.timebase.frame_duration();
    let document = parse_xml(text)?;
    if document.name != "fcpxml" {
        return Err(format!(
            "the document root is {:?}, not \"fcpxml\"",
            document.name
        ));
    }
    if document.attribute("version") != Some("1.11") {
        return Err("the document is not FCPXML 1.11".to_owned());
    }
    let resources = document
        .child("resources")
        .ok_or_else(|| "the document carries no resources".to_owned())?;
    let formats = resources.children_of("format");
    if formats.len() != 1 {
        return Err(format!(
            "the document carries {} format resources, the sequence needs one",
            formats.len()
        ));
    }
    let want_duration = format!("{}s", rate_frame_duration(sequence.timebase.fps()));
    if formats[0].attribute("frameDuration") != Some(want_duration.as_str()) {
        return Err(format!(
            "the format resource runs at {:?}, the sequence runs at {want_duration:?}",
            formats[0].attribute("frameDuration")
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
        if asset.attribute("duration") != Some(format!("{}s", reel.duration).as_str()) {
            return Err(format!("The asset {name:?} has an incorrect duration"));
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
            "the sequence starts at {:?}, the document says {want_start:?}",
            sequence_node.attribute("tcStart")
        ));
    }
    let spine = sequence_node
        .child("spine")
        .ok_or_else(|| "the sequence carries no spine".to_owned())?;
    let mut clips = 0;
    let mut markers = 0;
    for element in &spine.children {
        let offset = parse_frames(element.attribute("offset").unwrap_or("0s"), frame_duration)?;
        let start = parse_frames(element.attribute("start").unwrap_or("0s"), frame_duration)?;
        for marker in element
            .children
            .iter()
            .filter(|child| matches!(child.name.as_str(), "marker" | "chapter-marker"))
        {
            let at = parse_frames(
                marker.attribute("start").ok_or("Missing marker start")?,
                frame_duration,
            )?;
            let duration = parse_frames(
                marker
                    .attribute("duration")
                    .ok_or("Missing marker duration")?,
                frame_duration,
            )?;
            let value = marker.attribute("value").ok_or("Missing marker name")?;
            if !sequence.marks.iter().any(|mark| {
                mark.name == value
                    && mark.record_in == sequence.start + offset + at - start
                    && mark.record_out - mark.record_in == duration
                    && mark.chapter == (marker.name == "chapter-marker")
                    && mark.comment.as_deref() == marker.attribute("note")
            }) {
                return Err(format!("Unexpected project marker {value:?}"));
            }
            markers += 1;
        }
        match element.name.as_str() {
            "gap" => {}
            "asset-clip" => {
                clips += 1;
                let reference = element
                    .attribute("ref")
                    .ok_or_else(|| "an asset clip carries no reference".to_owned())?;
                let reel = asset_reels.get(reference).ok_or_else(|| {
                    format!("the asset clip points at {reference:?}, which is not an asset")
                })?;
                let duration: i64 = parse_frames(
                    element.attribute("duration").unwrap_or("0s"),
                    frame_duration,
                )?;
                let cut = sequence
                    .cuts
                    .iter()
                    .filter(|cut| {
                        cut.reel == *reel
                            && cut.record_in - sequence.start == offset
                            && cut.record_out - cut.record_in == duration
                            && cut.source_in == start
                    })
                    .next()
                    .ok_or_else(|| {
                        format!(
                            "the asset clip for {reel:?} at {offset} frames is not a cut of the sequence"
                        )
                    })?;
                let _ = cut;
            }
            "clip" => {
                for inner in element
                    .children_of("video")
                    .into_iter()
                    .chain(element.children_of("audio"))
                {
                    clips += 1;
                    let reference = inner
                        .attribute("ref")
                        .ok_or_else(|| "an inner story element carries no reference".to_owned())?;
                    if !asset_reels.contains_key(reference) {
                        return Err(format!(
                            "the inner story element points at {reference:?}, which is not an asset"
                        ));
                    }
                }
            }
            other => return Err(format!("{other:?} is not a story element")),
        }
    }
    if clips != sequence.cuts.len() {
        return Err(format!(
            "the spine carries {clips} clips, the sequence carries {}",
            sequence.cuts.len()
        ));
    }
    if markers != sequence.marks.len() {
        return Err(format!(
            "the spine carries {markers} markers, the sequence carries {}",
            sequence.marks.len()
        ));
    }
    Ok(())
}

/// Reads one rational seconds value written as `Ns` or `N/Ds` and returns the
/// whole number of frames it names on one grid.
fn parse_frames(text: &str, frame_duration: Rational) -> R<i64> {
    let text = text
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
    let seconds = Rational::new(numerator, denominator);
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
        for format in FORMATS {
            request["format"] = json!(format);
            let receipt = operation(&request).unwrap();
            assert_eq!(receipt["markers"], 3);
            assert_eq!(receipt["reels"][0]["reel"], "A");
            assert_eq!(receipt["reels"][1]["duration"], "2997/100");
        }
        let sequence = resolve(&request).unwrap();
        let project = String::from_utf8(write_fcpxml(&sequence)).unwrap();
        assert!(project.contains("<marker start=\"3s\""));
        assert!(project.contains("note=\"Start &amp; cue\""));
        assert!(project.contains("<chapter-marker start=\"1/5s\""));
        assert!(
            verify_fcpxml(&sequence, &project.replace("start=\"3s\"", "start=\"4s\"")).is_err()
        );
        let list = String::from_utf8(write_edl(&sequence)).unwrap();
        assert!(list.contains("V     C  "));
        verify_edl(&sequence, &list.replace(" C  ", " ")).unwrap();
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
        assert!(operation(&project()).is_ok());
        for (rate, nominal) in [("23.976", 24), ("29.97", 30), ("59.94", 60)] {
            let fps = parse_timebase(rate).unwrap().fps();
            assert_eq!(xmeml_timebase(fps), nominal);
            assert_eq!(ntsc_flag(fps), "TRUE");
        }
    }
}
