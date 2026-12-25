//! The audio track / song splitter.
//!
//! A continuous recording - a live set, a lecture, a whole side of an album -
//! arrives as one audio file, and the listener wants it as songs. This module
//! decodes the input in process through the codecs it owns, listens for the
//! places where one track ends and the next begins, and writes one real file
//! per track in the container the caller asked for.
//!
//! Two cues find the boundaries. The first is silence: a windowed level in
//! decibels relative to full scale, a hysteresis band that keeps one loud
//! window from cutting a silent stretch in two, and a minimum gap that keeps
//! a breath from becoming a track break. The second is the fade: an envelope
//! minimum that sits far below both of its shoulders over a short span is a
//! fade floor, and a cut is drawn at it even when the floor never reaches the
//! silence threshold. The caller may add manual points; a manual point inside
//! a detected gap replaces that gap's cut.
//!
//! Nothing leaves the process: every container this module reads is read by
//! its own code, and every container it writes is written by its own code. No
//! external program runs at any point.

pub mod aac;
pub mod aac_lc;
pub mod audio_codecs;
pub mod mkv_audio;
pub mod mp4_audio;
pub mod stream;
pub mod tags;

pub use stream::OUTPUT_FORMAT_CHOICES;

use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};

use audio_codecs::PcmTrack;
use stream::{
    detect_format, decode_input, render_output, resolve_output_format, InputFormat, OutputFormat,
    R, READABLE_FORMATS, WRITABLE_FORMATS,
};
use tags::{read_input_tags, tag_form, TrackTags};

/// The silence threshold the detector applies when no setting replaces it,
/// in decibels relative to full scale.
const DEFAULT_SILENCE_THRESHOLD_DB: f64 = -54.0;

/// The silence that has to last for a cut, in seconds, when no setting
/// replaces it.
const DEFAULT_MIN_SILENCE_SECONDS: f64 = 0.3;

/// Whether fade floors count as cuts when no setting replaces it.
const DEFAULT_DETECT_FADES: bool = true;

/// The silence kept at the tail of the outgoing track, in milliseconds, when
/// no setting replaces it.
const DEFAULT_PADDING_MS: u64 = 0;

/// The output container the split applies when no setting replaces it.
const DEFAULT_OUTPUT_FORMAT: &str = "source";

/// The output file name template the split applies when no setting replaces
/// it.
const DEFAULT_NAME_TEMPLATE: &str = "{index:02} - {title}";

/// Whether the split files carry playback tags when no setting replaces it.
const DEFAULT_WRITE_TAGS: bool = true;

/// The number of samples per channel one analysis window covers.
const WINDOW_FRAMES: usize = 1024;

/// The hysteresis band: a silent window has to rise this far above the
/// silence threshold before the detector leaves the silent state.
const HYSTERESIS_DB: f64 = 6.0;

/// The number of consecutive windows that confirm entering or leaving
/// silence, so one loud window cannot cut a silent stretch in two.
const HYSTERESIS_WINDOWS: usize = 2;

/// A loud dip this long, in seconds, that sits inside a longer silent
/// stretch is bridged across instead of cutting the stretch in two.
const MAX_DIP_SECONDS: f64 = 0.08;

/// The envelope drop a fade floor has to sit at on both of its shoulders,
/// in decibels.
const FADE_DEPTH_DB: f64 = 18.0;

/// The span of envelope a fade floor is compared against, in seconds.
const FADE_SPAN_SECONDS: f64 = 0.4;

/// The detector settings one split runs with, already validated.
struct SplitPolicy {
    silence_threshold_db: f64,
    min_silence_seconds: f64,
    detect_fades: bool,
    padding_ms: u64,
    manual_seconds: Vec<f64>,
}

/// What produced one cut between two tracks.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BoundaryKind {
    /// A stretch of silence at or below the threshold.
    Silence,
    /// A fade floor: an envelope minimum below both of its shoulders.
    Fade,
    /// A point the caller named.
    Manual,
}

impl BoundaryKind {
    /// The label the track list reports this boundary by.
    fn label(self) -> &'static str {
        match self {
            Self::Silence => "silence",
            Self::Fade => "fade",
            Self::Manual => "manual",
        }
    }
}

/// One cut: the frame it lands on, what produced it, and the gap it sits in.
struct Boundary {
    frame: u64,
    kind: BoundaryKind,
    gap: Option<(u64, u64)>,
}

/// One manual split point: a number of seconds, or an object naming them.
#[derive(Deserialize)]
#[serde(untagged)]
enum ManualPoint {
    /// The point as a bare number of seconds.
    Seconds(f64),
    /// The point as an object whose `seconds` field names it.
    Named {
        /// The position of the cut, in seconds from the start.
        seconds: f64,
    },
}

/// The operation input, with every field this operation understands.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SplitRequest {
    /// Which of the four actions to run: `analyze`, `split`, `tag` or
    /// `status`. It defaults to `analyze`.
    #[serde(default)]
    action: Option<String>,
    /// The file to analyze, split or tag.
    #[serde(default)]
    input: Option<String>,
    /// The directory the split files are written to; the input's own
    /// directory when it is absent.
    #[serde(default)]
    output_dir: Option<String>,
    /// The path a tagged file is written to; the input itself when it is
    /// absent.
    #[serde(default)]
    output: Option<String>,
    /// The container the split files carry: `source` keeps the input's own.
    #[serde(default)]
    output_format: Option<String>,
    /// The silence threshold in decibels relative to full scale.
    #[serde(default)]
    silence_threshold_db: Option<f64>,
    /// The silence that has to last for a cut, in seconds.
    #[serde(default)]
    min_silence_seconds: Option<f64>,
    /// Whether fade floors count as cuts.
    #[serde(default)]
    detect_fades: Option<bool>,
    /// The silence kept at the tail of the outgoing track, in milliseconds.
    #[serde(default)]
    padding_ms: Option<u64>,
    /// The output file name template; `{index}`, `{title}`, `{artist}` and
    /// `{album}` are the placeholders it carries.
    #[serde(default)]
    name_template: Option<String>,
    /// Whether the split files carry playback tags.
    #[serde(default)]
    write_tags: Option<bool>,
    /// Whether a JSON track sheet is written beside the split files.
    #[serde(default)]
    track_sheet: Option<bool>,
    /// Points the caller names as cuts, in seconds from the start.
    #[serde(default)]
    manual_splits: Option<Vec<ManualPoint>>,
    /// Tags the tag action writes over the file's own.
    #[serde(default)]
    tags: Option<TrackTags>,
}

/// Run one audio track splitter operation.
///
/// The merged operation input - the built-in defaults, the persisted
/// operation settings and the explicit request fields - arrives already
/// combined; this entry point validates it, runs the requested action and
/// reports what happened. Invalid input is refused with the reason and
/// writes nothing.
pub fn operation(input: &Value) -> R<Value> {
    let request: SplitRequest = serde_json::from_value(input.clone())
        .map_err(|e| format!("audio_track_splitter: {e}"))?;
    let policy = policy_from(&request)?;
    match request.action.as_deref().unwrap_or("analyze") {
        "analyze" => analyze(&request, &policy),
        "split" => split(&request, &policy),
        "tag" => tag(&request),
        "status" => status(&request),
        other => Err(format!(
            "audio_track_splitter: unknown action {other:?}; expected analyze, split, tag or status"
        )),
    }
}

/// The fields that may be persisted as saved defaults for
/// `audio_track_splitter`. Request-specific fields (`action`, `input`,
/// `output_dir`, `output`, `track_sheet`, `manual_splits`, `tags`) belong
/// to individual invocations and are rejected by both persistence validation
/// and runtime default loading through this shared allowlist.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "silence_threshold_db",
    "min_silence_seconds",
    "detect_fades",
    "padding_ms",
    "output_format",
    "name_template",
    "write_tags",
];

/// Validate one saved operation document against this operation's saved
/// defaults allowlist and value bounds.
///
/// Any key outside [`SAVED_DEFAULT_FIELDS`], any null value, or any value
/// that fails type/range/template checks is refused here before it can be
/// written to `studio.json` or redirect a later run.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "audio_track_splitter: unknown field `{key}` in saved defaults"
            ));
        }
        if value.is_null() {
            return Err(format!(
                "audio_track_splitter: saved default `{key}` cannot be null"
            ));
        }
    }
    let request: SplitRequest = serde_json::from_value(Value::Object(values.clone()))
        .map_err(|e| format!("audio_track_splitter: {e}"))?;
    policy_from(&request)?;
    if let Some(format) = request.output_format.as_deref() {
        OutputFormat::from_option(format).map_err(|e| format!("audio_track_splitter: {e}"))?;
    }
    if let Some(template) = request.name_template.as_deref() {
        render_name(template, 1, "title", "artist", "album")?;
    }
    Ok(())
}

/// Validate one dotted `audio_track_splitter.<field>` setting value using the
/// exact same [`validate_defaults`] rules enforced on whole-JSON saved
/// defaults.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut single = Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// Build the detector policy from the request, validating every value.
fn policy_from(request: &SplitRequest) -> R<SplitPolicy> {
    let threshold = request
        .silence_threshold_db
        .unwrap_or(DEFAULT_SILENCE_THRESHOLD_DB);
    if !threshold.is_finite() || threshold < -120.0 || threshold > 0.0 {
        return Err(format!(
            "audio_track_splitter: silence_threshold_db must be a level between -120 and 0, got {threshold}"
        ));
    }
    let min_silence = request
        .min_silence_seconds
        .unwrap_or(DEFAULT_MIN_SILENCE_SECONDS);
    if !min_silence.is_finite() || min_silence <= 0.0 || min_silence > 30.0 {
        return Err(format!(
            "audio_track_splitter: min_silence_seconds must be above zero and at most 30, got {min_silence}"
        ));
    }
    let padding_ms = request.padding_ms.unwrap_or(DEFAULT_PADDING_MS);
    if padding_ms > 10_000 {
        return Err(format!(
            "audio_track_splitter: padding_ms must be at most 10000, got {padding_ms}"
        ));
    }
    let mut manual_seconds = Vec::new();
    if let Some(points) = &request.manual_splits {
        for point in points {
            let seconds = match point {
                ManualPoint::Seconds(value) => *value,
                ManualPoint::Named { seconds } => *seconds,
            };
            if !seconds.is_finite() || seconds < 0.0 || seconds > 86_400.0 {
                return Err(format!(
                    "audio_track_splitter: manual split points must be seconds between 0 and 86400, got {seconds}"
                ));
            }
            manual_seconds.push(seconds);
        }
    }
    Ok(SplitPolicy {
        silence_threshold_db: threshold,
        min_silence_seconds: min_silence,
        detect_fades: request.detect_fades.unwrap_or(DEFAULT_DETECT_FADES),
        padding_ms,
        manual_seconds,
    })
}

/// One decoded input: where it came from, what it is, and its audio.
struct Loaded {
    path: String,
    format: InputFormat,
    codec: Option<String>,
    track: PcmTrack,
    bytes: Vec<u8>,
}

/// Read and decode one input file.
///
/// A file that carries no signature this operation reads, a file that is
/// truncated or corrupt part way through, and a file whose audio decodes to
/// nothing are all refused here, before any output exists.
fn load(path: &str) -> R<Loaded> {
    reject_parent_dir(Path::new(path))?;
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let format = detect_format(&bytes).ok_or_else(|| {
        format!("{path}: the file carries no audio signature this operation reads")
    })?;
    // The video containers are read here rather than through `decode_input`
    // because the split also needs the codec the file carries, so that a
    // source-format output keeps the container the file's own audio lives in.
    let (codec, track) = match format {
        InputFormat::Mp4 => {
            let audio = mp4_audio::read_mp4_audio(&bytes)?;
            let codec = audio.codec.clone();
            let track = mp4_audio::decode_mp4_audio(&audio)?;
            (Some(codec), track)
        }
        InputFormat::Mkv => {
            let audio = mkv_audio::read_mkv_audio(&bytes)?;
            let codec = audio.codec.clone();
            (Some(codec), audio.track)
        }
        InputFormat::Ogg => (
            stream::detect_ogg_codec(&bytes).map(str::to_owned),
            decode_input(InputFormat::Ogg, &bytes, Path::new(path))?,
        ),
        other => (None, decode_input(other, &bytes, Path::new(path))?),
    };
    if track.frames() == 0 {
        return Err(format!("{path}: the file decoded to zero audio frames"));
    }
    Ok(Loaded {
        path: path.to_owned(),
        format,
        codec,
        track,
        bytes,
    })
}

/// The windowed level of one track in decibels relative to full scale, one
/// entry per analysis window.
fn window_levels(track: &PcmTrack) -> Vec<f64> {
    let channels = track.channels.max(1);
    let stride = WINDOW_FRAMES * channels;
    let mut levels = Vec::with_capacity(track.samples.len() / stride + 1);
    for window in track.samples.chunks(stride) {
        let mut sum = 0.0f64;
        for sample in window {
            sum += f64::from(*sample) * f64::from(*sample);
        }
        let rms = (sum / window.len() as f64).max(0.0).sqrt();
        levels.push(if rms > 1e-10 {
            (20.0 * rms.log10()).max(-120.0)
        } else {
            -120.0
        });
    }
    levels
}

/// Find every cut between two tracks of one decoded input.
///
/// The silence state machine runs over the windowed levels with a
/// hysteresis band, short loud dips inside a longer silent stretch are
/// bridged across, and gaps shorter than the minimum are dropped. When fade
/// detection is on, an envelope minimum that sits below both of its shoulders
/// by the fade depth over the fade span is a fade floor and carries a cut of
/// its own. Manual points replace the cut of the gap that contains them and
/// add their own cut anywhere else. Every cut is clamped inside the input.
fn detect_boundaries(track: &PcmTrack, policy: &SplitPolicy) -> R<Vec<Boundary>> {
    let levels = window_levels(track);
    if levels.is_empty() {
        return Err("The input carries no audio to split".into());
    }
    let rate = u64::from(track.sample_rate.max(1));
    let total_frames = track.frames() as u64;
    let window_frames = WINDOW_FRAMES as u64;
    let exit_db = policy.silence_threshold_db + HYSTERESIS_DB;
    let min_silence_frames = (policy.min_silence_seconds * rate as f64) as u64;
    let max_dip_frames = (MAX_DIP_SECONDS * rate as f64) as u64;
    let padding_frames = (policy.padding_ms as f64 * rate as f64 / 1000.0) as u64;

    // The level-triggered silence state machine: a window enters silence
    // after two consecutive windows at or below the threshold and leaves it
    // after two consecutive windows above the threshold plus the hysteresis
    // band, so one loud window cannot cut a silent stretch in two.
    let mut gaps: Vec<(u64, u64)> = Vec::new();
    let mut in_silence = false;
    let mut quiet_run = 0usize;
    let mut loud_run = 0usize;
    let mut gap_start = 0u64;
    for (index, &level) in levels.iter().enumerate() {
        let frame = index as u64 * window_frames;
        if in_silence {
            if level > exit_db {
                loud_run += 1;
                if loud_run >= HYSTERESIS_WINDOWS {
                    in_silence = false;
                    loud_run = 0;
                    gaps.push((
                        gap_start,
                        frame.saturating_sub((HYSTERESIS_WINDOWS as u64 - 1) * window_frames),
                    ));
                }
            } else {
                loud_run = 0;
            }
            quiet_run = 0;
        } else if level <= policy.silence_threshold_db {
            quiet_run += 1;
            if quiet_run >= HYSTERESIS_WINDOWS {
                in_silence = true;
                quiet_run = 0;
                gap_start = frame.saturating_sub((HYSTERESIS_WINDOWS as u64 - 1) * window_frames);
            }
        } else {
            quiet_run = 0;
        }
    }
    if in_silence {
        gaps.push((gap_start, total_frames));
    }

    // A short loud dip that sits inside a longer silent stretch is bridged
    // across: the two silent stretches and the dip between them are one
    // gap, not two cuts.
    let mut bridged: Vec<(u64, u64)> = Vec::with_capacity(gaps.len());
    for gap in gaps {
        match bridged.last_mut() {
            Some(previous) if gap.0.saturating_sub(previous.1) < max_dip_frames => {
                previous.1 = previous.1.max(gap.1);
            }
            _ => bridged.push(gap),
        }
    }
    let gaps: Vec<(u64, u64)> = bridged
        .into_iter()
        .filter(|(start, end)| end.saturating_sub(*start) >= min_silence_frames)
        .collect();

    // One cut per gap, drawn at the middle of the gap shifted by the
    // padding and clamped inside the gap, so the cut never leaves its own
    // silence.
    let mut boundaries: Vec<Boundary> = gaps
        .iter()
        .map(|&(start, end)| {
            let middle = start + (end - start) / 2;
            let high = end.saturating_sub(1).max(start + 1);
            Boundary {
                frame: (middle + padding_frames).clamp(start + 1, high),
                kind: BoundaryKind::Silence,
                gap: Some((start, end)),
            }
        })
        .collect();

    // The fade cue: an envelope minimum that sits at least the fade depth
    // below both of its shoulders over the fade span is a fade floor, and a
    // cut is drawn at it even when the floor never reaches the silence
    // threshold.
    if policy.detect_fades {
        // The fade span in seconds, carried in analysis windows: the envelope
        // levels are one entry per window, so the shoulder slices and the
        // length gate below count windows, not frames.
        let span = (((FADE_SPAN_SECONDS * rate as f64) / WINDOW_FRAMES as f64) as usize).max(1);
        if levels.len() > 2 * span {
            for index in span..levels.len() - span {
                let floor = levels[index];
                let before = levels[index - span..index]
                    .iter()
                    .fold(f64::MIN, |acc, &level| acc.max(level));
                let after = levels[index + 1..index + span + 1]
                    .iter()
                    .fold(f64::MIN, |acc, &level| acc.max(level));
                if floor > before - FADE_DEPTH_DB || floor > after - FADE_DEPTH_DB {
                    continue;
                }
                if levels[index - span..index + span + 1]
                    .iter()
                    .any(|&level| level < floor)
                {
                    continue;
                }
                // A single quiet window is a moment, not a fade floor: its
                // neighbours have to sit at the floor's depth as well.
                if levels[index - 1] > before - FADE_DEPTH_DB
                    || levels[index + 1] > after - FADE_DEPTH_DB
                {
                    continue;
                }
                let frame = index as u64 * window_frames + window_frames / 2;
                // A floor inside an already found gap carries no extra cut.
                if boundaries
                    .iter()
                    .any(|b| b.gap.is_some_and(|(start, end)| frame >= start && frame < end))
                {
                    continue;
                }
                boundaries.push(Boundary {
                    frame: (frame + padding_frames)
                        .min(total_frames.saturating_sub(1))
                        .max(1),
                    kind: BoundaryKind::Fade,
                    gap: None,
                });
            }
        }
    }

    // A manual point inside a detected gap replaces that gap's cut; a manual
    // point anywhere else adds its own cut.
    let mut pending: Vec<u64> = policy
        .manual_seconds
        .iter()
        .map(|seconds| {
            ((seconds * rate as f64) as u64).clamp(1, total_frames.saturating_sub(1))
        })
        .collect();
    for boundary in boundaries.iter_mut() {
        if let Some((start, end)) = boundary.gap {
            if let Some(position) = pending.iter().position(|&frame| frame > start && frame < end)
            {
                boundary.frame = pending.remove(position);
                boundary.kind = BoundaryKind::Manual;
            }
        }
    }
    for frame in pending {
        boundaries.push(Boundary {
            frame,
            kind: BoundaryKind::Manual,
            gap: None,
        });
    }

    // Drops cuts that land on either end of the input, sorts what remains,
    // and collapses cuts within one window of each other - when a detected
    // cut and a manual cut collide, the manual one stays.
    boundaries.retain(|boundary| boundary.frame > 0 && boundary.frame < total_frames);
    boundaries.sort_by_key(|boundary| boundary.frame);
    let mut kept: Vec<Boundary> = Vec::with_capacity(boundaries.len());
    for boundary in boundaries {
        match kept.last() {
            Some(previous) if boundary.frame - previous.frame < window_frames => {
                if boundary.kind == BoundaryKind::Manual {
                    let _ = std::mem::replace(kept.last_mut().unwrap(), boundary);
                }
            }
            _ => kept.push(boundary),
        }
    }
    Ok(kept)
}

/// The frame spans of the tracks one set of boundaries produces.
fn track_spans(total_frames: u64, boundaries: &[Boundary]) -> Vec<(u64, u64)> {
    let mut spans = Vec::with_capacity(boundaries.len() + 1);
    let mut start = 0u64;
    for boundary in boundaries {
        spans.push((start, boundary.frame));
        start = boundary.frame;
    }
    spans.push((start, total_frames));
    spans
}

/// One frame count as seconds, rounded to microseconds.
fn round_seconds(frames: u64, rate: u32) -> f64 {
    ((frames as f64 / f64::from(rate)) * 1e6).round() / 1e6
}

/// The file name of a path without its directory or extension.
fn file_stem(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .map(|stem| stem.to_string_lossy().into_owned())
        .filter(|stem| !stem.is_empty())
        .unwrap_or_else(|| "track".to_owned())
}

/// Render one output file name from the template.
fn render_name(template: &str, index: usize, title: &str, artist: &str, album: &str) -> R<String> {
    let mut out = String::with_capacity(template.len());
    let mut rest = template;
    while let Some(open) = rest.find('{') {
        out.push_str(&rest[..open]);
        let after = &rest[open + 1..];
        let close = after.find('}').ok_or_else(|| {
            format!(
                "audio_track_splitter: the name template has an unclosed placeholder at byte {open}"
            )
        })?;
        out.push_str(&render_placeholder(&after[..close], index, title, artist, album)?);
        rest = &after[close + 1..];
    }
    out.push_str(rest);
    Ok(out)
}

/// Render one `{placeholder}` of the name template.
fn render_placeholder(
    spec: &str,
    index: usize,
    title: &str,
    artist: &str,
    album: &str,
) -> R<String> {
    let (name, width) = match spec.split_once(':') {
        Some((name, width)) => (name, Some(width)),
        None => (spec, None),
    };
    match name {
        "index" => match width {
            None => Ok(index.to_string()),
            Some(width) => {
                let (zero_padded, digits) = match width.strip_prefix('0') {
                    Some(rest) => (true, rest),
                    None => (false, width),
                };
                let digits: usize = digits.parse().map_err(|_| {
                    format!(
                        "audio_track_splitter: the name template placeholder {{{spec}}} needs a numeric width"
                    )
                })?;
                if !(1..=6).contains(&digits) {
                    return Err(format!(
                        "audio_track_splitter: the name template placeholder {{{spec}}} needs a width between 1 and 6"
                    ));
                }
                Ok(if zero_padded {
                    format!("{index:0width$}", width = digits)
                } else {
                    format!("{index:width$}", width = digits)
                })
            }
        },
        "title" => Ok(title.to_owned()),
        "artist" => Ok(artist.to_owned()),
        "album" => Ok(album.to_owned()),
        other => Err(format!(
            "audio_track_splitter: unknown placeholder {{{other}}} in the name template; use index, title, artist or album"
        )),
    }
}

/// Make one rendered name safe to use as a file name.
fn sanitize_name(name: &str) -> String {
    let mut cleaned = String::with_capacity(name.len());
    for character in name.chars() {
        cleaned.push(if character.is_control()
            || matches!(
                character,
                '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|'
            ) {
            ' '
        } else {
            character
        });
    }
    let trimmed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    if trimmed.is_empty() || trimmed == "." || trimmed == ".." {
        "track".to_owned()
    } else {
        trimmed
    }
}

/// Refuse any path carrying a parent-directory component before it can
/// escape the directory the caller asked for.
fn reject_parent_dir(path: &Path) -> R<()> {
    if path
        .components()
        .any(|part| matches!(part, Component::ParentDir))
    {
        return Err(format!(
            "audio_track_splitter: refusing the path {} because it contains '..'",
            path.display()
        ));
    }
    Ok(())
}

/// Resolve one path to an absolute form without requiring the leaf to exist.
fn resolved_path(path: &Path) -> R<PathBuf> {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map_err(|e| format!("Cannot resolve the current directory: {e}"))?
            .join(path)
    };
    let mut cleaned = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                cleaned.pop();
            }
            other => cleaned.push(other.as_os_str()),
        }
    }
    let mut existing = cleaned.as_path();
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    while !existing.exists() {
        let Some(name) = existing.file_name() else {
            break;
        };
        tail.push(name.to_os_string());
        match existing.parent() {
            Some(parent) => existing = parent,
            None => break,
        }
    }
    let mut resolved = std::fs::canonicalize(existing).unwrap_or_else(|_| existing.to_path_buf());
    for name in tail.iter().rev() {
        resolved.push(name);
    }
    Ok(resolved)
}

/// Whether two paths resolve to the same file.
fn resolves_to_same_file(first: &Path, second: &Path) -> bool {
    match (resolved_path(first), resolved_path(second)) {
        (Ok(a), Ok(b)) => a == b,
        _ => false,
    }
}

/// Refuse a destination that is a symlink, an existing file the caller did
/// not ask to update in place, or the source file itself.
fn ensure_writable_output(target: &Path, source: &Path, in_place: bool) -> R<()> {
    reject_parent_dir(target)?;
    match std::fs::symlink_metadata(target) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "audio_track_splitter: refusing to write through the symlink {}",
                    target.display()
                ));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Cannot inspect {}: {error}", target.display())),
    }
    if !in_place && resolves_to_same_file(target, source) {
        return Err(format!(
            "audio_track_splitter: refusing to overwrite the source file {}",
            source.display()
        ));
    }
    if !in_place && std::fs::symlink_metadata(target).is_ok() {
        return Err(format!(
            "audio_track_splitter: refusing to overwrite the existing file {}",
            target.display()
        ));
    }
    Ok(())
}

/// Refuse an output directory that is a symlink or not a directory.
fn ensure_output_dir(dir: &Path) -> R<()> {
    reject_parent_dir(dir)?;
    match std::fs::symlink_metadata(dir) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "audio_track_splitter: refusing to write into the symlink {}",
                    dir.display()
                ));
            }
            if !metadata.is_dir() {
                return Err(format!(
                    "Cannot create {}: the path is not a directory",
                    dir.display()
                ));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => return Err(format!("Cannot inspect {}: {error}", dir.display())),
    }
    Ok(())
}

/// Report the tracks of one input without writing any audio.
fn analyze(request: &SplitRequest, policy: &SplitPolicy) -> R<Value> {
    let path = request
        .input
        .as_deref()
        .ok_or("audio_track_splitter: the analyze action needs an input file")?;
    let loaded = load(path)?;
    let boundaries = detect_boundaries(&loaded.track, policy)?;
    let total_frames = loaded.track.frames() as u64;
    let spans = track_spans(total_frames, &boundaries);
    let rate = loaded.track.sample_rate.max(1);
    let tracks: Vec<Value> = spans
        .iter()
        .enumerate()
        .map(|(index, &(start, end))| {
            json!({
                "index": index + 1,
                "start_frame": start,
                "end_frame": end,
                "start_seconds": round_seconds(start, rate),
                "end_seconds": round_seconds(end, rate),
                "duration_seconds": round_seconds(end - start, rate),
                "start_boundary": if index == 0 { "start" } else { boundaries[index - 1].kind.label() },
                "end_boundary": if index + 1 == spans.len() { "end" } else { boundaries[index].kind.label() },
            })
        })
        .collect();
    Ok(json!({
        "action": "analyze",
        "input": loaded.path,
        "format": loaded.format.name(),
        "sample_rate": rate,
        "channels": loaded.track.channels,
        "bit_depth": loaded.track.bit_depth,
        "duration_seconds": round_seconds(total_frames, rate),
        "track_count": tracks.len(),
        "tracks": tracks,
    }))
}

/// Split one input into one file per detected track.
///
/// Every track is rendered before a single file is written, so a failure
/// part way through leaves no partial set behind. With tags on, each file
/// carries the input's own playback tags plus its position in the set; with
/// tags off, the files come back exactly as the untagged writer produces
/// them.
fn split(request: &SplitRequest, policy: &SplitPolicy) -> R<Value> {
    let path = request
        .input
        .as_deref()
        .ok_or("audio_track_splitter: the split action needs an input file")?;
    let loaded = load(path)?;
    let boundaries = detect_boundaries(&loaded.track, policy)?;
    let total_frames = loaded.track.frames() as u64;
    let spans = track_spans(total_frames, &boundaries);
    let rate = loaded.track.sample_rate.max(1);
    let channels = loaded.track.channels.max(1);

    let requested = match request.output_format.as_deref() {
        Some(value) => OutputFormat::from_option(value)?,
        None => OutputFormat::Source,
    };
    let out_format = resolve_output_format(requested, loaded.format, loaded.codec.as_deref())?;

    let input_tags = read_input_tags(loaded.format, &loaded.bytes);
    let write_tags = request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS);
    let template = request
        .name_template
        .clone()
        .unwrap_or_else(|| DEFAULT_NAME_TEMPLATE.to_owned());
    let title = input_tags
        .title
        .clone()
        .unwrap_or_else(|| file_stem(&loaded.path));
    let artist = input_tags.artist.clone().unwrap_or_default();
    let album = input_tags.album.clone().unwrap_or_default();

    let out_dir = match request.output_dir.as_deref() {
        Some(dir) if !dir.trim().is_empty() => PathBuf::from(dir),
        _ => Path::new(&loaded.path)
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    ensure_output_dir(&out_dir)?;

    // Build and validate every destination plan before encoding so filename
    // collisions and overwrite refusals fail fast without wasting CPU.
    struct TrackPlan {
        start: u64,
        end: u64,
        file_path: PathBuf,
        tags: TrackTags,
        receipt: Value,
    }
    let source_path = Path::new(&loaded.path);
    let mut plans: Vec<TrackPlan> = Vec::with_capacity(spans.len());
    let mut seen_names: BTreeMap<String, usize> = BTreeMap::new();
    for (index, &(start, end)) in spans.iter().enumerate() {
        let mut tags = TrackTags::default();
        if write_tags {
            tags = input_tags.clone();
            tags.track_number = Some((index + 1) as u16);
            tags.track_total = Some(spans.len() as u16);
        }
        let name = render_name(&template, index + 1, &title, &artist, &album)?;
        let file_name = sanitize_name(&name);
        let file_path = out_dir.join(format!("{}.{}", file_name, out_format.extension()));
        if let Some(previous) = seen_names.insert(file_name.clone(), index + 1) {
            return Err(format!(
                "audio_track_splitter: the name template gives tracks {previous} and {} the same file name; include {{index}} to tell them apart",
                index + 1
            ));
        }
        ensure_writable_output(&file_path, source_path, false)?;
        let end_boundary = if index + 1 == spans.len() {
            "end"
        } else {
            boundaries[index].kind.label()
        };
        let receipt = json!({
            "index": index + 1,
            "path": file_path.to_string_lossy(),
            "file_name": format!("{}.{}", file_name, out_format.extension()),
            "start_seconds": round_seconds(start, rate),
            "end_seconds": round_seconds(end, rate),
            "duration_seconds": round_seconds(end - start, rate),
            "end_boundary": end_boundary,
        });
        plans.push(TrackPlan {
            start,
            end,
            file_path,
            tags,
            receipt,
        });
    }
    let sheet_path = if request.track_sheet.unwrap_or(false) {
        Some(out_dir.join(format!("{}.tracks.json", file_stem(&loaded.path))))
    } else {
        None
    };
    if let Some(sheet_path) = &sheet_path {
        ensure_writable_output(sheet_path, source_path, false)?;
    }

    // Render and structurally verify every track before a single file is
    // written, partitioning independent tracks across a bounded multicore CPU
    // pool with deterministic index-ordered assembly.
    let encode_plan = |plan: &TrackPlan| -> R<Vec<u8>> {
        let samples =
            loaded.track.samples[plan.start as usize * channels..plan.end as usize * channels]
                .to_vec();
        let mut track = PcmTrack::new(rate, channels, samples);
        track.bit_depth = loaded.track.bit_depth;
        track.float = loaded.track.float;
        track.language = loaded.track.language;
        render_output(out_format, &track, &plan.tags, 0)
    };
    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(plans.len())
        .max(1);
    let encoded_bytes: Vec<Vec<u8>> = if workers <= 1 {
        let mut out = Vec::with_capacity(plans.len());
        for plan in &plans {
            out.push(encode_plan(plan)?);
        }
        out
    } else {
        let cursor = AtomicUsize::new(0);
        let plans_ref = &plans;
        let encode_ref = &encode_plan;
        let worker_results: Vec<Vec<(usize, R<Vec<u8>>)>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(scope.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let idx = cursor.fetch_add(1, Ordering::Relaxed);
                        if idx >= plans_ref.len() {
                            break;
                        }
                        local.push((idx, encode_ref(&plans_ref[idx])));
                    }
                    local
                }));
            }
            handles
                .into_iter()
                .map(|handle| handle.join().unwrap_or_default())
                .collect()
        });
        let mut slots: Vec<Option<R<Vec<u8>>>> = (0..plans.len()).map(|_| None).collect();
        for batch in worker_results {
            for (idx, res) in batch {
                slots[idx] = Some(res);
            }
        }
        let mut out = Vec::with_capacity(plans.len());
        for slot in slots {
            out.push(slot.ok_or("audio_track_splitter: track worker did not produce output")??);
        }
        out
    };
    let rendered: Vec<(PathBuf, Vec<u8>, Value)> = plans
        .into_iter()
        .zip(encoded_bytes)
        .map(|(plan, bytes)| (plan.file_path, bytes, plan.receipt))
        .collect();

    std::fs::create_dir_all(&out_dir)
        .map_err(|e| format!("Cannot create {}: {e}", out_dir.display()))?;
    for (file_path, bytes, _) in &rendered {
        std::fs::write(file_path, bytes)
            .map_err(|e| format!("Cannot write {}: {e}", file_path.display()))?;
    }

    // The optional track sheet names every file beside the boundaries it
    // was cut at, so a consumer can line the set up without re-analyzing.
    let track_sheet = if let Some(sheet_path) = sheet_path {
        let sheet = json!({
            "input": loaded.path,
            "format": out_format.name(),
            "sample_rate": rate,
            "channels": channels,
            "tracks": rendered.iter().map(|(_, _, receipt)| receipt.clone()).collect::<Vec<_>>(),
        });
        std::fs::write(
            &sheet_path,
            serde_json::to_vec_pretty(&sheet).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("Cannot write {}: {e}", sheet_path.display()))?;
        Some(sheet_path.to_string_lossy().into_owned())
    } else {
        None
    };

    Ok(json!({
        "action": "split",
        "input": loaded.path,
        "output_format": out_format.name(),
        "track_count": rendered.len(),
        "files": rendered.iter().map(|(_, _, receipt)| receipt.clone()).collect::<Vec<_>>(),
        "track_sheet": track_sheet,
    }))
}

/// Remove a leading ID3v2 tag from an MPEG file, keeping the frame stream.
fn strip_id3v2(bytes: &[u8]) -> R<Vec<u8>> {
    if bytes.len() < 10 || bytes[0..3] != *b"ID3" {
        return Ok(bytes.to_vec());
    }
    let size = ((bytes[6] as u32) << 21)
        | ((bytes[7] as u32) << 14)
        | ((bytes[8] as u32) << 7)
        | (bytes[9] as u32);
    let end = 10usize + size as usize;
    if end > bytes.len() {
        return Err("The MP3 file carries a truncated ID3v2 tag".into());
    }
    Ok(bytes[end..].to_vec())
}

/// Write the tagged bytes to the request's output path or back over the
/// input.
fn write_target(input: &str, output: Option<&str>, bytes: &[u8]) -> R<String> {
    let (target, in_place) = match output {
        Some(path) if !path.trim().is_empty() => (PathBuf::from(path), false),
        _ => (PathBuf::from(input), true),
    };
    reject_parent_dir(&target)?;
    ensure_writable_output(&target, Path::new(input), in_place)?;
    if let Some(parent) = target
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
    {
        std::fs::create_dir_all(parent)
            .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
    }
    std::fs::write(&target, bytes)
        .map_err(|e| format!("Cannot write {}: {e}", target.display()))?;
    Ok(target.to_string_lossy().into_owned())
}

/// The tag form one input container carries its tags in.
fn input_tag_form(format: InputFormat) -> &'static str {
    match format {
        InputFormat::Mp3 => tag_form(OutputFormat::Mp3),
        InputFormat::Flac => tag_form(OutputFormat::Flac),
        InputFormat::Ogg => tag_form(OutputFormat::Ogg),
        InputFormat::Mp4 => tag_form(OutputFormat::M4a),
        InputFormat::Aiff => tag_form(OutputFormat::Aiff),
        InputFormat::Wav | InputFormat::Mkv => tag_form(OutputFormat::Wav),
    }
}

/// Re-tag one existing audio file in place or at a new path.
///
/// The file's own playback tags are the base and the request's explicit tags
/// win over them; with tags off the file comes back stripped. The MPEG family
/// keeps its audio frames byte for byte; the lossless containers are decoded
/// and re-encoded without loss; the lossy ones are decoded and re-encoded
/// once. A container this operation writes no tag block for is reported
/// honestly instead of being rewritten.
fn tag(request: &SplitRequest) -> R<Value> {
    let path = request
        .input
        .as_deref()
        .ok_or("audio_track_splitter: the tag action needs an input file")?;
    reject_parent_dir(Path::new(path))?;
    if let Some(output) = request.output.as_deref() {
        reject_parent_dir(Path::new(output))?;
    }
    let bytes = std::fs::read(path).map_err(|e| format!("Cannot read {path}: {e}"))?;
    let format = detect_format(&bytes).ok_or_else(|| {
        format!("{path}: the file carries no audio signature this operation reads")
    })?;
    let write_tags = request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS);

    // The container the re-encoded bytes carry decides which extensions a
    // new output path may name: an explicit output whose extension resolves
    // to a different format family would make the file lie about its
    // container. A container this operation writes no tag block for keeps
    // its own report and is never rewritten, so it carries no container.
    let ogg_codec = if format == InputFormat::Ogg {
        stream::detect_ogg_codec(&bytes)
    } else {
        None
    };
    let container = match format {
        InputFormat::Mp3 => Some(audio_codecs::AudioFormat::Mp3),
        InputFormat::Flac => Some(audio_codecs::AudioFormat::Flac),
        InputFormat::Ogg => match ogg_codec {
            Some("opus") => Some(audio_codecs::AudioFormat::Opus),
            Some("flac") => None,
            _ => Some(audio_codecs::AudioFormat::Ogg),
        },
        InputFormat::Mp4 => Some(audio_codecs::AudioFormat::M4a),
        InputFormat::Aiff => Some(audio_codecs::AudioFormat::Aiff),
        InputFormat::Wav | InputFormat::Mkv => None,
    };
    if let (Some(output), Some(container)) = (&request.output, container) {
        let target = Path::new(output);
        if target.extension().is_some() {
            audio_codecs::AudioFormat::resolve_output(target, Some(container.extension()))
                .map_err(|e| format!("audio_track_splitter: {e}"))?;
        }
    }

    let mut tags = TrackTags::default();
    if write_tags {
        if let Some(explicit) = &request.tags {
            tags = explicit.clone();
        }
        let existing = read_input_tags(format, &bytes);
        tags.overlay(&existing);
    }

    let written = match format {
        InputFormat::Mp3 => {
            let frames = strip_id3v2(&bytes)?;
            audio_codecs::mpeg_audio::verify_mpeg_audio(&frames, 3)?;
            let out = tags::prepend_id3v2(frames, &tags);
            write_target(path, request.output.as_deref(), &out)?
        }
        InputFormat::Flac => {
            let mut track = audio_codecs::flac::decode_flac(&bytes)?;
            if tags.title.is_none() {
                // The codec persists the decoded track name as TITLE, so a
                // name the tag model no longer carries would survive a strip.
                track.name = "Sound".to_owned();
            }
            let out = audio_codecs::flac::encode_flac_with_comments(&track, &tags.vorbis_comments())?;
            write_target(path, request.output.as_deref(), &out)?
        }
        InputFormat::Ogg => {
            if ogg_codec == Some("flac") {
                return Ok(json!({
                    "action": "tag",
                    "input": path,
                    "output": null,
                    "tagged": false,
                    "tag_form": input_tag_form(format),
                    "note": "the Ogg FLAC container has no tag writer in this operation",
                }));
            }
            let tracks = audio_codecs::ogg::decode_ogg(&bytes)?;
            let mut track = tracks
                .first()
                .ok_or_else(|| format!("{path}: the file carries no audio stream"))?
                .clone();
            if tags.title.is_none() {
                track.name = "Sound".to_owned();
            }
            let out = if ogg_codec == Some("opus") {
                let encoded = audio_codecs::opus::encode_ogg_opus(
                    std::slice::from_ref(&track),
                    0,
                    &tags.vorbis_comments(),
                )?;
                audio_codecs::opus::verify_ogg_opus(&encoded)?;
                encoded
            } else {
                audio_codecs::ogg::encode_ogg_vorbis_with_comments(
                    std::slice::from_ref(&track),
                    0,
                    &tags.vorbis_comments(),
                )?
            };
            write_target(path, request.output.as_deref(), &out)?
        }
        InputFormat::Mp4 => {
            let audio = mp4_audio::read_mp4_audio(&bytes)?;
            let track = mp4_audio::decode_mp4_audio(&audio)?;
            let codec = if audio.codec.eq_ignore_ascii_case("alac") {
                mp4_audio::M4aCodec::Alac
            } else {
                mp4_audio::M4aCodec::Aac
            };
            let out = mp4_audio::write_m4a(&track, &tags, codec, 0)?;
            write_target(path, request.output.as_deref(), &out)?
        }
        InputFormat::Aiff => {
            let track = audio_codecs::aiff::decode_aiff(&bytes)?;
            let out = audio_codecs::aiff::encode_aiff(&track, track.float)?;
            let out = match tags::build_id3v2(&tags) {
                Some(tag) => audio_codecs::aiff::append_id3_chunk(out, &tag)?,
                None => out,
            };
            write_target(path, request.output.as_deref(), &out)?
        }
        InputFormat::Wav | InputFormat::Mkv => {
            return Ok(json!({
                "action": "tag",
                "input": path,
                "output": null,
                "tagged": false,
                "tag_form": input_tag_form(format),
                "note": "the container has no tag block this operation writes",
            }));
        }
    };

    Ok(json!({
        "action": "tag",
        "input": path,
        "output": written,
        "tagged": true,
        "tag_form": input_tag_form(format),
        "fields_written": tags.vorbis_comments().len(),
    }))
}

/// Report the defaults this operation applies and what it carries.
///
/// The defaults reported are the ones the operation would run with right
/// now: the persisted settings when no explicit field replaces them, the
/// built-in defaults when nothing is persisted.
fn status(request: &SplitRequest) -> R<Value> {
    let mut output_formats = vec!["source"];
    output_formats.extend(WRITABLE_FORMATS.iter().copied());
    let mut tag_forms = Map::new();
    for name in ["mp3", "flac", "ogg", "m4a", "alac", "wav", "aiff"] {
        let format = OutputFormat::from_option(name)?;
        tag_forms.insert(name.to_owned(), json!(tag_form(format)));
    }
    // The codec layer's full format registry: every identifier the settings
    // and the controls accept, with the capability each format carries.
    // `source` and `auto` name no container of their own and are absent.
    let mut format_registry = Vec::new();
    for choice in audio_codecs::FORMAT_CHOICES {
        if let Some(format) = audio_codecs::AudioFormat::from_extension(choice) {
            format_registry.push(json!({
                "format": choice,
                "extension": format.extension(),
                "video": format.supports_video(),
                "multi_track": format.supports_multi_track(),
            }));
        }
    }
    Ok(json!({
        "action": "status",
        "defaults": {
            "silence_threshold_db": request.silence_threshold_db.unwrap_or(DEFAULT_SILENCE_THRESHOLD_DB),
            "min_silence_seconds": request.min_silence_seconds.unwrap_or(DEFAULT_MIN_SILENCE_SECONDS),
            "detect_fades": request.detect_fades.unwrap_or(DEFAULT_DETECT_FADES),
            "padding_ms": request.padding_ms.unwrap_or(DEFAULT_PADDING_MS),
            "output_format": request.output_format.clone().unwrap_or_else(|| DEFAULT_OUTPUT_FORMAT.to_owned()),
            "name_template": request.name_template.clone().unwrap_or_else(|| DEFAULT_NAME_TEMPLATE.to_owned()),
            "write_tags": request.write_tags.unwrap_or(DEFAULT_WRITE_TAGS),
        },
        "input_formats": READABLE_FORMATS,
        "output_formats": output_formats,
        "tag_forms": tag_forms,
        "format_registry": format_registry,
        "boundaries": ["start", "silence", "fade", "manual", "end"],
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_pcm(sample_rate: u32, channels: usize, frames: usize, freq: f64) -> PcmTrack {
        let mut samples = Vec::with_capacity(frames * channels);
        for i in 0..frames {
            let t = i as f64 / f64::from(sample_rate);
            let v = (std::f64::consts::TAU * freq * t).sin() as f32 * 0.4;
            for _ in 0..channels {
                samples.push(v);
            }
        }
        let mut track = PcmTrack::new(sample_rate, channels, samples);
        track.bit_depth = 16;
        track
    }

    #[test]
    fn ogg_vorbis_and_opus_tags_roundtrip_including_multisegment_comments() {
        let track = test_pcm(48_000, 2, 12_000, 440.0);
        let long_comment = "A".repeat(320);
        let tags = TrackTags {
            title: Some("Opening Set".to_owned()),
            artist: Some("Ensemble North".to_owned()),
            album_artist: Some("Festival Cast".to_owned()),
            album: Some("Winter Broadcast".to_owned()),
            track_number: Some(2),
            track_total: Some(7),
            disc_number: Some(1),
            disc_total: Some(2),
            year: Some(2026),
            genre: Some("Jazz".to_owned()),
            comment: Some(long_comment.clone()),
        };

        let vorbis_bytes = audio_codecs::ogg::encode_ogg_vorbis_with_comments(
            std::slice::from_ref(&track),
            160,
            &tags.vorbis_comments(),
        )
        .unwrap();
        assert_eq!(stream::detect_ogg_codec(&vorbis_bytes), Some("vorbis"));
        let parsed_vorbis = tags::parse_ogg_tags(&vorbis_bytes).expect("vorbis tags parsed");
        assert_eq!(parsed_vorbis, tags);

        let opus_bytes = audio_codecs::opus::encode_ogg_opus(
            std::slice::from_ref(&track),
            128,
            &tags.vorbis_comments(),
        )
        .unwrap();
        assert_eq!(stream::detect_ogg_codec(&opus_bytes), Some("opus"));
        assert_eq!(
            resolve_output_format(OutputFormat::Source, InputFormat::Ogg, Some("opus")).unwrap(),
            OutputFormat::Opus
        );
        let parsed_opus = tags::parse_ogg_tags(&opus_bytes).expect("opus tags parsed");
        assert_eq!(parsed_opus, tags);
    }

    #[test]
    fn mp4_m4a_and_alac_tags_roundtrip_and_mdat_box_size_matches_file() {
        let track = test_pcm(48_000, 2, 8_192, 330.0);
        let tags = TrackTags {
            title: Some("Track One".to_owned()),
            artist: Some("Quartet".to_owned()),
            album_artist: Some("Quartet".to_owned()),
            album: Some("Studio Session".to_owned()),
            track_number: Some(3),
            track_total: Some(9),
            disc_number: Some(1),
            disc_total: Some(1),
            year: Some(2025),
            genre: Some("Acoustic".to_owned()),
            comment: Some("Live room take".to_owned()),
        };

        for codec in [mp4_audio::M4aCodec::Aac, mp4_audio::M4aCodec::Alac] {
            let bytes = mp4_audio::write_m4a(&track, &tags, codec, 0).unwrap();
            let parsed = mp4_audio::read_mp4_tags(&bytes).expect("mp4 tags parsed");
            assert_eq!(parsed, tags);

            // Walk top-level ISO BMFF boxes and verify exact size coverage through EOF.
            let mut pos = 0usize;
            let mut saw_mdat = false;
            while pos + 8 <= bytes.len() {
                let size = u32::from_be_bytes([
                    bytes[pos],
                    bytes[pos + 1],
                    bytes[pos + 2],
                    bytes[pos + 3],
                ]) as usize;
                assert!(size >= 8, "invalid box size {size} at {pos}");
                assert!(
                    pos + size <= bytes.len(),
                    "box at {pos} with size {size} overruns file len {}",
                    bytes.len()
                );
                if &bytes[pos + 4..pos + 8] == b"mdat" {
                    saw_mdat = true;
                }
                pos += size;
            }
            assert!(saw_mdat, "missing mdat box");
            assert_eq!(pos, bytes.len(), "mdat box size must cover entire payload through EOF");
        }
    }

    #[test]
    fn id3v22_tags_parse_with_six_byte_frame_headers() {
        let mut body = Vec::new();
        let mut push_v22 = |id: &[u8; 3], text: &str| {
            let payload_len = 1 + text.len();
            body.extend_from_slice(id);
            body.push(((payload_len >> 16) & 0xff) as u8);
            body.push(((payload_len >> 8) & 0xff) as u8);
            body.push((payload_len & 0xff) as u8);
            body.push(0x00); // ISO-8859-1
            body.extend_from_slice(text.as_bytes());
        };
        push_v22(b"TT2", "Vintage Title");
        push_v22(b"TP1", "Vintage Artist");
        push_v22(b"TAL", "Vintage Album");
        push_v22(b"TRK", "4/10");
        push_v22(b"TYE", "1998");

        let sz = body.len() as u32;
        let mut tag = Vec::new();
        tag.extend_from_slice(b"ID3");
        tag.push(2); // v2.2
        tag.push(0);
        tag.push(0);
        tag.push(((sz >> 21) & 0x7f) as u8);
        tag.push(((sz >> 14) & 0x7f) as u8);
        tag.push(((sz >> 7) & 0x7f) as u8);
        tag.push((sz & 0x7f) as u8);
        tag.extend_from_slice(&body);

        let parsed = tags::parse_id3v2(&tag).expect("v2.2 parsed");
        assert_eq!(parsed.title.as_deref(), Some("Vintage Title"));
        assert_eq!(parsed.artist.as_deref(), Some("Vintage Artist"));
        assert_eq!(parsed.album.as_deref(), Some("Vintage Album"));
        assert_eq!(parsed.track_number, Some(4));
        assert_eq!(parsed.track_total, Some(10));
        assert_eq!(parsed.year, Some(1998));
    }

    #[test]
    fn mkv_walk_handles_zero_byte_elements_and_decodes_pcm_int_lit() {
        fn ebml_vint_size(len: usize) -> Vec<u8> {
            if len < 0x7f {
                vec![0x80 | (len as u8)]
            } else if len < 0x3fff {
                vec![0x40 | ((len >> 8) as u8), (len & 0xff) as u8]
            } else {
                vec![
                    0x20 | ((len >> 16) as u8),
                    ((len >> 8) & 0xff) as u8,
                    (len & 0xff) as u8,
                ]
            }
        }
        fn elem(id: &[u8], body: &[u8]) -> Vec<u8> {
            let mut out = id.to_vec();
            out.extend_from_slice(&ebml_vint_size(body.len()));
            out.extend_from_slice(body);
            out
        }

        // EBML header + Segment containing a 0-byte Void element BEFORE Tracks and Cluster.
        let ebml_hdr = elem(&[0x1A, 0x45, 0xDF, 0xA3], &elem(&[0x42, 0x82], b"matroska"));
        let void_zero = elem(&[0xEC], &[]);
        let mut audio_settings = Vec::new();
        audio_settings.extend(elem(&[0xB5], &48_000.0f32.to_be_bytes()));
        audio_settings.extend(elem(&[0x9F], &[1]));
        audio_settings.extend(elem(&[0x62, 0x64], &[16]));
        let mut track_entry = Vec::new();
        track_entry.extend(elem(&[0xD7], &[1]));
        track_entry.extend(elem(&[0x83], &[2])); // Audio
        track_entry.extend(elem(&[0x86], b"A_PCM/INT/LIT"));
        track_entry.extend(elem(&[0xE1], &audio_settings));
        let tracks = elem(&[0x16, 0x54, 0xAE, 0x6B], &elem(&[0xAE], &track_entry));

        let mut block_body = vec![0x81, 0x00, 0x00, 0x00]; // track 1, ts=0, flags=0
        for i in 0..512 {
            let s = ((std::f64::consts::TAU * 440.0 * (i as f64) / 48_000.0).sin() * 16_000.0)
                .round() as i16;
            block_body.extend_from_slice(&s.to_le_bytes());
        }
        let cluster = elem(&[0x1F, 0x43, 0xB6, 0x75], &elem(&[0xA3], &block_body));
        let mut seg_body = Vec::new();
        seg_body.extend(void_zero);
        seg_body.extend(tracks);
        seg_body.extend(cluster);
        let mut mkv = ebml_hdr;
        mkv.extend(elem(&[0x18, 0x53, 0x80, 0x67], &seg_body));

        let decoded = mkv_audio::read_mkv_audio(&mkv).expect("MKV PCM decoded past 0-byte Void");
        assert_eq!(decoded.codec, "A_PCM/INT/LIT");
        assert_eq!(decoded.track.sample_rate, 48_000);
        assert_eq!(decoded.track.channels, 1);
        assert_eq!(decoded.track.bit_depth, 16);
        assert_eq!(decoded.track.frames(), 512);
    }

    fn ebml_vint_size_test(len: usize) -> Vec<u8> {
        if len < 0x7f {
            vec![0x80 | (len as u8)]
        } else if len < 0x3fff {
            vec![0x40 | ((len >> 8) as u8), (len & 0xff) as u8]
        } else {
            vec![
                0x20 | ((len >> 16) as u8),
                ((len >> 8) & 0xff) as u8,
                (len & 0xff) as u8,
            ]
        }
    }

    fn ebml_elem_test(id: &[u8], body: &[u8]) -> Vec<u8> {
        let mut out = id.to_vec();
        out.extend_from_slice(&ebml_vint_size_test(body.len()));
        out.extend_from_slice(body);
        out
    }

    fn build_mkv_audio_test(
        codec_id: &str,
        sample_rate: f32,
        channels: u8,
        bit_depth_in_audio: Option<u8>,
        blocks: &[Vec<u8>],
    ) -> Vec<u8> {
        let ebml_hdr = ebml_elem_test(
            &[0x1A, 0x45, 0xDF, 0xA3],
            &ebml_elem_test(&[0x42, 0x82], b"matroska"),
        );
        let mut audio_settings = Vec::new();
        audio_settings.extend(ebml_elem_test(&[0xB5], &sample_rate.to_be_bytes()));
        audio_settings.extend(ebml_elem_test(&[0x9F], &[channels]));
        if let Some(depth) = bit_depth_in_audio {
            audio_settings.extend(ebml_elem_test(&[0x62, 0x64], &[depth]));
        }
        let mut track_entry = Vec::new();
        track_entry.extend(ebml_elem_test(&[0xD7], &[1]));
        track_entry.extend(ebml_elem_test(&[0x83], &[2])); // Audio
        track_entry.extend(ebml_elem_test(&[0x86], codec_id.as_bytes()));
        track_entry.extend(ebml_elem_test(&[0xE1], &audio_settings));
        let tracks = ebml_elem_test(
            &[0x16, 0x54, 0xAE, 0x6B],
            &ebml_elem_test(&[0xAE], &track_entry),
        );
        let mut cluster_body = Vec::new();
        for payload in blocks {
            let mut block_body = Vec::with_capacity(4 + payload.len());
            block_body.extend_from_slice(&[0x81, 0x00, 0x00, 0x00]); // track 1, ts=0, flags=0
            block_body.extend_from_slice(payload);
            cluster_body.extend(ebml_elem_test(&[0xA3], &block_body));
        }
        let cluster = ebml_elem_test(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body);
        let mut seg_body = Vec::new();
        seg_body.extend(tracks);
        seg_body.extend(cluster);
        let mut mkv = ebml_hdr;
        mkv.extend(ebml_elem_test(&[0x18, 0x53, 0x80, 0x67], &seg_body));
        mkv
    }

    #[test]
    fn mkv_pcm_reads_audio_bit_depth_for_24bit_32bit_and_float() {
        let frames = 512usize;
        let rate = 48_000.0f64;

        // 1. 24-bit little-endian stereo PCM (BitDepth inside Audio 0xE1)
        let mut expected_s24le = Vec::with_capacity(frames * 2);
        let mut payload_s24le = Vec::with_capacity(frames * 2 * 3);
        for i in 0..frames {
            let t = i as f64 / rate;
            let l = ((std::f64::consts::TAU * 440.0 * t).sin() * 0.5) as f32;
            let r = ((std::f64::consts::TAU * 660.0 * t).sin() * 0.4) as f32;
            for s in [l, r] {
                expected_s24le.push(s);
                let q = (s * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
                payload_s24le.push((q & 0xFF) as u8);
                payload_s24le.push(((q >> 8) & 0xFF) as u8);
                payload_s24le.push(((q >> 16) & 0xFF) as u8);
            }
        }
        let mkv_24le = build_mkv_audio_test("A_PCM/INT/LIT", 48_000.0, 2, Some(24), &[payload_s24le]);
        let dec_24le = mkv_audio::read_mkv_audio(&mkv_24le).expect("24-bit LE MKV PCM decoded");
        assert_eq!(dec_24le.track.bit_depth, 24);
        assert!(!dec_24le.track.float);
        assert_eq!(dec_24le.track.sample_rate, 48_000);
        assert_eq!(dec_24le.track.channels, 2);
        assert_eq!(dec_24le.track.frames(), frames);
        let max_err_24le = dec_24le
            .track
            .samples
            .iter()
            .zip(&expected_s24le)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_24le < 1e-5, "24-bit LE max sample error too high: {max_err_24le}");

        // 2. 24-bit big-endian mono PCM
        let mut expected_mono = Vec::with_capacity(frames);
        let mut payload_s24be = Vec::with_capacity(frames * 3);
        let mut payload_s32le = Vec::with_capacity(frames * 4);
        let mut payload_f32le = Vec::with_capacity(frames * 4);
        let mut payload_f64le = Vec::with_capacity(frames * 8);
        for i in 0..frames {
            let t = i as f64 / rate;
            let s64 = (std::f64::consts::TAU * 330.0 * t).sin() * 0.6;
            let s = s64 as f32;
            expected_mono.push(s);
            let q24 = (s * 8_388_608.0).round().clamp(-8_388_608.0, 8_388_607.0) as i32;
            payload_s24be.push(((q24 >> 16) & 0xFF) as u8);
            payload_s24be.push(((q24 >> 8) & 0xFF) as u8);
            payload_s24be.push((q24 & 0xFF) as u8);

            let q32 = (s64 * 2_147_483_648.0)
                .round()
                .clamp(-2_147_483_648.0, 2_147_483_647.0) as i32;
            payload_s32le.extend_from_slice(&q32.to_le_bytes());
            payload_f32le.extend_from_slice(&s.to_le_bytes());
            payload_f64le.extend_from_slice(&s64.to_le_bytes());
        }

        let mkv_24be = build_mkv_audio_test("A_PCM/INT/BIG", 48_000.0, 1, Some(24), &[payload_s24be]);
        let dec_24be = mkv_audio::read_mkv_audio(&mkv_24be).expect("24-bit BE MKV PCM decoded");
        assert_eq!(dec_24be.track.bit_depth, 24);
        assert!(!dec_24be.track.float);
        assert_eq!(dec_24be.track.frames(), frames);
        let max_err_24be = dec_24be
            .track
            .samples
            .iter()
            .zip(&expected_mono)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_24be < 1e-5, "24-bit BE max sample error too high: {max_err_24be}");

        // 3. 32-bit little-endian integer PCM
        let mkv_32le = build_mkv_audio_test("A_PCM/INT/LIT", 48_000.0, 1, Some(32), &[payload_s32le]);
        let dec_32le = mkv_audio::read_mkv_audio(&mkv_32le).expect("32-bit int MKV PCM decoded");
        assert_eq!(dec_32le.track.bit_depth, 32);
        assert!(!dec_32le.track.float);
        assert_eq!(dec_32le.track.frames(), frames);
        let max_err_32le = dec_32le
            .track
            .samples
            .iter()
            .zip(&expected_mono)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_32le < 1e-5, "32-bit int max sample error too high: {max_err_32le}");

        // 4. 32-bit IEEE float PCM
        let mkv_f32 = build_mkv_audio_test("A_PCM/FLOAT/IEEE", 48_000.0, 1, Some(32), &[payload_f32le]);
        let dec_f32 = mkv_audio::read_mkv_audio(&mkv_f32).expect("32-bit float MKV PCM decoded");
        assert_eq!(dec_f32.track.bit_depth, 32);
        assert!(dec_f32.track.float);
        assert_eq!(dec_f32.track.frames(), frames);
        let max_err_f32 = dec_f32
            .track
            .samples
            .iter()
            .zip(&expected_mono)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_f32 < 1e-6, "32-bit float max sample error too high: {max_err_f32}");

        // 5. 64-bit IEEE float PCM
        let mkv_f64 = build_mkv_audio_test("A_PCM/FLOAT/IEEE", 48_000.0, 1, Some(64), &[payload_f64le]);
        let dec_f64 = mkv_audio::read_mkv_audio(&mkv_f64).expect("64-bit float MKV PCM decoded");
        assert_eq!(dec_f64.track.bit_depth, 64);
        assert!(dec_f64.track.float);
        assert_eq!(dec_f64.track.frames(), frames);
        let max_err_f64 = dec_f64
            .track
            .samples
            .iter()
            .zip(&expected_mono)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err_f64 < 1e-6, "64-bit float max sample error too high: {max_err_f64}");
    }

    #[test]
    fn mkv_lossy_container_bit_depth_does_not_clobber_decoded_width() {
        let track = test_pcm(48_000, 2, 4_096, 440.0);
        let ogg_bytes = audio_codecs::ogg::encode_ogg_vorbis(std::slice::from_ref(&track), 160)
            .expect("vorbis encoded");
        let packets = tags::first_stream_packets(&ogg_bytes, 64).expect("vorbis packets");
        assert!(packets.len() >= 4, "need header + audio packets");

        // Many muxers record BitDepth=32 in Matroska Audio for float-decoded lossy streams.
        let mkv = build_mkv_audio_test("A_VORBIS", 48_000.0, 2, Some(32), &packets);
        let decoded = mkv_audio::read_mkv_audio(&mkv).expect("MKV Vorbis decoded");
        assert_eq!(decoded.codec, "A_VORBIS");
        assert_eq!(decoded.track.bit_depth, 16);
        assert!(!decoded.track.float);

        // Lossless split targets that reject 32-bit integer PCM must still succeed.
        let empty = TrackTags::default();
        render_output(OutputFormat::Aiff, &decoded.track, &empty, 0)
            .expect("AIFF render from MKV Vorbis succeeds");
        render_output(OutputFormat::Flac, &decoded.track, &empty, 0)
            .expect("FLAC render from MKV Vorbis succeeds");
    }

    #[test]
    fn vorbis_comment_reads_description_with_comment_precedence() {
        fn build_vc_block(fields: &[&str]) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&0u32.to_le_bytes()); // empty vendor
            out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
            for field in fields {
                out.extend_from_slice(&(field.len() as u32).to_le_bytes());
                out.extend_from_slice(field.as_bytes());
            }
            out
        }

        // Standard Vorbis comment DESCRIPTION key populates comment.
        let desc_only = build_vc_block(&["TITLE=Song", "DESCRIPTION=OrigComment"]);
        let parsed = tags::parse_vorbis_comment(&desc_only).expect("desc parsed");
        assert_eq!(parsed.title.as_deref(), Some("Song"));
        assert_eq!(parsed.comment.as_deref(), Some("OrigComment"));

        // Case-insensitive description key works.
        let lower_desc = build_vc_block(&["description=LowerDesc"]);
        let parsed = tags::parse_vorbis_comment(&lower_desc).expect("lower desc parsed");
        assert_eq!(parsed.comment.as_deref(), Some("LowerDesc"));

        // Explicit COMMENT wins over DESCRIPTION regardless of order.
        let desc_then_comment =
            build_vc_block(&["DESCRIPTION=FromDesc", "COMMENT=ExplicitComment"]);
        let parsed = tags::parse_vorbis_comment(&desc_then_comment).expect("both parsed");
        assert_eq!(parsed.comment.as_deref(), Some("ExplicitComment"));

        let comment_then_desc =
            build_vc_block(&["COMMENT=ExplicitComment", "DESCRIPTION=FromDesc"]);
        let parsed = tags::parse_vorbis_comment(&comment_then_desc).expect("both parsed");
        assert_eq!(parsed.comment.as_deref(), Some("ExplicitComment"));

        // Ogg Vorbis and Ogg Opus containers carrying DESCRIPTION parse comment cleanly.
        let track = test_pcm(48_000, 2, 8_192, 440.0);
        let raw_fields = vec![
            ("TITLE".to_owned(), "OrigTitle".to_owned()),
            ("ARTIST".to_owned(), "OrigArtist".to_owned()),
            ("DESCRIPTION".to_owned(), "OrigDescComment".to_owned()),
        ];
        let vorbis_bytes = audio_codecs::ogg::encode_ogg_vorbis_with_comments(
            std::slice::from_ref(&track),
            160,
            &raw_fields,
        )
        .unwrap();
        let parsed_vorbis = tags::parse_ogg_tags(&vorbis_bytes).expect("vorbis tags parsed");
        assert_eq!(parsed_vorbis.comment.as_deref(), Some("OrigDescComment"));

        let opus_bytes = audio_codecs::opus::encode_ogg_opus(
            std::slice::from_ref(&track),
            128,
            &raw_fields,
        )
        .unwrap();
        let parsed_opus = tags::parse_ogg_tags(&opus_bytes).expect("opus tags parsed");
        assert_eq!(parsed_opus.comment.as_deref(), Some("OrigDescComment"));
    }

    #[test]
    fn validate_defaults_enforces_saved_default_allowlist() {
        let valid = json!({
            "silence_threshold_db": -48.0,
            "min_silence_seconds": 0.5,
            "detect_fades": false,
            "padding_ms": 25,
            "output_format": "flac",
            "name_template": "{index:03} - {title}",
            "write_tags": false
        });
        validate_defaults(valid.as_object().unwrap()).expect("all seven saved defaults pass");
        validate_defaults(json!({}).as_object().unwrap()).expect("empty defaults pass");

        for disallowed in [
            json!({"input": "/tmp/a.wav"}),
            json!({"output_dir": "/tmp/out"}),
            json!({"output": "/tmp/out.flac"}),
            json!({"action": "split"}),
            json!({"track_sheet": true}),
            json!({"manual_splits": [1.5]}),
            json!({"tags": {"title": "Track"}}),
            json!({"bogus": 1}),
            json!({"silence_threshold_db": -48.0, "track_sheet": true}),
            json!({"silence_threshold_db": null}),
        ] {
            let err = validate_defaults(disallowed.as_object().unwrap())
                .expect_err(&format!("must refuse {disallowed}"));
            assert!(
                err.contains("audio_track_splitter:"),
                "error names operation: {err}"
            );
        }
    }

    #[test]
    fn validate_default_field_enforces_bounds_and_output_format_choices() {
        for (field, value) in [
            ("silence_threshold_db", json!(-120.0)),
            ("silence_threshold_db", json!(-48.0)),
            ("silence_threshold_db", json!(0.0)),
            ("min_silence_seconds", json!(0.05)),
            ("min_silence_seconds", json!(30.0)),
            ("detect_fades", json!(true)),
            ("detect_fades", json!(false)),
            ("padding_ms", json!(0)),
            ("padding_ms", json!(10_000)),
            ("name_template", json!("{index:03} - {artist} - {title}")),
            ("write_tags", json!(true)),
            ("write_tags", json!(false)),
        ] {
            validate_default_field(field, value.clone())
                .unwrap_or_else(|e| panic!("valid dotted field {field}={value} failed: {e}"));
        }
        for choice in OUTPUT_FORMAT_CHOICES {
            validate_default_field("output_format", json!(choice))
                .unwrap_or_else(|e| panic!("OUTPUT_FORMAT_CHOICES entry {choice:?} failed: {e}"));
        }

        for (field, value) in [
            ("silence_threshold_db", json!(-150.0)),
            ("silence_threshold_db", json!(0.5)),
            ("min_silence_seconds", json!(0.0)),
            ("min_silence_seconds", json!(-1.0)),
            ("min_silence_seconds", json!(50.0)),
            ("padding_ms", json!(-5)),
            ("padding_ms", json!(20_000)),
            ("output_format", json!("mkv")),
            ("output_format", json!("ac3")),
            ("output_format", json!("wave")),
            ("output_format", json!("m4b")),
            ("output_format", json!("aif")),
            ("output_format", json!("m4v")),
            ("output_format", json!("mka")),
            ("output_format", json!("mov")),
            ("name_template", json!("{bad}")),
            ("name_template", json!("{index")),
            ("name_template", json!("{index:09}")),
            ("name_template", json!("{index:abc}")),
            ("input", json!("/tmp/a.wav")),
            ("track_sheet", json!(true)),
            ("silence_threshold_db", Value::Null),
        ] {
            let err = validate_default_field(field, value.clone())
                .expect_err(&format!("invalid dotted field {field}={value} must be refused"));
            assert!(
                err.contains("audio_track_splitter:"),
                "error names operation for {field}={value}: {err}"
            );
        }
    }

    #[test]
    fn vorbis_comment_preserves_track_and_disc_totals_regardless_of_order() {
        fn build_vc_block(fields: &[&str]) -> Vec<u8> {
            let mut out = Vec::new();
            out.extend_from_slice(&0u32.to_le_bytes()); // empty vendor
            out.extend_from_slice(&(fields.len() as u32).to_le_bytes());
            for field in fields {
                out.extend_from_slice(&(field.len() as u32).to_le_bytes());
                out.extend_from_slice(field.as_bytes());
            }
            out
        }

        // Totals BEFORE numbers: bare TRACKNUMBER / DISCNUMBER must not wipe totals.
        let totals_first = build_vc_block(&[
            "TITLE=Side A",
            "TRACKTOTAL=10",
            "TRACKNUMBER=2",
            "DISCTOTAL=3",
            "DISCNUMBER=1",
        ]);
        let parsed_totals_first =
            tags::parse_vorbis_comment(&totals_first).expect("totals-first parsed");
        assert_eq!(parsed_totals_first.title.as_deref(), Some("Side A"));
        assert_eq!(parsed_totals_first.track_number, Some(2));
        assert_eq!(parsed_totals_first.track_total, Some(10));
        assert_eq!(parsed_totals_first.disc_number, Some(1));
        assert_eq!(parsed_totals_first.disc_total, Some(3));

        // Numbers BEFORE totals: exact same parsed result.
        let numbers_first = build_vc_block(&[
            "TITLE=Side A",
            "TRACKNUMBER=2",
            "TRACKTOTAL=10",
            "DISCNUMBER=1",
            "DISCTOTAL=3",
        ]);
        let parsed_numbers_first =
            tags::parse_vorbis_comment(&numbers_first).expect("numbers-first parsed");
        assert_eq!(parsed_numbers_first, parsed_totals_first);

        // Standard TOTALTRACKS / TOTALDISCS aliases preceding numbers also survive.
        let aliases_first = build_vc_block(&[
            "TOTALTRACKS=12",
            "TRACKNUMBER=4",
            "TOTALDISCS=2",
            "DISCNUMBER=2",
        ]);
        let parsed_aliases = tags::parse_vorbis_comment(&aliases_first).expect("aliases parsed");
        assert_eq!(parsed_aliases.track_number, Some(4));
        assert_eq!(parsed_aliases.track_total, Some(12));
        assert_eq!(parsed_aliases.disc_number, Some(2));
        assert_eq!(parsed_aliases.disc_total, Some(2));

        // Slash notation continues to populate both number and total.
        let slash_form = build_vc_block(&["TRACKNUMBER=5/11", "DISCNUMBER=2/4"]);
        let parsed_slash = tags::parse_vorbis_comment(&slash_form).expect("slash parsed");
        assert_eq!(parsed_slash.track_number, Some(5));
        assert_eq!(parsed_slash.track_total, Some(11));
        assert_eq!(parsed_slash.disc_number, Some(2));
        assert_eq!(parsed_slash.disc_total, Some(4));

        // Real FLAC, Ogg Vorbis, and Ogg Opus streams carrying totals before numbers.
        let track = test_pcm(48_000, 2, 8_192, 440.0);
        let reverse_fields = vec![
            ("TITLE".to_owned(), "Order Test".to_owned()),
            ("TRACKTOTAL".to_owned(), "9".to_owned()),
            ("TRACKNUMBER".to_owned(), "3".to_owned()),
            ("DISCTOTAL".to_owned(), "2".to_owned()),
            ("DISCNUMBER".to_owned(), "1".to_owned()),
        ];

        let flac_bytes =
            audio_codecs::flac::encode_flac_with_comments(&track, &reverse_fields).unwrap();
        let parsed_flac = tags::parse_flac_tags(&flac_bytes).expect("flac tags parsed");
        assert_eq!(parsed_flac.track_number, Some(3));
        assert_eq!(parsed_flac.track_total, Some(9));
        assert_eq!(parsed_flac.disc_number, Some(1));
        assert_eq!(parsed_flac.disc_total, Some(2));

        let vorbis_bytes = audio_codecs::ogg::encode_ogg_vorbis_with_comments(
            std::slice::from_ref(&track),
            160,
            &reverse_fields,
        )
        .unwrap();
        let parsed_vorbis = tags::parse_ogg_tags(&vorbis_bytes).expect("vorbis tags parsed");
        assert_eq!(parsed_vorbis.track_number, Some(3));
        assert_eq!(parsed_vorbis.track_total, Some(9));
        assert_eq!(parsed_vorbis.disc_number, Some(1));
        assert_eq!(parsed_vorbis.disc_total, Some(2));

        let opus_bytes = audio_codecs::opus::encode_ogg_opus(
            std::slice::from_ref(&track),
            128,
            &reverse_fields,
        )
        .unwrap();
        let parsed_opus = tags::parse_ogg_tags(&opus_bytes).expect("opus tags parsed");
        assert_eq!(parsed_opus.track_number, Some(3));
        assert_eq!(parsed_opus.track_total, Some(9));
        assert_eq!(parsed_opus.disc_number, Some(1));
        assert_eq!(parsed_opus.disc_total, Some(2));
    }
}
