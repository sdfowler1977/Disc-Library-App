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

use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::BTreeMap;
use std::path::{Component, Path, PathBuf};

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

/// Validate one saved operation document against this operation's schema.
///
/// A saved default that carries a field this operation does not understand,
/// or a field of the wrong kind, is refused here before it can redirect a
/// later run.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    let request: SplitRequest = serde_json::from_value(Value::Object(values.clone()))
        .map_err(|e| format!("audio_track_splitter: {e}"))?;
    policy_from(&request)?;
    if let Some(action) = request.action.as_deref() {
        if !matches!(action, "analyze" | "split" | "tag" | "status") {
            return Err(format!(
                "audio_track_splitter: unknown action {action:?}; expected analyze, split, tag or status"
            ));
        }
    }
    if let Some(format) = request.output_format.as_deref() {
        OutputFormat::from_option(format).map_err(|e| format!("audio_track_splitter: {e}"))?;
    }
    if let Some(template) = request.name_template.as_deref() {
        render_name(template, 1, "title", "artist", "album")?;
    }
    if let Some(input) = request.input.as_deref() {
        reject_parent_dir(Path::new(input))?;
    }
    if let Some(dir) = request.output_dir.as_deref() {
        reject_parent_dir(Path::new(dir))?;
    }
    if let Some(output) = request.output.as_deref() {
        reject_parent_dir(Path::new(output))?;
    }
    Ok(())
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

    // Render every track before a single file is written, so a failure part
    // way through leaves no partial set behind.
    let mut rendered: Vec<(PathBuf, Vec<u8>, Value)> = Vec::with_capacity(spans.len());
    let mut seen_names: BTreeMap<String, usize> = BTreeMap::new();
    for (index, &(start, end)) in spans.iter().enumerate() {
        let samples = loaded.track.samples[start as usize * channels..end as usize * channels]
            .to_vec();
        let mut track = PcmTrack::new(rate, channels, samples);
        track.bit_depth = loaded.track.bit_depth;
        track.float = loaded.track.float;
        track.language = loaded.track.language;

        let mut tags = TrackTags::default();
        if write_tags {
            tags = input_tags.clone();
            tags.track_number = Some((index + 1) as u16);
            tags.track_total = Some(spans.len() as u16);
        }

        let bytes = render_output(out_format, &track, &tags, 0)?;
        let name = render_name(&template, index + 1, &title, &artist, &album)?;
        let file_name = sanitize_name(&name);
        let file_path = out_dir.join(format!("{}.{}", file_name, out_format.extension()));
        if let Some(previous) = seen_names.insert(file_name.clone(), index + 1) {
            return Err(format!(
                "audio_track_splitter: the name template gives tracks {previous} and {} the same file name; include {{index}} to tell them apart",
                index + 1
            ));
        }
        let end_boundary = if index + 1 == spans.len() {
            "end"
        } else {
            boundaries[index].kind.label()
        };
        rendered.push((
            file_path.clone(),
            bytes,
            json!({
                "index": index + 1,
                "path": file_path.to_string_lossy(),
                "file_name": format!("{}.{}", file_name, out_format.extension()),
                "start_seconds": round_seconds(start, rate),
                "end_seconds": round_seconds(end, rate),
                "duration_seconds": round_seconds(end - start, rate),
                "end_boundary": end_boundary,
            }),
        ));
    }

    let source_path = Path::new(&loaded.path);
    for (file_path, _, _) in &rendered {
        ensure_writable_output(file_path, source_path, false)?;
    }
    let sheet_path = if request.track_sheet.unwrap_or(false) {
        Some(out_dir.join(format!("{}.tracks.json", file_stem(&loaded.path))))
    } else {
        None
    };
    if let Some(sheet_path) = &sheet_path {
        ensure_writable_output(sheet_path, source_path, false)?;
    }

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
    let container = match format {
        InputFormat::Mp3 => Some(audio_codecs::AudioFormat::Mp3),
        InputFormat::Flac => Some(audio_codecs::AudioFormat::Flac),
        InputFormat::Ogg => Some(audio_codecs::AudioFormat::Ogg),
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
            let tracks = audio_codecs::ogg::decode_ogg(&bytes)?;
            let mut track = tracks
                .first()
                .ok_or_else(|| format!("{path}: the file carries no audio stream"))?
                .clone();
            if tags.title.is_none() {
                track.name = "Sound".to_owned();
            }
            let out = audio_codecs::ogg::encode_ogg_vorbis_with_comments(
                std::slice::from_ref(&track),
                0,
                &tags.vorbis_comments(),
            )?;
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