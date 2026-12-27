//! Scene-cut, black-frame and freeze-frame detection with automatic chapter
//! and EDL export.
//!
//! The detector reads a video source entirely inside this process. Every
//! picture is reduced to its luma plane, and every pair of neighbouring
//! pictures produces three whole-number measurements:
//!
//! * the distance between the two luma histograms, on a scale of one
//!   thousandth,
//! * the mean absolute luma change between the two pictures, on a scale of
//!   one hundredth,
//! * the share of picture blocks whose mean luma moved by at least the
//!   configured block delta, in whole percent.
//!
//! A cut is declared when the histogram distance and the luma change both
//! rise past an adaptive threshold. The adaptive threshold is the mean of a
//! rolling window of earlier pair measurements plus the window's standard
//! deviation scaled by `cut_margin_percent`, so the threshold follows the
//! dynamics of the material instead of a fixed number. A declared cut keeps
//! its measurements out of the window, so one hard cut cannot mask the next,
//! and `cut_gap_frames` keeps a single cut from being reported twice.
//!
//! A picture is black when its mean luma sits at or under `black_threshold`
//! and its luma deviation sits at or under `black_spread`; a run of at least
//! `black_min_frames` black pictures is reported. A pair of pictures is
//! frozen when its mean absolute luma change sits at or under
//! `freeze_threshold`; a run of at least `freeze_min_frames` frozen pictures
//! is reported.
//!
//! The accepted cuts split the source into chapters. The chapters, the cuts,
//! the black runs and the freeze runs leave the product as a JSON report, a
//! CSV report, an MP4 chapter list, an MKV chapter list and a CMX 3600 EDL.
//!
//! Decoding is streaming: pictures are decoded in decode order, emitted in
//! display order, and their pair measurements run on a bounded pool of
//! workers, so the resident memory stays proportional to the worker count
//! and not to the length of the source. `workers` of zero asks for the
//! machine's core count and `max_frames` of zero leaves the scan uncapped.
//!
//! The frame rate is read from the container as an exact rational number,
//! and every timecode in every export is computed from that rational and
//! the frame index with integer arithmetic, so the same source always
//! produces the same timecodes.

use crate::disc::R;
use crate::timeline_edl::{Edl, EdlEvent, Rational, Timebase, Timecode};
use serde_json::{json, Map, Value};
use std::collections::VecDeque;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// The actions the operation answers.
pub const ACTIONS: [&str; 2] = ["analyze", "export"];

/// The fields a request carries and a persisted default never does: the
/// action, the source, the destination and the replace switch name one run
/// and not the product's standing settings.
const REQUEST_ONLY_FIELDS: [&str; 4] = ["action", "source", "output", "overwrite"];

/// The largest picture block edge the block grid accepts.
const MAX_BLOCK_EDGE: u64 = 128;
/// The largest luma histogram resolution: one bin per luma level.
const MAX_HISTOGRAM_BINS: u64 = 256;
/// The smallest luma histogram resolution.
const MIN_HISTOGRAM_BINS: u64 = 4;
/// The largest rolling window of pair measurements.
const MAX_ADAPTIVE_WINDOW: u64 = 4096;
/// The largest cut margin expressed as a percentage.
const MAX_CUT_MARGIN_PERCENT: u64 = 10_000;
/// The largest run length a duration gate may name.
const MAX_RUN_FRAMES: u64 = 1_000_000;
/// The largest worker count a request may name.
const MAX_WORKERS: u64 = 4096;
/// The depth of the display reorder window: H.264 and HEVC both hold at
/// most sixteen reordering pictures, so one window of that size always sees
/// every earlier picture before a later one is emitted.
const REORDER_WINDOW: usize = 16;

/// The default luma histogram resolution.
const DEFAULT_HISTOGRAM_BINS: u64 = 64;
/// The default picture block edge.
const DEFAULT_BLOCK_SIZE: u64 = 16;
/// The default block change delta in luma levels.
const DEFAULT_BLOCK_DELTA: u64 = 8;
/// The default rolling window of pair measurements.
const DEFAULT_ADAPTIVE_WINDOW: u64 = 96;
/// The default cut margin: the threshold sits two standard deviations above
/// the window mean.
const DEFAULT_CUT_MARGIN_PERCENT: u64 = 250;
/// The default refractory period between two declared cuts.
const DEFAULT_CUT_GAP_FRAMES: u64 = 12;
/// The default mean luma a picture must sit at or under to count as black.
const DEFAULT_BLACK_THRESHOLD: u64 = 16;
/// The default luma deviation a black picture must sit at or under.
const DEFAULT_BLACK_SPREAD: u64 = 8;
/// The default minimum length of a black run.
const DEFAULT_BLACK_MIN_FRAMES: u64 = 1;
/// The default mean luma change a pair of pictures must sit at or under to
/// count as frozen.
const DEFAULT_FREEZE_THRESHOLD: u64 = 1;
/// The default minimum length of a freeze run.
const DEFAULT_FREEZE_MIN_FRAMES: u64 = 2;

// ---------------------------------------------------------------------------
// The settings one request carries
// ---------------------------------------------------------------------------

/// The settings one scan runs with: every value the request named, the
/// persisted default, or the product default, after validation.
#[derive(Clone, Debug)]
struct Settings {
    action: String,
    source: PathBuf,
    output: Option<PathBuf>,
    overwrite: bool,
    workers: u64,
    max_frames: u64,
    histogram_bins: u64,
    block_size: u64,
    block_delta: u64,
    adaptive_window: u64,
    cut_margin_percent: u64,
    cut_gap_frames: u64,
    black_threshold: u64,
    black_spread: u64,
    black_min_frames: u64,
    freeze_threshold: u64,
    freeze_min_frames: u64,
}

/// The fields the `analyze` action reads.
const ANALYZE_FIELDS: [&str; 15] = [
    "action",
    "source",
    "workers",
    "max_frames",
    "histogram_bins",
    "block_size",
    "block_delta",
    "adaptive_window",
    "cut_margin_percent",
    "cut_gap_frames",
    "black_threshold",
    "black_spread",
    "black_min_frames",
    "freeze_threshold",
    "freeze_min_frames",
];

/// The fields the `export` action reads: everything `analyze` reads, plus
/// the destination folder and the replace switch.
const EXPORT_FIELDS: [&str; 17] = [
    "action",
    "source",
    "output",
    "overwrite",
    "workers",
    "max_frames",
    "histogram_bins",
    "block_size",
    "block_delta",
    "adaptive_window",
    "cut_margin_percent",
    "cut_gap_frames",
    "black_threshold",
    "black_spread",
    "black_min_frames",
    "freeze_threshold",
    "freeze_min_frames",
];

/// The fields the named action reads. An unknown action is an error.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "analyze" => Ok(&ANALYZE_FIELDS),
        "export" => Ok(&EXPORT_FIELDS),
        other => Err(format!("Unknown scene_cut action {other}")),
    }
}

/// The action a request or a persisted default names, with the product
/// default standing in when nothing names one.
fn normalize_action(value: Option<&Value>) -> R<String> {
    let raw = match value {
        None | Some(Value::Null) => "analyze".to_owned(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(format!(
                "The scene_cut action must be text and carries {}",
                type_name(other)
            ))
        }
    };
    if !ACTIONS.contains(&raw.as_str()) {
        return Err(format!(
            "Unknown scene_cut action {raw}; the operation answers {}",
            ACTIONS.join(" and ")
        ));
    }
    Ok(raw)
}

fn type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

/// Reads one whole-number field, checks it against its range, and reports
/// the field by name when the request carries the wrong shape.
fn field_u64(
    fields: &Map<String, Value>,
    name: &str,
    default: u64,
    min: u64,
    max: u64,
) -> R<u64> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => {
            let number = value
                .as_u64()
                .ok_or_else(|| format!("The scene_cut field {name} must be a whole number"))?;
            if number < min || number > max {
                return Err(format!(
                    "The scene_cut field {name} carries {number}, which sits outside {min}..={max}"
                ));
            }
            Ok(number)
        }
    }
}

/// Reads one boolean field.
fn field_bool(fields: &Map<String, Value>, name: &str, default: bool) -> R<bool> {
    match fields.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(other) => Err(format!(
            "The scene_cut field {name} must be a switch and carries {}",
            type_name(other)
        )),
    }
}

/// Reads one path field.
fn field_path(fields: &Map<String, Value>, name: &str, required: bool) -> R<Option<PathBuf>> {
    match fields.get(name) {
        None | Some(Value::Null) if !required => Ok(None),
        None | Some(Value::Null) => Err(format!("The scene_cut field {name} is required")),
        Some(Value::String(text)) if text.trim().is_empty() => {
            if required {
                Err(format!("The scene_cut field {name} is empty"))
            } else {
                Ok(None)
            }
        }
        Some(Value::String(text)) => Ok(Some(PathBuf::from(text))),
        Some(other) => Err(format!(
            "The scene_cut field {name} must be a path and carries {}",
            type_name(other)
        )),
    }
}

/// Validates one field map against the action it names and reads every
/// value into a [`Settings`].
///
/// A request carries the source, and the `export` action carries the
/// destination; a persisted default carries neither, and `require_request`
/// says which of the two this map is.
fn settings_from(fields: &Map<String, Value>, require_request: bool) -> R<Settings> {
    let action = normalize_action(fields.get("action"))?;
    let allowed = allowed_fields_for_action(&action)?;
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "The scene_cut action {action} does not read the field {key:?}"
            ));
        }
    }
    // A persisted default names the standing thresholds and no picture, so
    // the source and the destination are required of a request alone; an
    // absent one validates as an empty path and is never read.
    let source = field_path(fields, "source", require_request)?;
    if source.is_none() && require_request {
        return Err("The scene_cut field source is required".to_owned());
    }
    let source = source.unwrap_or_default();
    let output = if action == "export" {
        let output = field_path(fields, "output", require_request)?;
        if output.is_none() && require_request {
            return Err("The scene_cut field output is required".to_owned());
        }
        output
    } else {
        field_path(fields, "output", false)?
    };
    let overwrite = field_bool(fields, "overwrite", false)?;
    Ok(Settings {
        action,
        source,
        output,
        overwrite,
        workers: field_u64(fields, "workers", 0, 0, MAX_WORKERS)?,
        max_frames: field_u64(fields, "max_frames", 0, 0, i64::MAX as u64)?,
        histogram_bins: field_u64(
            fields,
            "histogram_bins",
            DEFAULT_HISTOGRAM_BINS,
            MIN_HISTOGRAM_BINS,
            MAX_HISTOGRAM_BINS,
        )?,
        block_size: field_u64(
            fields,
            "block_size",
            DEFAULT_BLOCK_SIZE,
            2,
            MAX_BLOCK_EDGE,
        )?,
        block_delta: field_u64(fields, "block_delta", DEFAULT_BLOCK_DELTA, 0, 255)?,
        adaptive_window: field_u64(
            fields,
            "adaptive_window",
            DEFAULT_ADAPTIVE_WINDOW,
            2,
            MAX_ADAPTIVE_WINDOW,
        )?,
        cut_margin_percent: field_u64(
            fields,
            "cut_margin_percent",
            DEFAULT_CUT_MARGIN_PERCENT,
            0,
            MAX_CUT_MARGIN_PERCENT,
        )?,
        cut_gap_frames: field_u64(
            fields,
            "cut_gap_frames",
            DEFAULT_CUT_GAP_FRAMES,
            0,
            MAX_RUN_FRAMES,
        )?,
        black_threshold: field_u64(
            fields,
            "black_threshold",
            DEFAULT_BLACK_THRESHOLD,
            0,
            255,
        )?,
        black_spread: field_u64(fields, "black_spread", DEFAULT_BLACK_SPREAD, 0, 255)?,
        black_min_frames: field_u64(
            fields,
            "black_min_frames",
            DEFAULT_BLACK_MIN_FRAMES,
            0,
            MAX_RUN_FRAMES,
        )?,
        freeze_threshold: field_u64(
            fields,
            "freeze_threshold",
            DEFAULT_FREEZE_THRESHOLD,
            0,
            255,
        )?,
        freeze_min_frames: field_u64(
            fields,
            "freeze_min_frames",
            DEFAULT_FREEZE_MIN_FRAMES,
            0,
            MAX_RUN_FRAMES,
        )?,
    })
}

/// Validates one field map against the action it names: every field must
/// belong to the action and sit inside its range. The request-only fields
/// are validated when present but never required, so a persisted default
/// passes this check.
fn validate_fields(fields: &Map<String, Value>) -> R<()> {
    let _ = settings_from(fields, false)?;
    Ok(())
}

/// Validates one field map of a request, which is what the command line and
/// the bridge hand over before the operation runs.
pub fn validate_request_fields(fields: &Map<String, Value>) -> R<()> {
    let _ = settings_from(fields, true)?;
    Ok(())
}

/// Validates the persisted defaults of the operation: every field must
/// belong to some action and sit inside its range, and the request-only
/// fields never belong to a saved default.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for key in values.keys() {
        if REQUEST_ONLY_FIELDS.contains(&key.as_str()) {
            return Err(format!(
                "The scene_cut field {key:?} belongs to a request and never to a saved default"
            ));
        }
    }
    validate_fields(values)
}

/// Validate one saved setting of this operation on its own, exactly as the
/// document it belongs to would be validated. The settings registry calls
/// this for every `scene_cut.` key it stores.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut document = Map::new();
    document.insert(field.to_owned(), value);
    validate_defaults(&document)
}

// ---------------------------------------------------------------------------
// The measurement of a picture and of a pair
// ---------------------------------------------------------------------------

/// The luma measurements of one picture: its mean and its population
/// standard deviation, both on a scale of one hundredth of a luma level.
/// These are the two numbers the black-frame gate reads.
#[derive(Clone, Copy, Debug)]
struct FrameStat {
    mean_hundredths: u64,
    spread_hundredths: u64,
}

/// The measurements of one pair of neighbouring pictures, all whole
/// numbers: the distance between their luma histograms on a scale of one
/// thousandth, the mean absolute luma change between them on a scale of one
/// hundredth, and the share of their picture blocks whose mean luma moved by
/// at least the configured delta, in whole percent.
#[derive(Clone, Copy, Debug)]
struct PairMetric {
    histogram_distance: u64,
    luma_delta_hundredths: u64,
    block_change_percent: u64,
}

/// Reduces one luma plane to the measurements a picture carries: the mean
/// and the population standard deviation on a scale of one hundredth, and
/// the luma histogram at the configured resolution.
///
/// The histogram bin of a level is `level * bins / 256`, so the bins tile
/// the whole luma range at every resolution and the counts stay exact whole
/// numbers. The deviation is computed from squared one-hundredth deviations
/// in a wide integer, so the result is a deterministic whole number on every
/// host.
fn frame_stat(luma: &[u8], bins: usize) -> (FrameStat, Vec<u64>) {
    let count = luma.len().max(1) as u64;
    let sum: u64 = luma.iter().map(|&level| u64::from(level)).sum();
    let mean = sum.saturating_mul(100) / count;
    let mean_wide = i128::from(mean);
    let squares: u128 = luma
        .iter()
        .map(|&level| {
            let deviation = i128::from(level) * 100 - mean_wide;
            (deviation * deviation).max(0) as u128
        })
        .sum();
    let spread = ((squares as f64) / (count as f64)).sqrt().round() as u64;
    let mut histogram = vec![0u64; bins];
    for &level in luma {
        let bin = usize::try_from(u64::from(level) * bins as u64 / 256)
            .unwrap_or(bins - 1)
            .min(bins - 1);
        histogram[bin] += 1;
    }
    (
        FrameStat {
            mean_hundredths: mean,
            spread_hundredths: spread,
        },
        histogram,
    )
}

/// Measures one pair of neighbouring pictures: the histogram distance, the
/// mean absolute luma change and the block change, all as whole numbers.
///
/// The two planes carry the same geometry, which the caller has already
/// checked. The histogram distance is the L1 distance of the two histograms
/// scaled to one thousandth of the picture; because both histograms count
/// the same pixels it stays inside `0..=2000`. The block change counts the
/// picture blocks whose mean luma moved by at least `block_delta`, in whole
/// percent of the blocks the grid covers.
fn pair_metric(
    first: &[u8],
    second: &[u8],
    first_histogram: &[u64],
    second_histogram: &[u64],
    width: usize,
    height: usize,
    block_size: usize,
    block_delta: u64,
) -> PairMetric {
    let count = first.len().min(second.len()).max(1) as u64;
    let histogram_distance = first_histogram
        .iter()
        .zip(second_histogram.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .sum::<u64>()
        .saturating_mul(1000)
        / count;
    let luma_delta = first
        .iter()
        .zip(second.iter())
        .map(|(a, b)| u64::from(a.abs_diff(*b)))
        .sum::<u64>()
        .saturating_mul(100)
        / count;
    let blocks_x = width / block_size;
    let blocks_y = height / block_size;
    let limit = first.len().min(second.len());
    let mut changed = 0u64;
    let mut total = 0u64;
    for by in 0..blocks_y {
        for bx in 0..blocks_x {
            let row = by * block_size;
            let col = bx * block_size;
            let mut sum_a = 0u64;
            let mut sum_b = 0u64;
            let mut pixels = 0u64;
            for dy in 0..block_size {
                let base = (row + dy) * width + col;
                if base + block_size > limit {
                    continue;
                }
                for dx in 0..block_size {
                    sum_a += u64::from(first[base + dx]);
                    sum_b += u64::from(second[base + dx]);
                    pixels += 1;
                }
            }
            if pixels == 0 {
                continue;
            }
            total += 1;
            let mean_a = sum_a.saturating_mul(100) / pixels;
            let mean_b = sum_b.saturating_mul(100) / pixels;
            if mean_a.abs_diff(mean_b) >= block_delta.saturating_mul(100) {
                changed += 1;
            }
        }
    }
    let block_change_percent = if total == 0 {
        0
    } else {
        changed.saturating_mul(100) / total
    };
    PairMetric {
        histogram_distance: histogram_distance.min(2000),
        luma_delta_hundredths: luma_delta,
        block_change_percent,
    }
}

/// Reduces one RGB24 picture to its luma plane with the same fixed-point
/// BT.601 matrix the library's own conversion uses, so a measurement never
/// depends on which decoder produced the picture.
fn luma_plane(rgb: &[u8], width: usize, height: usize) -> R<Vec<u8>> {
    let count = width
        .checked_mul(height)
        .ok_or("Picture dimensions overflow the luma plane")?;
    if rgb.len() < count.saturating_mul(3) {
        return Err("The picture does not carry the colour it needs".to_owned());
    }
    let mut luma = Vec::with_capacity(count);
    for pixel in rgb.chunks_exact(3).take(count) {
        let r = i32::from(pixel[0]);
        let g = i32::from(pixel[1]);
        let b = i32::from(pixel[2]);
        luma.push((16 + ((r * 66 + g * 129 + b * 25 + 128) >> 8)).clamp(16, 235) as u8);
    }
    Ok(luma)
}

// ---------------------------------------------------------------------------
// The streaming decode
// ---------------------------------------------------------------------------

/// The picture geometry and the clock of one source.
#[derive(Clone, Copy)]
struct SourceTiming {
    width: usize,
    height: usize,
    fps: Rational,
}

/// One picture of one source, reduced to the measurements the scan needs:
/// its luma plane, its mean and deviation, and its histogram.
struct DecodedPicture {
    luma: Arc<[u8]>,
    mean_hundredths: u64,
    spread_hundredths: u64,
    histogram: Arc<[u64]>,
    width: usize,
    height: usize,
}

/// Reduces one decoded luma plane to a [`DecodedPicture`].
fn picture_of_luma(luma: Vec<u8>, width: usize, height: usize, bins: usize) -> DecodedPicture {
    let (stat, histogram) = frame_stat(&luma, bins);
    DecodedPicture {
        luma: luma.into(),
        mean_hundredths: stat.mean_hundredths,
        spread_hundredths: stat.spread_hundredths,
        histogram: histogram.into(),
        width,
        height,
    }
}

/// The work one pair worker carries: one pair of neighbouring pictures in
/// display order, and the histograms of both.
struct PairTask {
    index: u64,
    first: Arc<[u8]>,
    second: Arc<[u8]>,
    first_histogram: Arc<[u64]>,
    second_histogram: Arc<[u64]>,
    width: usize,
    height: usize,
}

/// A bounded display reorder window.
///
/// Pictures arrive in decode order and leave in display order. H.264 and
/// HEVC both hold at most sixteen reordering pictures, so a window that
/// holds sixteen pictures always sees every earlier picture before a later
/// one is emitted: when the seventeenth picture arrives, the picture with
/// the smallest display key in the window is the next one to emit.
struct ReorderWindow {
    held: Vec<(i64, u64, DecodedPicture)>,
}

impl ReorderWindow {
    fn new() -> Self {
        Self {
            held: Vec::with_capacity(REORDER_WINDOW + 1),
        }
    }

    /// Adds one picture and returns the pictures ready to emit, in display
    /// order.
    fn push(&mut self, key: i64, index: u64, picture: DecodedPicture) -> Vec<DecodedPicture> {
        self.held.push((key, index, picture));
        let mut ready = Vec::new();
        while self.held.len() > REORDER_WINDOW {
            let oldest = self
                .held
                .iter()
                .enumerate()
                .min_by_key(|&(_, (key, index, _))| (*key, *index))
                .map(|(position, _)| position)
                .expect("The window holds a picture");
            ready.push(self.held.remove(oldest).2);
        }
        ready
    }

    /// Emits every picture the window still holds, in display order.
    fn drain(&mut self) -> Vec<DecodedPicture> {
        let mut held = std::mem::take(&mut self.held);
        held.sort_by_key(|(key, index, _)| (*key, *index));
        held.into_iter().map(|(_, _, picture)| picture).collect()
    }
}

/// The number of samples one decode loop reads: the whole track, or the
/// `max_frames` cap when the request names one.
fn picture_limit(samples: usize, max_frames: u64) -> usize {
    if max_frames == 0 {
        samples
    } else {
        samples.min(usize::try_from(max_frames).unwrap_or(usize::MAX))
    }
}

/// Confirms a decoded picture carries the geometry the source names. A
/// picture whose geometry changes mid-scan would break every measurement
/// the scan takes, so the scan stops there.
fn check_dimensions(width: usize, height: usize, timing: &SourceTiming) -> R<()> {
    if width != timing.width || height != timing.height {
        return Err(format!(
            "The picture geometry changes to {width}x{height} mid-scan"
        ));
    }
    Ok(())
}

/// One source, measured before the scan reserves its memory: the video
/// track or packet set the scan decodes, and the clock of the source.
enum Probed {
    Mp4 {
        tracks: Vec<crate::media_pipeline::mp4::Mp4Track>,
        timing: SourceTiming,
    },
    Matroska {
        packets: crate::legacy_footage::MatroskaVideoPackets,
        timing: SourceTiming,
    },
    Legacy {
        clip: crate::footage::Clip,
        timing: SourceTiming,
    },
}

impl Probed {
    /// The clock and geometry of the source.
    fn timing(&self) -> SourceTiming {
        match self {
            Self::Mp4 { timing, .. }
            | Self::Matroska { timing, .. }
            | Self::Legacy { timing, .. } => *timing,
        }
    }

    /// The bytes the source reader holds while the scan runs. An MP4 streams
    /// its samples from disk, so it holds none; a Matroska source holds its
    /// whole video track, and a legacy source holds its whole pictures.
    fn resident_bytes(&self) -> u64 {
        match self {
            Self::Mp4 { .. } => 0,
            Self::Matroska { packets, .. } => {
                packets.packets.iter().map(|packet| packet.len() as u64).sum()
            }
            Self::Legacy { clip, timing } => {
                let plane = (timing.width as u64).saturating_mul(timing.height as u64).max(1);
                (clip.frames.len() as u64).saturating_mul(plane).saturating_mul(3)
            }
        }
    }
}

/// Measures one source before the scan runs: its video track, its clock and
/// its picture geometry.
///
/// An MP4 or Matroska source whose codec the scan cannot decode is refused
/// here, before any memory is reserved. Every other format decodes through
/// the legacy picture reader.
fn probe_source(path: &Path) -> R<Probed> {
    let kind = crate::media_pipeline::source::detect(path)?;
    match kind {
        crate::media_pipeline::source::SourceKind::Mp4 => {
            let tracks = crate::media_pipeline::mp4::read_tracks(path)?;
            let video = tracks
                .iter()
                .find(|track| track.is_video())
                .ok_or("The MP4 source has no video track")?;
            if video.width == 0 || video.height == 0 {
                return Err("The MP4 video track carries no picture geometry".to_owned());
            }
            if !matches!(video.codec.as_str(), "avc1" | "avc3" | "hvc1" | "hev1") {
                return Err(format!(
                    "The MP4 video codec {} is not decodable by the scene-cut scan",
                    video.codec
                ));
            }
            let timing = SourceTiming {
                width: video.width as usize,
                height: video.height as usize,
                fps: mp4_frame_rate(video)?,
            };
            Ok(Probed::Mp4 { tracks, timing })
        }
        crate::media_pipeline::source::SourceKind::Matroska => {
            let packets = crate::legacy_footage::matroska_video_packets(path)?;
            if packets.width == 0 || packets.height == 0 {
                return Err("The Matroska video track carries no picture geometry".to_owned());
            }
            let timing = SourceTiming {
                width: packets.width,
                height: packets.height,
                fps: matroska_frame_rate(&packets)?,
            };
            Ok(Probed::Matroska { packets, timing })
        }
        _ => {
            let clip = crate::footage::read_picture_only(path)?;
            if clip.width == 0 || clip.height == 0 {
                return Err("The source carries no picture geometry".to_owned());
            }
            if clip.fps.0 == 0 || clip.fps.1 == 0 {
                return Err("The source carries no picture rate".to_owned());
            }
            let timing = SourceTiming {
                width: clip.width,
                height: clip.height,
                fps: Rational::checked_new(i64::from(clip.fps.0), i64::from(clip.fps.1))
                    .ok_or("The source's picture rate overflows")?,
            };
            Ok(Probed::Legacy { clip, timing })
        }
    }
}

/// The measurements one scan produced: every picture's luma statistics and
/// every neighbouring pair's change measurements, in display order.
struct ScanOutput {
    timing: SourceTiming,
    stats: Vec<FrameStat>,
    metrics: Vec<PairMetric>,
}

/// The sequential number of the next memory-budget lease, so two scans in
/// one process never share a ledger name.
static LEASE_SEQ: AtomicU64 = AtomicU64::new(1);

/// A charge against the memory budget, released when the scan ends.
struct BudgetLease(String);

impl Drop for BudgetLease {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            let _ = crate::memory_budget::unload_shared(&self.0);
        }
    }
}

/// Reserves the resident memory one scan needs: the reorder window, the
/// pair channel and the source reader's payload, all charged against the
/// memory budget under one lease.
fn reserve_scan_budget(plane_bytes: u64, workers: usize, resident_bytes: u64) -> R<BudgetLease> {
    let planes = (REORDER_WINDOW as u64)
        .saturating_add((workers as u64).saturating_mul(2))
        .saturating_add(4);
    let total = plane_bytes
        .saturating_mul(planes)
        .saturating_add(resident_bytes);
    if total == 0 {
        return Ok(BudgetLease(String::new()));
    }
    let id = LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = format!("scene_cut:{id}");
    let fresh = crate::memory_budget::measure();
    {
        let mut ledger = crate::memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        ledger.refresh_host_capacity(fresh);
        ledger.load(&name, total, 0).map(|_| ()).map_err(|failure| {
            format!(
                "The scan needs {total} bytes of resident memory and the memory budget allows {}",
                failure.ceiling
            )
        })?;
        ledger.pin(&name);
    }
    Ok(BudgetLease(name))
}

/// The number of pair workers one scan runs: the count the request names,
/// capped at the machine's core count, and never fewer than one.
fn worker_count(asked: u64) -> usize {
    let available = crate::memory_budget::host_cpu_cores();
    if asked == 0 {
        available
    } else {
        (asked as usize).min(available).max(1)
    }
}

/// Decodes one probed source in display order and measures every pair of
/// neighbouring pictures on a bounded pool of workers.
///
/// The decode thread reduces every picture to its luma plane and hands each
/// pair to the pool; the workers measure the pairs and return the results.
/// The resident memory stays proportional to the worker count and not to the
/// length of the source.
fn run_scan(probed: Probed, settings: &Settings) -> R<ScanOutput> {
    let timing = probed.timing();
    let workers = worker_count(settings.workers);
    let plane_bytes = (timing.width as u64)
        .saturating_mul(timing.height as u64)
        .max(1);
    let _lease = reserve_scan_budget(plane_bytes, workers, probed.resident_bytes())?;
    let capacity = workers.saturating_mul(2).max(1);
    let (task_tx, task_rx) = mpsc::sync_channel::<PairTask>(capacity);
    let results: Arc<Mutex<Vec<(u64, PairMetric)>>> = Arc::new(Mutex::new(Vec::new()));
    let block_size = settings.block_size as usize;
    let block_delta = settings.block_delta;

    let mut stats: Vec<FrameStat> = Vec::new();
    let mut previous: Option<DecodedPicture> = None;
    let mut frames_seen = 0u64;

    let outcome = std::thread::scope(|scope| {
        let receiver = Arc::new(Mutex::new(task_rx));
        for _ in 0..workers {
            let receiver = Arc::clone(&receiver);
            let results = Arc::clone(&results);
            scope.spawn(move || loop {
                let task = receiver
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .recv();
                let Ok(task) = task else { break };
                let metric = pair_metric(
                    &task.first,
                    &task.second,
                    &task.first_histogram,
                    &task.second_histogram,
                    task.width,
                    task.height,
                    block_size,
                    block_delta,
                );
                results
                    .lock()
                    .unwrap_or_else(|error| error.into_inner())
                    .push((task.index, metric));
            });
        }
        let outcome = {
            let mut emit = |picture: DecodedPicture| -> R<()> {
                let index = frames_seen;
                frames_seen += 1;
                stats.push(FrameStat {
                    mean_hundredths: picture.mean_hundredths,
                    spread_hundredths: picture.spread_hundredths,
                });
                if let Some(first) = previous.as_ref() {
                    let task = PairTask {
                        index: index - 1,
                        first: Arc::clone(&first.luma),
                        second: Arc::clone(&picture.luma),
                        first_histogram: Arc::clone(&first.histogram),
                        second_histogram: Arc::clone(&picture.histogram),
                        width: picture.width,
                        height: picture.height,
                    };
                    task_tx
                        .send(task)
                        .map_err(|_| "The pair workers stopped before the scan finished".to_owned())?;
                }
                previous = Some(picture);
                Ok(())
            };
            decode_pass(&probed, settings, &mut emit)
        };
        drop(task_tx);
        outcome
    });
    outcome?;

    if stats.is_empty() {
        return Err("The source carries no pictures".to_owned());
    }
    let expected = stats.len() as u64 - 1;
    let mut collected = {
        let mut guard = results.lock().unwrap_or_else(|error| error.into_inner());
        std::mem::take(&mut *guard)
    };
    collected.sort_by_key(|(index, _)| *index);
    let complete = collected.len() as u64 == expected
        && collected.first().is_some_and(|(index, _)| *index == 0)
        && collected
            .last()
            .is_some_and(|(index, _)| *index == expected - 1);
    if !complete {
        return Err("The scan lost a pair measurement".to_owned());
    }
    Ok(ScanOutput {
        timing,
        stats,
        metrics: collected.into_iter().map(|(_, metric)| metric).collect(),
    })
}

/// Decodes one probed source and hands every picture it emits to `emit`, in
/// display order.
fn decode_pass(
    probed: &Probed,
    settings: &Settings,
    emit: &mut dyn FnMut(DecodedPicture) -> R<()>,
) -> R<()> {
    let bins = settings.histogram_bins as usize;
    match probed {
        Probed::Mp4 { tracks, timing } => decode_mp4(&settings.source, tracks, timing, bins, settings, emit),
        Probed::Matroska { packets, timing } => {
            decode_matroska(packets, timing, bins, settings, emit)
        }
        Probed::Legacy { clip, timing } => decode_legacy(clip, timing, bins, settings, emit),
    }
}

/// Decodes one MP4 source: its video track decodes picture by picture in
/// display order. H.264 decodes through the in-process H.264 decoder and
/// HEVC through the in-process HEVC decoder.
fn decode_mp4(
    path: &Path,
    tracks: &[crate::media_pipeline::mp4::Mp4Track],
    timing: &SourceTiming,
    bins: usize,
    settings: &Settings,
    emit: &mut dyn FnMut(DecodedPicture) -> R<()>,
) -> R<()> {
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The MP4 source has no video track")?;
    match video.codec.as_str() {
        "avc1" | "avc3" => {
            let mut decoder =
                crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?;
            let mut file = fs::File::open(path).map_err(|error| error.to_string())?;
            let mut window = ReorderWindow::new();
            let mut decode_tick = 0i64;
            let limit = picture_limit(video.sizes.len(), settings.max_frames);
            for index in 0..limit {
                let sample = crate::media_pipeline::mp4::read_sample(&mut file, video, index)?;
                let frame = decoder.decode_avcc_sample(&sample)?;
                check_dimensions(frame.width, frame.height, timing)?;
                let display_tick = decode_tick
                    + i64::from(
                        video
                            .composition_offsets
                            .get(index)
                            .copied()
                            .unwrap_or(0),
                    );
                decode_tick += i64::from(
                    video
                        .sample_durations
                        .get(index)
                        .copied()
                        .unwrap_or(video.sample_delta),
                );
                let picture = picture_of_luma(frame.y, frame.width, frame.height, bins);
                for ready in window.push(display_tick, index as u64, picture) {
                    emit(ready)?;
                }
            }
            for ready in window.drain() {
                emit(ready)?;
            }
            Ok(())
        }
        "hvc1" | "hev1" => {
            let mut decoder =
                crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(&video.avcc_record)?;
            let mut file = fs::File::open(path).map_err(|error| error.to_string())?;
            let limit = picture_limit(video.sizes.len(), settings.max_frames);
            let mut emitted = 0u64;
            for index in 0..limit {
                if settings.max_frames != 0 && emitted >= settings.max_frames {
                    break;
                }
                let sample = crate::media_pipeline::mp4::read_sample(&mut file, video, index)?;
                for frame in decoder.push_sample(&sample)? {
                    if settings.max_frames != 0 && emitted >= settings.max_frames {
                        break;
                    }
                    check_dimensions(frame.width, frame.height, timing)?;
                    emit(picture_of_luma(frame.y, frame.width, frame.height, bins))?;
                    emitted += 1;
                }
            }
            for frame in decoder.flush() {
                if settings.max_frames != 0 && emitted >= settings.max_frames {
                    break;
                }
                check_dimensions(frame.width, frame.height, timing)?;
                emit(picture_of_luma(frame.y, frame.width, frame.height, bins))?;
                emitted += 1;
            }
            Ok(())
        }
        other => Err(format!(
            "The MP4 video codec {other} is not decodable by the scene-cut scan"
        )),
    }
}

/// Decodes one Matroska source: its video track decodes picture by picture
/// in display order. HEVC decodes through the in-process HEVC decoder; H.264
/// decodes through the in-process H.264 decoder and reorders through the
/// container's own display mapping.
fn decode_matroska(
    packets: &crate::legacy_footage::MatroskaVideoPackets,
    timing: &SourceTiming,
    bins: usize,
    settings: &Settings,
    emit: &mut dyn FnMut(DecodedPicture) -> R<()>,
) -> R<()> {
    match packets.codec.as_str() {
        "V_MPEGH/ISO/HEVC" => {
            let mut decoder =
                crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(&packets.config)?;
            let limit = picture_limit(packets.packets.len(), settings.max_frames);
            let mut emitted = 0u64;
            for index in 0..limit {
                if settings.max_frames != 0 && emitted >= settings.max_frames {
                    break;
                }
                for frame in decoder.push_sample(&packets.packets[index])? {
                    if settings.max_frames != 0 && emitted >= settings.max_frames {
                        break;
                    }
                    check_dimensions(frame.width, frame.height, timing)?;
                    emit(picture_of_luma(frame.y, frame.width, frame.height, bins))?;
                    emitted += 1;
                }
            }
            for frame in decoder.flush() {
                if settings.max_frames != 0 && emitted >= settings.max_frames {
                    break;
                }
                check_dimensions(frame.width, frame.height, timing)?;
                emit(picture_of_luma(frame.y, frame.width, frame.height, bins))?;
                emitted += 1;
            }
            Ok(())
        }
        "V_MPEG4/ISO/AVC" => {
            // Map every decode index to its display ordinal, so the reorder
            // window emits the pictures in display order.
            let mut display_of = vec![0usize; packets.packets.len()];
            for (ordinal, decode_index) in packets.display_to_decode.iter().enumerate() {
                display_of[*decode_index] = ordinal;
            }
            let mut decoder = if packets.config.is_empty() {
                crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(
                    &packets.packets[0],
                )?
            } else {
                crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&packets.config)?
            };
            let mut window = ReorderWindow::new();
            let limit = picture_limit(packets.packets.len(), settings.max_frames);
            for index in 0..limit {
                let frame = decoder.decode_avcc_sample(&packets.packets[index])?;
                check_dimensions(frame.width, frame.height, timing)?;
                let picture = picture_of_luma(frame.y, frame.width, frame.height, bins);
                let key = i64::try_from(display_of[index]).unwrap_or(i64::MAX);
                for ready in window.push(key, index as u64, picture) {
                    emit(ready)?;
                }
            }
            for ready in window.drain() {
                emit(ready)?;
            }
            Ok(())
        }
        other => Err(format!(
            "The Matroska video codec {other} is not decodable by the scene-cut scan"
        )),
    }
}

/// Decodes one legacy source: the whole clip decodes through the library's
/// legacy picture reader, and every picture reduces to its luma plane.
fn decode_legacy(
    clip: &crate::footage::Clip,
    timing: &SourceTiming,
    bins: usize,
    settings: &Settings,
    emit: &mut dyn FnMut(DecodedPicture) -> R<()>,
) -> R<()> {
    let limit = picture_limit(clip.frames.len(), settings.max_frames);
    for index in 0..limit {
        let luma = luma_plane(&clip.frames[index], timing.width, timing.height)?;
        emit(picture_of_luma(luma, timing.width, timing.height, bins))?;
    }
    Ok(())
}

/// The clock of an MP4 video track: its timescale over its sample duration,
/// reduced. A track whose samples do not all last the same time is measured
/// over its whole duration, the way the library's own reader measures it.
fn mp4_frame_rate(track: &crate::media_pipeline::mp4::Mp4Track) -> R<Rational> {
    if track.timescale == 0
        || track.sample_durations.len() != track.sizes.len()
        || track.sample_durations.iter().any(|duration| *duration == 0)
    {
        return Err("The movie has an invalid picture clock".to_owned());
    }
    let uniform = track
        .sample_durations
        .iter()
        .all(|duration| *duration == track.sample_delta);
    if uniform {
        return Rational::checked_new(i64::from(track.timescale), i64::from(track.sample_delta))
            .ok_or_else(|| "The movie's picture clock overflows".to_owned());
    }
    let numerator = u128::from(track.timescale)
        * u128::try_from(track.sizes.len()).map_err(|_| "The movie's picture count overflows")?;
    let denominator = u128::from(track.duration_ticks);
    if denominator == 0 {
        return Err("The movie has an invalid picture duration".to_owned());
    }
    let divisor = gcd_u128(numerator, denominator);
    Rational::checked_new(
        i64::try_from(numerator / divisor).map_err(|_| "The movie's picture clock overflows")?,
        i64::try_from(denominator / divisor).map_err(|_| "The movie's picture clock overflows")?,
    )
    .ok_or_else(|| "The movie's picture clock overflows".to_owned())
}

/// The clock of a Matroska source: its picture count over the span of its
/// presentation timestamps. Matroska carries no frame rate of its own, so
/// the clock is measured from the timestamps the container carries. A source
/// of fewer than two pictures carries no rate of its own, and the report
/// clock falls back to the product default.
fn matroska_frame_rate(packets: &crate::legacy_footage::MatroskaVideoPackets) -> R<Rational> {
    let count = packets.packets.len();
    if count < 2 {
        return Ok(Rational::from_int(FALLBACK_CLOCK as i64));
    }
    let earliest = packets.pts_ns.iter().copied().min().unwrap_or(0);
    let latest = packets.pts_ns.iter().copied().max().unwrap_or(0);
    let elapsed = u128::try_from(latest.saturating_sub(earliest))
        .map_err(|_| "Matroska timestamp overflow".to_owned())?;
    if elapsed == 0 {
        return Ok(Rational::from_int(FALLBACK_CLOCK as i64));
    }
    let numerator = u128::try_from(count - 1)
        .map_err(|_| "Matroska picture count overflows".to_owned())?
        .saturating_mul(1_000_000_000);
    let divisor = gcd_u128(numerator, elapsed);
    Rational::checked_new(
        i64::try_from(numerator / divisor).map_err(|_| "Matroska picture clock overflows")?,
        i64::try_from(elapsed / divisor).map_err(|_| "Matroska picture clock overflows")?,
    )
    .ok_or_else(|| "Matroska picture clock overflows".to_owned())
}

/// The greatest common divisor of two whole numbers, by Euclid's algorithm.
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a.max(1)
}

// ---------------------------------------------------------------------------
// The detection
// ---------------------------------------------------------------------------

/// One declared cut: the first picture of the new scene and the measurements
/// that declared it.
#[derive(Clone, Copy, Debug)]
struct Cut {
    frame: u64,
    histogram_distance: u64,
    luma_delta_hundredths: u64,
    block_change_percent: u64,
}

/// A run of pictures: the first picture of the run and how many it holds.
#[derive(Clone, Copy, Debug)]
struct Run {
    first: u64,
    frames: u64,
}

/// One chapter of the source: the first picture and the picture after it.
#[derive(Clone, Copy, Debug)]
struct Chapter {
    index: u32,
    start: u64,
    end: u64,
}

/// The number of pair measurements the rolling window must hold before it
/// speaks. The mean and the spread are both defined from two measurements,
/// and two more keep a single outlier from setting the threshold alone.
const MIN_ADAPTIVE_HISTORY: usize = 4;

/// The product's default clock for a source that carries none: twenty-five
/// frames per second, the rate the report falls back to.
const FALLBACK_CLOCK: u64 = 25;

/// The mean and the population standard deviation of a window of whole
/// numbers, both whole numbers.
fn mean_and_spread(window: &[u64]) -> (u64, u64) {
    if window.is_empty() {
        return (0, 0);
    }
    let count = window.len() as u64;
    let mean = window.iter().sum::<u64>() / count;
    let squares: u128 = window
        .iter()
        .map(|&value| {
            let deviation = i128::from(value) - i128::from(mean);
            (deviation * deviation).max(0) as u128
        })
        .sum();
    (mean, integer_sqrt(squares / count as u128))
}

/// The integer square root of a whole number, by Newton's method.
fn integer_sqrt(value: u128) -> u64 {
    if value == 0 {
        return 0;
    }
    let mut x = 1u128 << ((129 - value.leading_zeros()) / 2);
    loop {
        let next = (x + value / x) / 2;
        if next >= x {
            return x as u64;
        }
        x = next;
    }
}

/// Adds one measurement to the rolling window and evicts the oldest when the
/// window is full.
fn push_window(window: &mut VecDeque<u64>, value: u64, size: usize) {
    if window.len() == size {
        window.pop_front();
    }
    window.push_back(value);
}

/// Declares the cuts of the scan: a pair of neighbouring pictures whose
/// histogram distance and luma change both rise past the adaptive threshold
/// of the rolling window that precedes them.
///
/// The threshold of each signal is the window mean plus the window's
/// population standard deviation scaled by `cut_margin_percent`, so the
/// threshold follows the dynamics of the material instead of a fixed number.
/// A candidate measurement never enters the window, so one hard cut cannot
/// mask the next, and `cut_gap_frames` keeps one cut from being reported
/// twice.
fn detect_cuts(metrics: &[PairMetric], settings: &Settings) -> Vec<Cut> {
    let margin = settings.cut_margin_percent;
    let window_size = settings
        .adaptive_window
        .max(MIN_ADAPTIVE_HISTORY as u64) as usize;
    let gap = settings.cut_gap_frames;
    let mut histogram_window: VecDeque<u64> = VecDeque::with_capacity(window_size);
    let mut delta_window: VecDeque<u64> = VecDeque::with_capacity(window_size);
    let mut cuts = Vec::new();
    let mut last_cut: Option<u64> = None;
    for (index, metric) in metrics.iter().enumerate() {
        let pair = index as u64;
        let speaks = histogram_window.len() >= MIN_ADAPTIVE_HISTORY
            && delta_window.len() >= MIN_ADAPTIVE_HISTORY;
        let candidate = speaks
            && {
                let (hist_mean, hist_spread) = mean_and_spread(histogram_window.make_contiguous());
                let (delta_mean, delta_spread) = mean_and_spread(delta_window.make_contiguous());
                let hist_threshold = hist_mean
                    .saturating_add(hist_spread.saturating_mul(margin) / 100);
                let delta_threshold = delta_mean
                    .saturating_add(delta_spread.saturating_mul(margin) / 100);
                metric.histogram_distance > hist_threshold
                    && metric.luma_delta_hundredths > delta_threshold
            };
        if candidate {
            let apart = last_cut.map_or(true, |last| pair >= last.saturating_add(gap));
            if apart {
                cuts.push(Cut {
                    frame: pair + 1,
                    histogram_distance: metric.histogram_distance,
                    luma_delta_hundredths: metric.luma_delta_hundredths,
                    block_change_percent: metric.block_change_percent,
                });
                last_cut = Some(pair);
            }
            continue;
        }
        push_window(
            &mut histogram_window,
            metric.histogram_distance,
            window_size,
        );
        push_window(&mut delta_window, metric.luma_delta_hundredths, window_size);
    }
    cuts
}

/// The runs of black pictures: a picture is black when its mean luma sits at
/// or under `black_threshold` and its luma deviation sits at or under
/// `black_spread`; a run is reported when it holds at least
/// `black_min_frames` pictures.
fn black_runs(stats: &[FrameStat], settings: &Settings) -> Vec<Run> {
    let threshold = settings.black_threshold.saturating_mul(100);
    let spread = settings.black_spread.saturating_mul(100);
    let minimum = settings.black_min_frames;
    let mut runs = Vec::new();
    let mut start: Option<u64> = None;
    for (index, stat) in stats.iter().enumerate() {
        let black = stat.mean_hundredths <= threshold && stat.spread_hundredths <= spread;
        if black {
            if start.is_none() {
                start = Some(index as u64);
            }
        } else if let Some(first) = start.take() {
            push_run(&mut runs, first, index as u64 - first, minimum);
        }
    }
    if let Some(first) = start {
        push_run(&mut runs, first, stats.len() as u64 - first, minimum);
    }
    runs
}

/// The runs of frozen pictures: a pair of neighbouring pictures is frozen
/// when its mean absolute luma change sits at or under `freeze_threshold`
/// luma levels; a run of consecutive frozen pairs holds one picture more
/// than it does pairs, and is reported when it holds at least
/// `freeze_min_frames` pictures.
fn freeze_runs(metrics: &[PairMetric], settings: &Settings) -> Vec<Run> {
    let threshold = settings.freeze_threshold.saturating_mul(100);
    let minimum = settings.freeze_min_frames;
    let mut runs = Vec::new();
    let mut start: Option<u64> = None;
    for (index, metric) in metrics.iter().enumerate() {
        let frozen = metric.luma_delta_hundredths <= threshold;
        if frozen {
            if start.is_none() {
                start = Some(index as u64);
            }
        } else if let Some(first) = start.take() {
            push_freeze_run(&mut runs, first, index as u64 - first, minimum);
        }
    }
    if let Some(first) = start {
        push_freeze_run(&mut runs, first, metrics.len() as u64 - first, minimum);
    }
    runs
}

/// Reports one run of pictures when it holds at least the minimum.
fn push_run(runs: &mut Vec<Run>, first: u64, frames: u64, minimum: u64) {
    if frames >= minimum {
        runs.push(Run { first, frames });
    }
}

/// Reports one run of frozen pictures. A run of `pairs` frozen pairs holds
/// one picture more than it does pairs.
fn push_freeze_run(runs: &mut Vec<Run>, first: u64, pairs: u64, minimum: u64) {
    push_run(runs, first, pairs + 1, minimum);
}

/// Splits the source into chapters at the declared cuts: the first chapter
/// starts at the first picture and every chapter that follows starts at the
/// picture a cut declares.
fn build_chapters(cuts: &[Cut], frames: u64) -> Vec<Chapter> {
    let mut chapters = Vec::new();
    let mut start = 0u64;
    for (index, cut) in cuts.iter().enumerate() {
        if cut.frame > start && cut.frame < frames {
            chapters.push(Chapter {
                index: index as u32,
                start,
                end: cut.frame,
            });
            start = cut.frame;
        }
    }
    chapters.push(Chapter {
        index: chapters.len() as u32,
        start,
        end: frames,
    });
    chapters
}

/// The complete result of one scan: the measurements, the detection and the
/// clock every report reads.
struct Scan {
    timing: SourceTiming,
    frames: u64,
    stats: Vec<FrameStat>,
    cuts: Vec<Cut>,
    chapters: Vec<Chapter>,
    black: Vec<Run>,
    freeze: Vec<Run>,
}

/// Runs the detection over one scan's measurements.
fn build_scan(output: ScanOutput, settings: &Settings) -> Scan {
    let frames = output.stats.len() as u64;
    let cuts = detect_cuts(&output.metrics, settings);
    let chapters = build_chapters(&cuts, frames);
    let black = black_runs(&output.stats, settings);
    let freeze = freeze_runs(&output.metrics, settings);
    Scan {
        timing: output.timing,
        frames,
        stats: output.stats,
        cuts,
        chapters,
        black,
        freeze,
    }
}

// ---------------------------------------------------------------------------
// The clock readings
// ---------------------------------------------------------------------------

/// The clock reading of one frame index, on the clock the source carries,
/// and whether that clock is drop frame.
///
/// A source whose rate is a broadcast rate reads its timecode on that
/// rate's clock, drop frame or not the way the rate carries it. A source of
/// any other rate carries no clock of its own, and its reading falls back to
/// the product's default clock, computed with integer arithmetic so the same
/// source always produces the same reading.
fn timecode_of(fps: Rational, index: u64) -> (Timecode, bool) {
    let timebase = Timebase::new(fps);
    match timebase.nominal_rate() {
        Some(_) => {
            let drop = timebase.drop_frame();
            match timebase.timecode_with(i64::try_from(index).unwrap_or(i64::MAX), drop) {
                Ok(reading) => (reading, drop),
                Err(_) => fallback_timecode(fps, index),
            }
        }
        None => fallback_timecode(fps, index),
    }
}

/// The clock reading of one frame index on the product's default clock,
/// computed with integer arithmetic.
fn fallback_timecode(fps: Rational, index: u64) -> (Timecode, bool) {
    let num = i128::from(fps.num()).max(1);
    let den = i128::from(fps.den()).max(1);
    let clock = i128::from(index)
        .saturating_mul(den)
        .saturating_mul(i128::from(FALLBACK_CLOCK))
        / num;
    let clock = clock.max(0) as u64;
    let frames = clock % FALLBACK_CLOCK;
    let seconds = clock / FALLBACK_CLOCK;
    (
        Timecode {
            hours: (seconds / 3600) as u32,
            minutes: ((seconds / 60) % 60) as u32,
            seconds: (seconds % 60) as u32,
            frames: frames as u32,
        },
        false,
    )
}

/// The clock reading of one frame index as text.
fn timecode_text(fps: Rational, index: u64) -> String {
    let (reading, drop) = timecode_of(fps, index);
    reading.to_text(drop)
}

/// The Matroska chapter timecode of one frame index: `HH:MM:SS.mmm`.
fn matroska_timecode(fps: Rational, index: u64) -> String {
    let num = u128::try_from(fps.num()).unwrap_or(1).max(1);
    let den = u128::try_from(fps.den()).unwrap_or(1);
    let milliseconds = u64::try_from(
        u128::from(index).saturating_mul(1000).saturating_mul(den) / num,
    )
    .unwrap_or(u64::MAX);
    format!(
        "{:02}:{:02}:{:02}.{:03}",
        milliseconds / 3_600_000,
        (milliseconds / 60_000) % 60,
        (milliseconds / 1000) % 60,
        milliseconds % 1000,
    )
}

// ---------------------------------------------------------------------------
// The exports
// ---------------------------------------------------------------------------

/// The names of the five files one export writes, in publication order.
const EXPORT_NAMES: [&str; 5] = [
    "chapters.txt",
    "chapters.xml",
    "chapters.edl",
    "report.csv",
    "report.json",
];

/// The chapter list as a tab-separated list: one line per chapter, carrying
/// its number, its label, and the clock readings of its first and last
/// pictures.
fn chapters_txt(chapters: &[Chapter], fps: Rational) -> String {
    let mut out = String::from("number\tlabel\tstart_timecode\tend_timecode\n");
    for chapter in chapters {
        let last = chapter.end.saturating_sub(1);
        out.push_str(&format!(
            "{}\tScene {}\t{}\t{}\n",
            chapter.index + 1,
            chapter.index + 1,
            timecode_text(fps, chapter.start),
            timecode_text(fps, last),
        ));
    }
    out
}

/// Escapes one text for an XML document.
fn escape_xml(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for character in text.chars() {
        match character {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

/// The chapter list as a Matroska chapter document: one chapter atom per
/// chapter, carrying its start and end timecodes and its label.
fn chapters_xml(chapters: &[Chapter], fps: Rational) -> String {
    let mut out = String::from("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Chapters>\n  <EditionEntry>\n");
    for chapter in chapters {
        let last = chapter.end.saturating_sub(1);
        out.push_str("    <ChapterAtom>\n");
        out.push_str(&format!(
            "      <ChapterTimeStart>{}</ChapterTimeStart>\n",
            matroska_timecode(fps, chapter.start)
        ));
        out.push_str(&format!(
            "      <ChapterTimeEnd>{}</ChapterTimeEnd>\n",
            matroska_timecode(fps, last)
        ));
        out.push_str("      <ChapterDisplay>\n");
        out.push_str(&format!(
            "        <ChapterString>Scene {}</ChapterString>\n",
            escape_xml(&format!("Scene {}", chapter.index + 1))
        ));
        out.push_str("        <ChapterLanguage>en</ChapterLanguage>\n");
        out.push_str("      </ChapterDisplay>\n");
        out.push_str("    </ChapterAtom>\n");
    }
    out.push_str("  </EditionEntry>\n</Chapters>\n");
    out
}

/// The chapter list as a CMX 3600 edit decision list: one event per chapter,
/// each cutting from the chapter's source timecodes to a record timecode that
/// runs on from the last.
fn chapters_edl(chapters: &[Chapter], fps: Rational, source_name: &str) -> String {
    let mut events = Vec::new();
    let mut record_frame = 0u64;
    for (index, chapter) in chapters.iter().enumerate() {
        let duration = chapter.end.saturating_sub(chapter.start);
        let (source_in, _) = timecode_of(fps, chapter.start);
        let (source_out, _) = timecode_of(fps, chapter.end.saturating_sub(1));
        let (record_in, _) = timecode_of(fps, record_frame);
        let (record_out, _) = timecode_of(fps, record_frame + duration.saturating_sub(1));
        events.push(EdlEvent {
            number: (index as u32) + 1,
            reel: source_name.to_owned(),
            track: "V".to_owned(),
            transition: "C".to_owned(),
            filler: String::new(),
            source_in,
            source_out,
            record_in,
            record_out,
            comment: Some(format!("FROM CLIP NAME: {source_name}")),
        });
        record_frame += duration;
    }
    let timebase = Timebase::new(fps);
    let edl = Edl {
        title: source_name.to_owned(),
        frame_rate: fps,
        drop_frame: timebase.drop_frame(),
        events,
        markers: Vec::new(),
        comments: Vec::new(),
    };
    edl.to_text()
}

/// The measurement report as a comma-separated list: one line per chapter,
/// cut, black run and freeze run, each carrying its kind, its index, the
/// pictures it covers, their clock readings and its measurements.
fn report_csv(scan: &Scan) -> String {
    let fps = scan.timing.fps;
    let mut out = String::from(
        "kind,index,first_frame,last_frame,start_timecode,end_timecode,\
         histogram_distance,luma_delta_hundredths,block_change_percent,\
         mean_hundredths,spread_hundredths\n",
    );
    let stat = |index: u64| -> (u64, u64) {
        scan.stats
            .get(index as usize)
            .map(|stat| (stat.mean_hundredths, stat.spread_hundredths))
            .unwrap_or((0, 0))
    };
    for (index, chapter) in scan.chapters.iter().enumerate() {
        let last = chapter.end.saturating_sub(1);
        let (mean, spread) = stat(chapter.start);
        out.push_str(&format!(
            "chapter,{},{},{},{},{},0,0,0,{},{}\n",
            index + 1,
            chapter.start,
            last,
            timecode_text(fps, chapter.start),
            timecode_text(fps, last),
            mean,
            spread,
        ));
    }
    for (index, cut) in scan.cuts.iter().enumerate() {
        let first = cut.frame.saturating_sub(1);
        let (mean, spread) = stat(first);
        out.push_str(&format!(
            "cut,{},{},{},{},{},{},{},{},{},{}\n",
            index + 1,
            first,
            cut.frame,
            timecode_text(fps, first),
            timecode_text(fps, cut.frame),
            cut.histogram_distance,
            cut.luma_delta_hundredths,
            cut.block_change_percent,
            mean,
            spread,
        ));
    }
    for (index, run) in scan.black.iter().enumerate() {
        let last = run.first + run.frames - 1;
        let (mean, spread) = stat(run.first);
        out.push_str(&format!(
            "black,{},{},{},{},{},0,0,0,{},{}\n",
            index + 1,
            run.first,
            last,
            timecode_text(fps, run.first),
            timecode_text(fps, last),
            mean,
            spread,
        ));
    }
    for (index, run) in scan.freeze.iter().enumerate() {
        let last = run.first + run.frames - 1;
        let (mean, spread) = stat(run.first);
        out.push_str(&format!(
            "freeze,{},{},{},{},{},0,0,0,{},{}\n",
            index + 1,
            run.first,
            last,
            timecode_text(fps, run.first),
            timecode_text(fps, last),
            mean,
            spread,
        ));
    }
    out
}

/// Refuses parent-directory traversal in a destination path before any file
/// is created or written.
fn refuse_parent_traversal(path: &Path, key: &str) -> R<()> {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!(
            "The scene_cut {key} carries parent-directory traversal ('..'), which is refused: {}",
            path.display()
        ));
    }
    Ok(())
}

/// The backup of one target, kept for the rollback of a failed publish.
struct PublishState {
    backups: Vec<(PathBuf, PathBuf)>,
    fresh: Vec<PathBuf>,
}

/// Writes the five export files into the destination folder by a staged
/// publish: the collision check runs before any file is touched, every file
/// is written beside its target first, and a failure part-way through rolls
/// every published file back.
///
/// Returns the name and the byte count of every file written, in publication
/// order.
fn write_exports(
    directory: &Path,
    overwrite: bool,
    files: &[(String, Vec<u8>)],
) -> R<Vec<(String, u64)>> {
    refuse_parent_traversal(directory, "output")?;
    if !directory.is_dir() {
        fs::create_dir_all(directory).map_err(|error| {
            format!(
                "The scene_cut output {} could not be created: {error}",
                directory.display()
            )
        })?;
    }
    for (name, _) in files {
        let target = directory.join(name);
        match fs::symlink_metadata(&target) {
            Ok(_) if overwrite => {}
            Ok(_) => {
                return Err(format!(
                    "The scene_cut output {} already exists; the overwrite switch is off",
                    target.display()
                ))
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!(
                    "The scene_cut output {} could not be inspected: {error}",
                    target.display()
                ))
            }
        }
    }
    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (name, bytes) in files {
        let target = directory.join(name);
        let staging = directory.join(format!(".{name}.scene-cut-staging"));
        let _ = fs::remove_file(&staging);
        fs::write(&staging, bytes).map_err(|error| {
            format!(
                "The scene_cut staging file {} could not be written: {error}",
                staging.display()
            )
        })?;
        staged.push((staging, target));
    }
    let mut state = PublishState {
        backups: Vec::new(),
        fresh: Vec::new(),
    };
    let outcome = publish_staged(&staged, &mut state);
    if let Err(error) = outcome {
        rollback(&staged, &state);
        return Err(error);
    }
    for (backup, _) in &state.backups {
        let _ = fs::remove_file(backup);
    }
    Ok(files
        .iter()
        .map(|(name, bytes)| (name.clone(), bytes.len() as u64))
        .collect())
}

/// Publishes every staged file over its target, keeping a backup of every
/// replaced target for the rollback.
fn publish_staged(staged: &[(PathBuf, PathBuf)], state: &mut PublishState) -> R<()> {
    for (staging, target) in staged {
        match fs::symlink_metadata(target) {
            Ok(_) => {
                let backup = target
                    .parent()
                    .unwrap_or(Path::new("."))
                    .join(format!(".{}-backup", target_display(target)));
                fs::rename(target, &backup).map_err(|error| {
                    format!(
                        "The scene_cut target {} could not be backed up: {error}",
                        target.display()
                    )
                })?;
                state.backups.push((backup, target.clone()));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                state.fresh.push(target.clone());
            }
            Err(error) => {
                return Err(format!(
                    "The scene_cut target {} could not be inspected: {error}",
                    target.display()
                ))
            }
        }
        fs::rename(staging, target).map_err(|error| {
            if let Some((backup, target)) = state.backups.last() {
                let _ = fs::rename(backup, target);
                state.backups.pop();
            } else if let Some(position) = state.fresh.iter().position(|p| p == target) {
                state.fresh.remove(position);
            }
            format!(
                "The scene_cut output {} could not be published: {error}",
                target.display()
            )
        })?;
    }
    Ok(())
}

/// The file name of one path, for a staging or backup name.
fn target_display(target: &Path) -> String {
    target
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "scene-cut".to_owned())
}

/// Rolls a failed publish back: every replaced target is restored from its
/// backup, every fresh target is removed, and every staging file is cleared.
fn rollback(staged: &[(PathBuf, PathBuf)], state: &PublishState) {
    for (backup, target) in state.backups.iter().rev() {
        let _ = fs::rename(backup, target);
    }
    for target in state.fresh.iter().rev() {
        let _ = fs::remove_file(target);
    }
    for (staging, _) in staged {
        let _ = fs::remove_file(staging);
    }
}

// ---------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------

/// The settings one scan ran with, as the JSON the report carries.
fn settings_json(settings: &Settings) -> Value {
    json!({
        "action": settings.action,
        "workers": settings.workers,
        "max_frames": settings.max_frames,
        "histogram_bins": settings.histogram_bins,
        "block_size": settings.block_size,
        "block_delta": settings.block_delta,
        "adaptive_window": settings.adaptive_window,
        "cut_margin_percent": settings.cut_margin_percent,
        "cut_gap_frames": settings.cut_gap_frames,
        "black_threshold": settings.black_threshold,
        "black_spread": settings.black_spread,
        "black_min_frames": settings.black_min_frames,
        "freeze_threshold": settings.freeze_threshold,
        "freeze_min_frames": settings.freeze_min_frames,
    })
}

/// The complete result of one scan as one JSON document: the source, its
/// clock, the cuts, the chapters, the black runs and the freeze runs, the
/// settings the scan ran with, and the files one export wrote.
fn report_json(scan: &Scan, settings: &Settings, exports: &[(String, u64)]) -> Value {
    let fps = scan.timing.fps;
    let timebase = Timebase::new(fps);
    json!({
        "operation": "scene_cut",
        "action": settings.action,
        "source": settings.source.display().to_string(),
        "output": settings.output.as_ref().map(|path| path.display().to_string()),
        "frames": scan.frames,
        "width": scan.timing.width,
        "height": scan.timing.height,
        "frame_rate": [fps.num(), fps.den()],
        "drop_frame": timebase.drop_frame(),
        "cuts": scan.cuts.iter().enumerate().map(|(index, cut)| json!({
            "index": index + 1,
            "frame": cut.frame,
            "timecode": timecode_text(fps, cut.frame),
            "histogram_distance": cut.histogram_distance,
            "luma_delta_hundredths": cut.luma_delta_hundredths,
            "block_change_percent": cut.block_change_percent,
        })).collect::<Vec<_>>(),
        "chapters": scan.chapters.iter().map(|chapter| json!({
            "index": chapter.index + 1,
            "first_frame": chapter.start,
            "last_frame": chapter.end.saturating_sub(1),
            "start_timecode": timecode_text(fps, chapter.start),
            "end_timecode": timecode_text(fps, chapter.end.saturating_sub(1)),
        })).collect::<Vec<_>>(),
        "black_runs": scan.black.iter().enumerate().map(|(index, run)| json!({
            "index": index + 1,
            "first_frame": run.first,
            "last_frame": run.first + run.frames - 1,
            "frames": run.frames,
            "start_timecode": timecode_text(fps, run.first),
            "end_timecode": timecode_text(fps, run.first + run.frames - 1),
        })).collect::<Vec<_>>(),
        "freeze_runs": scan.freeze.iter().enumerate().map(|(index, run)| json!({
            "index": index + 1,
            "first_frame": run.first,
            "last_frame": run.first + run.frames - 1,
            "frames": run.frames,
            "start_timecode": timecode_text(fps, run.first),
            "end_timecode": timecode_text(fps, run.first + run.frames - 1),
        })).collect::<Vec<_>>(),
        "settings": settings_json(settings),
        "exports": exports.iter().map(|(name, bytes)| json!({
            "file": name,
            "bytes": bytes,
        })).collect::<Vec<_>>(),
    })
}

/// Runs the `analyze` action: the scan and its report, no files written.
fn analyse(scan: &Scan, settings: &Settings) -> Value {
    report_json(scan, settings, &[])
}

/// Runs the `export` action: the scan, the five export files, and the report
/// that carries them.
fn export(scan: &Scan, settings: &Settings) -> R<Value> {
    let directory = settings
        .output
        .as_deref()
        .ok_or("The scene_cut field output is required")?;
    let fps = scan.timing.fps;
    let source_name = settings
        .source
        .file_stem()
        .map(|name| name.to_string_lossy().into_owned())
        .filter(|name| !name.is_empty())
        .unwrap_or_else(|| "source".to_owned());
    let report = report_json(scan, settings, &[]);
    let files: Vec<(String, Vec<u8>)> = vec![
        (
            EXPORT_NAMES[0].to_owned(),
            chapters_txt(&scan.chapters, fps).into_bytes(),
        ),
        (
            EXPORT_NAMES[1].to_owned(),
            chapters_xml(&scan.chapters, fps).into_bytes(),
        ),
        (
            EXPORT_NAMES[2].to_owned(),
            chapters_edl(&scan.chapters, fps, &source_name).into_bytes(),
        ),
        (EXPORT_NAMES[3].to_owned(), report_csv(scan).into_bytes()),
        (
            EXPORT_NAMES[4].to_owned(),
            serde_json::to_vec_pretty(&report)
                .map_err(|error| format!("The scene_cut report could not be encoded: {error}"))?,
        ),
    ];
    let written = write_exports(directory, settings.overwrite, &files)?;
    Ok(report_json(scan, settings, &written))
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Runs the operation on one request: the scan, the detection, and the
/// report or the export the action names.
pub fn operation(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or_else(|| "The scene_cut request must be an object".to_owned())?;
    let settings = settings_from(fields, true)?;
    let probe = probe_source(&settings.source)?;
    let scan = run_scan(probe, &settings)?;
    let scan = build_scan(scan, &settings);
    match settings.action.as_str() {
        "analyze" => Ok(analyse(&scan, &settings)),
        "export" => export(&scan, &settings),
        other => Err(format!("Unknown scene_cut action {other}")),
    }
}

