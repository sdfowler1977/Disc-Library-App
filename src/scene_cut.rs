//! Scene-cut, black-frame and freeze-frame detection with chapter/EDL export
//! and real media cutting.
//!
//! The detector reads a video source entirely inside this process across all
//! in-house decoders (H.264, HEVC, ProRes, MPEG-2, Motion JPEG, PNG, v210,
//! P016/Y216/Y416, b64a, Matroska, and legacy formats). Every picture is
//! reduced to its luma plane, and every pair of neighbouring pictures produces
//! three whole-number measurements:
//!
//! * the distance between the two luma histograms, on a scale of one
//!   thousandth,
//! * the mean absolute luma change between the two pictures, on a scale of
//!   one hundredth,
//! * the share of picture blocks whose mean luma moved by at least the
//!   configured block delta, in whole percent.
//!
//! A cut is declared only when all three signals corroborate a genuine global
//! scene transition: the histogram distance, the mean absolute luma delta, and
//! the spatial block-change percentage must all clear their rolling adaptive
//! thresholds, and the spatial block-change percentage must also clear the
//! configurable `block_change_percent` floor. A declared cut keeps its
//! measurements out of the rolling windows so one hard cut cannot mask the
//! next, and `cut_gap_frames` prevents duplicate declarations on a single
//! transition.
//!
//! A picture is black when its mean luma sits at or under `black_threshold`
//! and its luma deviation sits at or under `black_spread`; a run of at least
//! `black_min_frames` black pictures is reported. A pair of pictures is
//! frozen when its mean absolute luma change sits at or under
//! `freeze_threshold`; a run of at least `freeze_min_frames` frozen pictures
//! is reported.
//!
//! Three actions are provided:
//! * `analyze` — scans the source and returns the structured JSON report.
//! * `export` — writes `chapters.txt`, `chapters.xml`, `chapters.edl`,
//!   `report.csv`, and `report.json` with atomic staged publication.
//! * `cut` — splits the source into playable per-scene MP4 segments
//!   (`cut_mode = "segments"`) or writes a chaptered cut MP4
//!   (`cut_mode = "chaptered"`), using lossless stream-copy when cut
//!   boundaries align on keyframes and frame-accurate re-encoding otherwise,
//!   writing only playback-required metadata with zero watermarks, geodata, or
//!   encoder tags.
//!
//! Decoding and pair measurement run in parallel across CPU cores on
//! independent GOPs or frame chunks while streaming results into the detector
//! in deterministic display order, keeping resident memory bounded and
//! explicitly accounted for in the memory budget ledger (with YOLO uncapped).

pub(crate) mod target_quality;

use crate::audio_mastering::Soundtrack;
use crate::disc::R;
use crate::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Track, Mp4Writer};
use crate::media_pipeline::types::{MarkerKind, MarkerSpan, MediaTags};
use crate::timeline_edl::{Edl, EdlEvent, Rational, Timebase, Timecode};
use serde_json::{json, Map, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Condvar, Mutex};

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// The actions the operation answers.
pub const ACTIONS: [&str; 3] = ["analyze", "export", "cut"];

/// The output modes the `cut` action answers.
pub const CUT_MODES: [&str; 2] = ["segments", "chaptered"];

/// The fields a request carries and a persisted default never does: the
/// action, the source, the destination and the replace switch name one run
/// and not the product's standing settings.
const REQUEST_ONLY_FIELDS: [&str; 4] = ["action", "source", "output", "overwrite"];

/// The smallest picture block edge the block grid accepts.
pub const MIN_BLOCK_EDGE: u64 = 2;
/// The largest luma histogram resolution: one bin per 8-bit luma level.
pub const MAX_HISTOGRAM_BINS: u64 = 256;
/// The smallest luma histogram resolution.
pub const MIN_HISTOGRAM_BINS: u64 = 4;
/// The smallest rolling window of pair measurements.
pub const MIN_ADAPTIVE_WINDOW: u64 = 2;
/// Minimum re-encode video bitrate in kbps for `cut`.
pub const MIN_BITRATE_KBPS: u64 = 1;
/// Maximum re-encode video bitrate in kbps for `cut` (`u32` encoder parameter).
pub const MAX_BITRATE_KBPS: u64 = u32::MAX as u64;
/// The depth of the display reorder window: H.264 and HEVC both hold at
/// most sixteen reordering pictures, so one window of that size always sees
/// every earlier picture before a later one is emitted.
const REORDER_WINDOW: usize = 16;
/// Chunk size used when partitioning intra-only MP4 codecs and legacy clips
/// across worker threads.
const INTRA_CHUNK_FRAMES: usize = 24;

/// The default luma histogram resolution.
const DEFAULT_HISTOGRAM_BINS: u64 = 64;
/// The default picture block edge.
const DEFAULT_BLOCK_SIZE: u64 = 16;
/// The default block change delta in luma levels.
const DEFAULT_BLOCK_DELTA: u64 = 8;
/// The default minimum share of blocks that must change to declare a cut.
const DEFAULT_BLOCK_CHANGE_PERCENT: u64 = 35;
/// The default rolling window of pair measurements.
const DEFAULT_ADAPTIVE_WINDOW: u64 = 96;
/// The default cut margin: the threshold sits 2.5 standard deviations above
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
/// The default cut output mode.
const DEFAULT_CUT_MODE: &str = "segments";
/// The default cut re-encode bitrate in kbps.
const DEFAULT_BITRATE_KBPS: u64 = 4000;
/// Whether `cut` prefers lossless stream-copy when cut points align on keyframes.
const DEFAULT_STREAM_COPY: bool = true;

// ---------------------------------------------------------------------------
// The settings one request carries
// ---------------------------------------------------------------------------

/// The settings one scan runs with: every value the request named, the
/// persisted default, or the product default, after validation.
#[derive(Clone, Debug)]
struct Settings<'a> {
    cancel: Option<&'a AtomicBool>,
    hard_cut_percent: u64,
    action: String,
    source: PathBuf,
    output: Option<PathBuf>,
    overwrite: bool,
    cut_mode: String,
    bitrate_kbps: u64,
    stream_copy: bool,
    workers: u64,
    max_frames: u64,
    histogram_bins: u64,
    block_size: u64,
    block_delta: u64,
    block_change_percent: u64,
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
const ANALYZE_FIELDS: [&str; 16] = [
    "action",
    "source",
    "workers",
    "max_frames",
    "histogram_bins",
    "block_size",
    "block_delta",
    "block_change_percent",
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
const EXPORT_FIELDS: [&str; 18] = [
    "action",
    "source",
    "output",
    "overwrite",
    "workers",
    "max_frames",
    "histogram_bins",
    "block_size",
    "block_delta",
    "block_change_percent",
    "adaptive_window",
    "cut_margin_percent",
    "cut_gap_frames",
    "black_threshold",
    "black_spread",
    "black_min_frames",
    "freeze_threshold",
    "freeze_min_frames",
];

/// The fields the `cut` action reads: everything `export` reads, plus the
/// media cutting options.
const CUT_FIELDS: [&str; 21] = [
    "action",
    "source",
    "output",
    "overwrite",
    "cut_mode",
    "bitrate_kbps",
    "stream_copy",
    "workers",
    "max_frames",
    "histogram_bins",
    "block_size",
    "block_delta",
    "block_change_percent",
    "adaptive_window",
    "cut_margin_percent",
    "cut_gap_frames",
    "black_threshold",
    "black_spread",
    "black_min_frames",
    "freeze_threshold",
    "freeze_min_frames",
];

/// Standing default fields permitted in persisted settings (everything except
/// per-request `action`, `source`, `output`, `overwrite`).
const STANDING_DEFAULT_FIELDS: [&str; 17] = [
    "cut_mode",
    "bitrate_kbps",
    "stream_copy",
    "workers",
    "max_frames",
    "histogram_bins",
    "block_size",
    "block_delta",
    "block_change_percent",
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
        "cut" => Ok(&CUT_FIELDS),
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
            ACTIONS.join(", ")
        ));
    }
    Ok(raw)
}

fn normalize_cut_mode(value: Option<&Value>) -> R<String> {
    let raw = match value {
        None | Some(Value::Null) => DEFAULT_CUT_MODE.to_owned(),
        Some(Value::String(text)) => text.clone(),
        Some(other) => {
            return Err(format!(
                "The scene_cut field cut_mode must be text and carries {}",
                type_name(other)
            ))
        }
    };
    if !CUT_MODES.contains(&raw.as_str()) {
        return Err(format!(
            "Unknown scene_cut cut_mode {raw}; valid modes are {}",
            CUT_MODES.join(" and ")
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

/// Validates one field map against the action it names (or against the full
/// standing-default set when `require_request` is false and no action is named)
/// and reads every value into a [`Settings`].
fn settings_from<'a>(fields: &Map<String, Value>, require_request: bool) -> R<Settings<'a>> {
    let action = normalize_action(fields.get("action"))?;
    let allowed: &[&str] = if !require_request && !fields.contains_key("action") {
        &STANDING_DEFAULT_FIELDS
    } else {
        allowed_fields_for_action(&action)?
    };
    for key in fields.keys() {
        if !allowed.contains(&key.as_str()) {
            return Err(format!(
                "The scene_cut action {action} does not read the field {key:?}"
            ));
        }
    }
    let source = field_path(fields, "source", require_request)?;
    if source.is_none() && require_request {
        return Err("The scene_cut field source is required".to_owned());
    }
    let source = source.unwrap_or_default();
    let needs_output = matches!(action.as_str(), "export" | "cut");
    let output = if needs_output {
        let output = field_path(fields, "output", require_request)?;
        if output.is_none() && require_request {
            return Err("The scene_cut field output is required".to_owned());
        }
        output
    } else {
        field_path(fields, "output", false)?
    };
    let overwrite = field_bool(fields, "overwrite", false)?;
    let cut_mode = normalize_cut_mode(fields.get("cut_mode"))?;
    let bitrate_kbps = field_u64(
        fields,
        "bitrate_kbps",
        DEFAULT_BITRATE_KBPS,
        MIN_BITRATE_KBPS,
        MAX_BITRATE_KBPS,
    )?;
    let stream_copy = field_bool(fields, "stream_copy", DEFAULT_STREAM_COPY)?;
    Ok(Settings {
        cancel: None,
        hard_cut_percent: 0,
        action,
        source,
        output,
        overwrite,
        cut_mode,
        bitrate_kbps,
        stream_copy,
        workers: field_u64(fields, "workers", 0, 0, i64::MAX as u64)?,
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
            MIN_BLOCK_EDGE,
            i64::MAX as u64,
        )?,
        block_delta: field_u64(fields, "block_delta", DEFAULT_BLOCK_DELTA, 0, 255)?,
        block_change_percent: field_u64(
            fields,
            "block_change_percent",
            DEFAULT_BLOCK_CHANGE_PERCENT,
            0,
            100,
        )?,
        adaptive_window: field_u64(
            fields,
            "adaptive_window",
            DEFAULT_ADAPTIVE_WINDOW,
            MIN_ADAPTIVE_WINDOW,
            i64::MAX as u64,
        )?,
        cut_margin_percent: field_u64(
            fields,
            "cut_margin_percent",
            DEFAULT_CUT_MARGIN_PERCENT,
            0,
            i64::MAX as u64,
        )?,
        cut_gap_frames: field_u64(
            fields,
            "cut_gap_frames",
            DEFAULT_CUT_GAP_FRAMES,
            0,
            i64::MAX as u64,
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
            i64::MAX as u64,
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
            i64::MAX as u64,
        )?,
    })
}

/// Validates one field map against the action it names (or standing defaults
/// when no action is present).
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
/// belong to the standing defaults and sit inside its range, and the
/// request-only fields never belong to a saved default.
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
#[derive(Clone, Copy, Debug, Default)]
struct FrameStat {
    mean_hundredths: u64,
    spread_hundredths: u64,
}

/// The measurements of one pair of neighbouring pictures, all whole
/// numbers: the distance between their luma histograms on a scale of one
/// thousandth, the mean absolute luma change between them on a scale of one
/// hundredth, and the share of their picture blocks whose mean luma moved by
/// at least the configured delta, in whole percent.
#[derive(Clone, Copy, Debug, Default)]
struct PairMetric {
    histogram_distance: u64,
    luma_delta_hundredths: u64,
    block_change_percent: u64,
}

/// Reduces one luma plane to the measurements a picture carries in a single
/// linear pass over the plane via a 256-level histogram.
///
/// The mean, population standard deviation, and `bins`-bucket histogram are
/// all derived from the 256 level counts, yielding bit-for-bit identical whole
/// numbers to the per-pixel formulas while eliminating per-pixel `i128`
/// arithmetic and multiple passes over the plane.
fn frame_stat(luma: &[u8], bins: usize) -> (FrameStat, Vec<u64>) {
    let mut counts = [0u64; 256];
    for &level in luma {
        counts[usize::from(level)] += 1;
    }
    let count = luma.len().max(1) as u64;
    let mut sum = 0u64;
    for (level, &n) in counts.iter().enumerate() {
        sum = sum.saturating_add(n.saturating_mul(level as u64));
    }
    let mean = sum.saturating_mul(100) / count;
    let mean_wide = i128::from(mean);
    let mut squares = 0u128;
    let mut histogram = vec![0u64; bins];
    for (level, &n) in counts.iter().enumerate() {
        if n == 0 {
            continue;
        }
        let deviation = i128::from(level as u64) * 100 - mean_wide;
        let sq = (deviation * deviation).max(0) as u128;
        squares = squares.saturating_add(sq.saturating_mul(u128::from(n)));
        let bin = usize::try_from((level as u64) * (bins as u64) / 256)
            .unwrap_or(bins - 1)
            .min(bins - 1);
        histogram[bin] += n;
    }
    let spread = ((squares as f64) / (count as f64)).sqrt().round() as u64;
    (
        FrameStat {
            mean_hundredths: mean,
            spread_hundredths: spread,
        },
        histogram,
    )
}

/// Measures one pair of neighbouring pictures in a single cache-friendly
/// row-strip pass: the histogram distance, the mean absolute luma change and
/// the spatial block change, all as whole numbers.
///
/// Produces bit-for-bit identical measurements to the two-pass formula while
/// halving memory reads over the luma planes.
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
    let limit = first.len().min(second.len());
    let count = limit.max(1) as u64;
    let histogram_distance = first_histogram
        .iter()
        .zip(second_histogram.iter())
        .map(|(a, b)| a.abs_diff(*b))
        .sum::<u64>()
        .saturating_mul(1000)
        / count;

    let blocks_x = width / block_size;
    let blocks_y = height / block_size;
    let covered_x = blocks_x * block_size;
    let covered_y = blocks_y * block_size;
    let block_delta_scaled = block_delta.saturating_mul(100);

    let mut abs_sum = 0u64;
    let mut changed = 0u64;
    let mut total = 0u64;

    if blocks_x > 0 && blocks_y > 0 && width > 0 {
        let mut sum_a = vec![0u64; blocks_x];
        let mut sum_b = vec![0u64; blocks_x];
        let mut pix_c = vec![0u64; blocks_x];
        for by in 0..blocks_y {
            sum_a.fill(0);
            sum_b.fill(0);
            pix_c.fill(0);
            let row_start = by * block_size;
            for dy in 0..block_size {
                let row_off = (row_start + dy) * width;
                if row_off >= limit {
                    continue;
                }
                let row_end = (row_off + width).min(limit);
                let row_a = &first[row_off..row_end];
                let row_b = &second[row_off..row_end];
                let row_len = row_a.len();
                for bx in 0..blocks_x {
                    let c0 = bx * block_size;
                    let c1 = c0 + block_size;
                    if c1 <= row_len {
                        let sa = &row_a[c0..c1];
                        let sb = &row_b[c0..c1];
                        let mut ba = 0u64;
                        let mut bb = 0u64;
                        let mut bd = 0u64;
                        for (&pa, &pb) in sa.iter().zip(sb.iter()) {
                            ba += u64::from(pa);
                            bb += u64::from(pb);
                            bd += u64::from(pa.abs_diff(pb));
                        }
                        sum_a[bx] += ba;
                        sum_b[bx] += bb;
                        pix_c[bx] += block_size as u64;
                        abs_sum += bd;
                    } else if c0 < row_len {
                        for (&pa, &pb) in row_a[c0..row_len].iter().zip(row_b[c0..row_len].iter()) {
                            abs_sum += u64::from(pa.abs_diff(pb));
                        }
                    }
                }
                if covered_x < row_len {
                    for (&pa, &pb) in row_a[covered_x..row_len]
                        .iter()
                        .zip(row_b[covered_x..row_len].iter())
                    {
                        abs_sum += u64::from(pa.abs_diff(pb));
                    }
                }
            }
            for bx in 0..blocks_x {
                let pixels = pix_c[bx];
                if pixels == 0 {
                    continue;
                }
                total += 1;
                let mean_a = sum_a[bx].saturating_mul(100) / pixels;
                let mean_b = sum_b[bx].saturating_mul(100) / pixels;
                if mean_a.abs_diff(mean_b) >= block_delta_scaled {
                    changed += 1;
                }
            }
        }
        let tail_start = (covered_y * width).min(limit);
        for (&pa, &pb) in first[tail_start..limit]
            .iter()
            .zip(second[tail_start..limit].iter())
        {
            abs_sum += u64::from(pa.abs_diff(pb));
        }
    } else {
        for (&pa, &pb) in first[..limit].iter().zip(second[..limit].iter()) {
            abs_sum += u64::from(pa.abs_diff(pb));
        }
    }

    let luma_delta = abs_sum.saturating_mul(100) / count;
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
// The streaming decode & multicore GOP / chunk execution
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
    stat: FrameStat,
    histogram: Arc<[u64]>,
    width: usize,
    height: usize,
}

/// Reduces one decoded luma plane to a [`DecodedPicture`].
fn picture_of_luma(luma: Vec<u8>, width: usize, height: usize, bins: usize) -> DecodedPicture {
    let (stat, histogram) = frame_stat(&luma, bins);
    DecodedPicture {
        luma: luma.into(),
        stat,
        histogram: histogram.into(),
        width,
        height,
    }
}

/// The work one pair worker carries in the single-unit fallback path.
struct PairTask {
    index: u64,
    first: Arc<[u8]>,
    second: Arc<[u8]>,
    first_histogram: Arc<[u64]>,
    second_histogram: Arc<[u64]>,
    width: usize,
    height: usize,
    prev_stat: FrameStat,
    curr_stat: FrameStat,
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

/// True when the MP4/MOV visual sample entry fourcc has an in-house decoder.
fn is_supported_mp4_video_codec(codec: &str) -> bool {
    matches!(
        codec,
        "avc1"
            | "avc3"
            | "hvc1"
            | "hev1"
            | "v210"
            | "V210"
            | "b64a"
            | "P016"
            | "p016"
            | "Y216"
            | "y216"
            | "Y416"
            | "y416"
            | "apcn"
            | "apch"
            | "apcs"
            | "apco"
            | "ap4h"
            | "ap4x"
            | "m2v1"
            | "mp2v"
            | "jpeg"
            | "mjpa"
            | "mjpg"
            | "vp08"
            | "png "
    )
}

/// True when every sample of the MP4 video track decodes independently of all
/// other samples (intra-only), allowing arbitrary chunk parallelism.
fn is_intra_only_mp4_codec(codec: &str) -> bool {
    matches!(
        codec,
        "v210"
            | "V210"
            | "b64a"
            | "P016"
            | "p016"
            | "Y216"
            | "y216"
            | "Y416"
            | "y416"
            | "apcn"
            | "apch"
            | "apcs"
            | "apco"
            | "ap4h"
            | "ap4x"
            | "jpeg"
            | "mjpa"
            | "mjpg"
            | "vp08"
            | "png "
    )
}

/// One source, measured before the scan reserves its memory: the video
/// track or packet set the scan decodes, and the clock of the source.
enum Probed {
    Mp4 {
        tracks: Vec<Mp4Track>,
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

    /// Total frames planned for this scan.
    fn planned_frames(&self, max_frames: u64) -> u64 {
        let total = match self {
            Self::Mp4 { tracks, .. } => tracks
                .iter()
                .find(|t| t.is_video())
                .map_or(0, |v| v.sizes.len()),
            Self::Matroska { packets, .. } => packets.packets.len(),
            Self::Legacy { clip, .. } => clip.frames.len(),
        };
        picture_limit(total, max_frames) as u64
    }

    /// Whether the source can hold up to `REORDER_WINDOW` pictures for display
    /// reordering.
    fn needs_reorder(&self) -> bool {
        match self {
            Self::Mp4 { tracks, .. } => tracks
                .iter()
                .find(|t| t.is_video())
                .is_some_and(|v| {
                    matches!(v.codec.as_str(), "avc1" | "avc3" | "hvc1" | "hev1")
                        && v.composition_offsets.iter().any(|&o| o != 0)
                }),
            Self::Matroska { .. } => true,
            Self::Legacy { .. } => false,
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
                let plane = (timing.width as u64)
                    .saturating_mul(timing.height as u64)
                    .max(1);
                (clip.frames.len() as u64)
                    .saturating_mul(plane)
                    .saturating_mul(3)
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
    let mp4_alias = path.extension().is_some_and(|ext| {
        ["mov", "m4v", "3gp", "3g2"]
            .iter()
            .any(|alias| ext.eq_ignore_ascii_case(alias))
    });
    let kind = crate::media_pipeline::source::detect(path)?;
    if matches!(kind, crate::media_pipeline::source::SourceKind::Mp4)
        || (mp4_alias && mp4::read_tracks(path).is_ok())
    {
        let tracks = mp4::read_tracks(path)?;
        let video = tracks
            .iter()
            .find(|track| track.is_video())
            .ok_or("The MP4 source has no video track")?;
        if video.width == 0 || video.height == 0 {
            return Err("The MP4 video track carries no picture geometry".to_owned());
        }
        if !is_supported_mp4_video_codec(&video.codec) {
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
        return Ok(Probed::Mp4 { tracks, timing });
    }
    match kind {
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

/// Reserves the resident memory one scan needs: working luma planes across
/// active workers, source-reader payload, and in-flight/retained per-frame
/// `FrameStat` + `PairMetric` result storage, all charged against the memory
/// budget under one lease. In YOLO mode the budget policy lifts the software
/// ceiling (`UNBOUNDED_CEILING`) so YOLO scans are never artificially refused.
fn reserve_scan_budget(
    plane_bytes: u64,
    workers: usize,
    needs_reorder: bool,
    resident_bytes: u64,
    in_flight_result_frames: u64,
    window_bytes: u64,
) -> R<BudgetLease> {
    let per_worker_planes = if needs_reorder {
        (REORDER_WINDOW as u64).saturating_add(4)
    } else {
        4u64
    };
    let planes = per_worker_planes
        .saturating_mul(workers.max(1) as u64)
        .saturating_add((workers.max(1) as u64).saturating_mul(2));
    let per_frame_result_bytes =
        (std::mem::size_of::<FrameStat>() + std::mem::size_of::<PairMetric>()) as u64;
    let retained_result_bytes = in_flight_result_frames.saturating_mul(per_frame_result_bytes);
    let total = plane_bytes
        .saturating_mul(planes)
        .saturating_add(resident_bytes)
        .saturating_add(retained_result_bytes)
        .saturating_add(window_bytes);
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

/// Reserves resident memory for `cut` operations (stream-copy I/O buffers,
/// streaming decode/encode working frames, audio buffers, or legacy fallback
/// clips) under a pinned ledger lease that releases automatically on drop.
/// In YOLO mode the budget lifts the software ceiling so YOLO stays uncapped.
fn reserve_cut_budget(total: u64) -> R<BudgetLease> {
    if total == 0 {
        return Ok(BudgetLease(String::new()));
    }
    let id = LEASE_SEQ.fetch_add(1, Ordering::Relaxed);
    let name = format!("scene_cut_cut:{id}");
    let fresh = crate::memory_budget::measure();
    {
        let mut ledger = crate::memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        ledger.refresh_host_capacity(fresh);
        ledger.load(&name, total, 0).map(|_| ()).map_err(|failure| {
            format!(
                "The scene_cut cut needs {total} bytes of resident memory and the memory budget allows {}",
                failure.ceiling
            )
        })?;
        ledger.pin(&name);
    }
    Ok(BudgetLease(name))
}

/// Active per-allocation audio budget limit: `None` in YOLO mode (uncapped),
/// or the current remaining system headroom in Standard/Performance modes.
fn active_audio_budget_limit() -> Option<u64> {
    if crate::memory_budget::shared_config().mode.is_yolo() {
        return None;
    }
    let fresh = crate::memory_budget::measure();
    let mut ledger = crate::memory_budget::shared_ledger()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    ledger.refresh_host_capacity(fresh);
    Some(ledger.headroom_system().max(1))
}

/// Automatic scans use all logical cores. Explicit counts are independent
/// of topology. The scan only starts workers for existing jobs.
fn worker_count(asked: u64) -> usize {
    if asked == 0 {
        crate::memory_budget::host_cpu_cores()
    } else {
        usize::try_from(asked).unwrap_or(usize::MAX)
    }
}

fn check_cancel(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire)) {
        Err("Encoding cancelled".into())
    } else {
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// NAL inspection for safe GOP-parallel splitting
// ---------------------------------------------------------------------------

/// Inspects an H.264 sample (AVCC length-prefixed or Annex-B) and returns
/// `(has_idr_vcl, has_sps_and_pps)`.
fn inspect_h264_sample(sample: &[u8], nal_length_size: usize) -> (bool, bool) {
    let mut has_idr = false;
    let mut has_sps = false;
    let mut has_pps = false;
    let mut valid_len = (1..=4).contains(&nal_length_size) && !sample.is_empty();
    let mut pos = 0usize;
    let mut found_any = false;
    while valid_len && pos < sample.len() {
        if pos + nal_length_size > sample.len() {
            valid_len = false;
            break;
        }
        let mut nlen = 0usize;
        for k in 0..nal_length_size {
            nlen = (nlen << 8) | usize::from(sample[pos + k]);
        }
        if nlen == 0 || pos + nal_length_size + nlen > sample.len() {
            valid_len = false;
            break;
        }
        let nt = sample[pos + nal_length_size] & 0x1F;
        found_any = true;
        match nt {
            5 => has_idr = true,
            7 => has_sps = true,
            8 => has_pps = true,
            _ => {}
        }
        pos += nal_length_size + nlen;
    }
    if valid_len && found_any {
        return (has_idr, has_sps && has_pps);
    }
    // Fall back to Annex-B start codes.
    has_idr = false;
    has_sps = false;
    has_pps = false;
    let mut i = 0usize;
    while i + 3 < sample.len() {
        let start = if sample[i] == 0 && sample[i + 1] == 0 && sample[i + 2] == 1 {
            Some(i + 3)
        } else if i + 4 < sample.len()
            && sample[i] == 0
            && sample[i + 1] == 0
            && sample[i + 2] == 0
            && sample[i + 3] == 1
        {
            Some(i + 4)
        } else {
            None
        };
        if let Some(off) = start {
            if off < sample.len() {
                let nt = sample[off] & 0x1F;
                match nt {
                    5 => has_idr = true,
                    7 => has_sps = true,
                    8 => has_pps = true,
                    _ => {}
                }
            }
            i = off;
        } else {
            i += 1;
        }
    }
    (has_idr, has_sps && has_pps)
}

/// True when an HVCC sample carries a closed-GOP IDR NAL unit (`IDR_W_RADL`
/// type 19 or `IDR_N_LP` type 20). CRA (21) is excluded because open-GOP RASL
/// leading pictures can depend on the preceding GOP.
fn inspect_hevc_sample_idr(sample: &[u8], nal_length_size: usize) -> bool {
    let ls = nal_length_size.clamp(1, 4);
    let mut pos = 0usize;
    while pos + ls <= sample.len() {
        let mut nlen = 0usize;
        for k in 0..ls {
            nlen = (nlen << 8) | usize::from(sample[pos + k]);
        }
        if nlen == 0 || pos + ls + nlen > sample.len() {
            return false;
        }
        let nal_type = (sample[pos + ls] >> 1) & 0x3F;
        if nal_type == 19 || nal_type == 20 {
            return true;
        }
        pos += ls + nlen;
    }
    false
}

/// Computes safe independent decode ranges `[start..end)` for an MP4 video track
/// so multiple CPU cores can decode independent GOPs or intra chunks in
/// parallel while guaranteeing bit-exact identical display ordering.
fn plan_mp4_units(path: &Path, video: &Mp4Track, limit: usize) -> R<Vec<std::ops::Range<usize>>> {
    if limit == 0 {
        return Ok(Vec::new());
    }
    if is_intra_only_mp4_codec(&video.codec) {
        let mut units = Vec::new();
        let mut start = 0usize;
        while start < limit {
            let end = (start + INTRA_CHUNK_FRAMES).min(limit);
            units.push(start..end);
            start = end;
        }
        return Ok(units);
    }
    if !matches!(video.codec.as_str(), "avc1" | "avc3" | "hvc1" | "hev1") {
        return Ok(vec![0..limit]);
    }
    if video.sync_samples.len() < 2 {
        return Ok(vec![0..limit]);
    }

    // Precompute display timestamps to guarantee strict monotonic separation
    // across every GOP boundary (`prefix_max[s - 1] < suffix_min[s]`).
    let mut display_ticks = Vec::with_capacity(limit);
    let mut decode_tick = 0i64;
    for i in 0..limit {
        let cto = i64::from(video.composition_offsets.get(i).copied().unwrap_or(0));
        display_ticks.push(decode_tick + cto);
        decode_tick += i64::from(
            video
                .sample_durations
                .get(i)
                .copied()
                .unwrap_or(video.sample_delta),
        );
    }
    let mut prefix_max = vec![i64::MIN; limit];
    let mut cur_max = i64::MIN;
    for i in 0..limit {
        cur_max = cur_max.max(display_ticks[i]);
        prefix_max[i] = cur_max;
    }
    let mut suffix_min = vec![i64::MAX; limit];
    let mut cur_min = i64::MAX;
    for i in (0..limit).rev() {
        cur_min = cur_min.min(display_ticks[i]);
        suffix_min[i] = cur_min;
    }

    let is_h264 = matches!(video.codec.as_str(), "avc1" | "avc3");
    let nal_len_size = if is_h264 {
        video
            .avcc_record
            .get(4)
            .map(|b| usize::from(b & 0x03) + 1)
            .unwrap_or(4)
    } else {
        video
            .avcc_record
            .get(21)
            .map(|b| usize::from(b & 0x03) + 1)
            .unwrap_or(4)
    };
    let has_config = !video.avcc_record.is_empty();

    let mut file = fs::File::open(path).map_err(|error| error.to_string())?;
    let mut splits = vec![0usize];
    let mut syncs: Vec<usize> = video
        .sync_samples
        .iter()
        .filter_map(|&s| s.checked_sub(1).map(|v| v as usize))
        .filter(|&idx| idx > 0 && idx < limit)
        .collect();
    syncs.sort_unstable();
    syncs.dedup();

    for idx in syncs {
        if prefix_max[idx - 1] >= suffix_min[idx] {
            continue;
        }
        let sample = mp4::read_sample(&mut file, video, idx)?;
        let safe = if is_h264 {
            let (idr, params) = inspect_h264_sample(&sample, nal_len_size);
            idr && (has_config || params)
        } else {
            has_config && inspect_hevc_sample_idr(&sample, nal_len_size)
        };
        if safe {
            splits.push(idx);
        }
    }

    let mut units = Vec::with_capacity(splits.len());
    for i in 0..splits.len() {
        let start = splits[i];
        let end = splits.get(i + 1).copied().unwrap_or(limit);
        if start < end {
            units.push(start..end);
        }
    }
    Ok(units)
}

/// Computes safe independent GOP ranges for a Matroska H.264/HEVC video track.
fn plan_matroska_units(
    packets: &crate::legacy_footage::MatroskaVideoPackets,
    limit: usize,
) -> Vec<std::ops::Range<usize>> {
    if limit == 0 {
        return Vec::new();
    }
    if packets.codec == "V_VP8" {
        let monotonic = packets.display_to_decode.iter().copied().eq(0..packets.packets.len());
        if monotonic && limit >= 2 {
            let mut units = Vec::new();
            let mut start = 0usize;
            while start < limit {
                let end = (start + INTRA_CHUNK_FRAMES).min(limit);
                units.push(start..end);
                start = end;
            }
            return units;
        }
        return vec![0..limit];
    }
    let is_h264 = packets.codec == "V_MPEG4/ISO/AVC";
    let is_hevc = packets.codec == "V_MPEGH/ISO/HEVC";
    if (!is_h264 && !is_hevc) || packets.config.is_empty() || limit < 2 {
        return vec![0..limit];
    }

    // Build display ordinals to enforce monotonic separation across GOP splits.
    let mut display_of = vec![0usize; packets.packets.len()];
    for (ordinal, &decode_index) in packets.display_to_decode.iter().enumerate() {
        if decode_index < display_of.len() {
            display_of[decode_index] = ordinal;
        }
    }
    let mut prefix_max = vec![0usize; limit];
    let mut cur_max = 0usize;
    for i in 0..limit {
        cur_max = cur_max.max(display_of[i]);
        prefix_max[i] = cur_max;
    }
    let mut suffix_min = vec![usize::MAX; limit];
    let mut cur_min = usize::MAX;
    for i in (0..limit).rev() {
        cur_min = cur_min.min(display_of[i]);
        suffix_min[i] = cur_min;
    }

    let nal_len_size = if is_h264 {
        packets
            .config
            .get(4)
            .map(|b| usize::from(b & 0x03) + 1)
            .unwrap_or(4)
    } else {
        packets
            .config
            .get(21)
            .map(|b| usize::from(b & 0x03) + 1)
            .unwrap_or(4)
    };

    let mut splits = vec![0usize];
    for idx in 1..limit {
        if prefix_max[idx - 1] >= suffix_min[idx] {
            continue;
        }
        let pkt = &packets.packets[idx];
        let safe = if is_h264 {
            inspect_h264_sample(pkt, nal_len_size).0
        } else {
            inspect_hevc_sample_idr(pkt, nal_len_size)
        };
        if safe {
            splits.push(idx);
        }
    }
    let mut units = Vec::with_capacity(splits.len());
    for i in 0..splits.len() {
        let start = splits[i];
        let end = splits.get(i + 1).copied().unwrap_or(limit);
        if start < end {
            units.push(start..end);
        }
    }
    units
}

/// Completed measurement batch for one independent GOP or intra frame chunk.
struct UnitResult {
    stats: Vec<FrameStat>,
    intra_metrics: Vec<PairMetric>,
    first_luma: Arc<[u8]>,
    first_hist: Arc<[u64]>,
    last_luma: Arc<[u8]>,
    last_hist: Arc<[u64]>,
    width: usize,
    height: usize,
}

/// Reduces a sequence of decoded pictures inside one unit into its `UnitResult`,
/// computing intra-unit `PairMetric`s immediately and keeping only the first
/// and last luma planes for boundary-pair measurement.
fn measure_unit_pictures<F>(
    settings: &Settings,
    decode_into: F,
) -> R<Option<UnitResult>>
where
    F: FnOnce(&mut dyn FnMut(DecodedPicture) -> R<()>) -> R<()>,
{
    let block_size = usize::try_from(settings.block_size).unwrap_or(usize::MAX);
    let block_delta = settings.block_delta;
    let mut stats: Vec<FrameStat> = Vec::new();
    let mut intra_metrics: Vec<PairMetric> = Vec::new();
    let mut first_pic: Option<(Arc<[u8]>, Arc<[u64]>, usize, usize)> = None;
    let mut prev: Option<DecodedPicture> = None;

    {
        let mut emit = |pic: DecodedPicture| -> R<()> {
            check_cancel(settings.cancel)?;
            stats.push(pic.stat);
            if first_pic.is_none() {
                first_pic = Some((
                    Arc::clone(&pic.luma),
                    Arc::clone(&pic.histogram),
                    pic.width,
                    pic.height,
                ));
            }
            if let Some(ref p) = prev {
                intra_metrics.push(pair_metric(
                    &p.luma,
                    &pic.luma,
                    &p.histogram,
                    &pic.histogram,
                    pic.width,
                    pic.height,
                    block_size,
                    block_delta,
                ));
            }
            prev = Some(pic);
            Ok(())
        };
        decode_into(&mut emit)?;
    }

    let Some((first_luma, first_hist, width, height)) = first_pic else {
        return Ok(None);
    };
    let last = prev.expect("non-empty unit has a last picture");
    Ok(Some(UnitResult {
        stats,
        intra_metrics,
        first_luma,
        first_hist,
        last_luma: last.luma,
        last_hist: last.histogram,
        width,
        height,
    }))
}

/// Decodes one single intra-only MP4 video sample directly to an 8-bit luma
/// plane.
fn decode_intra_mp4_sample_luma(
    codec: &str,
    sample: &[u8],
    video: &Mp4Track,
    path: &Path,
) -> R<(Vec<u8>, usize, usize)> {
    let width = video.width as usize;
    let height = video.height as usize;
    let color_meta = video
        .color_nclx
        .map(|(p, t, m, f)| disc_library::time_remap::ColorMetadata {
            primaries: p,
            transfer_characteristics: t,
            matrix_coefficients: m,
            full_range: f,
        })
        .unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
    match codec {
        "v210" | "V210" => {
            let yuv = crate::footage::unpack_v210(sample, width, height, color_meta)?;
            let luma: Vec<u8> = yuv.y().iter().map(|&v| ((v >> 2).min(255)) as u8).collect();
            Ok((luma, width, height))
        }
        "P016" | "p016" | "Y216" | "y216" | "Y416" | "y416" => {
            let chroma = crate::footage::yuv16_chroma_for_fourcc(codec.as_bytes())
                .ok_or_else(|| format!("Unsupported 16-bit YUV fourcc {codec}"))?;
            let yuv = crate::footage::unpack_yuv16(sample, width, height, chroma, color_meta)?;
            let luma: Vec<u8> = yuv.y().iter().map(|&v| (v >> 8) as u8).collect();
            Ok((luma, width, height))
        }
        "b64a" => {
            let pic = crate::footage::unpack_b64a(sample, width, height)?;
            let rgb = pic.to_rgb24();
            let luma = luma_plane(&rgb, width, height)?;
            Ok((luma, width, height))
        }
        "apcn" | "apch" | "apcs" | "apco" | "ap4h" | "ap4x" => {
            let decoded = crate::media_pipeline::prores::decode_prores_frame(sample)?;
            let luma: Vec<u8> = decoded
                .y10
                .iter()
                .map(|&v| ((v >> 2).min(255)) as u8)
                .collect();
            Ok((luma, decoded.width, decoded.height))
        }
        "vp08" => {
            let (fw, fh, y, _u, _v) = crate::media_pipeline::vp8::decode_vp8_keyframe(sample)?;
            Ok((y, fw, fh))
        }
        "jpeg" | "mjpa" | "mjpg" | "png " => {
            crate::color_scopes::decode_still_luma8(path, sample)
        }
        other => Err(format!(
            "The MP4 video codec {other} is not decodable by the scene-cut scan"
        )),
    }
}

/// Decodes one sample range `[range.start..range.end)` of an MP4 video track
/// and hands every decoded picture in display order to `emit`.
fn decode_mp4_range(
    path: &Path,
    video: &Mp4Track,
    timing: &SourceTiming,
    range: std::ops::Range<usize>,
    bins: usize,
    max_frames_cap: Option<u64>,
    emit: &mut dyn FnMut(DecodedPicture) -> R<()>,
) -> R<()> {
    let mut file = fs::File::open(path).map_err(|error| error.to_string())?;
    match video.codec.as_str() {
        "avc1" | "avc3" => {
            let mut decoder = if video.avcc_record.is_empty() {
                let first = mp4::read_sample(&mut file, video, range.start)?;
                crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(&first)?
            } else {
                crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?
            };
            let has_cto = video.composition_offsets.iter().any(|&o| o != 0);
            let mut window = ReorderWindow::new();
            let mut decode_tick = 0i64;
            for index in range {
                let sample = mp4::read_sample(&mut file, video, index)?;
                let (y, width, height) = decoder.decode_avcc_sample_luma(&sample)?;
                check_dimensions(width, height, timing)?;
                let picture = picture_of_luma(y, width, height, bins);
                if !has_cto {
                    emit(picture)?;
                } else {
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
                    for ready in window.push(display_tick, index as u64, picture) {
                        emit(ready)?;
                    }
                }
            }
            if has_cto {
                for ready in window.drain() {
                    emit(ready)?;
                }
            }
            Ok(())
        }
        "hvc1" | "hev1" => {
            let mut decoder =
                crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(&video.avcc_record)?;
            let mut emitted = 0u64;
            for index in range {
                if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                    break;
                }
                let sample = mp4::read_sample(&mut file, video, index)?;
                for frame in decoder.push_sample(&sample)? {
                    if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                        break;
                    }
                    check_dimensions(frame.width, frame.height, timing)?;
                    emit(picture_of_luma(frame.y, frame.width, frame.height, bins))?;
                    emitted += 1;
                }
            }
            for frame in decoder.flush() {
                if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                    break;
                }
                check_dimensions(frame.width, frame.height, timing)?;
                emit(picture_of_luma(frame.y, frame.width, frame.height, bins))?;
                emitted += 1;
            }
            Ok(())
        }
        "m2v1" | "mp2v" => {
            let mut decoder = crate::media_pipeline::mpeg2::Mpeg2Reader::new();
            let mut emitted = 0u64;
            for index in range {
                if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                    break;
                }
                let sample = mp4::read_sample(&mut file, video, index)?;
                decoder.push(&sample);
                for picture in decoder.next_pictures()? {
                    if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                        break;
                    }
                    check_dimensions(picture.width, picture.height, timing)?;
                    emit(picture_of_luma(
                        picture.y,
                        picture.width,
                        picture.height,
                        bins,
                    ))?;
                    emitted += 1;
                }
            }
            decoder.finish();
            for picture in decoder.next_pictures()? {
                if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                    break;
                }
                check_dimensions(picture.width, picture.height, timing)?;
                emit(picture_of_luma(
                    picture.y,
                    picture.width,
                    picture.height,
                    bins,
                ))?;
                emitted += 1;
            }
            Ok(())
        }
        codec if is_intra_only_mp4_codec(codec) => {
            for index in range {
                let sample = mp4::read_sample(&mut file, video, index)?;
                let (luma, width, height) =
                    decode_intra_mp4_sample_luma(codec, &sample, video, path)?;
                check_dimensions(width, height, timing)?;
                emit(picture_of_luma(luma, width, height, bins))?;
            }
            Ok(())
        }
        other => Err(format!(
            "The MP4 video codec {other} is not decodable by the scene-cut scan"
        )),
    }
}

/// Decodes one sample range of a Matroska source and hands every decoded
/// picture in display order to `emit`.
fn decode_matroska_range(
    packets: &crate::legacy_footage::MatroskaVideoPackets,
    timing: &SourceTiming,
    range: std::ops::Range<usize>,
    bins: usize,
    max_frames_cap: Option<u64>,
    emit: &mut dyn FnMut(DecodedPicture) -> R<()>,
) -> R<()> {
    match packets.codec.as_str() {
        "V_MPEGH/ISO/HEVC" => {
            let mut decoder =
                crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(&packets.config)?;
            let mut emitted = 0u64;
            for index in range {
                if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                    break;
                }
                for frame in decoder.push_sample(&packets.packets[index])? {
                    if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                        break;
                    }
                    check_dimensions(frame.width, frame.height, timing)?;
                    emit(picture_of_luma(frame.y, frame.width, frame.height, bins))?;
                    emitted += 1;
                }
            }
            for frame in decoder.flush() {
                if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                    break;
                }
                check_dimensions(frame.width, frame.height, timing)?;
                emit(picture_of_luma(frame.y, frame.width, frame.height, bins))?;
                emitted += 1;
            }
            Ok(())
        }
        "V_MPEG4/ISO/AVC" => {
            let mut display_of = vec![0usize; packets.packets.len()];
            for (ordinal, decode_index) in packets.display_to_decode.iter().enumerate() {
                display_of[*decode_index] = ordinal;
            }
            let mut decoder = if packets.config.is_empty() {
                crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(
                    &packets.packets[range.start],
                )?
            } else {
                crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&packets.config)?
            };
            let mut window = ReorderWindow::new();
            for index in range {
                let (y, width, height) = decoder.decode_avcc_sample_luma(&packets.packets[index])?;
                check_dimensions(width, height, timing)?;
                let picture = picture_of_luma(y, width, height, bins);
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
        "V_VP8" => {
            let mut display_of = vec![0usize; packets.packets.len()];
            for (ordinal, decode_index) in packets.display_to_decode.iter().enumerate() {
                display_of[*decode_index] = ordinal;
            }
            let mut window = ReorderWindow::new();
            let mut emitted = 0u64;
            for index in range {
                if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                    break;
                }
                let (width, height, y, _u, _v) =
                    crate::media_pipeline::vp8::decode_vp8_keyframe(&packets.packets[index])?;
                check_dimensions(width, height, timing)?;
                let picture = picture_of_luma(y, width, height, bins);
                let key = i64::try_from(display_of[index]).unwrap_or(i64::MAX);
                for ready in window.push(key, index as u64, picture) {
                    if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                        break;
                    }
                    emit(ready)?;
                    emitted += 1;
                }
            }
            for ready in window.drain() {
                if max_frames_cap.is_some_and(|cap| emitted >= cap) {
                    break;
                }
                emit(ready)?;
                emitted += 1;
            }
            Ok(())
        }
        other => Err(format!(
            "The Matroska video codec {other} is not decodable by the scene-cut scan"
        )),
    }
}

/// Decodes one frame range of a legacy clip and hands every picture to `emit`.
fn decode_legacy_range(
    clip: &crate::footage::Clip,
    timing: &SourceTiming,
    range: std::ops::Range<usize>,
    bins: usize,
    emit: &mut dyn FnMut(DecodedPicture) -> R<()>,
) -> R<()> {
    for index in range {
        let luma = luma_plane(&clip.frames[index], timing.width, timing.height)?;
        emit(picture_of_luma(luma, timing.width, timing.height, bins))?;
    }
    Ok(())
}

/// Runs a bounded parallel unit scan across `workers` CPU cores, streaming each
/// unit's `FrameStat` and `PairMetric` measurements into `detector` in strict
/// deterministic unit order and dropping each unit's planes immediately upon
/// commit so resident memory stays O(workers).
fn run_parallel_units<F>(
    unit_count: usize,
    workers: usize,
    settings: &Settings,
    detector: &mut StreamingDetector,
    decode_unit: F,
) -> R<()>
where
    F: Fn(usize) -> R<Option<UnitResult>> + Sync,
{
    let active_workers = workers.min(unit_count).max(1);
    let max_in_flight = active_workers.saturating_mul(2).max(2);
    let block_size = usize::try_from(settings.block_size).unwrap_or(usize::MAX);
    let block_delta = settings.block_delta;

    struct SharedState {
        next_dispatch: usize,
        next_commit: usize,
        completed: BTreeMap<usize, Option<UnitResult>>,
        error: Option<String>,
        finished: bool,
    }

    let state = Arc::new((
        Mutex::new(SharedState {
            next_dispatch: 0,
            next_commit: 0,
            completed: BTreeMap::new(),
            error: None,
            finished: false,
        }),
        Condvar::new(),
    ));

    let decode_ref = &decode_unit;

    std::thread::scope(|scope| -> R<()> {
        for _ in 0..active_workers {
            let state = Arc::clone(&state);
            scope.spawn(move || loop {
                let unit_index = {
                    let (lock, cv) = &*state;
                    let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                    loop {
                        if guard.error.is_some() || guard.finished {
                            return;
                        }
                        if guard.next_dispatch >= unit_count {
                            return;
                        }
                        if guard.next_dispatch < guard.next_commit + max_in_flight {
                            let idx = guard.next_dispatch;
                            guard.next_dispatch += 1;
                            break idx;
                        }
                        guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                    }
                };

                match decode_ref(unit_index) {
                    Ok(unit) => {
                        let (lock, cv) = &*state;
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        guard.completed.insert(unit_index, unit);
                        cv.notify_all();
                    }
                    Err(err) => {
                        let (lock, cv) = &*state;
                        let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                        if guard.error.is_none() {
                            guard.error = Some(err);
                        }
                        cv.notify_all();
                        return;
                    }
                }
            });
        }

        // Main thread commits completed units in exact sequential order,
        // measuring boundary pairs and streaming directly into `detector`.
        let mut prev_tail: Option<(Arc<[u8]>, Arc<[u64]>, FrameStat)> = None;
        let max_frames_cap = (settings.max_frames != 0).then_some(settings.max_frames);

        loop {
            let maybe_unit = {
                let (lock, cv) = &*state;
                let mut guard = lock.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(err) = guard.error.clone() {
                        guard.finished = true;
                        cv.notify_all();
                        return Err(err);
                    }
                    if guard.next_commit >= unit_count {
                        guard.finished = true;
                        cv.notify_all();
                        return Ok(());
                    }
                    let want = guard.next_commit;
                    if let Some(unit) = guard.completed.remove(&want) {
                        guard.next_commit += 1;
                        cv.notify_all();
                        break unit;
                    }
                    guard = cv.wait(guard).unwrap_or_else(|e| e.into_inner());
                }
            };

            let Some(unit) = maybe_unit else {
                continue;
            };
            if unit.stats.is_empty() {
                continue;
            }
            if max_frames_cap.is_some_and(|cap| detector.frames >= cap) {
                continue;
            }

            let remaining = max_frames_cap
                .map(|cap| usize::try_from(cap - detector.frames).unwrap_or(usize::MAX))
                .unwrap_or(unit.stats.len());
            let take_count = unit.stats.len().min(remaining);
            if take_count == 0 {
                continue;
            }

            // Boundary pair between previous unit's last picture and this unit's first picture.
            if let Some((prev_luma, prev_hist, prev_stat)) = prev_tail.take() {
                let boundary = pair_metric(
                    &prev_luma,
                    &unit.first_luma,
                    &prev_hist,
                    &unit.first_hist,
                    unit.width,
                    unit.height,
                    block_size,
                    block_delta,
                );
                detector.push_frame(unit.stats[0]);
                detector.push_pair(boundary, prev_stat, unit.stats[0]);
            } else {
                detector.push_frame(unit.stats[0]);
            }

            for i in 1..take_count {
                let prev_stat = unit.stats[i - 1];
                let curr_stat = unit.stats[i];
                detector.push_frame(curr_stat);
                detector.push_pair(unit.intra_metrics[i - 1], prev_stat, curr_stat);
            }

            if take_count == unit.stats.len() {
                let last_stat = *unit.stats.last().expect("non-empty unit");
                prev_tail = Some((unit.last_luma, unit.last_hist, last_stat));
            }
        }
    })
}

/// Runs a single-unit streaming scan with a bounded pool of pair-measurement
/// workers, committing completed pairs into `detector` in exact order so
/// full-movie `Vec<FrameStat>` and `Vec<PairMetric>` are never retained.
fn run_single_unit_streaming<F>(
    workers: usize,
    settings: &Settings,
    detector: &mut StreamingDetector,
    decode_all: F,
) -> R<()>
where
    F: FnOnce(&mut dyn FnMut(DecodedPicture) -> R<()>) -> R<()>,
{
    let capacity = workers.saturating_mul(2).max(2);
    let (task_tx, task_rx) = mpsc::sync_channel::<PairTask>(capacity);
    let (done_tx, done_rx) = mpsc::sync_channel::<(u64, PairMetric, FrameStat, FrameStat)>(capacity);
    let block_size = usize::try_from(settings.block_size).unwrap_or(usize::MAX);
    let block_delta = settings.block_delta;

    let outcome: R<(u64, Option<FrameStat>)> = std::thread::scope(|scope| {
        let receiver = Arc::new(Mutex::new(task_rx));
        for _ in 0..workers {
            let receiver = Arc::clone(&receiver);
            let done_tx = done_tx.clone();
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
                if done_tx
                    .send((task.index, metric, task.prev_stat, task.curr_stat))
                    .is_err()
                {
                    break;
                }
            });
        }
        drop(done_tx);

        // Collector thread drains pair metrics in strict sequential order into
        // `detector`, keeping memory bounded to O(workers).
        let det = &mut *detector;
        let collector = scope.spawn(move || -> R<()> {
            let mut pending: BTreeMap<u64, (PairMetric, FrameStat, FrameStat)> = BTreeMap::new();
            let mut next_pair = 0u64;
            while let Ok((idx, metric, prev_stat, curr_stat)) = done_rx.recv() {
                pending.insert(idx, (metric, prev_stat, curr_stat));
                while let Some((m, ps, cs)) = pending.remove(&next_pair) {
                    if next_pair == 0 {
                        det.push_frame(ps);
                    }
                    det.push_frame(cs);
                    det.push_pair(m, ps, cs);
                    next_pair += 1;
                }
            }
            if !pending.is_empty() {
                return Err("The scan lost a pair measurement".to_owned());
            }
            Ok(())
        });

        let mut previous: Option<DecodedPicture> = None;
        let mut first_only: Option<FrameStat> = None;
        let mut frames_seen = 0u64;
        let decode_outcome = {
            let mut emit = |picture: DecodedPicture| -> R<()> {
                check_cancel(settings.cancel)?;
                let index = frames_seen;
                frames_seen += 1;
                if index == 0 {
                    first_only = Some(picture.stat);
                }
                if let Some(first) = previous.as_ref() {
                    let task = PairTask {
                        index: index - 1,
                        first: Arc::clone(&first.luma),
                        second: Arc::clone(&picture.luma),
                        first_histogram: Arc::clone(&first.histogram),
                        second_histogram: Arc::clone(&picture.histogram),
                        width: picture.width,
                        height: picture.height,
                        prev_stat: first.stat,
                        curr_stat: picture.stat,
                    };
                    task_tx
                        .send(task)
                        .map_err(|_| "The pair workers stopped before the scan finished".to_owned())?;
                }
                previous = Some(picture);
                Ok(())
            };
            decode_all(&mut emit)
        };
        drop(task_tx);
        let collect_outcome = collector
            .join()
            .unwrap_or_else(|_| Err("The scan collector thread panicked".to_owned()));
        decode_outcome?;
        collect_outcome?;
        Ok((frames_seen, first_only))
    });

    let (frames_seen, first_only) = outcome?;
    if frames_seen == 1 {
        if let Some(stat) = first_only {
            detector.push_frame(stat);
        }
    }
    Ok(())
}

/// Decodes one probed source in display order across all usable CPU cores,
/// streaming every picture and neighbouring pair directly into the detector.
fn run_scan(probed: Probed, settings: &Settings) -> R<Scan> {
    let timing = probed.timing();
    check_cancel(settings.cancel)?;
    let plane_bytes = (timing.width as u64)
        .saturating_mul(timing.height as u64)
        .max(1);
    let bins = settings.histogram_bins as usize;
    let planned_frames = probed.planned_frames(settings.max_frames);
    let needs_reorder = probed.needs_reorder();

    // Plan parallel units before reserving memory so the reservation accurately
    // accounts for in-flight per-frame `FrameStat` + `PairMetric` batches.
    enum Plan {
        Mp4(Vec<std::ops::Range<usize>>),
        Matroska(Vec<std::ops::Range<usize>>),
        Legacy(Vec<std::ops::Range<usize>>),
    }

    let plan = match &probed {
        Probed::Mp4 { tracks, .. } => {
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or("The MP4 source has no video track")?;
            let limit = picture_limit(video.sizes.len(), settings.max_frames);
            Plan::Mp4(plan_mp4_units(&settings.source, video, limit)?)
        }
        Probed::Matroska { packets, .. } => {
            let limit = picture_limit(packets.packets.len(), settings.max_frames);
            Plan::Matroska(plan_matroska_units(packets, limit))
        }
        Probed::Legacy { clip, .. } => {
            let limit = picture_limit(clip.frames.len(), settings.max_frames);
            let mut units = Vec::new();
            let mut start = 0usize;
            while start < limit {
                let end = (start + INTRA_CHUNK_FRAMES).min(limit);
                units.push(start..end);
                start = end;
            }
            Plan::Legacy(units)
        }
    };

    let (unit_count, max_unit_frames) = match &plan {
        Plan::Mp4(u) | Plan::Matroska(u) | Plan::Legacy(u) => (
            u.len(),
            u.iter().map(|r| r.len() as u64).max().unwrap_or(0),
        ),
    };
    let jobs = if unit_count > 1 { unit_count } else {
        usize::try_from(planned_frames.saturating_sub(1)).unwrap_or(usize::MAX).max(1)
    };
    let workers = worker_count(settings.workers).min(jobs);
    let in_flight_result_frames = if unit_count > 1 && workers > 1 {
        let max_units_live = (workers.min(unit_count) as u64).saturating_mul(2);
        max_units_live
            .saturating_mul(max_unit_frames)
            .min(planned_frames)
    } else {
        (workers as u64).saturating_mul(2).min(planned_frames)
    };

    let window_entries = settings
        .adaptive_window
        .max(MIN_ADAPTIVE_HISTORY as u64)
        .min(planned_frames);
    let window_bytes = window_entries
        .saturating_mul(3)
        .saturating_mul(std::mem::size_of::<u64>() as u64);

    let _lease = reserve_scan_budget(
        plane_bytes,
        workers,
        needs_reorder,
        probed.resident_bytes(),
        in_flight_result_frames,
        window_bytes,
    )?;

    let mut detector = StreamingDetector::new(timing, settings, planned_frames);
    let max_cap = (settings.max_frames != 0).then_some(settings.max_frames);

    match (&probed, plan) {
        (Probed::Mp4 { tracks, .. }, Plan::Mp4(units)) => {
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or("The MP4 source has no video track")?;
            if units.len() > 1 && workers > 1 {
                run_parallel_units(units.len(), workers, settings, &mut detector, |idx| {
                    let range = units[idx].clone();
                    measure_unit_pictures(settings, |emit| {
                        decode_mp4_range(&settings.source, video, &timing, range, bins, None, emit)
                    })
                })?;
            } else if let (Some(first), Some(last)) = (units.first(), units.last()) {
                let full_range = first.start..last.end;
                run_single_unit_streaming(workers, settings, &mut detector, |emit| {
                    decode_mp4_range(
                        &settings.source,
                        video,
                        &timing,
                        full_range,
                        bins,
                        max_cap,
                        emit,
                    )
                })?;
            }
        }
        (Probed::Matroska { packets, .. }, Plan::Matroska(units)) => {
            if units.len() > 1 && workers > 1 {
                run_parallel_units(units.len(), workers, settings, &mut detector, |idx| {
                    let range = units[idx].clone();
                    measure_unit_pictures(settings, |emit| {
                        decode_matroska_range(packets, &timing, range, bins, None, emit)
                    })
                })?;
            } else if let (Some(first), Some(last)) = (units.first(), units.last()) {
                let full_range = first.start..last.end;
                run_single_unit_streaming(workers, settings, &mut detector, |emit| {
                    decode_matroska_range(packets, &timing, full_range, bins, max_cap, emit)
                })?;
            }
        }
        (Probed::Legacy { clip, .. }, Plan::Legacy(units)) => {
            if units.len() > 1 && workers > 1 {
                run_parallel_units(units.len(), workers, settings, &mut detector, |idx| {
                    let range = units[idx].clone();
                    measure_unit_pictures(settings, |emit| {
                        decode_legacy_range(clip, &timing, range, bins, emit)
                    })
                })?;
            } else if let (Some(first), Some(last)) = (units.first(), units.last()) {
                let full_range = first.start..last.end;
                run_single_unit_streaming(workers, settings, &mut detector, |emit| {
                    decode_legacy_range(clip, &timing, full_range, bins, emit)
                })?;
            }
        }
        _ => unreachable!("plan matches probed variant"),
    }

    if detector.frames == 0 {
        return Err("The source carries no pictures".to_owned());
    }
    Ok(detector.finish())
}

/// The clock of an MP4 video track: its timescale over its sample duration,
/// reduced. A track whose samples do not all last the same time is measured
/// over its whole duration, the way the library's own reader measures it.
fn mp4_frame_rate(track: &Mp4Track) -> R<Rational> {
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
// Streaming detection (constant memory in movie length; uses spatial
// block_change_percent alongside histogram distance and luma delta)
// ---------------------------------------------------------------------------

/// One declared cut: the first picture of the new scene, the measurements
/// that declared it, and the luma statistics of the preceding picture.
#[derive(Clone, Copy, Debug)]
struct Cut {
    frame: u64,
    histogram_distance: u64,
    luma_delta_hundredths: u64,
    block_change_percent: u64,
    stat: FrameStat,
}

/// A run of pictures: the first picture of the run, how many it holds, and
/// the luma statistics of its first picture.
#[derive(Clone, Copy, Debug)]
struct Run {
    first: u64,
    frames: u64,
    stat: FrameStat,
}

/// One chapter of the source: the first picture, the exclusive end picture,
/// and the luma statistics of its opening picture.
#[derive(Clone, Copy, Debug)]
struct Chapter {
    index: u32,
    start: u64,
    end: u64,
    stat: FrameStat,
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
    let count = window.len() as u128;
    let sum: u128 = window.iter().map(|&v| u128::from(v)).sum();
    let mean = (sum / count) as u64;
    let squares: u128 = window
        .iter()
        .map(|&value| {
            let deviation = i128::from(value) - i128::from(mean);
            (deviation * deviation).max(0) as u128
        })
        .sum();
    (mean, integer_sqrt(squares / count))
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

/// Incremental scene-cut, black-frame and freeze-frame detector.
///
/// Consumes frames and adjacent pairs strictly in display order without
/// retaining full-movie `FrameStat` or `PairMetric` vectors.
struct StreamingDetector {
    timing: SourceTiming,
    frames: u64,
    pairs: u64,

    // Cut detection parameters & rolling windows
    margin: u64,
    hard_cut_percent: u64,
    window_size: usize,
    gap: u64,
    block_change_floor: u64,
    histogram_window: VecDeque<u64>,
    delta_window: VecDeque<u64>,
    block_window: VecDeque<u64>,
    last_cut: Option<u64>,
    cuts: Vec<Cut>,
    chapters: Vec<Chapter>,
    current_chapter_start: u64,
    current_chapter_stat: FrameStat,

    // Black run state
    black_threshold_scaled: u64,
    black_spread_scaled: u64,
    black_min_frames: u64,
    black_open: Option<(u64, FrameStat)>,
    black_runs: Vec<Run>,

    // Freeze run state
    freeze_threshold_scaled: u64,
    freeze_min_frames: u64,
    freeze_open: Option<(u64, FrameStat)>,
    freeze_runs: Vec<Run>,
}

impl StreamingDetector {
    fn new(timing: SourceTiming, settings: &Settings, planned_frames: u64) -> Self {
        let window_size = usize::try_from(
            settings.adaptive_window.max(MIN_ADAPTIVE_HISTORY as u64),
        )
        .unwrap_or(usize::MAX);
        let initial_cap = window_size
            .min(usize::try_from(planned_frames).unwrap_or(usize::MAX))
            .min(4096);
        Self {
            timing,
            frames: 0,
            pairs: 0,
            margin: settings.cut_margin_percent,
            hard_cut_percent: settings.hard_cut_percent,
            window_size,
            gap: settings.cut_gap_frames,
            block_change_floor: settings.block_change_percent,
            histogram_window: VecDeque::with_capacity(initial_cap),
            delta_window: VecDeque::with_capacity(initial_cap),
            block_window: VecDeque::with_capacity(initial_cap),
            last_cut: None,
            cuts: Vec::new(),
            chapters: Vec::new(),
            current_chapter_start: 0,
            current_chapter_stat: FrameStat::default(),
            black_threshold_scaled: settings.black_threshold.saturating_mul(100),
            black_spread_scaled: settings.black_spread.saturating_mul(100),
            black_min_frames: settings.black_min_frames,
            black_open: None,
            black_runs: Vec::new(),
            freeze_threshold_scaled: settings.freeze_threshold.saturating_mul(100),
            freeze_min_frames: settings.freeze_min_frames,
            freeze_open: None,
            freeze_runs: Vec::new(),
        }
    }

    fn push_frame(&mut self, stat: FrameStat) {
        let index = self.frames;
        self.frames += 1;
        if index == 0 {
            self.current_chapter_stat = stat;
        }
        let black = stat.mean_hundredths <= self.black_threshold_scaled
            && stat.spread_hundredths <= self.black_spread_scaled;
        if black {
            if self.black_open.is_none() {
                self.black_open = Some((index, stat));
            }
        } else if let Some((first, first_stat)) = self.black_open.take() {
            let count = index - first;
            if count >= self.black_min_frames {
                self.black_runs.push(Run {
                    first,
                    frames: count,
                    stat: first_stat,
                });
            }
        }
    }

    fn push_pair(&mut self, metric: PairMetric, prev_stat: FrameStat, curr_stat: FrameStat) {
        let pair = self.pairs;
        self.pairs += 1;

        // Freeze-run accumulation.
        let frozen = metric.luma_delta_hundredths <= self.freeze_threshold_scaled;
        if frozen {
            if self.freeze_open.is_none() {
                self.freeze_open = Some((pair, prev_stat));
            }
        } else if let Some((first, first_stat)) = self.freeze_open.take() {
            let count = (pair - first) + 1;
            if count >= self.freeze_min_frames {
                self.freeze_runs.push(Run {
                    first,
                    frames: count,
                    stat: first_stat,
                });
            }
        }

        // Scene-cut decision using all three signals: histogram distance,
        // mean absolute luma change, and spatial block-change percentage.
        let speaks = self.histogram_window.len() >= MIN_ADAPTIVE_HISTORY
            && self.delta_window.len() >= MIN_ADAPTIVE_HISTORY
            && self.block_window.len() >= MIN_ADAPTIVE_HISTORY;
        // Large global changes can be unambiguous even during warm-up.
        // Histogram L1 distance spans 0..2000 and mean change 0..25500.
        let hard = self.hard_cut_percent != 0
            && metric.histogram_distance >= 20 * self.hard_cut_percent
            && metric.luma_delta_hundredths >= 255 * self.hard_cut_percent
            && metric.block_change_percent >= self.block_change_floor;
        let candidate = hard || speaks && {
            let (hist_mean, hist_spread) =
                mean_and_spread(self.histogram_window.make_contiguous());
            let (delta_mean, delta_spread) =
                mean_and_spread(self.delta_window.make_contiguous());
            let (block_mean, block_spread) =
                mean_and_spread(self.block_window.make_contiguous());
            let scale = |spread: u64| -> u64 {
                ((u128::from(spread) * u128::from(self.margin)) / 100)
                    .min(u128::from(u64::MAX)) as u64
            };
            let hist_threshold = hist_mean.saturating_add(scale(hist_spread));
            let delta_threshold = delta_mean.saturating_add(scale(delta_spread));
            let block_threshold = block_mean.saturating_add(scale(block_spread)).min(99);
            metric.histogram_distance > hist_threshold
                && metric.luma_delta_hundredths > delta_threshold
                && metric.block_change_percent >= self.block_change_floor
                && metric.block_change_percent > block_threshold
        };
        if candidate {
            let apart = self
                .last_cut
                .map_or(true, |last| pair >= last.saturating_add(self.gap));
            if apart {
                let cut_frame = pair + 1;
                self.cuts.push(Cut {
                    frame: cut_frame,
                    histogram_distance: metric.histogram_distance,
                    luma_delta_hundredths: metric.luma_delta_hundredths,
                    block_change_percent: metric.block_change_percent,
                    stat: prev_stat,
                });
                if cut_frame > self.current_chapter_start {
                    self.chapters.push(Chapter {
                        index: self.chapters.len() as u32,
                        start: self.current_chapter_start,
                        end: cut_frame,
                        stat: self.current_chapter_stat,
                    });
                    self.current_chapter_start = cut_frame;
                    self.current_chapter_stat = curr_stat;
                }
                self.last_cut = Some(pair);
            }
            return;
        }
        push_window(
            &mut self.histogram_window,
            metric.histogram_distance,
            self.window_size,
        );
        push_window(
            &mut self.delta_window,
            metric.luma_delta_hundredths,
            self.window_size,
        );
        push_window(
            &mut self.block_window,
            metric.block_change_percent,
            self.window_size,
        );
    }

    fn finish(mut self) -> Scan {
        if let Some((first, first_stat)) = self.black_open.take() {
            let count = self.frames - first;
            if count >= self.black_min_frames {
                self.black_runs.push(Run {
                    first,
                    frames: count,
                    stat: first_stat,
                });
            }
        }
        if let Some((first, first_stat)) = self.freeze_open.take() {
            let count = (self.pairs - first) + 1;
            if count >= self.freeze_min_frames {
                self.freeze_runs.push(Run {
                    first,
                    frames: count,
                    stat: first_stat,
                });
            }
        }
        if self.current_chapter_start < self.frames {
            self.chapters.push(Chapter {
                index: self.chapters.len() as u32,
                start: self.current_chapter_start,
                end: self.frames,
                stat: self.current_chapter_stat,
            });
        }
        Scan {
            timing: self.timing,
            frames: self.frames,
            cuts: self.cuts,
            chapters: self.chapters,
            black: self.black_runs,
            freeze: self.freeze_runs,
        }
    }
}

/// The complete result of one scan: the detected cuts, chapters, black runs,
/// freeze runs, and the clock every report reads.
struct Scan {
    timing: SourceTiming,
    frames: u64,
    cuts: Vec<Cut>,
    chapters: Vec<Chapter>,
    black: Vec<Run>,
    freeze: Vec<Run>,
}

// ---------------------------------------------------------------------------
// The clock readings
// ---------------------------------------------------------------------------

/// The clock reading of one frame index, on the clock the source carries,
/// and whether that clock is drop frame.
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

/// Frame index converted to whole milliseconds with exact integer arithmetic.
fn frame_to_ms(fps: Rational, index: u64) -> u64 {
    let num = u128::try_from(fps.num()).unwrap_or(1).max(1);
    let den = u128::try_from(fps.den()).unwrap_or(1);
    u64::try_from(u128::from(index).saturating_mul(1000).saturating_mul(den) / num)
        .unwrap_or(u64::MAX)
}

/// The Matroska chapter timecode of one frame index: `HH:MM:SS.mmm`.
fn matroska_timecode(fps: Rational, index: u64) -> String {
    let milliseconds = frame_to_ms(fps, index);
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
    let mut out = String::from(
        "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<Chapters>\n  <EditionEntry>\n",
    );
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
            "        <ChapterString>{}</ChapterString>\n",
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
            sequence: None,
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
    for (index, chapter) in scan.chapters.iter().enumerate() {
        let last = chapter.end.saturating_sub(1);
        out.push_str(&format!(
            "chapter,{},{},{},{},{},0,0,0,{},{}\n",
            index + 1,
            chapter.start,
            last,
            timecode_text(fps, chapter.start),
            timecode_text(fps, last),
            chapter.stat.mean_hundredths,
            chapter.stat.spread_hundredths,
        ));
    }
    for (index, cut) in scan.cuts.iter().enumerate() {
        let first = cut.frame.saturating_sub(1);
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
            cut.stat.mean_hundredths,
            cut.stat.spread_hundredths,
        ));
    }
    for (index, run) in scan.black.iter().enumerate() {
        let last = run.first + run.frames - 1;
        out.push_str(&format!(
            "black,{},{},{},{},{},0,0,0,{},{}\n",
            index + 1,
            run.first,
            last,
            timecode_text(fps, run.first),
            timecode_text(fps, last),
            run.stat.mean_hundredths,
            run.stat.spread_hundredths,
        ));
    }
    for (index, run) in scan.freeze.iter().enumerate() {
        let last = run.first + run.frames - 1;
        out.push_str(&format!(
            "freeze,{},{},{},{},{},0,0,0,{},{}\n",
            index + 1,
            run.first,
            last,
            timecode_text(fps, run.first),
            timecode_text(fps, last),
            run.stat.mean_hundredths,
            run.stat.spread_hundredths,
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

/// Checks collision and symlink safety for a batch of targets before any
/// staging file is written.
fn check_targets_writable(targets: &[PathBuf], overwrite: bool) -> R<()> {
    for target in targets {
        match fs::symlink_metadata(target) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "The scene_cut output {} is a symbolic link, which is refused",
                    target.display()
                ));
            }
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
    Ok(())
}

/// Allocates a unique sibling file in `directory` via `create_new(true)` so
/// staging and backup operations never clobber or delete pre-existing user
/// files at predictable names.
fn create_unique_sibling_file(
    directory: &Path,
    target_name: &str,
    role: &str,
) -> R<(PathBuf, fs::File)> {
    use std::collections::hash_map::RandomState;
    use std::hash::{BuildHasher, Hasher};

    static SIBLING_SEQ: AtomicU64 = AtomicU64::new(1);

    let pid = std::process::id();
    for attempt in 0u64..64 {
        let seq = SIBLING_SEQ.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0u128, |d| d.as_nanos());
        let mut h1 = RandomState::new().build_hasher();
        h1.write_u32(pid);
        h1.write_u64(seq);
        h1.write_u128(nanos);
        h1.write_u64(attempt);
        let r1 = h1.finish();
        let mut h2 = RandomState::new().build_hasher();
        h2.write_u64(r1 ^ 0x9E37_79B9_7F4A_7C15);
        h2.write(role.as_bytes());
        h2.write(target_name.as_bytes());
        let r2 = h2.finish();

        let candidate = directory.join(format!(
            ".{target_name}.scene-cut-{role}-{pid:x}-{seq:x}-{r1:016x}{r2:016x}"
        ));
        if fs::symlink_metadata(&candidate).is_ok() {
            continue;
        }
        let mut opts = fs::OpenOptions::new();
        opts.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            opts.mode(0o600);
        }
        match opts.open(&candidate) {
            Ok(file) => return Ok((candidate, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(format!(
                    "The scene_cut {role} file {} could not be created: {error}",
                    candidate.display()
                ));
            }
        }
    }
    Err(format!(
        "Could not allocate a unique scene_cut {role} file in {}",
        directory.display()
    ))
}

/// Writes the five export files into the destination folder by a staged
/// publish: the collision check runs before any file is touched, every file
/// is written to a unique exclusively-created sibling first, and a failure
/// part-way through rolls every published file back without touching unrelated
/// files in the folder.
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
    let targets: Vec<PathBuf> = files.iter().map(|(name, _)| directory.join(name)).collect();
    check_targets_writable(&targets, overwrite)?;
    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::new();
    for (name, bytes) in files {
        let target = directory.join(name);
        let (staging, mut file) = match create_unique_sibling_file(directory, name, "staging") {
            Ok(pair) => pair,
            Err(error) => {
                for (prev, _) in &staged {
                    let _ = fs::remove_file(prev);
                }
                return Err(error);
            }
        };
        if let Err(error) = file.write_all(bytes).and_then(|_| file.sync_all()) {
            drop(file);
            let _ = fs::remove_file(&staging);
            for (prev, _) in &staged {
                let _ = fs::remove_file(prev);
            }
            return Err(format!(
                "The scene_cut staging file {} could not be written: {error}",
                staging.display()
            ));
        }
        drop(file);
        staged.push((staging, target));
    }
    commit_staged(&staged)?;
    Ok(files
        .iter()
        .map(|(name, bytes)| (name.clone(), bytes.len() as u64))
        .collect())
}

/// Atomically publishes staged files over their targets, rolling back cleanly
/// on any error.
fn commit_staged(staged: &[(PathBuf, PathBuf)]) -> R<()> {
    let mut state = PublishState {
        backups: Vec::new(),
        fresh: Vec::new(),
    };
    let outcome = publish_staged(staged, &mut state);
    if let Err(error) = outcome {
        rollback(staged, &state);
        return Err(error);
    }
    for (backup, _) in &state.backups {
        let _ = fs::remove_file(backup);
    }
    Ok(())
}

/// Publishes every staged file over its target, keeping an exclusively-owned
/// unique backup of every replaced target for rollback without ever removing
/// pre-existing files at predictable names.
fn publish_staged(staged: &[(PathBuf, PathBuf)], state: &mut PublishState) -> R<()> {
    for (staging, target) in staged {
        let mut backed_up_current = false;
        match fs::symlink_metadata(target) {
            Ok(meta) if meta.file_type().is_symlink() => {
                return Err(format!(
                    "The scene_cut target {} is a symbolic link, which is refused",
                    target.display()
                ));
            }
            Ok(_) => {
                let parent = target
                    .parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."));
                let (backup, placeholder) =
                    create_unique_sibling_file(parent, &target_display(target), "backup")?;
                drop(placeholder);
                if let Err(error) = fs::rename(target, &backup) {
                    let _ = fs::remove_file(&backup);
                    return Err(format!(
                        "The scene_cut target {} could not be backed up: {error}",
                        target.display()
                    ));
                }
                state.backups.push((backup, target.clone()));
                backed_up_current = true;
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
        if let Err(error) = fs::rename(staging, target) {
            if backed_up_current {
                if let Some((backup, orig_target)) = state.backups.pop() {
                    let _ = fs::rename(&backup, &orig_target);
                }
            } else {
                state.fresh.pop();
            }
            return Err(format!(
                "The scene_cut output {} could not be published: {error}",
                target.display()
            ));
        }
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
// Real media cutting (`action = "cut"`)
// ---------------------------------------------------------------------------

/// One written media file produced by the `cut` action.
struct CutSegmentOutput {
    index: u32,
    file: String,
    path: PathBuf,
    first_frame: u64,
    last_frame: u64,
    frames: u64,
    bytes: u64,
    method: &'static str,
}

/// One planned media file for `cut_media` (either the single chaptered MP4 or
/// one per-scene segment MP4).
struct CutPlan<'a> {
    video: VideoPlan<'a>,
    index: u32,
    name: String,
    target: PathBuf,
    staging: PathBuf,
    staging_file: RefCell<Option<fs::File>>,
    start: usize,
    end: usize,
    markers: Vec<MarkerSpan>,
}

enum VideoPlan<'a> {
    Bitrate(u32),
    Target(RefCell<target_quality::Session<'a>>),
}

/// One decoded YUV420p 8-bit picture passed through the streaming cutter.
struct Yuv420Picture {
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    width: usize,
    height: usize,
}

/// Bounded display reorder buffer for streaming YUV420p re-encoding (at most
/// `REORDER_WINDOW` pictures resident at once).
struct YuvReorderWindow {
    held: Vec<(i64, u64, Yuv420Picture)>,
}

impl YuvReorderWindow {
    fn new() -> Self {
        Self {
            held: Vec::with_capacity(REORDER_WINDOW + 1),
        }
    }

    fn push(&mut self, key: i64, index: u64, pic: Yuv420Picture) -> Vec<Yuv420Picture> {
        self.held.push((key, index, pic));
        let mut ready = Vec::new();
        while self.held.len() > REORDER_WINDOW {
            let oldest = self
                .held
                .iter()
                .enumerate()
                .min_by_key(|&(_, (k, i, _))| (*k, *i))
                .map(|(pos, _)| pos)
                .expect("reorder window holds a picture");
            ready.push(self.held.remove(oldest).2);
        }
        ready
    }

    fn drain(&mut self) -> Vec<Yuv420Picture> {
        let mut held = std::mem::take(&mut self.held);
        held.sort_by_key(|(k, i, _)| (*k, *i));
        held.into_iter().map(|(_, _, p)| p).collect()
    }
}

/// Normalizes any `DecodedYuvFrame` (4:0:0, 4:2:0, 4:2:2, or 4:4:4) into
/// 8-bit planar YUV 4:2:0 for `RealH264Encoder::encode_yuv420p`.
fn h264_frame_to_yuv420p(frame: crate::media_pipeline::h264::DecodedYuvFrame) -> Yuv420Picture {
    let w = frame.width;
    let h = frame.height;
    let cw = w / 2;
    let ch = h / 2;
    match frame.chroma_format {
        crate::media_pipeline::h264::YuvChromaFormat::Yuv420
            if frame.u.len() == cw * ch && frame.v.len() == cw * ch =>
        {
            Yuv420Picture {
                y: frame.y,
                u: frame.u,
                v: frame.v,
                width: w,
                height: h,
            }
        }
        crate::media_pipeline::h264::YuvChromaFormat::Monochrome400 => Yuv420Picture {
            y: frame.y,
            u: vec![128u8; cw * ch],
            v: vec![128u8; cw * ch],
            width: w,
            height: h,
        },
        crate::media_pipeline::h264::YuvChromaFormat::Yuv422 => {
            let mut u420 = vec![128u8; cw * ch];
            let mut v420 = vec![128u8; cw * ch];
            for row in 0..ch {
                let r0 = (row * 2) * cw;
                let r1 = (row * 2 + 1).min(h.saturating_sub(1)) * cw;
                for col in 0..cw {
                    let i0 = r0 + col;
                    let i1 = r1 + col;
                    if i0 < frame.u.len() && i1 < frame.u.len() {
                        u420[row * cw + col] =
                            ((u16::from(frame.u[i0]) + u16::from(frame.u[i1]) + 1) >> 1) as u8;
                    }
                    if i0 < frame.v.len() && i1 < frame.v.len() {
                        v420[row * cw + col] =
                            ((u16::from(frame.v[i0]) + u16::from(frame.v[i1]) + 1) >> 1) as u8;
                    }
                }
            }
            Yuv420Picture {
                y: frame.y,
                u: u420,
                v: v420,
                width: w,
                height: h,
            }
        }
        _ => {
            let mut u420 = vec![128u8; cw * ch];
            let mut v420 = vec![128u8; cw * ch];
            for row in 0..ch {
                let y0 = row * 2;
                let y1 = (y0 + 1).min(h.saturating_sub(1));
                for col in 0..cw {
                    let x0 = col * 2;
                    let x1 = (x0 + 1).min(w.saturating_sub(1));
                    let idxs = [y0 * w + x0, y0 * w + x1, y1 * w + x0, y1 * w + x1];
                    if idxs.iter().all(|&i| i < frame.u.len() && i < frame.v.len()) {
                        let us: u16 = idxs.iter().map(|&i| u16::from(frame.u[i])).sum();
                        let vs: u16 = idxs.iter().map(|&i| u16::from(frame.v[i])).sum();
                        u420[row * cw + col] = ((us + 2) >> 2) as u8;
                        v420[row * cw + col] = ((vs + 2) >> 2) as u8;
                    }
                }
            }
            Yuv420Picture {
                y: frame.y,
                u: u420,
                v: v420,
                width: w,
                height: h,
            }
        }
    }
}

/// Converts a single RGB24 picture into YUV420p without retaining any clip-wide
/// frame vector.
fn rgb24_frame_to_yuv420p(rgb: &[u8], width: usize, height: usize) -> R<Yuv420Picture> {
    let (y, u, v) = crate::media_pipeline::color::rgb24_to_yuv420p(rgb, width, height)?;
    Ok(Yuv420Picture {
        y,
        u,
        v,
        width,
        height,
    })
}

/// Selects a valid AAC-LC output rate for `AacEncoder`.
fn aac_target_rate(sample_rate: u32) -> u32 {
    if matches!(
        sample_rate,
        32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
    ) {
        sample_rate
    } else {
        48_000
    }
}

/// Computes the exact audio sample span `[start_sample..end_sample)` for video
/// frame range `[start_frame..end_frame)` at `fps`.
fn audio_sample_span(
    start_frame: usize,
    end_frame: usize,
    fps: Rational,
    sample_rate: u32,
    total_audio_frames: Option<usize>,
) -> (usize, usize) {
    let fps_num = u128::try_from(fps.num()).unwrap_or(1).max(1);
    let fps_den = u128::try_from(fps.den()).unwrap_or(1);
    let rate = u128::from(sample_rate);
    let cap = total_audio_frames.unwrap_or(usize::MAX);
    let start_sample = usize::try_from(
        (start_frame as u128)
            .saturating_mul(fps_den)
            .saturating_mul(rate)
            / fps_num,
    )
    .unwrap_or(cap)
    .min(cap);
    let end_sample = usize::try_from(
        (end_frame as u128)
            .saturating_mul(fps_den)
            .saturating_mul(rate)
            / fps_num,
    )
    .unwrap_or(cap)
    .min(cap)
    .max(start_sample);
    (start_sample, end_sample)
}

/// Streams a bounded `f32` PCM chunk through optional resampling and
/// `AacPcmStream` directly into `Mp4Writer`.
fn push_f32_pcm_to_aac_writer(
    pcm_f32: &[f32],
    channels: usize,
    src_rate: u32,
    enc_rate: u32,
    stream: &mut crate::media_pipeline::aac::AacPcmStream,
    writer: &mut Mp4Writer,
    track_id: usize,
) -> R<()> {
    if pcm_f32.is_empty() {
        return Ok(());
    }
    if pcm_f32.iter().any(|s| !s.is_finite()) {
        return Err("The soundtrack contains a nonfinite sample".to_owned());
    }
    let mut pcm_i16: Vec<i16> = pcm_f32
        .iter()
        .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    if enc_rate != src_rate {
        pcm_i16 = crate::media_pipeline::aac::resample_pcm_i16(
            &pcm_i16,
            channels,
            src_rate,
            enc_rate,
        );
    }
    for sample in stream.push(&pcm_i16) {
        writer.set_audio_frame_samples(track_id, sample.samples_per_channel as u32);
        writer.write_audio_sample(track_id, &sample.data)?;
    }
    Ok(())
}

/// Encodes one sliced `Soundtrack` into `writer` in bounded 32 Ki-frame chunks.
fn write_soundtrack_slice_to_writer(
    sound: &Soundtrack,
    start_frame: usize,
    end_frame: usize,
    fps: Rational,
    audio_kbps: u32,
    writer: &mut Mp4Writer,
    track_id: usize,
) -> R<()> {
    let ch = sound.channels.max(1);
    let enc_rate = aac_target_rate(sound.sample_rate);
    let enc = crate::media_pipeline::aac::AacEncoder::new(enc_rate, ch as u16, audio_kbps);
    let mut stream = crate::media_pipeline::aac::AacPcmStream::new(enc);
    let (start_sample, end_sample) = audio_sample_span(
        start_frame,
        end_frame,
        fps,
        sound.sample_rate,
        Some(sound.frames()),
    );
    const CHUNK_FRAMES: usize = 32_768;
    let mut cursor = start_sample;
    while cursor < end_sample {
        let next = (cursor + CHUNK_FRAMES).min(end_sample);
        let slice = &sound.samples[cursor * ch..next * ch];
        push_f32_pcm_to_aac_writer(
            slice,
            ch,
            sound.sample_rate,
            enc_rate,
            &mut stream,
            writer,
            track_id,
        )?;
        cursor = next;
    }
    for sample in stream.finish() {
        writer.set_audio_frame_samples(track_id, sample.samples_per_channel as u32);
        writer.write_audio_sample(track_id, &sample.data)?;
    }
    Ok(())
}

/// Metadata for one MP4 audio track discovered without decoding any audio.
struct Mp4AudioPlan<'a> {
    track: &'a Mp4Track,
    sorted_index: usize,
    src_rate: u32,
    enc_rate: u32,
    channels: usize,
    spec: AudioTrackSpec,
    peak_bytes: u64,
}

/// Inspects MP4 audio tracks without decoding them, matching `footage.rs` track
/// ordering, and calculates each track's truthful streaming/decode peak memory.
fn inspect_mp4_audio_plans<'a>(
    tracks: &'a [Mp4Track],
    audio_kbps: u32,
) -> R<Vec<Mp4AudioPlan<'a>>> {
    let mut sound_tracks: Vec<&Mp4Track> = tracks
        .iter()
        .filter(|t| &t.handler == b"soun")
        .collect();
    sound_tracks.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.enabled) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    let mut plans = Vec::with_capacity(sound_tracks.len());
    for (sorted_index, track) in sound_tracks.into_iter().enumerate() {
        let (src_rate, channels) = if track.codec == "mp4a" {
            let (rate, ch) =
                crate::media_pipeline::aac_lc::validate_aac_lc_config(track.aac_config())?;
            (rate, usize::from(ch))
        } else if track.codec == "alac" {
            let dec =
                disc_library::audio_codecs::alac::AlacStreamDecoder::new(&track.alac_cookie)?;
            (dec.sample_rate(), dec.channels())
        } else {
            (track.sample_rate.max(1), usize::from(track.channels.max(1)))
        };
        if !matches!(channels, 1 | 2 | 6) || src_rate == 0 {
            return Err("The soundtrack format is unsupported by the AAC encoder".to_owned());
        }
        let enc_rate = aac_target_rate(src_rate);
        let enc = crate::media_pipeline::aac::AacEncoder::new(
            enc_rate,
            channels as u16,
            audio_kbps,
        );
        let spec = AudioTrackSpec::aac(
            &track.name,
            track.language,
            enc.sample_rate,
            enc.channels,
            enc.audio_specific_config(),
        );
        let max_pkt = track.sizes.iter().map(|&s| u64::from(s)).max().unwrap_or(0);
        let peak_bytes = if track.codec == "mp4a"
            || matches!(
                track.codec.as_str(),
                "sowt" | "twos" | "fl32" | "in24" | "in32" | "lpcm"
            ) {
            // Bounded chunked streaming: 32 Ki frames of f32/i16 + 1 packet + codec state.
            (32_768u64)
                .saturating_mul(channels as u64)
                .saturating_mul(6)
                .saturating_add(max_pkt)
                .saturating_add(64 * 1024)
        } else {
            // Whole-track decode fallback (`ac-3`, `.mp2`, `.mp3`, `alac`):
            // decoded PCM + compressed bytes, one track at a time.
            let ticks: u64 = if !track.sample_durations.is_empty() {
                track.sample_durations.iter().map(|&d| u64::from(d)).sum()
            } else {
                track.duration_ticks
            };
            let est_pcm = ticks
                .saturating_mul(channels as u64)
                .saturating_mul(std::mem::size_of::<f32>() as u64);
            let compressed: u64 = track.sizes.iter().map(|&s| u64::from(s)).sum();
            est_pcm.saturating_add(compressed).saturating_add(64 * 1024)
        };
        plans.push(Mp4AudioPlan {
            track,
            sorted_index,
            src_rate,
            enc_rate,
            channels,
            spec,
            peak_bytes,
        });
    }
    Ok(plans)
}

/// Streams only the audio slice overlapping `[start_frame..end_frame)` for one
/// MP4 audio track directly into `writer` with O(1) memory for AAC-LC and raw
/// PCM tracks, and budget-checked single-track decode for AC-3/MP2/ALAC.
fn stream_write_mp4_audio_slice(
    source: &Path,
    plan: &Mp4AudioPlan<'_>,
    audio_kbps: u32,
    start_frame: usize,
    end_frame: usize,
    fps: Rational,
    writer: &mut Mp4Writer,
    track_id: usize,
) -> R<()> {
    let ch = plan.channels;
    if plan.track.codec == "mp4a" {
        if plan.track.sizes.is_empty() {
            return Ok(());
        }
        let total_frames = plan.track.sizes.len().saturating_mul(1024);
        let (start_sample, end_sample) = audio_sample_span(
            start_frame,
            end_frame,
            fps,
            plan.src_rate,
            Some(total_frames),
        );
        if start_sample >= end_sample {
            return Ok(());
        }
        let first_pkt = (start_sample / 1024).saturating_sub(1);
        let last_pkt = end_sample.div_ceil(1024).min(plan.track.sizes.len());
        let mut file = fs::File::open(source).map_err(|e| e.to_string())?;
        let mut dec =
            crate::media_pipeline::aac_lc::AacLcStreamDecoder::new(ch, plan.src_rate)?;
        let enc = crate::media_pipeline::aac::AacEncoder::new(
            plan.enc_rate,
            ch as u16,
            audio_kbps,
        );
        let mut stream = crate::media_pipeline::aac::AacPcmStream::new(enc);
        let mut pkt_pcm: Vec<f32> = Vec::with_capacity(1024 * ch);
        for pkt_idx in first_pkt..last_pkt {
            let sample_bytes = mp4::read_sample(&mut file, plan.track, pkt_idx)?;
            pkt_pcm.clear();
            dec.decode_frame(&sample_bytes, &mut pkt_pcm)?;
            let pkt_start = pkt_idx.saturating_mul(1024);
            let pkt_frames = pkt_pcm.len() / ch;
            let pkt_end = pkt_start.saturating_add(pkt_frames);
            let lo = start_sample.max(pkt_start);
            let hi = end_sample.min(pkt_end);
            if lo < hi {
                let slice = &pkt_pcm[(lo - pkt_start) * ch..(hi - pkt_start) * ch];
                push_f32_pcm_to_aac_writer(
                    slice,
                    ch,
                    plan.src_rate,
                    plan.enc_rate,
                    &mut stream,
                    writer,
                    track_id,
                )?;
            }
        }
        for sample in stream.finish() {
            writer.set_audio_frame_samples(track_id, sample.samples_per_channel as u32);
            writer.write_audio_sample(track_id, &sample.data)?;
        }
        return Ok(());
    }

    if matches!(
        plan.track.codec.as_str(),
        "sowt" | "twos" | "fl32" | "in24" | "in32" | "lpcm"
    ) {
        use std::io::{Read, Seek, SeekFrom};
        let sample_width = match plan.track.codec.as_str() {
            "sowt" | "twos" | "lpcm" => 2usize,
            "in24" => 3usize,
            _ => 4usize,
        };
        let frame_bytes = sample_width.saturating_mul(ch);
        let total_bytes: u64 = plan.track.sizes.iter().map(|&s| u64::from(s)).sum();
        let total_frames = usize::try_from(total_bytes / (frame_bytes as u64)).unwrap_or(0);
        let (start_sample, end_sample) = audio_sample_span(
            start_frame,
            end_frame,
            fps,
            plan.src_rate,
            Some(total_frames),
        );
        if start_sample >= end_sample {
            return Ok(());
        }
        let target_byte_lo = (start_sample as u64).saturating_mul(frame_bytes as u64);
        let target_byte_hi = (end_sample as u64).saturating_mul(frame_bytes as u64);
        let mut file = fs::File::open(source).map_err(|e| e.to_string())?;
        let enc = crate::media_pipeline::aac::AacEncoder::new(
            plan.enc_rate,
            ch as u16,
            audio_kbps,
        );
        let mut stream = crate::media_pipeline::aac::AacPcmStream::new(enc);
        let cap = (65_536 / frame_bytes).max(1) * frame_bytes;
        let mut raw_buf = vec![0u8; cap];
        let mut carry: Vec<u8> = Vec::with_capacity(frame_bytes);
        let mut pcm_f32: Vec<f32> = Vec::with_capacity((cap / sample_width).max(1));
        let mut stream_pos = 0u64;
        let n = plan.track.sizes.len().min(plan.track.offsets.len());
        let mut i = 0usize;
        while i < n && stream_pos < target_byte_hi {
            let start_off = plan.track.offsets[i];
            let mut span_len = u64::from(plan.track.sizes[i]);
            let mut j = i + 1;
            while j < n && plan.track.offsets[j] == start_off + span_len {
                span_len = span_len.saturating_add(u64::from(plan.track.sizes[j]));
                j += 1;
            }
            let span_end = stream_pos.saturating_add(span_len);
            let lo = target_byte_lo.max(stream_pos);
            let hi = target_byte_hi.min(span_end);
            if lo < hi {
                file.seek(SeekFrom::Start(start_off + (lo - stream_pos)))
                    .map_err(|e| format!("Cannot seek MP4 audio track: {e}"))?;
                let mut rem = (hi - lo) as usize;
                while rem > 0 {
                    let take = rem.min(cap - carry.len());
                    if !carry.is_empty() {
                        raw_buf[..carry.len()].copy_from_slice(&carry);
                    }
                    let cl = carry.len();
                    file.read_exact(&mut raw_buf[cl..cl + take])
                        .map_err(|e| format!("Cannot read MP4 audio track: {e}"))?;
                    let avail = cl + take;
                    let usable = (avail / frame_bytes) * frame_bytes;
                    if usable > 0 {
                        pcm_f32.clear();
                        match plan.track.codec.as_str() {
                            "sowt" => {
                                for c in raw_buf[..usable].chunks_exact(2) {
                                    pcm_f32.push(
                                        f32::from(i16::from_le_bytes([c[0], c[1]])) / 32768.0,
                                    );
                                }
                            }
                            "twos" | "lpcm" => {
                                for c in raw_buf[..usable].chunks_exact(2) {
                                    pcm_f32.push(
                                        f32::from(i16::from_be_bytes([c[0], c[1]])) / 32768.0,
                                    );
                                }
                            }
                            "in24" => {
                                for c in raw_buf[..usable].chunks_exact(3) {
                                    let v = ((i32::from(c[0]) << 24)
                                        | (i32::from(c[1]) << 16)
                                        | (i32::from(c[2]) << 8))
                                        >> 8;
                                    pcm_f32.push((f64::from(v) / 8_388_608.0) as f32);
                                }
                            }
                            "in32" => {
                                for c in raw_buf[..usable].chunks_exact(4) {
                                    pcm_f32.push(
                                        i32::from_be_bytes([c[0], c[1], c[2], c[3]]) as f32
                                            / 2_147_483_648.0,
                                    );
                                }
                            }
                            _ => {
                                for c in raw_buf[..usable].chunks_exact(4) {
                                    pcm_f32.push(f32::from_be_bytes([c[0], c[1], c[2], c[3]]));
                                }
                            }
                        }
                        push_f32_pcm_to_aac_writer(
                            &pcm_f32,
                            ch,
                            plan.src_rate,
                            plan.enc_rate,
                            &mut stream,
                            writer,
                            track_id,
                        )?;
                    }
                    carry.clear();
                    if usable < avail {
                        carry.extend_from_slice(&raw_buf[usable..avail]);
                    }
                    rem -= take;
                }
            }
            stream_pos = span_end;
            i = j;
        }
        for sample in stream.finish() {
            writer.set_audio_frame_samples(track_id, sample.samples_per_channel as u32);
            writer.write_audio_sample(track_id, &sample.data)?;
        }
        return Ok(());
    }

    // Budget-checked single-track decode fallback for `ac-3`, `.mp2`, `.mp3`, `alac`.
    // Include `plan.peak_bytes` because the caller's `_cut_lease` already reserved
    // this track's audio budget against the shared ledger.
    let audio_limit = active_audio_budget_limit().map(|h| h.saturating_add(plan.peak_bytes));
    let (sound, _, _) =
        crate::footage::read_mp4_audio_track(source, plan.sorted_index, audio_limit)?;
    write_soundtrack_slice_to_writer(
        &sound,
        start_frame,
        end_frame,
        fps,
        audio_kbps,
        writer,
        track_id,
    )
}

/// Active per-segment streaming H.264 + MP4 writer; at most one exists at a
/// time so resident encoder memory is O(1) regardless of clip length or segment count.
struct ActiveSegmentEncoder {
    plan_pos: usize,
    encoder: Option<crate::media_pipeline::h264::RealH264Encoder>,
    writer: Mp4Writer,
    audio_track_ids: Vec<usize>,
    local_frame: u64,
}

/// Drives sequential streaming encoding across an ordered list of non-overlapping
/// `CutPlan`s in a single pass over the decoded video stream.
struct SegmentStreamSink<'a, 'cancel> {
    plans: &'a [&'a CutPlan<'cancel>],
    width: usize,
    height: usize,
    fps_pair: (u32, u32),
    fps_u32: u32,
    topology: crate::media_pipeline::compute::ComputeTopology,
    audio_specs: &'a [AudioTrackSpec],
    next_plan: usize,
    active: Option<ActiveSegmentEncoder>,
}

impl<'a, 'cancel> SegmentStreamSink<'a, 'cancel> {
    fn new(
        plans: &'a [&'a CutPlan<'cancel>],
        width: usize,
        height: usize,
        fps_pair: (u32, u32),
        audio_specs: &'a [AudioTrackSpec],
    ) -> R<Self> {
        if width < 16
            || height < 16
            || width % 2 != 0
            || height % 2 != 0
            || width > u32::MAX as usize
            || height > u32::MAX as usize
        {
            return Err("H.264 requires even picture dimensions of at least 16 pixels".to_owned());
        }
        if fps_pair.0 == 0 || fps_pair.1 == 0 {
            return Err("The picture rate is invalid".to_owned());
        }
        let rounded = (u64::from(fps_pair.0) + u64::from(fps_pair.1) / 2) / u64::from(fps_pair.1);
        let fps_u32 =
            u32::try_from(rounded.max(1)).map_err(|_| "Picture rate exceeds encoder range")?;
        let topology =
            crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
        Ok(Self {
            plans,
            width,
            height,
            fps_pair,
            fps_u32,
            topology,
            audio_specs,
            next_plan: 0,
            active: None,
        })
    }

    /// True once every planned segment has been completely written.
    fn is_done(&self) -> bool {
        self.next_plan >= self.plans.len() && self.active.is_none()
    }

    /// True when `frame_idx` falls inside any remaining segment (used by
    /// intra-only codecs to skip decoding unrequested frames entirely).
    fn needs_frame(&self, frame_idx: usize) -> bool {
        if let Some(ref active) = self.active {
            let plan = self.plans[active.plan_pos];
            if frame_idx >= plan.start && frame_idx < plan.end {
                return true;
            }
        }
        self.plans[self.next_plan..]
            .iter()
            .any(|p| frame_idx >= p.start && frame_idx < p.end)
    }

    /// Feeds one decoded YUV420p frame at display index `frame_idx`. Returns
    /// `Ok(true)` when all planned segments are complete.
    fn push_frame<F>(
        &mut self,
        frame_idx: usize,
        pic: &Yuv420Picture,
        write_audio: &mut F,
    ) -> R<bool>
    where
        F: FnMut(&mut Mp4Writer, &[usize], usize, usize) -> R<()>,
    {
        if self.is_done() {
            return Ok(true);
        }
        if pic.width != self.width || pic.height != self.height {
            return Err(format!(
                "The picture geometry changes to {}x{} during cutting",
                pic.width, pic.height
            ));
        }

        // Open the next segment when `frame_idx` reaches its start.
        if self.active.is_none() {
            let plan = self.plans[self.next_plan];
            if frame_idx < plan.start {
                return Ok(false);
            }
            if frame_idx > plan.start {
                return Err(format!(
                    "Scene {} start frame {} was skipped during streaming cut",
                    plan.index, plan.start
                ));
            }
            let staging_file = plan
                .staging_file
                .borrow_mut()
                .take()
                .ok_or_else(|| {
                    format!(
                        "The scene_cut staging handle for {} was already consumed",
                        plan.name
                    )
                })?;
            let encoder = match &plan.video {
                VideoPlan::Bitrate(rate) => Some(crate::media_pipeline::h264::RealH264Encoder::new(
                    self.width, self.height, self.fps_u32, *rate,
                )),
                VideoPlan::Target(_) => None,
            };
            let mut writer = Mp4Writer::create_with_file(
                &plan.staging,
                staging_file,
                self.width as u32,
                self.height as u32,
                self.fps_u32,
                &MediaTags::default(),
                &plan.markers,
            )?;
            writer.set_picture_rate(self.fps_pair.0, self.fps_pair.1)?;
            if let Some(enc) = &encoder {
                writer.set_video_config(enc.avcc_record());
            }
            let mut audio_track_ids = Vec::with_capacity(self.audio_specs.len());
            for spec in self.audio_specs {
                let mut spec = spec.clone();
                if matches!(plan.video, VideoPlan::Target(_)) {
                    spec.name.clear();
                }
                audio_track_ids.push(writer.add_audio(spec));
            }
            self.active = Some(ActiveSegmentEncoder {
                plan_pos: self.next_plan,
                encoder,
                writer,
                audio_track_ids,
                local_frame: 0,
            });
        }

        let mut finish_now = false;
        if let Some(ref mut active) = self.active {
            let plan = self.plans[active.plan_pos];
            let pts = (u128::from(active.local_frame)
                * 1_000_000
                * u128::from(self.fps_pair.1)
                / u128::from(self.fps_pair.0)) as u64;
            match (&plan.video, &mut active.encoder) {
                (VideoPlan::Bitrate(_), Some(encoder)) => {
                    let (sample, _) = encoder.encode_yuv420p(
                        &self.topology, &pic.y, &pic.u, &pic.v, pts, active.local_frame == 0,
                    );
                    active.writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
                }
                (VideoPlan::Target(session), None) => {
                    session.borrow_mut().push(frame_idx, pic, &mut active.writer)?;
                }
                _ => return Err("The video plan changed during encoding".into()),
            }
            active.local_frame += 1;
            if frame_idx + 1 >= plan.end {
                finish_now = true;
            }
        }

        if finish_now {
            let active = self.active.take().expect("active segment present");
            let plan = self.plans[active.plan_pos];
            // Release H.264 encoder working frames before encoding audio.
            drop(active.encoder);
            let mut writer = active.writer;
            write_audio(&mut writer, &active.audio_track_ids, plan.start, plan.end)?;
            writer.finish()?;
            self.next_plan += 1;
        }

        Ok(self.is_done())
    }

    fn verify_complete(&self, decoded_frames: usize) -> R<()> {
        if !self.is_done() {
            let plan = self.plans[self.next_plan];
            return Err(format!(
                "Scene {} frame span {}..{} exceeds decoded clip length {}",
                plan.index, plan.start, plan.end, decoded_frames
            ));
        }
        Ok(())
    }
}

/// Decodes one intra-only MP4 video sample directly to YUV420p for streaming
/// re-encode cutting.
fn decode_intra_mp4_sample_yuv420(
    codec: &str,
    sample: &[u8],
    video: &Mp4Track,
    path: &Path,
) -> R<Yuv420Picture> {
    let width = video.width as usize;
    let height = video.height as usize;
    let color_meta = video
        .color_nclx
        .map(|(p, t, m, f)| disc_library::time_remap::ColorMetadata {
            primaries: p,
            transfer_characteristics: t,
            matrix_coefficients: m,
            full_range: f,
        })
        .unwrap_or_else(disc_library::time_remap::ColorMetadata::bt709);
    match codec {
        "apcn" | "apch" | "apcs" | "apco" | "ap4h" | "ap4x" => {
            let decoded = crate::media_pipeline::prores::decode_prores_frame(sample)?;
            let (y, u, v) = decoded.to_yuv420p_8bit();
            Ok(Yuv420Picture {
                y,
                u,
                v,
                width: decoded.width,
                height: decoded.height,
            })
        }
        "v210" | "V210" => {
            let yuv = crate::footage::unpack_v210(sample, width, height, color_meta)?;
            rgb24_frame_to_yuv420p(&yuv.to_rgb24(), width, height)
        }
        "P016" | "p016" | "Y216" | "y216" | "Y416" | "y416" => {
            let chroma = crate::footage::yuv16_chroma_for_fourcc(codec.as_bytes())
                .ok_or_else(|| format!("Unsupported 16-bit YUV fourcc {codec}"))?;
            let yuv = crate::footage::unpack_yuv16(sample, width, height, chroma, color_meta)?;
            rgb24_frame_to_yuv420p(&yuv.to_rgb24(), width, height)
        }
        "b64a" => {
            let pic = crate::footage::unpack_b64a(sample, width, height)?;
            rgb24_frame_to_yuv420p(&pic.to_rgb24(), width, height)
        }
        "vp08" => {
            let (fw, fh, y, u, v) = crate::media_pipeline::vp8::decode_vp8_keyframe(sample)?;
            Ok(Yuv420Picture {
                y,
                u,
                v,
                width: fw,
                height: fh,
            })
        }
        "jpeg" | "mjpa" | "mjpg" | "png " => {
            let (frame, _) = crate::color_scopes::decode_still_picture(path, sample, false)?;
            let (r, g, b) = frame.to_eight_bit();
            let mut rgb = Vec::with_capacity(frame.width * frame.height * 3);
            for idx in 0..frame.width * frame.height {
                rgb.push(r[idx]);
                rgb.push(g[idx]);
                rgb.push(b[idx]);
            }
            rgb24_frame_to_yuv420p(&rgb, frame.width, frame.height)
        }
        other => Err(format!(
            "The MP4 video codec {other} cannot be re-encoded for cutting"
        )),
    }
}

/// Streams an MP4/MOV source frame-by-frame into `plans` under a single memory
/// budget lease without ever materializing the full video in memory.
fn reencode_mp4_plans_streaming(
    source: &Path,
    scan: &Scan,
    plans: &[&CutPlan],
    audio_kbps: u32,
) -> R<()> {
    let tracks = mp4::read_tracks(source)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The MP4 source has no video track")?;
    let width = video.width as usize;
    let height = video.height as usize;
    let fps = scan.timing.fps;
    let fps_pair = (
        u32::try_from(fps.num()).map_err(|_| "Picture rate overflows")?,
        u32::try_from(fps.den()).map_err(|_| "Picture rate overflows")?,
    );
    let audio_plans = inspect_mp4_audio_plans(&tracks, audio_kbps)?;
    let audio_specs: Vec<AudioTrackSpec> = audio_plans.iter().map(|a| a.spec.clone()).collect();
    let max_audio_peak = audio_plans.iter().map(|a| a.peak_bytes).max().unwrap_or(0);

    let yuv420_bytes = (width as u64)
        .saturating_mul(height as u64)
        .saturating_add(
            (width as u64 / 2)
                .saturating_mul(height as u64 / 2)
                .saturating_mul(2),
        )
        .max(1);
    let has_cto = matches!(video.codec.as_str(), "avc1" | "avc3" | "hvc1" | "hev1")
        && video.composition_offsets.iter().any(|&o| o != 0);
    let decoder_frames: u64 = if has_cto {
        (REORDER_WINDOW as u64).saturating_add(2)
    } else {
        2
    };
    let encoder_frames: u64 = 4;
    let rgb_scratch = if matches!(
        video.codec.as_str(),
        "v210" | "V210" | "P016" | "p016" | "Y216" | "y216" | "Y416" | "y416" | "b64a" | "jpeg"
            | "mjpa" | "mjpg" | "png "
    ) {
        (width as u64).saturating_mul(height as u64).saturating_mul(3)
    } else {
        0
    };
    let total_budget = yuv420_bytes
        .saturating_mul(decoder_frames.saturating_add(encoder_frames))
        .saturating_add(rgb_scratch)
        .saturating_add(max_audio_peak);
    let _cut_lease = reserve_cut_budget(total_budget)?;

    let mut sink =
        SegmentStreamSink::new(plans, width, height, fps_pair, &audio_specs)?;
    let mut write_audio = |writer: &mut Mp4Writer,
                           ids: &[usize],
                           start: usize,
                           end: usize|
     -> R<()> {
        let mut audio_fps = fps;
        if matches!(plans[0].video, VideoPlan::Target(_)) {
            let durations = video.sample_durations.get(start..end)
                .ok_or("The video has incomplete picture times")?;
            writer.set_picture_rate(video.timescale, video.sample_delta)?;
            writer.set_video_durations(durations)?;
            // A prefix of a variable-rate movie need not have the same
            // average frame rate as the complete track.
            let ticks = durations.iter().map(|&d| i64::from(d)).sum::<i64>();
            let units = i64::from(video.timescale).checked_mul(durations.len() as i64)
                .ok_or("The video clock overflows")?;
            audio_fps = Rational::checked_new(units, ticks).ok_or("Invalid scene duration")?;
        }
        for (ap, &tid) in audio_plans.iter().zip(ids.iter()) {
            stream_write_mp4_audio_slice(
                source,
                ap,
                audio_kbps,
                start,
                end,
                audio_fps,
                writer,
                tid,
            )?;
        }
        Ok(())
    };

    let mut file = fs::File::open(source).map_err(|e| e.to_string())?;
    let max_end = plans.iter().map(|p| p.end).max().unwrap_or(0);
    let mut emitted = 0usize;

    match video.codec.as_str() {
        "avc1" | "avc3" => {
            if video.sizes.is_empty() {
                return Err("The MP4 video track has no samples".to_owned());
            }
            let mut decoder = if video.avcc_record.is_empty() {
                let first = mp4::read_sample(&mut file, video, 0)?;
                crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(&first)?
            } else {
                crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&video.avcc_record)?
            };
            let mut window = YuvReorderWindow::new();
            let mut decode_tick = 0i64;
            let sample_limit = if has_cto {
                video.sizes.len()
            } else {
                video.sizes.len().min(max_end)
            };
            for index in 0..sample_limit {
                if sink.is_done() {
                    break;
                }
                let sample = mp4::read_sample(&mut file, video, index)?;
                let decoded = decoder.decode_avcc_sample(&sample)?;
                let pic = h264_frame_to_yuv420p(decoded);
                if !has_cto {
                    let done = sink.push_frame(emitted, &pic, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                } else {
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
                    for ready in window.push(display_tick, index as u64, pic) {
                        let done = sink.push_frame(emitted, &ready, &mut write_audio)?;
                        emitted += 1;
                        if done {
                            break;
                        }
                    }
                }
            }
            if has_cto && !sink.is_done() {
                for ready in window.drain() {
                    let done = sink.push_frame(emitted, &ready, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
        }
        "hvc1" | "hev1" => {
            let mut decoder =
                crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(&video.avcc_record)?;
            for index in 0..video.sizes.len() {
                if sink.is_done() {
                    break;
                }
                let sample = mp4::read_sample(&mut file, video, index)?;
                for frame in decoder.push_sample(&sample)? {
                    let pic = Yuv420Picture {
                        y: frame.y,
                        u: frame.u,
                        v: frame.v,
                        width: frame.width,
                        height: frame.height,
                    };
                    let done = sink.push_frame(emitted, &pic, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
            if !sink.is_done() {
                for frame in decoder.flush() {
                    let pic = Yuv420Picture {
                        y: frame.y,
                        u: frame.u,
                        v: frame.v,
                        width: frame.width,
                        height: frame.height,
                    };
                    let done = sink.push_frame(emitted, &pic, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
        }
        "m2v1" | "mp2v" => {
            let mut decoder = crate::media_pipeline::mpeg2::Mpeg2Reader::new();
            for index in 0..video.sizes.len() {
                if sink.is_done() {
                    break;
                }
                let sample = mp4::read_sample(&mut file, video, index)?;
                decoder.push(&sample);
                for picture in decoder.next_pictures()? {
                    let pic = Yuv420Picture {
                        y: picture.y,
                        u: picture.cb,
                        v: picture.cr,
                        width: picture.width,
                        height: picture.height,
                    };
                    let done = sink.push_frame(emitted, &pic, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
            if !sink.is_done() {
                decoder.finish();
                for picture in decoder.next_pictures()? {
                    let pic = Yuv420Picture {
                        y: picture.y,
                        u: picture.cb,
                        v: picture.cr,
                        width: picture.width,
                        height: picture.height,
                    };
                    let done = sink.push_frame(emitted, &pic, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
        }
        codec if is_intra_only_mp4_codec(codec) => {
            let sample_limit = video.sizes.len().min(max_end);
            for index in 0..sample_limit {
                if sink.is_done() {
                    break;
                }
                if !sink.needs_frame(index) {
                    emitted += 1;
                    continue;
                }
                let sample = mp4::read_sample(&mut file, video, index)?;
                let pic = decode_intra_mp4_sample_yuv420(codec, &sample, video, source)?;
                let done = sink.push_frame(emitted, &pic, &mut write_audio)?;
                emitted += 1;
                if done {
                    break;
                }
            }
        }
        other => {
            return Err(format!(
                "The MP4 video codec {other} cannot be re-encoded for cutting"
            ))
        }
    }

    sink.verify_complete(emitted)
}

/// Streams a Matroska H.264/HEVC source frame-by-frame into `plans` under a
/// memory budget lease without materializing a full-video RGB24 vector.
fn reencode_matroska_plans_streaming(
    source: &Path,
    scan: &Scan,
    plans: &[&CutPlan],
    audio_kbps: u32,
) -> R<()> {
    let packets = crate::legacy_footage::matroska_video_packets(source)?;
    let width = packets.width;
    let height = packets.height;
    let fps = scan.timing.fps;
    let fps_pair = (
        u32::try_from(fps.num()).map_err(|_| "Picture rate overflows")?,
        u32::try_from(fps.den()).map_err(|_| "Picture rate overflows")?,
    );

    let (audio_track_count, audio_budget_bytes, max_audio_peak) =
        match crate::legacy_footage::probe_matroska_precision_index(source) {
            Ok(idx) => {
                let total_pcm: u64 = idx.audio_track_estimated_bytes.iter().copied().sum();
                let max_overhead = idx
                    .audio_track_decode_peak_bytes
                    .iter()
                    .zip(idx.audio_track_estimated_bytes.iter())
                    .map(|(&peak, &pcm)| peak.saturating_sub(pcm))
                    .max()
                    .unwrap_or(0);
                let max_peak = idx
                    .audio_track_decode_peak_bytes
                    .iter()
                    .copied()
                    .max()
                    .unwrap_or(0);
                (
                    idx.audio_tracks,
                    total_pcm.saturating_add(max_overhead),
                    max_peak,
                )
            }
            Err(_) => (0, 0, 0),
        };
    let packet_bytes: u64 = packets.packets.iter().map(|p| p.len() as u64).sum();
    let yuv420_bytes = (width as u64)
        .saturating_mul(height as u64)
        .saturating_add(
            (width as u64 / 2)
                .saturating_mul(height as u64 / 2)
                .saturating_mul(2),
        )
        .max(1);
    let video_work = yuv420_bytes.saturating_mul((REORDER_WINDOW as u64) + 6);
    let _cut_lease = reserve_cut_budget(
        packet_bytes
            .saturating_add(video_work)
            .saturating_add(audio_budget_bytes),
    )?;

    // Decode Matroska audio tracks under the active budget limit, crediting
    // back the audio reservation already accounted for in `_cut_lease`.
    let audio_limit = active_audio_budget_limit().map(|h| h.saturating_add(max_audio_peak));
    let mut audio_tracks: Vec<Soundtrack> = Vec::with_capacity(audio_track_count);
    for idx in 0..audio_track_count {
        let (track, _, _) =
            crate::legacy_footage::read_matroska_audio_track(source, idx, audio_limit)?;
        audio_tracks.push(track);
    }
    let audio_specs: Vec<AudioTrackSpec> = audio_tracks
        .iter()
        .map(|track| {
            let rate = aac_target_rate(track.sample_rate);
            let enc = crate::media_pipeline::aac::AacEncoder::new(
                rate,
                track.channels as u16,
                audio_kbps,
            );
            AudioTrackSpec::aac(
                &track.name,
                track.language,
                enc.sample_rate,
                enc.channels,
                enc.audio_specific_config(),
            )
        })
        .collect();

    let mut sink =
        SegmentStreamSink::new(plans, width, height, fps_pair, &audio_specs)?;
    let mut write_audio = |writer: &mut Mp4Writer,
                           ids: &[usize],
                           start: usize,
                           end: usize|
     -> R<()> {
        for (sound, &tid) in audio_tracks.iter().zip(ids.iter()) {
            write_soundtrack_slice_to_writer(
                sound,
                start,
                end,
                fps,
                audio_kbps,
                writer,
                tid,
            )?;
        }
        Ok(())
    };

    let mut emitted = 0usize;
    match packets.codec.as_str() {
        "V_MPEG4/ISO/AVC" => {
            if packets.packets.is_empty() {
                return Err("The Matroska video track has no samples".to_owned());
            }
            let mut display_of = vec![0usize; packets.packets.len()];
            for (ordinal, &decode_index) in packets.display_to_decode.iter().enumerate() {
                if decode_index < display_of.len() {
                    display_of[decode_index] = ordinal;
                }
            }
            let mut decoder = if packets.config.is_empty() {
                crate::media_pipeline::h264::BaselineH264Decoder::from_annexb(&packets.packets[0])?
            } else {
                crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&packets.config)?
            };
            let mut window = YuvReorderWindow::new();
            for index in 0..packets.packets.len() {
                if sink.is_done() {
                    break;
                }
                let decoded = decoder.decode_avcc_sample(&packets.packets[index])?;
                let pic = h264_frame_to_yuv420p(decoded);
                let key = i64::try_from(display_of[index]).unwrap_or(i64::MAX);
                for ready in window.push(key, index as u64, pic) {
                    let done = sink.push_frame(emitted, &ready, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
            if !sink.is_done() {
                for ready in window.drain() {
                    let done = sink.push_frame(emitted, &ready, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
        }
        "V_MPEGH/ISO/HEVC" => {
            let mut decoder =
                crate::legacy_footage::hevc::dec::HvccStreamDecoder::from_hvcc(&packets.config)?;
            for pkt in &packets.packets {
                if sink.is_done() {
                    break;
                }
                for frame in decoder.push_sample(pkt)? {
                    let pic = Yuv420Picture {
                        y: frame.y,
                        u: frame.u,
                        v: frame.v,
                        width: frame.width,
                        height: frame.height,
                    };
                    let done = sink.push_frame(emitted, &pic, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
            if !sink.is_done() {
                for frame in decoder.flush() {
                    let pic = Yuv420Picture {
                        y: frame.y,
                        u: frame.u,
                        v: frame.v,
                        width: frame.width,
                        height: frame.height,
                    };
                    let done = sink.push_frame(emitted, &pic, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
        }
        "V_VP8" => {
            if packets.packets.is_empty() {
                return Err("The Matroska video track has no samples".to_owned());
            }
            let mut display_of = vec![0usize; packets.packets.len()];
            for (ordinal, &decode_index) in packets.display_to_decode.iter().enumerate() {
                if decode_index < display_of.len() {
                    display_of[decode_index] = ordinal;
                }
            }
            let mut window = YuvReorderWindow::new();
            for index in 0..packets.packets.len() {
                if sink.is_done() {
                    break;
                }
                let (width, height, y, u, v) =
                    crate::media_pipeline::vp8::decode_vp8_keyframe(&packets.packets[index])?;
                let pic = Yuv420Picture {
                    y,
                    u,
                    v,
                    width,
                    height,
                };
                let key = i64::try_from(display_of[index]).unwrap_or(i64::MAX);
                for ready in window.push(key, index as u64, pic) {
                    let done = sink.push_frame(emitted, &ready, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
            if !sink.is_done() {
                for ready in window.drain() {
                    let done = sink.push_frame(emitted, &ready, &mut write_audio)?;
                    emitted += 1;
                    if done {
                        break;
                    }
                }
            }
        }
        other => {
            return Err(format!(
                "The Matroska video codec {other} cannot be re-encoded for cutting"
            ))
        }
    }

    sink.verify_complete(emitted)
}

/// Budget-accounted legacy fallback for container formats without a streaming
/// decoder (AVI, MPEG-PS, etc.): reserves the full RGB24 clip + encoder working
/// set against the memory budget BEFORE decoding and streams frames into each
/// segment without cloning segment slices.
fn reencode_legacy_plans_budgeted(
    source: &Path,
    scan: &Scan,
    plans: &[&CutPlan],
    audio_kbps: u32,
) -> R<()> {
    let width = scan.timing.width;
    let height = scan.timing.height;
    let rgb_frame_bytes = (width as u64)
        .saturating_mul(height as u64)
        .saturating_mul(3)
        .max(1);
    let yuv420_bytes = (width as u64)
        .saturating_mul(height as u64)
        .saturating_add(
            (width as u64 / 2)
                .saturating_mul(height as u64 / 2)
                .saturating_mul(2),
        )
        .max(1);
    let estimated_clip_bytes = scan
        .frames
        .saturating_mul(rgb_frame_bytes)
        .saturating_add(yuv420_bytes.saturating_mul(5));
    let _cut_lease = reserve_cut_budget(estimated_clip_bytes)?;

    let clip = crate::footage::read(source)?;
    let fps = scan.timing.fps;
    let audio_specs: Vec<AudioTrackSpec> = clip
        .audio
        .iter()
        .map(|track| {
            let rate = aac_target_rate(track.sample_rate);
            let enc = crate::media_pipeline::aac::AacEncoder::new(
                rate,
                track.channels as u16,
                audio_kbps,
            );
            AudioTrackSpec::aac(
                &track.name,
                track.language,
                enc.sample_rate,
                enc.channels,
                enc.audio_specific_config(),
            )
        })
        .collect();
    let mut sink = SegmentStreamSink::new(
        plans,
        clip.width,
        clip.height,
        clip.fps,
        &audio_specs,
    )?;
    let mut write_audio = |writer: &mut Mp4Writer,
                           ids: &[usize],
                           start: usize,
                           end: usize|
     -> R<()> {
        for (sound, &tid) in clip.audio.iter().zip(ids.iter()) {
            write_soundtrack_slice_to_writer(
                sound,
                start,
                end,
                fps,
                audio_kbps,
                writer,
                tid,
            )?;
        }
        Ok(())
    };
    let mut emitted = 0usize;
    for (idx, rgb) in clip.frames.iter().enumerate() {
        if sink.is_done() {
            break;
        }
        if !sink.needs_frame(idx) {
            emitted += 1;
            continue;
        }
        let pic = rgb24_frame_to_yuv420p(rgb, clip.width, clip.height)?;
        let done = sink.push_frame(emitted, &pic, &mut write_audio)?;
        emitted += 1;
        if done {
            break;
        }
    }
    sink.verify_complete(emitted)
}

/// Dispatches streaming/budget-accounted re-encoding across all non-copied cut
/// plans in one pass.
fn reencode_plans_budgeted(
    source: &Path,
    scan: &Scan,
    plans: &[&CutPlan],
    audio_kbps: u32,
) -> R<()> {
    let mp4_alias = source.extension().is_some_and(|ext| {
        ["mov", "m4v", "3gp", "3g2"]
            .iter()
            .any(|alias| ext.eq_ignore_ascii_case(alias))
    });
    let kind = crate::media_pipeline::source::detect(source)?;
    if matches!(kind, crate::media_pipeline::source::SourceKind::Mp4)
        || (mp4_alias && mp4::read_tracks(source).is_ok())
    {
        reencode_mp4_plans_streaming(source, scan, plans, audio_kbps)
    } else if matches!(kind, crate::media_pipeline::source::SourceKind::Matroska) {
        reencode_matroska_plans_streaming(source, scan, plans, audio_kbps)
    } else {
        reencode_legacy_plans_budgeted(source, scan, plans, audio_kbps)
    }
}

/// Attempts a fast lossless stream-copy of sample range `[plan.start..plan.end)`
/// from a clean MP4 source into `plan`'s exclusively created staging file with
/// optional `chpl` chapters and zero non-playback metadata. Returns `Ok(true)`
/// if stream-copied, `Ok(false)` if the caller should use the frame-accurate
/// streaming re-encode path.
fn try_stream_copy_mp4_range(source: &Path, plan: &CutPlan) -> R<bool> {
    let start = plan.start;
    let end = plan.end;
    let chapters = &plan.markers;
    let Ok(tracks) = mp4::read_tracks(source) else {
        return Ok(false);
    };
    let Some(video) = tracks.iter().find(|t| t.is_video()) else {
        return Ok(false);
    };
    if !matches!(video.codec.as_str(), "avc1" | "avc3" | "hvc1" | "hev1")
        || video.avcc_record.is_empty()
        || video.composition_offsets.iter().any(|&o| o != 0)
        || video.timescale == 0
        || video.sample_delta == 0
        || video.sample_durations.iter().any(|&d| d != video.sample_delta)
        || start >= end
        || end > video.sizes.len()
    {
        return Ok(false);
    }

    // Every sample is a keyframe when `sync_samples` is empty; otherwise `start`
    // must be a verified keyframe sample so the segment starts cleanly.
    let is_key = |idx: usize| -> bool {
        if video.sync_samples.is_empty() {
            true
        } else {
            let one_based = (idx + 1) as u32;
            video.sync_samples.binary_search(&one_based).is_ok()
                || video.sync_samples.contains(&one_based)
        }
    };
    if !is_key(start) {
        return Ok(false);
    }

    // Verify all audio tracks are copyable and align cleanly on this span.
    let mut audio_plans: Vec<(&Mp4Track, std::ops::Range<usize>)> = Vec::new();
    for sound in tracks.iter().filter(|t| &t.handler == b"soun") {
        if !matches!(sound.codec.as_str(), "mp4a" | "ac-3")
            || (sound.codec == "mp4a"
                && crate::media_pipeline::aac_lc::validate_aac_lc_config(sound.aac_config())
                    .is_err())
            || sound.sample_delta == 0
            || sound.timescale == 0
            || sound.sample_durations.iter().any(|&d| d != sound.sample_delta)
        {
            return Ok(false);
        }
        let boundary = |frame: usize| -> Option<usize> {
            let ticks = (frame as u128) * (video.sample_delta as u128) * (sound.timescale as u128);
            let period = (video.timescale as u128) * (sound.sample_delta as u128);
            if period == 0 || ticks % period != 0 {
                return None;
            }
            usize::try_from(ticks / period)
                .ok()
                .filter(|&i| i <= sound.sizes.len())
        };
        let (Some(lo), Some(hi)) = (boundary(start), boundary(end)) else {
            return Ok(false);
        };
        audio_plans.push((sound, lo..hi));
    }

    // Account for stream-copy working sample buffer against the memory budget.
    let max_video_sample = video.sizes[start..end]
        .iter()
        .map(|&s| u64::from(s))
        .max()
        .unwrap_or(0);
    let max_audio_sample = audio_plans
        .iter()
        .filter_map(|(t, r)| t.sizes[r.clone()].iter().map(|&s| u64::from(s)).max())
        .max()
        .unwrap_or(0);
    let _copy_lease = reserve_cut_budget(
        max_video_sample
            .saturating_add(max_audio_sample)
            .saturating_add(64 * 1024),
    )?;

    let mut input = fs::File::open(source).map_err(|e| e.to_string())?;
    let fps = (video.timescale / video.sample_delta).max(1);
    let staging_file = plan
        .staging_file
        .borrow_mut()
        .take()
        .ok_or_else(|| {
            format!(
                "The scene_cut staging handle for {} was already consumed",
                plan.name
            )
        })?;
    let mut writer = Mp4Writer::create_with_file(
        &plan.staging,
        staging_file,
        video.width,
        video.height,
        fps,
        &MediaTags::default(),
        chapters,
    )?;
    writer.set_picture_rate(video.timescale, video.sample_delta)?;
    let sample_fourcc: [u8; 4] = video
        .codec
        .as_bytes()
        .try_into()
        .unwrap_or(*b"avc1");
    let config_fourcc = if matches!(video.codec.as_str(), "hvc1" | "hev1") {
        *b"hvcC"
    } else {
        *b"avcC"
    };
    writer.set_video_codec(sample_fourcc, config_fourcc, video.avcc_record.clone());
    if let Some((p, t, m, f)) = video.color_nclx {
        writer.set_color_info(p, t, m, f);
    }
    for index in start..end {
        let sample = mp4::read_sample(&mut input, video, index)?;
        writer.write_video_sample(&sample, is_key(index))?;
    }
    for (track, range) in audio_plans {
        let spec = if track.is_ac3 {
            AudioTrackSpec::ac3(&track.name, track.language, track.sample_rate, track.channels)
        } else {
            AudioTrackSpec::aac(
                &track.name,
                track.language,
                track.sample_rate,
                track.channels,
                track.audio_specific_config,
            )
        };
        let id = writer.add_audio(spec);
        writer.set_audio_frame_samples(id, track.sample_delta);
        for index in range {
            let sample = mp4::read_sample(&mut input, track, index)?;
            writer.write_audio_sample(id, &sample)?;
        }
    }
    writer.finish()?;
    Ok(true)
}

/// Builds Nero `chpl` chapter spans for the detected scenes.
fn mp4_chapter_markers(chapters: &[Chapter], fps: Rational) -> Vec<MarkerSpan> {
    chapters
        .iter()
        .map(|chapter| MarkerSpan {
            start_ms: frame_to_ms(fps, chapter.start),
            end_ms: frame_to_ms(fps, chapter.end),
            kind: MarkerKind::Chapter,
            label: format!("Scene {}", chapter.index + 1),
        })
        .collect()
}

/// Runs the `cut` action: writes real playable media files split by detected
/// scenes (`cut_mode = "segments"`) or a single chaptered cut MP4
/// (`cut_mode = "chaptered"`), using lossless stream-copy where keyframes
/// align and single-pass, memory-budgeted streaming re-encoding otherwise,
/// with atomic staged publishing and playback-only metadata hygiene.
fn cut_media(scan: &Scan, settings: &Settings) -> R<Value> {
    let destination = settings
        .output
        .as_deref()
        .ok_or("The scene_cut field output is required")?;
    refuse_parent_traversal(destination, "output")?;
    if destination == settings.source.as_path() {
        return Err("The scene_cut output must not match the source".to_owned());
    }
    let bitrate = u32::try_from(settings.bitrate_kbps)
        .map_err(|_| "The scene_cut field bitrate_kbps overflows".to_owned())?;
    let fps = scan.timing.fps;

    struct CutSpec {
        index: u32,
        name: String,
        target: PathBuf,
        start: usize,
        end: usize,
        markers: Vec<MarkerSpan>,
    }

    let mut specs: Vec<CutSpec> = Vec::new();
    let mut targets: Vec<PathBuf> = Vec::new();

    if settings.cut_mode == "chaptered" {
        let target = if destination
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("mp4"))
        {
            if let Some(parent) = destination.parent() {
                if !parent.as_os_str().is_empty() && !parent.is_dir() {
                    fs::create_dir_all(parent).map_err(|e| {
                        format!("The scene_cut output folder could not be created: {e}")
                    })?;
                }
            }
            destination.to_path_buf()
        } else {
            if !destination.is_dir() {
                fs::create_dir_all(destination).map_err(|e| {
                    format!(
                        "The scene_cut output {} could not be created: {e}",
                        destination.display()
                    )
                })?;
            }
            let stem = settings
                .source
                .file_stem()
                .map(|n| n.to_string_lossy().into_owned())
                .filter(|n| !n.is_empty())
                .unwrap_or_else(|| "source".to_owned());
            destination.join(format!("{stem}_cut.mp4"))
        };
        if target == settings.source {
            return Err("The scene_cut output must not match the source".to_owned());
        }
        let name = target_display(&target);
        let end = usize::try_from(scan.frames).map_err(|_| "Frame count overflow")?;
        targets.push(target.clone());
        specs.push(CutSpec {
            index: 1,
            name,
            target,
            start: 0,
            end,
            markers: mp4_chapter_markers(&scan.chapters, fps),
        });
    } else {
        if !destination.is_dir() {
            fs::create_dir_all(destination).map_err(|error| {
                format!(
                    "The scene_cut output {} could not be created: {error}",
                    destination.display()
                )
            })?;
        }
        let digits = if scan.chapters.len() >= 1000 { 4 } else { 3 };
        for chapter in &scan.chapters {
            let start = usize::try_from(chapter.start).map_err(|_| "Frame index overflow")?;
            let end = usize::try_from(chapter.end).map_err(|_| "Frame index overflow")?;
            if start >= end {
                continue;
            }
            let name = format!("scene_{:0width$}.mp4", chapter.index + 1, width = digits);
            let target = destination.join(&name);
            if target == settings.source {
                return Err("The scene_cut output must not match the source".to_owned());
            }
            targets.push(target.clone());
            specs.push(CutSpec {
                index: chapter.index + 1,
                name,
                target,
                start,
                end,
                markers: Vec::new(),
            });
        }
    }

    check_targets_writable(&targets, settings.overwrite)?;

    let mut plans: Vec<CutPlan> = Vec::with_capacity(specs.len());
    for spec in specs {
        let parent = spec
            .target
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(Path::new("."));
        let (staging, file) = match create_unique_sibling_file(parent, &spec.name, "staging") {
            Ok(pair) => pair,
            Err(error) => {
                for prev in &plans {
                    prev.staging_file.borrow_mut().take();
                    let _ = fs::remove_file(&prev.staging);
                }
                return Err(error);
            }
        };
        plans.push(CutPlan {
            video: VideoPlan::Bitrate(bitrate),
            index: spec.index,
            name: spec.name,
            target: spec.target,
            staging,
            staging_file: RefCell::new(Some(file)),
            start: spec.start,
            end: spec.end,
            markers: spec.markers,
        });
    }

    let mut methods: Vec<&'static str> = vec!["reencode"; plans.len()];
    let mut need_reencode: Vec<usize> = Vec::new();

    let write_outcome: R<()> = (|| {
        for (idx, plan) in plans.iter().enumerate() {
            let copied = if settings.stream_copy {
                try_stream_copy_mp4_range(&settings.source, plan)?
            } else {
                false
            };
            if copied {
                methods[idx] = "stream_copy";
            } else {
                need_reencode.push(idx);
            }
        }
        if !need_reencode.is_empty() {
            let reencode_refs: Vec<&CutPlan> = need_reencode.iter().map(|&i| &plans[i]).collect();
            reencode_plans_budgeted(&settings.source, scan, &reencode_refs, bitrate / 8)?;
        }
        Ok(())
    })();

    if let Err(err) = write_outcome {
        for plan in &plans {
            plan.staging_file.borrow_mut().take();
            let _ = fs::remove_file(&plan.staging);
        }
        return Err(err);
    }

    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(plans.len());
    let mut exports: Vec<(String, u64)> = Vec::with_capacity(plans.len());
    let mut segments: Vec<CutSegmentOutput> = Vec::with_capacity(plans.len());
    for (idx, plan) in plans.iter().enumerate() {
        let bytes = fs::metadata(&plan.staging)
            .map_err(|e| e.to_string())?
            .len();
        staged.push((plan.staging.clone(), plan.target.clone()));
        exports.push((plan.name.clone(), bytes));
        let frames = plan.end.saturating_sub(plan.start) as u64;
        segments.push(CutSegmentOutput {
            index: plan.index,
            file: plan.name.clone(),
            path: plan.target.clone(),
            first_frame: plan.start as u64,
            last_frame: (plan.end as u64).saturating_sub(1),
            frames,
            bytes,
            method: methods[idx],
        });
    }

    commit_staged(&staged)?;
    Ok(report_json(scan, settings, &exports, &segments))
}

// ---------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------

/// The settings one scan ran with, as the JSON the report carries.
fn settings_json(settings: &Settings) -> Value {
    let mut map = Map::new();
    map.insert("action".into(), json!(settings.action));
    map.insert("workers".into(), json!(settings.workers));
    map.insert("max_frames".into(), json!(settings.max_frames));
    map.insert("histogram_bins".into(), json!(settings.histogram_bins));
    map.insert("block_size".into(), json!(settings.block_size));
    map.insert("block_delta".into(), json!(settings.block_delta));
    map.insert(
        "block_change_percent".into(),
        json!(settings.block_change_percent),
    );
    map.insert("adaptive_window".into(), json!(settings.adaptive_window));
    map.insert(
        "cut_margin_percent".into(),
        json!(settings.cut_margin_percent),
    );
    map.insert("cut_gap_frames".into(), json!(settings.cut_gap_frames));
    map.insert("black_threshold".into(), json!(settings.black_threshold));
    map.insert("black_spread".into(), json!(settings.black_spread));
    map.insert("black_min_frames".into(), json!(settings.black_min_frames));
    map.insert("freeze_threshold".into(), json!(settings.freeze_threshold));
    map.insert(
        "freeze_min_frames".into(),
        json!(settings.freeze_min_frames),
    );
    if settings.action == "cut" {
        map.insert("cut_mode".into(), json!(settings.cut_mode));
        map.insert("bitrate_kbps".into(), json!(settings.bitrate_kbps));
        map.insert("stream_copy".into(), json!(settings.stream_copy));
    }
    Value::Object(map)
}

/// The complete result of one scan as one JSON document: the source, its
/// clock, the cuts, the chapters, the black runs and the freeze runs, the
/// settings the scan ran with, the files exported, and any cut media segments.
fn report_json(
    scan: &Scan,
    settings: &Settings,
    exports: &[(String, u64)],
    segments: &[CutSegmentOutput],
) -> Value {
    let fps = scan.timing.fps;
    let timebase = Timebase::new(fps);
    let mut out = json!({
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
    });
    if !segments.is_empty() || settings.action == "cut" {
        out["segments"] = json!(segments
            .iter()
            .map(|seg| json!({
                "index": seg.index,
                "file": seg.file,
                "path": seg.path.display().to_string(),
                "first_frame": seg.first_frame,
                "last_frame": seg.last_frame,
                "frames": seg.frames,
                "start_timecode": timecode_text(fps, seg.first_frame),
                "end_timecode": timecode_text(fps, seg.last_frame),
                "bytes": seg.bytes,
                "method": seg.method,
            }))
            .collect::<Vec<_>>());
    }
    out
}

/// Runs the `analyze` action: the scan and its report, no files written.
fn analyse(scan: &Scan, settings: &Settings) -> Value {
    report_json(scan, settings, &[], &[])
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
    let report = report_json(scan, settings, &[], &[]);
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
    Ok(report_json(scan, settings, &written, &[]))
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Runs the operation on one request: the scan, the detection, and the
/// report, sidecar export, or real media cut the action names.
pub fn operation(input: &Value) -> R<Value> {
    let fields = input
        .as_object()
        .ok_or_else(|| "The scene_cut request must be an object".to_owned())?;
    let settings = settings_from(fields, true)?;
    let probe = probe_source(&settings.source)?;
    let scan = run_scan(probe, &settings)?;
    match settings.action.as_str() {
        "analyze" => Ok(analyse(&scan, &settings)),
        "export" => export(&scan, &settings),
        "cut" => cut_media(&scan, &settings),
        other => Err(format!("Unknown scene_cut action {other}")),
    }
}
