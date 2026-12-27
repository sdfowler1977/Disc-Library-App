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

use crate::audio_mastering::Soundtrack;
use crate::disc::R;
use crate::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Track, Mp4Writer};
use crate::media_pipeline::types::{MarkerKind, MarkerSpan, MediaTags};
use crate::timeline_edl::{Edl, EdlEvent, Rational, Timebase, Timecode};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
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
/// The largest picture block edge the block grid accepts.
pub const MAX_BLOCK_EDGE: u64 = 128;
/// The largest luma histogram resolution: one bin per luma level.
pub const MAX_HISTOGRAM_BINS: u64 = 256;
/// The smallest luma histogram resolution.
pub const MIN_HISTOGRAM_BINS: u64 = 4;
/// The smallest rolling window of pair measurements.
pub const MIN_ADAPTIVE_WINDOW: u64 = 2;
/// The largest rolling window of pair measurements.
pub const MAX_ADAPTIVE_WINDOW: u64 = 4096;
/// The largest cut margin expressed as a percentage.
pub const MAX_CUT_MARGIN_PERCENT: u64 = 10_000;
/// The largest run length a duration gate may name.
pub const MAX_RUN_FRAMES: u64 = 1_000_000;
/// The largest worker count a non-YOLO request may name.
pub const MAX_WORKERS: u64 = 4096;
/// Minimum re-encode video bitrate in kbps for `cut`.
pub const MIN_BITRATE_KBPS: u64 = 1;
/// Maximum re-encode video bitrate in kbps for `cut`.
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
struct Settings {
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

/// Effective maximum worker count: uncapped in YOLO mode, `MAX_WORKERS` in
/// Standard and Performance modes.
fn effective_max_workers() -> u64 {
    if crate::memory_budget::shared_config().mode.is_yolo() {
        u64::MAX
    } else {
        MAX_WORKERS
    }
}

/// Validates one field map against the action it names (or against the full
/// standing-default set when `require_request` is false and no action is named)
/// and reads every value into a [`Settings`].
fn settings_from(fields: &Map<String, Value>, require_request: bool) -> R<Settings> {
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
        action,
        source,
        output,
        overwrite,
        cut_mode,
        bitrate_kbps,
        stream_copy,
        workers: field_u64(fields, "workers", 0, 0, effective_max_workers())?,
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
            MAX_BLOCK_EDGE,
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
            | "m2v1"
            | "mp2v"
            | "jpeg"
            | "mjpa"
            | "mjpg"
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
            | "jpeg"
            | "mjpa"
            | "mjpg"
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
        .saturating_add(retained_result_bytes);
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

/// The number of parallel workers one scan runs: all logical CPU cores when
/// `asked == 0`; when explicit, capped at the core count in Standard/Performance
/// modes and uncapped in YOLO mode.
fn worker_count(asked: u64) -> usize {
    let available = crate::memory_budget::host_cpu_cores();
    if asked == 0 {
        available
    } else if crate::memory_budget::shared_config().mode.is_yolo() {
        usize::try_from(asked).unwrap_or(available).max(1)
    } else {
        (asked as usize).min(available).max(1)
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
    let block_size = settings.block_size as usize;
    let block_delta = settings.block_delta;
    let mut stats: Vec<FrameStat> = Vec::new();
    let mut intra_metrics: Vec<PairMetric> = Vec::new();
    let mut first_pic: Option<(Arc<[u8]>, Arc<[u64]>, usize, usize)> = None;
    let mut prev: Option<DecodedPicture> = None;

    {
        let mut emit = |pic: DecodedPicture| -> R<()> {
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
        "apcn" | "apch" | "apcs" | "apco" | "ap4h" => {
            let decoded = crate::media_pipeline::prores::decode_prores_frame(sample)?;
            let luma: Vec<u8> = decoded
                .y10
                .iter()
                .map(|&v| ((v >> 2).min(255)) as u8)
                .collect();
            Ok((luma, decoded.width, decoded.height))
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
    let block_size = settings.block_size as usize;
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
    let block_size = settings.block_size as usize;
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
    let workers = worker_count(settings.workers);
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
    let in_flight_result_frames = if unit_count > 1 && workers > 1 {
        let max_units_live = (workers.min(unit_count) as u64).saturating_mul(2);
        max_units_live
            .saturating_mul(max_unit_frames)
            .min(planned_frames)
    } else {
        (workers as u64).saturating_mul(2).min(planned_frames)
    };

    let _lease = reserve_scan_budget(
        plane_bytes,
        workers,
        needs_reorder,
        probed.resident_bytes(),
        in_flight_result_frames,
    )?;

    let mut detector = StreamingDetector::new(timing, settings);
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
            } else if let Some(range) = units.into_iter().next() {
                run_single_unit_streaming(workers, settings, &mut detector, |emit| {
                    decode_mp4_range(
                        &settings.source,
                        video,
                        &timing,
                        range,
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
            } else if let Some(range) = units.into_iter().next() {
                run_single_unit_streaming(workers, settings, &mut detector, |emit| {
                    decode_matroska_range(packets, &timing, range, bins, max_cap, emit)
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
            } else if let Some(range) = units.into_iter().next() {
                run_single_unit_streaming(workers, settings, &mut detector, |emit| {
                    decode_legacy_range(clip, &timing, range, bins, emit)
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
    fn new(timing: SourceTiming, settings: &Settings) -> Self {
        let window_size = settings
            .adaptive_window
            .max(MIN_ADAPTIVE_HISTORY as u64) as usize;
        Self {
            timing,
            frames: 0,
            pairs: 0,
            margin: settings.cut_margin_percent,
            window_size,
            gap: settings.cut_gap_frames,
            block_change_floor: settings.block_change_percent,
            histogram_window: VecDeque::with_capacity(window_size),
            delta_window: VecDeque::with_capacity(window_size),
            block_window: VecDeque::with_capacity(window_size),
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
        let candidate = speaks && {
            let (hist_mean, hist_spread) =
                mean_and_spread(self.histogram_window.make_contiguous());
            let (delta_mean, delta_spread) =
                mean_and_spread(self.delta_window.make_contiguous());
            let (block_mean, block_spread) =
                mean_and_spread(self.block_window.make_contiguous());
            let hist_threshold = hist_mean
                .saturating_add(hist_spread.saturating_mul(self.margin) / 100);
            let delta_threshold = delta_mean
                .saturating_add(delta_spread.saturating_mul(self.margin) / 100);
            let block_threshold = block_mean
                .saturating_add(block_spread.saturating_mul(self.margin) / 100)
                .min(99);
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

/// Writes the five export files into the destination folder by a staged
/// publish: the collision check runs before any file is touched, every file
/// is written beside its target first, and a failure part-way through rolls
/// every published file back.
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
                let _ = fs::remove_file(&backup);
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

/// Decodes a source clip into RGB24 frames + audio tracks for frame-accurate
/// scene re-encoding, supporting every MP4 codec `scene_cut` accepts in
/// addition to every format `footage::read` handles.
fn read_clip_for_cut(path: &Path) -> R<crate::footage::Clip> {
    if let Ok(clip) = crate::footage::read(path) {
        return Ok(clip);
    }
    // Handle MP4/MOV codecs that `scene_cut` decodes in-house (ProRes, MPEG-2,
    // MJPEG, PNG) when `footage::read` declines them.
    let tracks = mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("The MP4 source has no video track")?;
    let width = video.width as usize;
    let height = video.height as usize;
    let fps_rat = mp4_frame_rate(video)?;
    let fps = (
        u32::try_from(fps_rat.num()).map_err(|_| "Picture rate overflows")?,
        u32::try_from(fps_rat.den()).map_err(|_| "Picture rate overflows")?,
    );
    let mut file = fs::File::open(path).map_err(|e| e.to_string())?;
    let mut frames = Vec::with_capacity(video.sizes.len());
    match video.codec.as_str() {
        "apcn" | "apch" | "apcs" | "apco" | "ap4h" => {
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                let decoded = crate::media_pipeline::prores::decode_prores_frame(&sample)?;
                let (y, u, v) = decoded.to_yuv420p_8bit();
                frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(
                    &y,
                    &u,
                    &v,
                    decoded.width,
                    decoded.height,
                )?);
            }
        }
        "m2v1" | "mp2v" => {
            let mut decoder = crate::media_pipeline::mpeg2::Mpeg2Reader::new();
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                decoder.push(&sample);
                for picture in decoder.next_pictures()? {
                    frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(
                        &picture.y,
                        &picture.cb,
                        &picture.cr,
                        picture.width,
                        picture.height,
                    )?);
                }
            }
            decoder.finish();
            for picture in decoder.next_pictures()? {
                frames.push(crate::media_pipeline::color::yuv420p_to_rgb24(
                    &picture.y,
                    &picture.cb,
                    &picture.cr,
                    picture.width,
                    picture.height,
                )?);
            }
        }
        "jpeg" | "mjpa" | "mjpg" | "png " => {
            for index in 0..video.sizes.len() {
                let sample = mp4::read_sample(&mut file, video, index)?;
                let (frame, _) = crate::color_scopes::decode_still_picture(path, &sample, false)?;
                let (r, g, b) = frame.to_eight_bit();
                let mut rgb = Vec::with_capacity(frame.width * frame.height * 3);
                for idx in 0..frame.width * frame.height {
                    rgb.push(r[idx]);
                    rgb.push(g[idx]);
                    rgb.push(b[idx]);
                }
                frames.push(rgb);
            }
        }
        other => {
            return Err(format!(
                "The MP4 video codec {other} cannot be re-encoded for cutting"
            ))
        }
    }
    let audio = crate::footage::read_mp4_audio_only(path).unwrap_or_default();
    Ok(crate::footage::Clip {
        width,
        height,
        fps,
        frames,
        audio,
    })
}

/// Slices a decoded `Soundtrack` to the exact frame span `[start_frame..end_frame)`.
fn slice_soundtrack(
    track: &Soundtrack,
    start_frame: u64,
    end_frame: u64,
    fps: Rational,
) -> Soundtrack {
    let fps_num = u128::try_from(fps.num()).unwrap_or(1).max(1);
    let fps_den = u128::try_from(fps.den()).unwrap_or(1);
    let rate = u128::from(track.sample_rate);
    let total_audio_frames = track.frames();
    let start_sample = usize::try_from(
        u128::from(start_frame)
            .saturating_mul(fps_den)
            .saturating_mul(rate)
            / fps_num,
    )
    .unwrap_or(total_audio_frames)
    .min(total_audio_frames);
    let end_sample = usize::try_from(
        u128::from(end_frame)
            .saturating_mul(fps_den)
            .saturating_mul(rate)
            / fps_num,
    )
    .unwrap_or(total_audio_frames)
    .min(total_audio_frames)
    .max(start_sample);
    let channels = track.channels.max(1);
    let mut out = Soundtrack::new(
        track.sample_rate,
        channels,
        track.samples[start_sample * channels..end_sample * channels].to_vec(),
    );
    out.language = track.language;
    out.name = track.name.clone();
    out.source_pcm_bits = track.source_pcm_bits;
    out
}

/// Attempts a fast lossless stream-copy of sample range `[start..end)` from a
/// clean MP4 source into `staging_path` with optional `chpl` chapters and zero
/// non-playback metadata. Returns `Ok(true)` if stream-copied, `Ok(false)` if
/// the caller should use the frame-accurate decoded re-encode path.
fn try_stream_copy_mp4_range(
    source: &Path,
    staging_path: &Path,
    start: usize,
    end: usize,
    chapters: &[MarkerSpan],
) -> R<bool> {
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

    let mut input = fs::File::open(source).map_err(|e| e.to_string())?;
    let fps = (video.timescale / video.sample_delta).max(1);
    let _ = fs::remove_file(staging_path);
    let mut writer = Mp4Writer::create(
        staging_path,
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
/// (`cut_mode = "chaptered"`), with atomic staged publishing and metadata
/// hygiene.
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
        check_targets_writable(&[target.clone()], settings.overwrite)?;
        let parent = target.parent().unwrap_or(Path::new("."));
        let file_name = target_display(&target);
        let staging = parent.join(format!(".scene-cut-staging-{file_name}"));
        let _ = fs::remove_file(&staging);
        let markers = mp4_chapter_markers(&scan.chapters, fps);
        let end_frame = usize::try_from(scan.frames).map_err(|_| "Frame count overflow")?;
        let copied = if settings.stream_copy {
            try_stream_copy_mp4_range(&settings.source, &staging, 0, end_frame, &markers)?
        } else {
            false
        };
        let method = if copied {
            "stream_copy"
        } else {
            let mut clip = read_clip_for_cut(&settings.source)?;
            if clip.frames.len() > end_frame {
                clip.frames.truncate(end_frame);
                clip.audio = clip
                    .audio
                    .iter()
                    .map(|a| slice_soundtrack(a, 0, scan.frames, fps))
                    .collect();
            }
            crate::footage::write_with_chapters(
                &staging,
                &clip,
                bitrate,
                &MediaTags::default(),
                &markers,
            )?;
            "reencode"
        };
        let bytes = fs::metadata(&staging).map_err(|e| e.to_string())?.len();
        commit_staged(&[(staging, target.clone())])?;
        let segment = CutSegmentOutput {
            index: 1,
            file: file_name.clone(),
            path: target,
            first_frame: 0,
            last_frame: scan.frames.saturating_sub(1),
            frames: scan.frames,
            bytes,
            method,
        };
        return Ok(report_json(
            scan,
            settings,
            &[(file_name, bytes)],
            &[segment],
        ));
    }

    // Default `cut_mode = "segments"`: split into one playable MP4 per scene.
    if !destination.is_dir() {
        fs::create_dir_all(destination).map_err(|error| {
            format!(
                "The scene_cut output {} could not be created: {error}",
                destination.display()
            )
        })?;
    }
    let digits = if scan.chapters.len() >= 1000 { 4 } else { 3 };
    let mut plan_entries: Vec<(&Chapter, String, PathBuf, PathBuf)> =
        Vec::with_capacity(scan.chapters.len());
    let mut targets = Vec::with_capacity(scan.chapters.len());
    for chapter in &scan.chapters {
        let name = format!("scene_{:0width$}.mp4", chapter.index + 1, width = digits);
        let target = destination.join(&name);
        if target == settings.source {
            return Err("The scene_cut output must not match the source".to_owned());
        }
        let staging = destination.join(format!(".scene-cut-staging-{name}"));
        targets.push(target.clone());
        plan_entries.push((chapter, name, target, staging));
    }
    check_targets_writable(&targets, settings.overwrite)?;

    let mut decoded_clip: Option<crate::footage::Clip> = None;
    let mut staged: Vec<(PathBuf, PathBuf)> = Vec::with_capacity(plan_entries.len());
    let mut segments: Vec<CutSegmentOutput> = Vec::with_capacity(plan_entries.len());
    let mut exports: Vec<(String, u64)> = Vec::with_capacity(plan_entries.len());

    let write_outcome: R<()> = (|| {
        for (chapter, name, target, staging) in &plan_entries {
            let start = usize::try_from(chapter.start).map_err(|_| "Frame index overflow")?;
            let end = usize::try_from(chapter.end).map_err(|_| "Frame index overflow")?;
            if start >= end {
                continue;
            }
            let _ = fs::remove_file(staging);
            let copied = if settings.stream_copy {
                try_stream_copy_mp4_range(&settings.source, staging, start, end, &[])?
            } else {
                false
            };
            let method = if copied {
                "stream_copy"
            } else {
                if decoded_clip.is_none() {
                    decoded_clip = Some(read_clip_for_cut(&settings.source)?);
                }
                let clip = decoded_clip.as_ref().expect("clip loaded");
                if end > clip.frames.len() {
                    return Err(format!(
                        "Scene {} frame span {}..{} exceeds decoded clip length {}",
                        chapter.index + 1,
                        start,
                        end,
                        clip.frames.len()
                    ));
                }
                let seg_clip = crate::footage::Clip {
                    width: clip.width,
                    height: clip.height,
                    fps: clip.fps,
                    frames: clip.frames[start..end].to_vec(),
                    audio: clip
                        .audio
                        .iter()
                        .map(|a| slice_soundtrack(a, chapter.start, chapter.end, fps))
                        .collect(),
                };
                crate::footage::write_with_tags(staging, &seg_clip, bitrate, &MediaTags::default())?;
                "reencode"
            };
            let bytes = fs::metadata(staging).map_err(|e| e.to_string())?.len();
            staged.push((staging.clone(), target.clone()));
            exports.push((name.clone(), bytes));
            segments.push(CutSegmentOutput {
                index: chapter.index + 1,
                file: name.clone(),
                path: target.clone(),
                first_frame: chapter.start,
                last_frame: chapter.end.saturating_sub(1),
                frames: chapter.end.saturating_sub(chapter.start),
                bytes,
                method,
            });
        }
        Ok(())
    })();

    if let Err(err) = write_outcome {
        for (_, _, _, staging) in &plan_entries {
            let _ = fs::remove_file(staging);
        }
        return Err(err);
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
