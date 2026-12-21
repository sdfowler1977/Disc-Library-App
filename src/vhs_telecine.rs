//! VHS 3:2 telecine detection, inverse telecine (IVTC), and motion-adaptive
//! deinterlacing.
//!
//! A film transferred to 29.97 fps video carries four film pictures across five
//! interlaced video frames (3:2 pulldown): three frames remain progressive and
//! two frames pair fields from neighbouring film pictures, repeating one top
//! field and one bottom field two transitions apart. A 2:2 pulldown repeats
//! every film picture twice.
//!
//! The engine analyses both spatial field parity and temporal field repeats:
//!
//! 1. Each picture is split into its true top (even-line) and bottom (odd-line)
//!    fields so spatial line parity is never inverted.
//! 2. An excess vertical combing detector compares inter-field sawtooth energy
//!    against intra-field vertical detail across 16x16 blocks, separating genuine
//!    interlaced combing from sharp progressive edges and 1-pixel lines.
//! 3. Field matching evaluates current (`c`), previous (`p`), and next (`n`)
//!    field pairings under both top-field-first and bottom-field-first orders
//!    across all five cadence phases, locking onto the true field order even
//!    when container or bitstream flags are absent or misleading.
//! 4. Hard 3:2 telecine is reconstructed via exact field matching (with
//!    motion-adaptive post-process deinterlacing on any orphaned boundary
//!    field) followed by 1-in-5 duplicate decimation, reducing frame count by
//!    4/5 and outputting exact 24000/1001 fps progressive film pictures.
//! 5. Soft 3:2 telecine (MPEG-2 repeat-first-field flags on progressive film
//!    pictures) preserves every film picture and sets the exact film clock.
//! 6. Mixed cadence reconstructs film cycles at 24000/1001 and deinterlaces
//!    non-cadence runs at the source rate under one exact common timescale.
//! 7. Every audio track is preserved from MP4 (AAC, AC-3, MP2) and MPEG-2
//!    Program Streams / VOB (AC-3 passthrough, MP2 decoded natively to AAC-LC),
//!    ordered stably with English first.

use serde_json::{json, Value};
use std::path::Path;
use std::thread;

use crate::media_pipeline::aac::{self, AacEncoder, AacPcmStream};
use crate::media_pipeline::aac_lc;
use crate::media_pipeline::analysis;
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::deinterlace::{Deinterlacer, OutputMode, Parity};
use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::mp2;
use crate::media_pipeline::mp4::{self, AudioCodec, AudioTrackSpec, Mp4Writer};
use crate::media_pipeline::mpeg2::Mpeg2Reader;
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::source::{self, SourceKind};
use crate::media_pipeline::types::{MediaTags, MemoryPolicy};
use crate::media_pipeline::{ac3, metadata};

type R<T> = Result<T, String>;

/// Floor difference below which two readings of the same field match despite
/// tape or codec noise.
const REPEAT_THRESHOLD: f64 = 4.0;

/// The mode the operation runs under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TelecineMode {
    /// Measure the cadence from the source and act on what is measured.
    #[default]
    Auto,
    /// Force inverse telecine whenever a cadence is present (or deinterlace if
    /// no cadence exists).
    ForceIvtc,
    /// Force motion-adaptive deinterlacing regardless of measured cadence.
    ForceDeinterlace,
    /// Carry the source pictures through without rebuilding.
    Passthrough,
}

impl TelecineMode {
    /// Parse a telecine mode key.
    pub fn parse(key: &str) -> R<Self> {
        match key.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "ivtc" | "force_ivtc" | "inverse_telecine" => Ok(Self::ForceIvtc),
            "force_deinterlace" | "deinterlace" => Ok(Self::ForceDeinterlace),
            "passthrough" | "pass_through" | "none" => Ok(Self::Passthrough),
            other => Err(format!("Unknown telecine mode {other:?}")),
        }
    }

    /// Human-readable label for the mode.
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::ForceIvtc => "Force inverse telecine",
            Self::ForceDeinterlace => "Force deinterlace",
            Self::Passthrough => "Passthrough",
        }
    }

    /// Serialised key for the mode.
    pub fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ForceIvtc => "force_ivtc",
            Self::ForceDeinterlace => "force_deinterlace",
            Self::Passthrough => "passthrough",
        }
    }
}

/// Requested field order, or automatic measurement.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FieldOrderPreference {
    /// Measure the field order from cadence, flags, or field continuity.
    #[default]
    Auto,
    /// Treat the top field (even lines) as temporally first.
    TopFieldFirst,
    /// Treat the bottom field (odd lines) as temporally first.
    BottomFieldFirst,
}

impl FieldOrderPreference {
    /// Parse a field order preference key.
    pub fn parse(key: &str) -> R<Self> {
        match key.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "tff" | "top" | "top_first" => Ok(Self::TopFieldFirst),
            "bff" | "bottom" | "bottom_first" => Ok(Self::BottomFieldFirst),
            other => Err(format!("Unknown field order {other:?}")),
        }
    }
}

/// Detected temporal cadence of a source.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Cadence {
    /// Progressive frames without interlacing or pulldown.
    #[default]
    Progressive,
    /// Native interlaced fields without film pulldown.
    Interlaced,
    /// Three-to-two telecine: four film pictures carried across five video frames.
    Telecine32,
    /// Two-to-two pulldown: every film picture duplicated across two frames.
    Pulldown22,
    /// Mixed film telecine and native interlaced sections.
    Mixed,
}

impl Cadence {
    /// Human-readable label for the cadence.
    pub fn label(self) -> &'static str {
        match self {
            Self::Progressive => "Progressive",
            Self::Interlaced => "Interlaced",
            Self::Telecine32 => "Three-to-two telecine",
            Self::Pulldown22 => "Two-to-two pulldown",
            Self::Mixed => "Mixed cadence",
        }
    }

    /// Serialised key for the cadence.
    pub fn key(self) -> &'static str {
        match self {
            Self::Progressive => "progressive",
            Self::Interlaced => "interlaced",
            Self::Telecine32 => "telecine_32",
            Self::Pulldown22 => "pulldown_22",
            Self::Mixed => "mixed",
        }
    }
}

/// Resolved temporal field order of a source.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldOrder {
    /// Top field (even lines) arrives first temporally.
    TopFieldFirst,
    /// Bottom field (odd lines) arrives first temporally.
    BottomFieldFirst,
}

impl FieldOrder {
    /// Human-readable label for the field order.
    pub fn label(self) -> &'static str {
        match self {
            Self::TopFieldFirst => "Top field first",
            Self::BottomFieldFirst => "Bottom field first",
        }
    }

    /// Serialised key for the field order.
    pub fn key(self) -> &'static str {
        match self {
            Self::TopFieldFirst => "tff",
            Self::BottomFieldFirst => "bff",
        }
    }
}

/// Settings controlling one telecine analysis and reconstruction pass.
#[derive(Debug, Clone)]
pub struct TelecineSettings {
    /// Operating mode.
    pub mode: TelecineMode,
    /// Field order override or auto detection.
    pub field_order: FieldOrderPreference,
    /// When deinterlacing, keep both fields stacked at double height.
    pub bob: bool,
    /// Output H.264 video bitrate in kbps when encoding a finished movie.
    pub bitrate_kbps: u32,
}

impl Default for TelecineSettings {
    fn default() -> Self {
        Self {
            mode: TelecineMode::default(),
            field_order: FieldOrderPreference::default(),
            bob: false,
            bitrate_kbps: 6000,
        }
    }
}

impl TelecineSettings {
    /// Parse telecine settings from a JSON operation request.
    pub fn from_request(request: &Value) -> R<Self> {
        let mut settings = Self::default();
        if let Some(mode) = request.get("mode").and_then(Value::as_str) {
            settings.mode = TelecineMode::parse(mode)?;
        }
        if let Some(order) = request.get("field_order").and_then(Value::as_str) {
            settings.field_order = FieldOrderPreference::parse(order)?;
        }
        if let Some(bob) = request.get("bob").and_then(Value::as_bool) {
            settings.bob = bob;
        }
        if let Some(bitrate) = request.get("bitrate_kbps").and_then(Value::as_u64) {
            if bitrate == 0 {
                return Err("The bitrate must be a positive number".into());
            }
            settings.bitrate_kbps = bitrate.min(u32::MAX as u64) as u32;
        }
        Ok(settings)
    }
}

/// Result of cadence analysis over a decoded picture sequence.
#[derive(Debug, Clone)]
pub struct CadenceReport {
    /// Detected cadence.
    pub cadence: Cadence,
    /// Detected or requested field order.
    pub field_order: Option<FieldOrder>,
    /// Evidence source for the field order decision.
    pub field_order_source: &'static str,
    /// Detected 3:2 phase (0..5) or 2:2 alignment (0..2), when locked from pixels.
    pub cadence_phase: Option<usize>,
    /// Detected MPEG-2 repeat-first-field period and repeat count, when present.
    pub flag_cadence: Option<(usize, usize)>,
    /// Confidence in [0, 1].
    pub confidence: f64,
    /// Number of input pictures analysed.
    pub frame_count: usize,
    /// Fraction of input pictures exhibiting measurable combing.
    pub interlaced_fraction: f64,
    /// Mean excess combing across all input pictures.
    pub mean_combing: f64,
    /// Diagnostic notes describing what was measured.
    pub notes: Vec<String>,
}

/// One decoded 4:2:0 input picture.
#[derive(Debug, Clone)]
pub struct SourceFrame {
    pub width: usize,
    pub height: usize,
    pub luma: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
    pub top_field_first: Option<bool>,
    pub repeat_first_field: bool,
}

/// One reconstructed progressive 4:2:0 output picture.
#[derive(Debug, Clone)]
pub struct ReconstructedFrame {
    pub width: usize,
    pub height: usize,
    pub luma: Vec<u8>,
    pub cb: Vec<u8>,
    pub cr: Vec<u8>,
}

/// Output of one telecine reconstruction pass.
#[derive(Debug, Clone)]
pub struct Reconstruction {
    pub frames: Vec<ReconstructedFrame>,
    pub action: &'static str,
    pub cadence: Cadence,
    pub field_order: Option<FieldOrder>,
    pub output_fps: (u32, u32),
    pub writer_fps: u32,
    pub sample_durations: Vec<u32>,
    pub combing_before: f64,
    pub combing_after: f64,
    pub notes: Vec<String>,
}

// ------------------------------------------------------------ spatial fields

/// Spatial top (even-line) and bottom (odd-line) fields of one picture.
#[derive(Debug, Clone)]
struct SpatialFields {
    top_y: Vec<u8>,
    bot_y: Vec<u8>,
    top_cb: Vec<u8>,
    bot_cb: Vec<u8>,
    top_cr: Vec<u8>,
    bot_cr: Vec<u8>,
}

impl SpatialFields {
    fn first_y(&self, order: FieldOrder) -> &[u8] {
        match order {
            FieldOrder::TopFieldFirst => &self.top_y,
            FieldOrder::BottomFieldFirst => &self.bot_y,
        }
    }

    fn second_y(&self, order: FieldOrder) -> &[u8] {
        match order {
            FieldOrder::TopFieldFirst => &self.bot_y,
            FieldOrder::BottomFieldFirst => &self.top_y,
        }
    }
}

/// Split one plane into even rows (top) and odd rows (bottom).
fn split_plane(plane: &[u8], width: usize, height: usize) -> (Vec<u8>, Vec<u8>) {
    let top_rows = height.div_ceil(2);
    let bot_rows = height / 2;
    let mut top = Vec::with_capacity(width * top_rows);
    let mut bot = Vec::with_capacity(width * bot_rows);
    for line in 0..height {
        let row = &plane[line * width..(line + 1) * width];
        if line % 2 == 0 {
            top.extend_from_slice(row);
        } else {
            bot.extend_from_slice(row);
        }
    }
    (top, bot)
}

/// Split one 4:2:0 frame into spatial top (even) and bottom (odd) fields.
fn split_spatial(frame: &SourceFrame) -> SpatialFields {
    let cw = frame.width / 2;
    let ch = frame.height / 2;
    let (top_y, bot_y) = split_plane(&frame.luma, frame.width, frame.height);
    let (top_cb, bot_cb) = split_plane(&frame.cb, cw, ch);
    let (top_cr, bot_cr) = split_plane(&frame.cr, cw, ch);
    SpatialFields {
        top_y,
        bot_y,
        top_cb,
        bot_cb,
        top_cr,
        bot_cr,
    }
}

/// Interleave top (even) and bottom (odd) field planes into one frame plane,
/// strictly preserving spatial line parity.
fn weave_plane(top: &[u8], bot: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height);
    for line in 0..height {
        let row = line / 2;
        let src = if line % 2 == 0 { top } else { bot };
        let start = row * width;
        out.extend_from_slice(&src[start..start + width]);
    }
    out
}

/// Weave one progressive 4:2:0 frame from a top field source and bottom field
/// source, always placing top fields on even lines and bottom fields on odd
/// lines.
fn weave_fields(
    top_src: &SpatialFields,
    bot_src: &SpatialFields,
    width: usize,
    height: usize,
) -> ReconstructedFrame {
    let cw = width / 2;
    let ch = height / 2;
    ReconstructedFrame {
        width,
        height,
        luma: weave_plane(&top_src.top_y, &bot_src.bot_y, width, height),
        cb: weave_plane(&top_src.top_cb, &bot_src.bot_cb, cw, ch),
        cr: weave_plane(&top_src.top_cr, &bot_src.bot_cr, cw, ch),
    }
}

// ------------------------------------------------------------ comb & diff math

/// Excess vertical combing measurements for one candidate (top, bottom) pair.
#[derive(Debug, Clone, Copy, Default)]
struct CombMetrics {
    /// Mean excess sawtooth energy across interior pixels.
    mean_excess: f64,
    /// Worst block-average excess sawtooth energy across 16x16 (or 8x8) blocks.
    max_block_excess: f64,
    /// Fraction of interior pixels exhibiting strong combing.
    combed_ratio: f64,
}

impl CombMetrics {
    /// Combined score sensitive to both full-frame and localized motion.
    fn score(self) -> f64 {
        self.mean_excess + 0.35 * self.max_block_excess
    }

    /// True when this field pairing shows genuine interlace combing.
    fn is_combed(self) -> bool {
        self.mean_excess >= 1.5 || (self.max_block_excess >= 14.0 && self.combed_ratio >= 0.004)
    }
}

/// Measure excess vertical combing directly on a `(top_y, bot_y)` field pair
/// without allocating a woven frame.
///
/// For each interior scanline `r`, inter-field sawtooth energy
/// `|2*cur - u1 - d1|` is only counted when `cur` is a local vertical extremum
/// (`(cur - u1) * (cur - d1) > 0`), and the same-field vertical curvature
/// `|2*cur - u2 - d2|` is subtracted. Progressive flat areas, gradients, step
/// edges, and 1-pixel horizontal lines score zero; interlaced combing scores
/// strongly positive.
fn comb_metrics_fields(top_y: &[u8], bot_y: &[u8], width: usize, height: usize) -> CombMetrics {
    if width < 4 || height < 6 {
        return CombMetrics::default();
    }
    let blk = if width < 64 || height < 64 { 8 } else { 16 };
    let bx_count = width.div_ceil(blk);
    let by_count = height.div_ceil(blk);
    let mut block_excess = vec![0u64; bx_count * by_count];
    let mut block_pixels = vec![0u32; bx_count * by_count];
    let mut total_excess = 0u64;
    let mut combed_pixels = 0u64;
    let mut total_pixels = 0u64;

    for r in 2..height - 2 {
        let k = r / 2;
        let (u2, u1, cur, d1, d2) = if r % 2 == 0 {
            (
                &top_y[(k - 1) * width..k * width],
                &bot_y[(k - 1) * width..k * width],
                &top_y[k * width..(k + 1) * width],
                &bot_y[k * width..(k + 1) * width],
                &top_y[(k + 1) * width..(k + 2) * width],
            )
        } else {
            (
                &bot_y[(k - 1) * width..k * width],
                &top_y[k * width..(k + 1) * width],
                &bot_y[k * width..(k + 1) * width],
                &top_y[(k + 1) * width..(k + 2) * width],
                &bot_y[(k + 1) * width..(k + 2) * width],
            )
        };
        let by = r / blk;
        for x in 0..width {
            let c = i32::from(cur[x]);
            let du = c - i32::from(u1[x]);
            let dd = c - i32::from(d1[x]);
            let bidx = by * bx_count + (x / blk);
            block_pixels[bidx] += 1;
            if du * dd > 0 {
                let inter = (du + dd).abs();
                let intra = (2 * c - i32::from(u2[x]) - i32::from(d2[x])).abs();
                let excess = (inter - intra).max(0);
                if excess > 0 {
                    total_excess += excess as u64;
                    block_excess[bidx] += excess as u64;
                    if excess >= 20 && du.abs() >= 8 && dd.abs() >= 8 {
                        combed_pixels += 1;
                    }
                }
            }
        }
        total_pixels += width as u64;
    }

    if total_pixels == 0 {
        return CombMetrics::default();
    }
    let mut max_block_excess = 0.0f64;
    for (sum, count) in block_excess.iter().zip(block_pixels.iter()) {
        if *count > 0 {
            let avg = *sum as f64 / f64::from(*count);
            if avg > max_block_excess {
                max_block_excess = avg;
            }
        }
    }
    CombMetrics {
        mean_excess: total_excess as f64 / total_pixels as f64,
        max_block_excess,
        combed_ratio: combed_pixels as f64 / total_pixels as f64,
    }
}

/// Measure excess vertical combing of one full-frame luma plane.
pub fn frame_combing(luma: &[u8], width: usize, height: usize) -> f64 {
    if width < 4 || height < 6 || luma.len() < width * height {
        return 0.0;
    }
    let (top, bot) = split_plane(luma, width, height);
    comb_metrics_fields(&top, &bot, width, height).mean_excess
}

/// Mean absolute difference between two equal-sized planes.
fn plane_mad(left: &[u8], right: &[u8]) -> f64 {
    if left.is_empty() || left.len() != right.len() {
        return f64::from(u32::MAX);
    }
    let mut total = 0u64;
    for (&a, &b) in left.iter().zip(right.iter()) {
        total += u64::from(a.abs_diff(b));
    }
    total as f64 / left.len() as f64
}

fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    values[values.len() / 2]
}

/// Bounded worker count obeying R4 multicore baseline without oversubscription.
fn worker_count(items: usize) -> usize {
    if items < 8 {
        return 1;
    }
    let cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1);
    cores.min(8).min(items / 4).max(1)
}

/// Execute an index-mapped pure function across bounded CPU worker threads with
/// deterministic result assembly.
fn parallel_map<T: Send, F: Fn(usize) -> T + Sync>(len: usize, f: F) -> Vec<T> {
    let workers = worker_count(len);
    if workers <= 1 {
        return (0..len).map(f).collect();
    }
    let chunk_size = len.div_ceil(workers);
    let f_ref = &f;
    let chunks: Vec<Vec<T>> = thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        for worker in 0..workers {
            let start = worker * chunk_size;
            let end = (start + chunk_size).min(len);
            if start >= end {
                continue;
            }
            handles.push(scope.spawn(move || (start..end).map(f_ref).collect::<Vec<T>>()));
        }
        handles
            .into_iter()
            .map(|h| h.join().expect("telecine worker thread completed"))
            .collect()
    });
    let mut out = Vec::with_capacity(len);
    for chunk in chunks {
        out.extend(chunk);
    }
    out
}

// ------------------------------------------------------------ rational clocks

fn gcd(left: u32, right: u32) -> u32 {
    let (mut a, mut b) = (left.max(right), left.min(right));
    while b != 0 {
        let next = a % b;
        a = b;
        b = next;
    }
    a.max(1)
}

fn gcd_u64(left: u64, right: u64) -> u64 {
    let (mut a, mut b) = (left.max(right), left.min(right));
    while b != 0 {
        let next = a % b;
        a = b;
        b = next;
    }
    a.max(1)
}

fn lcm_u64(left: u64, right: u64) -> u64 {
    left / gcd_u64(left, right) * right
}

fn reduce_rate(numerator: u32, denominator: u32) -> (u32, u32) {
    let numerator = numerator.max(1);
    let denominator = denominator.max(1);
    let shared = gcd(numerator, denominator);
    (numerator / shared, denominator / shared)
}

/// Compute one common MP4 writer fps clock and exact sample tick durations so
/// single-rate and mixed-rate outputs preserve exact playback timing.
fn clock_and_ticks(rates: &[(u32, u32)]) -> (u32, Vec<u32>) {
    let mut clock = 1u64;
    for &(numerator, denominator) in rates {
        let (numerator, _) = reduce_rate(numerator, denominator);
        let step = u64::from(numerator) / gcd_u64(u64::from(numerator), 1000);
        clock = lcm_u64(clock, step.max(1));
    }
    let clock = clock.clamp(1, u32::MAX as u64) as u32;
    let ticks = rates
        .iter()
        .map(|&(numerator, denominator)| {
            let (numerator, denominator) = reduce_rate(numerator, denominator);
            let ticks =
                (u64::from(clock) * 1000) * u64::from(denominator) / u64::from(numerator);
            ticks.max(1) as u32
        })
        .collect();
    (clock, ticks)
}

// ------------------------------------------------------------ cadence analysis

/// Candidate field pairings for one input frame under a given temporal field order.
#[derive(Debug, Clone, Copy)]
struct FrameMatches {
    c: CombMetrics,
    p: Option<CombMetrics>,
    n: Option<CombMetrics>,
}

/// Per-order temporal field differences and field-match scores across the clip.
struct OrderEval {
    order: FieldOrder,
    first_diff: Vec<f64>,
    second_diff: Vec<f64>,
    matches: Vec<FrameMatches>,
    repeat_threshold: f64,
    copies: Vec<bool>,
}

/// Result of scoring one 3:2 telecine phase under one field order.
#[derive(Debug, Clone)]
struct Telecine32Lock {
    phase: usize,
    score: f64,
    active_cycles: usize,
    matched_cycles: usize,
    comb_reduction: f64,
    cycle_is_film: Vec<bool>,
    cycle_is_static: Vec<bool>,
}

fn eval_field_matches(
    splits: &[SpatialFields],
    width: usize,
    height: usize,
    order: FieldOrder,
    c_scores: &[CombMetrics],
) -> OrderEval {
    let n = splits.len();
    let transitions = n.saturating_sub(1);
    let diffs: Vec<(f64, f64)> = parallel_map(transitions, |i| {
        let d1 = plane_mad(splits[i].first_y(order), splits[i + 1].first_y(order));
        let d2 = plane_mad(splits[i].second_y(order), splits[i + 1].second_y(order));
        (d1, d2)
    });
    let mut first_diff = Vec::with_capacity(transitions);
    let mut second_diff = Vec::with_capacity(transitions);
    for (d1, d2) in diffs {
        first_diff.push(d1);
        second_diff.push(d2);
    }

    let mut all_diffs = Vec::with_capacity(transitions * 2);
    all_diffs.extend_from_slice(&first_diff);
    all_diffs.extend_from_slice(&second_diff);
    let repeat_threshold = (median(all_diffs) * 0.12).max(REPEAT_THRESHOLD);
    let copies: Vec<bool> = first_diff
        .iter()
        .zip(second_diff.iter())
        .map(|(a, b)| *a < repeat_threshold && *b < repeat_threshold)
        .collect();

    let matches: Vec<FrameMatches> = parallel_map(n, |i| {
        let p = if i > 0 {
            let (top, bot) = match order {
                FieldOrder::TopFieldFirst => (&splits[i].top_y, &splits[i - 1].bot_y),
                FieldOrder::BottomFieldFirst => (&splits[i - 1].top_y, &splits[i].bot_y),
            };
            Some(comb_metrics_fields(top, bot, width, height))
        } else {
            None
        };
        let n_match = if i + 1 < n {
            let (top, bot) = match order {
                FieldOrder::TopFieldFirst => (&splits[i].top_y, &splits[i + 1].bot_y),
                FieldOrder::BottomFieldFirst => (&splits[i + 1].top_y, &splits[i].bot_y),
            };
            Some(comb_metrics_fields(top, bot, width, height))
        } else {
            None
        };
        FrameMatches {
            c: c_scores[i],
            p,
            n: n_match,
        }
    });

    OrderEval {
        order,
        first_diff,
        second_diff,
        matches,
        repeat_threshold,
        copies,
    }
}

/// Evaluate all five 3:2 telecine phases for one field order and return the
/// strongest phase lock.
fn best_telecine32_lock(eval: &OrderEval) -> Telecine32Lock {
    let n = eval.matches.len();
    let cycle_count = n / 5;
    let mut best = Telecine32Lock {
        phase: 0,
        score: 0.0,
        active_cycles: 0,
        matched_cycles: 0,
        comb_reduction: 0.0,
        cycle_is_film: Vec::new(),
        cycle_is_static: Vec::new(),
    };
    if cycle_count == 0 {
        return best;
    }

    for phase in 0..5usize {
        let mut active_cycles = 0usize;
        let mut matched_cycles = 0usize;
        let mut total_before = 0.0f64;
        let mut total_after = 0.0f64;
        let mut cycle_is_film = vec![false; cycle_count];
        let mut cycle_is_static = vec![false; cycle_count];

        for cycle in 0..cycle_count {
            let base = cycle * 5;
            let r1 = base + phase;
            let r2 = base + ((phase + 2) % 5);
            let m1 = base + ((phase + 1) % 5);
            let m2 = base + ((phase + 2) % 5);
            let prog_slots = [
                base + phase,
                base + ((phase + 3) % 5),
                base + ((phase + 4) % 5),
            ];

            let mut other_first = Vec::with_capacity(4);
            let mut other_second = Vec::with_capacity(4);
            for k in 0..5 {
                let idx = base + k;
                if idx >= eval.first_diff.len() {
                    continue;
                }
                if idx != r1 {
                    other_first.push(eval.first_diff[idx]);
                }
                if idx != r2 {
                    other_second.push(eval.second_diff[idx]);
                }
            }
            let base_first = median(other_first);
            let base_second = median(other_second);
            let max_comb = (base..base + 5)
                .map(|i| eval.matches[i].c.score())
                .fold(0.0f64, f64::max);

            // Completely static cycle: neutral for detection, kept in lockstep
            // during reconstruction if the rest of the clip locks to 3:2.
            if base_first < 0.8 && base_second < 0.8 && max_comb < 1.5 {
                cycle_is_static[cycle] = true;
                continue;
            }
            active_cycles += 1;

            let r1_repeat = if r1 < eval.first_diff.len() {
                let d = eval.first_diff[r1];
                let rel_limit = (base_first * 0.35).max(eval.repeat_threshold.min(5.0));
                d <= rel_limit && d < base_first * 0.6 + 0.25 && base_first > d + 0.5
            } else {
                true
            };
            let r2_repeat = if r2 < eval.second_diff.len() {
                let d = eval.second_diff[r2];
                let rel_limit = (base_second * 0.35).max(eval.repeat_threshold.min(5.0));
                d <= rel_limit && d < base_second * 0.6 + 0.25 && base_second > d + 0.5
            } else {
                true
            };

            let mut comb_before = 0.0f64;
            let mut comb_after = 0.0f64;
            let mut matched_slots = 0usize;
            for m in [m1, m2] {
                if let Some(p_metrics) = eval.matches[m].p {
                    comb_before += eval.matches[m].c.score();
                    comb_after += p_metrics.score();
                    matched_slots += 1;
                }
            }
            let mean_before = if matched_slots > 0 {
                comb_before / matched_slots as f64
            } else {
                0.0
            };
            let mean_after = if matched_slots > 0 {
                comb_after / matched_slots as f64
            } else {
                0.0
            };
            let prog_mean = prog_slots
                .iter()
                .map(|&idx| eval.matches[idx].c.score())
                .sum::<f64>()
                / prog_slots.len() as f64;

            let match_clears = mean_before >= 2.0 && mean_after <= mean_before * 0.45;
            let prog_clean = prog_mean <= mean_before * 0.48 + 1.0;

            let is_film = (r1_repeat && r2_repeat && (match_clears || max_comb < 2.0))
                || ((r1_repeat || r2_repeat) && match_clears && prog_clean);

            if is_film {
                matched_cycles += 1;
                cycle_is_film[cycle] = true;
                total_before += comb_before;
                total_after += comb_after;
            }
        }

        if active_cycles == 0 {
            continue;
        }
        let score = matched_cycles as f64 / active_cycles as f64;
        let comb_reduction = if total_before > 1e-6 {
            ((total_before - total_after) / total_before).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let better = score > best.score + 1e-9
            || ((score - best.score).abs() <= 1e-9
                && (comb_reduction > best.comb_reduction + 1e-6
                    || (comb_reduction - best.comb_reduction).abs() <= 1e-6
                        && matched_cycles > best.matched_cycles));
        if better {
            best = Telecine32Lock {
                phase,
                score,
                active_cycles,
                matched_cycles,
                comb_reduction,
                cycle_is_film,
                cycle_is_static,
            };
        }
    }
    best
}

/// Detect repeating MPEG-2 `repeat_first_field` soft-telecine flags.
fn flag_cadence(frames: &[SourceFrame]) -> Option<(usize, usize)> {
    let count = frames.len();
    if count < 8 {
        return None;
    }
    for period in [4usize, 5] {
        let mut flags = Vec::with_capacity(count);
        for frame in frames {
            let first = frame.top_field_first?;
            flags.push((first, frame.repeat_first_field));
        }
        let consistent = flags
            .iter()
            .enumerate()
            .all(|(idx, flag)| *flag == flags[idx % period]);
        if !consistent {
            continue;
        }
        let repeats = flags[..period]
            .iter()
            .filter(|(_, repeated)| *repeated)
            .count();
        let share = repeats as f64 / period as f64;
        if (0.15..=0.6).contains(&share) {
            return Some((period, repeats));
        }
    }
    None
}

/// Detect 2:2 pulldown (strict alternating copy pattern A, A, B, B, ...).
fn pulldown22_score(copies: &[bool]) -> Option<(usize, f64)> {
    if copies.len() < 3 {
        return None;
    }
    // Reject completely static clips (all copies true) as progressive, not 2:2.
    if copies.iter().all(|&c| c) || copies.iter().all(|&c| !c) {
        return None;
    }
    let mut best: Option<(usize, f64)> = None;
    for alignment in [0usize, 1] {
        let matches = copies
            .iter()
            .enumerate()
            .filter(|(idx, copy)| **copy == (idx % 2 == alignment))
            .count();
        let score = matches as f64 / copies.len() as f64;
        if best.is_none_or(|(_, best_score)| score > best_score) {
            best = Some((alignment, score));
        }
    }
    let (alignment, score) = best?;
    if score >= 0.8 {
        Some((alignment, score))
    } else {
        None
    }
}

/// One vote for temporal field continuity when picture flags are absent.
fn order_continuity_vote(first: &[u8], held: &[u8], next: &[u8], after: &[u8]) -> f64 {
    let jump = plane_mad(first, held);
    let step = plane_mad(held, next);
    let after_step = plane_mad(next, after);
    1.0 / (1.0 + jump - (step + after_step) * 0.5).max(0.001)
}

/// Fallback field-order detection from uniform picture flags or temporal field
/// continuity when hard 3:2 cadence does not uniquely identify the order.
fn fallback_field_order(
    frames: &[SourceFrame],
    splits: &[SpatialFields],
) -> (FieldOrder, &'static str) {
    let mut uniform = true;
    let mut flagged = None;
    for frame in frames {
        match frame.top_field_first {
            Some(flag) => match flagged {
                None => flagged = Some(flag),
                Some(prev) if prev == flag => {}
                Some(_) => {
                    uniform = false;
                    break;
                }
            },
            None => {
                uniform = false;
                break;
            }
        }
    }
    if uniform {
        if let Some(flag) = flagged {
            return (
                if flag {
                    FieldOrder::TopFieldFirst
                } else {
                    FieldOrder::BottomFieldFirst
                },
                "picture flags",
            );
        }
    }

    let mut top_score = 0.0f64;
    let mut bot_score = 0.0f64;
    for window in splits.windows(3) {
        let [a, b, c] = window else {
            continue;
        };
        top_score += order_continuity_vote(&a.top_y, &b.bot_y, &b.top_y, &c.top_y);
        bot_score += order_continuity_vote(&a.bot_y, &b.top_y, &b.bot_y, &c.bot_y);
    }
    if top_score > bot_score * 1.25 {
        (FieldOrder::TopFieldFirst, "field continuity")
    } else if bot_score > top_score * 1.25 {
        (FieldOrder::BottomFieldFirst, "field continuity")
    } else {
        (FieldOrder::TopFieldFirst, "measured, ambiguous")
    }
}

/// Measure the cadence, field order, and combing of a decoded picture sequence.
pub fn analyze(frames: &[SourceFrame], preference: FieldOrderPreference) -> R<CadenceReport> {
    if frames.is_empty() {
        return Err("The source holds no pictures".into());
    }
    let width = frames[0].width;
    let height = frames[0].height;
    for frame in frames {
        if frame.width != width || frame.height != height {
            return Err(format!(
                "The pictures hold mixed geometry: {width}x{height} and {}x{}",
                frame.width, frame.height
            ));
        }
    }

    let splits: Vec<SpatialFields> = parallel_map(frames.len(), |i| split_spatial(&frames[i]));
    let c_scores: Vec<CombMetrics> = parallel_map(splits.len(), |i| {
        comb_metrics_fields(&splits[i].top_y, &splits[i].bot_y, width, height)
    });
    let interlaced_count = c_scores.iter().filter(|m| m.is_combed()).count();
    let interlaced_fraction = interlaced_count as f64 / c_scores.len() as f64;
    let mean_combing =
        c_scores.iter().map(|m| m.mean_excess).sum::<f64>() / c_scores.len() as f64;

    let (chosen_eval, lock, order_source) = match preference {
        FieldOrderPreference::TopFieldFirst => {
            let eval = eval_field_matches(&splits, width, height, FieldOrder::TopFieldFirst, &c_scores);
            let lock = best_telecine32_lock(&eval);
            (eval, lock, "requested")
        }
        FieldOrderPreference::BottomFieldFirst => {
            let eval = eval_field_matches(&splits, width, height, FieldOrder::BottomFieldFirst, &c_scores);
            let lock = best_telecine32_lock(&eval);
            (eval, lock, "requested")
        }
        FieldOrderPreference::Auto => {
            let tff_eval = eval_field_matches(&splits, width, height, FieldOrder::TopFieldFirst, &c_scores);
            let bff_eval = eval_field_matches(&splits, width, height, FieldOrder::BottomFieldFirst, &c_scores);
            let tff_lock = best_telecine32_lock(&tff_eval);
            let bff_lock = best_telecine32_lock(&bff_eval);

            let tff_strong = tff_lock.active_cycles > 0 && tff_lock.score >= 0.35;
            let bff_strong = bff_lock.active_cycles > 0 && bff_lock.score >= 0.35;

            if tff_strong && (!bff_strong || tff_lock.score > bff_lock.score + 0.15
                || ((tff_lock.score - bff_lock.score).abs() <= 0.15
                    && tff_lock.comb_reduction > bff_lock.comb_reduction + 0.05))
            {
                (tff_eval, tff_lock, "telecine cadence")
            } else if bff_strong && (!tff_strong || bff_lock.score > tff_lock.score + 0.15
                || ((bff_lock.score - tff_lock.score).abs() <= 0.15
                    && bff_lock.comb_reduction > tff_lock.comb_reduction + 0.05))
            {
                (bff_eval, bff_lock, "telecine cadence")
            } else {
                let (fallback, src) = fallback_field_order(frames, &splits);
                if fallback == FieldOrder::TopFieldFirst {
                    (tff_eval, tff_lock, src)
                } else {
                    (bff_eval, bff_lock, src)
                }
            }
        }
    };

    let mut notes = Vec::new();
    let mut flags_cadence = None;
    let has_hard_32 = lock.active_cycles > 0 && lock.score >= 0.35;

    let (cadence, phase, confidence) = if let Some((alignment, score)) =
        pulldown22_score(&chosen_eval.copies)
    {
        notes.push(format!(
            "Every second picture repeats the one before it; the cadence is decimated by two \
             at alignment {alignment}."
        ));
        (Cadence::Pulldown22, Some(alignment), score)
    } else if has_hard_32 && (interlaced_fraction >= 0.15 || lock.score >= 0.75) {
        if lock.score >= 0.75 {
            notes.push(format!(
                "Detected 3:2 hard telecine ({}, phase {}, {}/{} active cycles locked); \
                 reconstructing progressive film pictures at 4/5 frame count.",
                chosen_eval.order.label(),
                lock.phase,
                lock.matched_cycles,
                lock.active_cycles
            ));
            (Cadence::Telecine32, Some(lock.phase), lock.score)
        } else {
            notes.push(format!(
                "Detected mixed cadence ({}/{} active cycles carry 3:2 telecine at phase {}); \
                 reconstructing film cycles and deinterlacing non-cadence runs.",
                lock.matched_cycles, lock.active_cycles, lock.phase
            ));
            (Cadence::Mixed, Some(lock.phase), lock.score)
        }
    } else if let Some(cadence_flags) = flag_cadence(frames) {
        flags_cadence = Some(cadence_flags);
        notes.push(format!(
            "Detected soft 3:2 telecine repeat flags (period {}, {} repeats); keeping progressive \
             film pictures at the film clock.",
            cadence_flags.0, cadence_flags.1
        ));
        (Cadence::Telecine32, None, 0.9)
    } else if interlaced_fraction >= 0.25 {
        notes.push(
            "Pictures show combing without a 3:2 or 2:2 pulldown cadence; treating as native \
             interlaced video."
                .into(),
        );
        (Cadence::Interlaced, None, interlaced_fraction.clamp(0.5, 1.0))
    } else {
        notes.push("No interlacing or pulldown cadence detected; source is progressive.".into());
        (
            Cadence::Progressive,
            None,
            (1.0 - interlaced_fraction).clamp(0.0, 1.0),
        )
    };

    Ok(CadenceReport {
        cadence,
        field_order: Some(chosen_eval.order),
        field_order_source: order_source,
        cadence_phase: phase,
        flag_cadence: flags_cadence,
        confidence: confidence.clamp(0.0, 1.0),
        frame_count: frames.len(),
        interlaced_fraction,
        mean_combing,
        notes,
    })
}

// ------------------------------------------------------------ reconstruction

/// Run the owned motion-adaptive deinterlacer over a slice of source frame
/// indices.
fn deinterlace_run(
    frames: &[SourceFrame],
    indices: &[usize],
    order: FieldOrder,
    parity: Parity,
    bob: bool,
) -> Vec<ReconstructedFrame> {
    let mode = if bob {
        OutputMode::Bob
    } else {
        OutputMode::FrameRate
    };
    let mut deinterlacer = Deinterlacer::new(parity).with_output_mode(mode);
    let mut out = Vec::with_capacity(indices.len());
    for &index in indices {
        let frame = &frames[index];
        let top_first = match parity {
            Parity::Top => true,
            Parity::Bottom => false,
            Parity::Auto => order == FieldOrder::TopFieldFirst,
        };
        if let Some(deinterlaced) = deinterlacer.push(
            frame.luma.clone(),
            frame.cb.clone(),
            frame.cr.clone(),
            frame.width,
            frame.height,
            top_first,
        ) {
            out.push(ReconstructedFrame {
                width: deinterlaced.width,
                height: deinterlaced.height,
                luma: deinterlaced.y,
                cb: deinterlaced.cb,
                cr: deinterlaced.cr,
            });
        }
    }
    if let Some(deinterlaced) = deinterlacer.flush() {
        out.push(ReconstructedFrame {
            width: deinterlaced.width,
            height: deinterlaced.height,
            luma: deinterlaced.y,
            cb: deinterlaced.cb,
            cr: deinterlaced.cr,
        });
    }
    out
}

/// Deinterlace a single orphaned combed frame using its neighbours as temporal
/// motion context so no combed boundary picture escapes IVTC.
fn deinterlace_single(
    frames: &[SourceFrame],
    index: usize,
    order: FieldOrder,
    parity: Parity,
) -> ReconstructedFrame {
    let top_first = match parity {
        Parity::Top => true,
        Parity::Bottom => false,
        Parity::Auto => order == FieldOrder::TopFieldFirst,
    };
    let mut deinterlacer = Deinterlacer::new(parity).with_output_mode(OutputMode::FrameRate);
    let frame = &frames[index];
    let _ = deinterlacer.push(
        frame.luma.clone(),
        frame.cb.clone(),
        frame.cr.clone(),
        frame.width,
        frame.height,
        top_first,
    );
    let neighbour = frames.get(index + 1).or_else(|| index.checked_sub(1).and_then(|p| frames.get(p)));
    let deinterlaced = if let Some(next) = neighbour {
        deinterlacer
            .push(
                next.luma.clone(),
                next.cb.clone(),
                next.cr.clone(),
                next.width,
                next.height,
                top_first,
            )
            .or_else(|| deinterlacer.flush())
    } else {
        deinterlacer.flush()
    }
    .expect("deinterlacer holds pushed picture");
    ReconstructedFrame {
        width: deinterlaced.width,
        height: deinterlaced.height,
        luma: deinterlaced.y,
        cb: deinterlaced.cb,
        cr: deinterlaced.cr,
    }
}

/// Stack one progressive picture vertically to match bob double-height geometry.
fn stacked(frame: &ReconstructedFrame) -> ReconstructedFrame {
    let mut luma = Vec::with_capacity(frame.luma.len() * 2);
    luma.extend_from_slice(&frame.luma);
    luma.extend_from_slice(&frame.luma);
    let mut cb = Vec::with_capacity(frame.cb.len() * 2);
    cb.extend_from_slice(&frame.cb);
    cb.extend_from_slice(&frame.cb);
    let mut cr = Vec::with_capacity(frame.cr.len() * 2);
    cr.extend_from_slice(&frame.cr);
    cr.extend_from_slice(&frame.cr);
    ReconstructedFrame {
        width: frame.width,
        height: frame.height * 2,
        luma,
        cb,
        cr,
    }
}

/// Match one frame `i` against current, previous, and next fields (preserving
/// exact spatial top/bottom parity), with secondary reverse matching and
/// motion-adaptive deinterlace safeguard for any orphaned combed boundary frame.
fn field_match_frame(
    frames: &[SourceFrame],
    splits: &[SpatialFields],
    eval: &OrderEval,
    index: usize,
    phase: usize,
    parity: Parity,
) -> ReconstructedFrame {
    let width = frames[index].width;
    let height = frames[index].height;
    let order = eval.order;
    let fm = eval.matches[index];
    let slot = index % 5;
    let expect_p = slot == (phase + 1) % 5 || slot == (phase + 2) % 5;

    // Candidate indices: (top_frame_idx, bot_frame_idx, metrics, weighted_score)
    let mut best_top = index;
    let mut best_bot = index;
    let mut best_metrics = fm.c;
    // Slight preference for `c` when `c` is already clean progressive, and
    // for `p` on phase-expected combed slots when scores are close.
    let c_weight = if !fm.c.is_combed() && !expect_p {
        0.85
    } else if !expect_p {
        0.95
    } else {
        1.0
    };
    let mut best_weighted = fm.c.score() * c_weight;

    if let Some(p_metrics) = fm.p {
        let (p_top, p_bot) = match order {
            FieldOrder::TopFieldFirst => (index, index - 1),
            FieldOrder::BottomFieldFirst => (index - 1, index),
        };
        let p_weight = if expect_p { 0.90 } else { 1.0 };
        let w = p_metrics.score() * p_weight;
        if w < best_weighted {
            best_top = p_top;
            best_bot = p_bot;
            best_metrics = p_metrics;
            best_weighted = w;
        }
    }

    if let Some(n_metrics) = fm.n {
        let (n_top, n_bot) = match order {
            FieldOrder::TopFieldFirst => (index, index + 1),
            FieldOrder::BottomFieldFirst => (index + 1, index),
        };
        let w = n_metrics.score() * 1.02;
        if w < best_weighted {
            best_top = n_top;
            best_bot = n_bot;
            best_metrics = n_metrics;
            best_weighted = w;
        }
    }

    // Secondary reverse-field matches (u / b) only if primary matches still comb
    // (e.g. an orphaned field at clip start/end or cadence edit boundary).
    if best_metrics.is_combed() {
        let mut try_pair = |top_idx: usize, bot_idx: usize| {
            let m = comb_metrics_fields(&splits[top_idx].top_y, &splits[bot_idx].bot_y, width, height);
            let w = m.score() * 1.05;
            if w < best_weighted {
                best_top = top_idx;
                best_bot = bot_idx;
                best_metrics = m;
                best_weighted = w;
            }
        };
        if index > 0 {
            let (b_top, b_bot) = match order {
                FieldOrder::TopFieldFirst => (index - 1, index),
                FieldOrder::BottomFieldFirst => (index, index - 1),
            };
            try_pair(b_top, b_bot);
        }
        if index + 1 < frames.len() {
            let (u_top, u_bot) = match order {
                FieldOrder::TopFieldFirst => (index + 1, index),
                FieldOrder::BottomFieldFirst => (index, index + 1),
            };
            try_pair(u_top, u_bot);
        }
    }

    if best_metrics.is_combed() {
        deinterlace_single(frames, index, order, parity)
    } else {
        weave_fields(&splits[best_top], &splits[best_bot], width, height)
    }
}

/// Decimate one 5-frame field-matched film cycle from 5 frames down to 4 by
/// dropping the duplicate frame (anchored at `(phase + 1) % 5` with adaptive
/// minimum-difference fallback for phase shifts).
fn decimate_film_cycle(
    matched: &[ReconstructedFrame],
    base: usize,
    phase: usize,
    out_frames: &mut Vec<ReconstructedFrame>,
    out_rates: &mut Vec<(u32, u32)>,
    film_fps: (u32, u32),
) {
    let expected_dup = (phase + 1) % 5;
    let mut diffs = [f64::INFINITY; 5];
    for (k, slot_diff) in diffs.iter_mut().enumerate() {
        let idx = base + k;
        if idx > 0 {
            *slot_diff = plane_mad(&matched[idx].luma, &matched[idx - 1].luma);
        } else if k == expected_dup && idx + 1 < matched.len() {
            *slot_diff = plane_mad(&matched[idx].luma, &matched[idx + 1].luma);
        }
    }
    let min_k = (0..5)
        .min_by(|&a, &b| {
            diffs[a]
                .partial_cmp(&diffs[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .unwrap_or(expected_dup);
    let drop_k = if diffs[expected_dup] <= diffs[min_k] * 1.35 + 1.5 {
        expected_dup
    } else {
        min_k
    };
    for k in 0..5 {
        if k != drop_k {
            out_frames.push(matched[base + k].clone());
            out_rates.push(film_fps);
        }
    }
}

/// Map mode + measured cadence to the reconstruction action.
fn resolve_action(mode: TelecineMode, cadence: Cadence) -> &'static str {
    match mode {
        TelecineMode::Passthrough => "passthrough",
        TelecineMode::ForceDeinterlace => "deinterlace",
        TelecineMode::ForceIvtc => match cadence {
            Cadence::Telecine32 | Cadence::Mixed => "inverse telecine",
            Cadence::Pulldown22 => "pulldown decimation",
            _ => "deinterlace",
        },
        TelecineMode::Auto => match cadence {
            Cadence::Telecine32 | Cadence::Mixed => "inverse telecine",
            Cadence::Pulldown22 => "pulldown decimation",
            Cadence::Interlaced => "deinterlace",
            Cadence::Progressive => "passthrough",
        },
    }
}

/// Reconstruct a source sequence under the measured cadence and requested mode.
pub fn reconstruct(
    frames: Vec<SourceFrame>,
    report: &CadenceReport,
    settings: &TelecineSettings,
    input_fps: (u32, u32),
) -> R<Reconstruction> {
    let n = frames.len();
    if n == 0 {
        return Err("The source holds no pictures".into());
    }
    let (width, height) = (frames[0].width, frames[0].height);
    let order = report.field_order.unwrap_or(FieldOrder::TopFieldFirst);
    let splits: Vec<SpatialFields> = parallel_map(n, |i| split_spatial(&frames[i]));
    let c_scores: Vec<CombMetrics> = parallel_map(n, |i| {
        comb_metrics_fields(&splits[i].top_y, &splits[i].bot_y, width, height)
    });
    let combing_before =
        c_scores.iter().map(|m| m.mean_excess).sum::<f64>() / c_scores.len() as f64;
    let eval = eval_field_matches(&splits, width, height, order, &c_scores);

    let action = resolve_action(settings.mode, report.cadence);
    let mut notes: Vec<String> = Vec::new();
    if action == "deinterlace"
        && matches!(settings.mode, TelecineMode::ForceIvtc)
        && !matches!(
            report.cadence,
            Cadence::Telecine32 | Cadence::Mixed | Cadence::Pulldown22
        )
    {
        notes.push(
            "Inverse telecine was requested and no cadence was found; the pictures are \
             deinterlaced instead."
                .into(),
        );
    }

    let parity = match settings.field_order {
        FieldOrderPreference::TopFieldFirst => Parity::Top,
        FieldOrderPreference::BottomFieldFirst => Parity::Bottom,
        FieldOrderPreference::Auto => match order {
            FieldOrder::TopFieldFirst => Parity::Top,
            FieldOrder::BottomFieldFirst => Parity::Bottom,
        },
    };

    let input_fps = reduce_rate(input_fps.0, input_fps.1);
    let film_fps = reduce_rate(input_fps.0.saturating_mul(4), input_fps.1.saturating_mul(5));
    let half_fps = reduce_rate(input_fps.0, input_fps.1.saturating_mul(2));

    let mut out_frames: Vec<ReconstructedFrame> = Vec::new();
    let mut out_rates: Vec<(u32, u32)> = Vec::new();

    match action {
        "passthrough" => {
            for frame in &frames {
                out_frames.push(ReconstructedFrame {
                    width: frame.width,
                    height: frame.height,
                    luma: frame.luma.clone(),
                    cb: frame.cb.clone(),
                    cr: frame.cr.clone(),
                });
                out_rates.push(input_fps);
            }
        }
        "inverse telecine" => {
            let lock = best_telecine32_lock(&eval);
            let hard_phase = report.cadence_phase.or_else(|| {
                if lock.active_cycles > 0 && lock.score >= 0.35 {
                    Some(lock.phase)
                } else {
                    None
                }
            });

            if let Some(phase) = hard_phase {
                let matched: Vec<ReconstructedFrame> = parallel_map(n, |i| {
                    field_match_frame(&frames, &splits, &eval, i, phase, parity)
                });
                let cycle_count = n / 5;
                let pure_32 = report.cadence == Cadence::Telecine32;
                let mut raw_run: Vec<usize> = Vec::new();
                let mut had_raw = false;

                let flush_raw = |raw: &mut Vec<usize>,
                                 out_f: &mut Vec<ReconstructedFrame>,
                                 out_r: &mut Vec<(u32, u32)>| {
                    if raw.is_empty() {
                        return;
                    }
                    let deinterlaced = deinterlace_run(&frames, raw, order, parity, settings.bob);
                    for f in deinterlaced {
                        out_f.push(f);
                        out_r.push(input_fps);
                    }
                    raw.clear();
                };

                for cycle in 0..cycle_count {
                    let base = cycle * 5;
                    let is_film_cycle = pure_32
                        || lock.cycle_is_film.get(cycle).copied().unwrap_or(false)
                        || lock.cycle_is_static.get(cycle).copied().unwrap_or(false);
                    if is_film_cycle {
                        flush_raw(&mut raw_run, &mut out_frames, &mut out_rates);
                        decimate_film_cycle(
                            &matched,
                            base,
                            phase,
                            &mut out_frames,
                            &mut out_rates,
                            film_fps,
                        );
                    } else {
                        had_raw = true;
                        raw_run.extend(base..base + 5);
                    }
                }

                let tail_start = cycle_count * 5;
                let rem = n - tail_start;
                if rem > 0 {
                    if pure_32 {
                        let expected_dup = (phase + 1) % 5;
                        let drop_tail = if expected_dup < rem && tail_start + expected_dup > 0 {
                            let d = plane_mad(
                                &matched[tail_start + expected_dup].luma,
                                &matched[tail_start + expected_dup - 1].luma,
                            );
                            if d <= eval.repeat_threshold.max(6.0) {
                                Some(expected_dup)
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        for k in 0..rem {
                            if Some(k) != drop_tail {
                                out_frames.push(matched[tail_start + k].clone());
                                out_rates.push(film_fps);
                            }
                        }
                    } else {
                        had_raw = true;
                        raw_run.extend(tail_start..n);
                    }
                }
                flush_raw(&mut raw_run, &mut out_frames, &mut out_rates);

                if had_raw {
                    notes.push(
                        "Non-cadence sections were motion-adaptively deinterlaced while preserving \
                         exact mixed-rate timing."
                            .into(),
                    );
                }
            } else {
                // Soft 3:2 telecine (MPEG-2 RFF flags without hard field repeats):
                // every coded frame is already a progressive film picture.
                let soft_fps = match report.flag_cadence {
                    Some((4, 2)) => film_fps,
                    _ => input_fps,
                };
                for frame in &frames {
                    out_frames.push(ReconstructedFrame {
                        width: frame.width,
                        height: frame.height,
                        luma: frame.luma.clone(),
                        cb: frame.cb.clone(),
                        cr: frame.cr.clone(),
                    });
                    out_rates.push(soft_fps);
                }
                notes.push(
                    "No window of the source carries hard field repeats; every coded picture is \
                     a progressive film picture and is kept as it is."
                        .into(),
                );
            }
        }
        "pulldown decimation" => {
            let alignment = (0..2usize)
                .map(|candidate| {
                    let copies_kept = (candidate..n)
                        .step_by(2)
                        .filter(|index| {
                            *index > 0
                                && eval.copies.get(*index - 1).copied().unwrap_or(false)
                        })
                        .count();
                    (candidate, copies_kept)
                })
                .min_by_key(|(_, copies_kept)| *copies_kept)
                .map(|(candidate, _)| candidate)
                .unwrap_or(0);
            let kept: Vec<usize> = (alignment..n).step_by(2).collect();
            if kept.is_empty() {
                return Err("The cadence leaves no pictures to keep".into());
            }
            let any_combed = kept.iter().filter(|&&idx| c_scores[idx].is_combed()).count() * 2
                > kept.len();
            if any_combed {
                out_frames = deinterlace_run(&frames, &kept, order, parity, settings.bob);
                for _ in 0..out_frames.len() {
                    out_rates.push(half_fps);
                }
                notes.push(
                    "The doubled pictures still showed combing and were deinterlaced as well."
                        .into(),
                );
            } else {
                for &index in &kept {
                    let frame = &frames[index];
                    out_frames.push(ReconstructedFrame {
                        width: frame.width,
                        height: frame.height,
                        luma: frame.luma.clone(),
                        cb: frame.cb.clone(),
                        cr: frame.cr.clone(),
                    });
                    out_rates.push(half_fps);
                }
            }
            if n % 2 != 0 {
                notes.push(
                    "The source holds an odd number of pictures; the last picture had no pair."
                        .into(),
                );
            }
        }
        _ => {
            let indices: Vec<usize> = (0..n).collect();
            out_frames = deinterlace_run(&frames, &indices, order, parity, settings.bob);
            for _ in 0..out_frames.len() {
                out_rates.push(input_fps);
            }
        }
    }

    if settings.bob {
        let target = height * 2;
        for frame in &mut out_frames {
            if frame.height != target {
                *frame = stacked(frame);
            }
        }
    }

    let combing_after = if out_frames.is_empty() {
        0.0
    } else {
        let out_combs = parallel_map(out_frames.len(), |i| {
            let f = &out_frames[i];
            frame_combing(&f.luma, f.width, f.height)
        });
        out_combs.iter().sum::<f64>() / out_combs.len() as f64
    };

    let mut distinct: Vec<(u32, u32)> = Vec::new();
    for &rate in &out_rates {
        let reduced = reduce_rate(rate.0, rate.1);
        if !distinct.contains(&reduced) {
            distinct.push(reduced);
        }
    }
    let (writer_fps, ticks) = clock_and_ticks(&distinct);
    let sample_durations: Vec<u32> = out_rates
        .iter()
        .map(|rate| {
            let reduced = reduce_rate(rate.0, rate.1);
            let pos = distinct
                .iter()
                .position(|candidate| *candidate == reduced)
                .unwrap_or(0);
            ticks[pos]
        })
        .collect();

    let output_fps = out_rates.first().copied().unwrap_or(input_fps);

    let mut all_notes = notes;
    all_notes.extend(report.notes.iter().cloned());

    Ok(Reconstruction {
        frames: out_frames,
        action,
        cadence: report.cadence,
        field_order: report.field_order,
        output_fps,
        writer_fps,
        sample_durations,
        combing_before,
        combing_after,
        notes: all_notes,
    })
}

// ------------------------------------------------------------ audio handling

/// One audio track prepared for muxing into the finished MP4.
struct OwnedAudio {
    spec: AudioTrackSpec,
    samples: Vec<Vec<u8>>,
    samples_per_channel: u32,
    language: [u8; 3],
    source_codec: &'static str,
}

fn language_name(language: [u8; 3]) -> String {
    match &language {
        b"eng" => "English".to_owned(),
        b"fra" | b"fre" => "French".to_owned(),
        b"deu" | b"ger" => "German".to_owned(),
        b"spa" => "Spanish".to_owned(),
        b"ita" => "Italian".to_owned(),
        b"jpn" => "Japanese".to_owned(),
        b"rus" => "Russian".to_owned(),
        b"por" => "Portuguese".to_owned(),
        b"chi" | b"zho" => "Chinese".to_owned(),
        b"und" => "Unknown".to_owned(),
        other => String::from_utf8_lossy(other).trim().to_owned(),
    }
}

/// Encode interleaved f32 PCM into AAC-LC samples using the owned encoder.
fn encode_pcm_to_aac(
    pcm_f32: &[f32],
    in_rate: u32,
    in_channels: usize,
    language: [u8; 3],
    source_codec: &'static str,
) -> R<Option<OwnedAudio>> {
    let in_ch = in_channels.max(1);
    let out_ch: u16 = if in_ch == 1 { 1 } else { 2 };
    let out_rate = if matches!(
        in_rate,
        32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
    ) {
        in_rate
    } else {
        48_000
    };
    let out_ch_usize = usize::from(out_ch);
    let mut pcm_i16 = Vec::with_capacity((pcm_f32.len() / in_ch) * out_ch_usize);
    for sample_frame in pcm_f32.chunks_exact(in_ch) {
        if in_ch == out_ch_usize {
            for &s in sample_frame {
                pcm_i16.push((s.clamp(-1.0, 1.0) * 32767.0).round() as i16);
            }
        } else if in_ch == 1 && out_ch_usize == 2 {
            let v = (sample_frame[0].clamp(-1.0, 1.0) * 32767.0).round() as i16;
            pcm_i16.push(v);
            pcm_i16.push(v);
        } else {
            let avg = sample_frame.iter().copied().sum::<f32>() / in_ch as f32;
            pcm_i16.push((avg.clamp(-1.0, 1.0) * 32767.0).round() as i16);
        }
    }
    if in_rate != out_rate {
        pcm_i16 = aac::resample_pcm_i16(&pcm_i16, out_ch_usize, in_rate, out_rate);
    }
    let encoder = AacEncoder::new(out_rate, out_ch, 192);
    let asc = encoder.audio_specific_config();
    let mut stream = AacPcmStream::new(encoder);
    let mut encoded = stream.push(&pcm_i16);
    encoded.extend(stream.finish());
    if encoded.is_empty() {
        return Ok(None);
    }
    let samples_per_channel = encoded
        .first()
        .map(|f| f.samples_per_channel.max(1))
        .unwrap_or(1024);
    let samples = encoded.into_iter().map(|f| f.data).collect();
    Ok(Some(OwnedAudio {
        spec: AudioTrackSpec::aac(&language_name(language), language, out_rate, out_ch, asc),
        samples,
        samples_per_channel,
        language,
        source_codec,
    }))
}

/// Decode an MPEG Layer I/II (MP2) elementary stream natively and encode to
/// AAC-LC so MP4 output preserves the audio cleanly.
fn transcode_mp2_to_aac(raw_mp2: &[u8], language: [u8; 3]) -> R<Option<OwnedAudio>> {
    let split = mp2::split_syncframes(raw_mp2);
    if split.frames.is_empty() {
        return Ok(None);
    }
    let decoded = mp2::decode_pcm(raw_mp2)?;
    encode_pcm_to_aac(
        &decoded.samples,
        decoded.sample_rate,
        decoded.channels,
        language,
        "mp2",
    )
}

/// Read every audio track of an MP4 container, using `Mp4Track.language`.
fn mp4_audio_tracks(path: &Path, tracks: &[mp4::Mp4Track]) -> R<Vec<OwnedAudio>> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the movie: {e}"))?;
    let mut out = Vec::new();
    for track in tracks.iter().filter(|t| t.handler == *b"soun") {
        let language = track.language;
        if matches!(track.codec.as_str(), ".mp2" | ".mp3") {
            let mut raw = Vec::new();
            for index in 0..track.sizes.len() {
                raw.extend(mp4::read_sample(&mut file, track, index)?);
            }
            if let Some(owned) = transcode_mp2_to_aac(&raw, language)? {
                out.push(owned);
            }
            continue;
        }
        let mut samples = Vec::with_capacity(track.sizes.len());
        for index in 0..track.sizes.len() {
            samples.push(mp4::read_sample(&mut file, track, index)?);
        }
        if !track.is_ac3
            && samples
                .iter()
                .any(|s| metadata::verify_clean_metadata(s).is_err())
        {
            // Scrub third-party encoder fill elements (e.g. Lavc strings inside
            // AAC ID_FIL) by decoding natively and re-encoding cleanly.
            let cfg = track.aac_config();
            let (rate, ch) = if !cfg.is_empty() {
                aac_lc::validate_aac_lc_config(cfg).unwrap_or((
                    track.sample_rate.max(1),
                    track.channels.max(1),
                ))
            } else {
                (track.sample_rate.max(1), track.channels.max(1))
            };
            let pcm = aac_lc::decode_audio_with_rate(&samples, usize::from(ch), rate)?;
            if let Some(owned) = encode_pcm_to_aac(&pcm, rate, usize::from(ch), language, "aac")? {
                out.push(owned);
            }
            continue;
        }
        let spec = if track.is_ac3 {
            AudioTrackSpec::ac3(
                &language_name(language),
                language,
                track.sample_rate.max(1),
                track.channels.max(1),
            )
        } else {
            AudioTrackSpec::aac(
                &language_name(language),
                language,
                track.sample_rate.max(1),
                track.channels.max(1),
                track.audio_specific_config,
            )
        };
        let samples_per_channel = if track.is_ac3 {
            1536
        } else {
            track.sample_delta.max(1024)
        };
        out.push(OwnedAudio {
            spec,
            samples,
            samples_per_channel,
            language,
            source_codec: if track.is_ac3 { "ac3" } else { "aac" },
        });
    }
    Ok(out)
}

/// Demux every audio stream from an MPEG-2 Program Stream / VOB (preserving
/// both Dolby Digital AC-3 passthrough and MPEG Layer I/II MP2 decoded
/// natively to AAC-LC).
fn ps_audio_tracks(path: &Path) -> R<Vec<OwnedAudio>> {
    let mut demuxer = PsDemuxer::open(path)?.all_audio();
    // Preserve deterministic first-seen track order: (audio_id, is_mpeg_audio, bytes)
    let mut streams: Vec<(u8, bool, Vec<u8>)> = Vec::new();
    while let Some(chunk) = demuxer.next_chunk()? {
        if chunk.kind != EsKind::Audio {
            continue;
        }
        let is_mpeg_audio = (0xC0..=0xDF).contains(&chunk.stream_id);
        let audio_id = chunk.substream_id.unwrap_or(chunk.stream_id);
        if let Some(entry) = streams
            .iter_mut()
            .find(|(id, mpeg, _)| *id == audio_id && *mpeg == is_mpeg_audio)
        {
            entry.2.extend_from_slice(&chunk.data);
        } else {
            streams.push((audio_id, is_mpeg_audio, chunk.data));
        }
    }

    let mut out = Vec::new();
    for (_, is_mpeg_audio, data) in streams {
        if is_mpeg_audio {
            if let Some(owned) = transcode_mp2_to_aac(&data, *b"und")? {
                out.push(owned);
            }
            continue;
        }
        let split = ac3::split_syncframes(&data);
        if split.frames.is_empty() {
            continue;
        }
        let (sample_rate, channels) = match ac3::parse_frame_header(&split.frames[0]) {
            Some(info) => (info.sample_rate.max(1), info.channels.max(1)),
            None => (48_000, 2),
        };
        out.push(OwnedAudio {
            spec: AudioTrackSpec::ac3("Unknown", *b"und", sample_rate, channels),
            samples: split.frames,
            samples_per_channel: 1536,
            language: *b"und",
            source_codec: "ac3",
        });
    }
    Ok(out)
}

// ------------------------------------------------------------ MP4 video decode

/// True when `bytes` begins with or contains an MPEG-1/2 video start code.
fn looks_like_mpeg2_bytes(bytes: &[u8]) -> bool {
    bytes
        .windows(4)
        .take(64)
        .any(|w| w == [0, 0, 1, 0xB3] || w == [0, 0, 1, 0xB8] || w == [0, 0, 1, 0x00])
}

/// Decode all video frames from an MP4 container, supporting both H.264
/// (`avc1`/`avc3`) and MPEG-1/2-in-MP4 (`mp2v`/`mp1v`/`mp4v`).
fn decode_mp4_video(path: &Path, video: &mp4::Mp4Track) -> R<Vec<SourceFrame>> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the movie: {e}"))?;
    let is_mpeg2 = matches!(video.codec.as_str(), "mp2v" | "mp1v" | "m2v1" | "mpg2")
        || (video.codec == "mp4v"
            && (looks_like_mpeg2_bytes(&video.avcc_record)
                || (!video.sizes.is_empty()
                    && mp4::read_sample(&mut file, video, 0)
                        .is_ok_and(|s| looks_like_mpeg2_bytes(&s)))));

    let mut frames = Vec::with_capacity(video.sizes.len());
    if is_mpeg2 {
        let mut reader = Mpeg2Reader::new();
        if !video.avcc_record.is_empty() && looks_like_mpeg2_bytes(&video.avcc_record) {
            reader.push(&video.avcc_record);
        }
        for index in 0..video.sizes.len() {
            let sample = mp4::read_sample(&mut file, video, index)?;
            reader.push(&sample);
            loop {
                let decoded = reader.next_pictures()?;
                if decoded.is_empty() {
                    break;
                }
                for pic in decoded {
                    frames.push(SourceFrame {
                        width: pic.width,
                        height: pic.height,
                        luma: pic.y,
                        cb: pic.cb,
                        cr: pic.cr,
                        top_field_first: Some(pic.top_field_first),
                        repeat_first_field: pic.repeat_first_field,
                    });
                }
            }
        }
        reader.finish();
        loop {
            let decoded = reader.next_pictures()?;
            if decoded.is_empty() {
                break;
            }
            for pic in decoded {
                frames.push(SourceFrame {
                    width: pic.width,
                    height: pic.height,
                    luma: pic.y,
                    cb: pic.cb,
                    cr: pic.cr,
                    top_field_first: Some(pic.top_field_first),
                    repeat_first_field: pic.repeat_first_field,
                });
            }
        }
        return Ok(frames);
    }

    if matches!(video.codec.as_str(), "avc1" | "avc3") {
        analysis::stream_ordered_avc_frames(&mut file, video, |_, frame| {
            frames.push(SourceFrame {
                width: frame.width,
                height: frame.height,
                luma: frame.y,
                cb: frame.u,
                cr: frame.v,
                top_field_first: None,
                repeat_first_field: false,
            });
            Ok(true)
        })?;
        return Ok(frames);
    }

    Err(format!(
        "Unsupported video codec {:?} inside MP4; expected H.264 or MPEG-2",
        video.codec
    ))
}

/// Derive exact source frame rate rational from an MP4 video track.
fn mp4_video_fps(video: &mp4::Mp4Track) -> R<(u32, u32)> {
    if video.timescale == 0 {
        return Err("The picture track of the movie carries no clock".into());
    }
    let uniform = !video.sample_durations.is_empty()
        && video
            .sample_durations
            .iter()
            .all(|&d| d == video.sample_durations[0]);
    if (uniform || video.sample_durations.is_empty()) && video.sample_delta > 0 {
        return Ok(reduce_rate(video.timescale, video.sample_delta));
    }
    if video.duration_ticks > 0 && !video.sizes.is_empty() {
        let avg = (f64::from(video.timescale) * video.sizes.len() as f64)
            / video.duration_ticks as f64;
        const STANDARD: [(u32, u32); 8] = [
            (24_000, 1_001),
            (24, 1),
            (25, 1),
            (30_000, 1_001),
            (30, 1),
            (50, 1),
            (60_000, 1_001),
            (60, 1),
        ];
        for (num, den) in STANDARD {
            let target = f64::from(num) / f64::from(den);
            if (avg - target).abs() / target < 0.001 {
                return Ok((num, den));
            }
        }
    }
    if video.sample_delta == 0 {
        return Err("The picture track of the movie carries no clock".into());
    }
    Ok(reduce_rate(video.timescale, video.sample_delta))
}

// ------------------------------------------------------------ movie writer

fn write_movie(
    output: &Path,
    reconstruction: &Reconstruction,
    audio: &[OwnedAudio],
    bitrate_kbps: u32,
) -> R<()> {
    let Some(first) = reconstruction.frames.first() else {
        return Err("The reconstruction holds no pictures".into());
    };
    let width = first.width as u32;
    let height = first.height as u32;
    let tags = metadata::playback_tags(&MediaTags::default());
    let mut writer = Mp4Writer::create(
        output,
        width,
        height,
        reconstruction.writer_fps,
        &tags,
        &[],
    )?;

    let mut audio_tracks = Vec::with_capacity(audio.len());
    for track in audio {
        audio_tracks.push(writer.add_audio(track.spec.clone()));
    }

    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let encoder_fps = ((f64::from(reconstruction.output_fps.0))
        / f64::from(reconstruction.output_fps.1.max(1)))
    .round()
    .max(1.0) as u32;
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        first.width,
        first.height,
        encoder_fps,
        bitrate_kbps.max(200),
    ));
    writer.set_video_config(encoder.avcc_record());

    let timescale = u64::from(reconstruction.writer_fps.max(1)) * 1000;
    let mut ticks = 0u64;
    for (index, frame) in reconstruction.frames.iter().enumerate() {
        let duration = reconstruction
            .sample_durations
            .get(index)
            .copied()
            .unwrap_or(1000u32)
            .max(1);
        let pts_us = ticks.saturating_mul(1_000_000) / timescale;
        let (sample, _receipt) = encoder.encode_yuv420p(
            &topology,
            &frame.luma,
            &frame.cb,
            &frame.cr,
            pts_us,
            index % 48 == 0,
        );
        writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
        ticks += u64::from(duration);
    }
    writer.set_video_durations(&reconstruction.sample_durations)?;
    for (position, track) in audio.iter().enumerate() {
        let track_index = audio_tracks[position];
        writer.set_audio_frame_samples(track_index, track.samples_per_channel);
        for sample in &track.samples {
            writer.write_audio_sample(track_index, sample)?;
        }
    }
    writer.finish()?;
    Ok(())
}

// ------------------------------------------------------------ operation entry

/// Run the end-to-end VHS telecine / IVTC / motion-adaptive deinterlace
/// operation over one media source (MP4 H.264, MP4 MPEG-2, MPEG-2 PS / VOB, or
/// bare MPEG-2 elementary stream).
pub fn operation(input: &Value) -> R<Value> {
    let settings = TelecineSettings::from_request(input)?;
    let source_text = input
        .get("source")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or("Supply the source file with \"source\"")?;
    let output_text = input
        .get("output")
        .and_then(Value::as_str)
        .filter(|s| !s.trim().is_empty())
        .ok_or("Supply the output file with \"output\"")?;
    let source = Path::new(source_text);
    let output = Path::new(output_text);
    let kind = source::detect(source)?;

    let (frames, mut audio, input_fps) = match kind {
        SourceKind::Mp4 => {
            let tracks = mp4::read_tracks(source)?;
            let video = tracks
                .iter()
                .find(|t| t.is_video())
                .ok_or("The movie has no picture track")?;
            let fps = mp4_video_fps(video)?;
            let decoded = decode_mp4_video(source, video)?;
            let sound = mp4_audio_tracks(source, &tracks)?;
            (decoded, sound, fps)
        }
        SourceKind::ProgramStream => {
            let mut decoded = Vec::new();
            analysis::program_pictures(source, 0, |frame| {
                decoded.push(SourceFrame {
                    width: frame.width,
                    height: frame.height,
                    luma: frame.y.clone(),
                    cb: frame.cb.clone(),
                    cr: frame.cr.clone(),
                    top_field_first: Some(frame.top_field_first),
                    repeat_first_field: frame.repeat_first_field,
                });
                Ok(true)
            })?;
            let info = PsDemuxer::probe(source)?;
            let fps = if info.fps.0 == 0 {
                (30_000, 1_001)
            } else {
                reduce_rate(info.fps.0, info.fps.1)
            };
            let sound = ps_audio_tracks(source)?;
            (decoded, sound, fps)
        }
        SourceKind::Mpeg2Elementary => {
            let mut decoded = Vec::new();
            analysis::elementary_pictures(source, |frame| {
                decoded.push(SourceFrame {
                    width: frame.width,
                    height: frame.height,
                    luma: frame.y.clone(),
                    cb: frame.cb.clone(),
                    cr: frame.cr.clone(),
                    top_field_first: Some(frame.top_field_first),
                    repeat_first_field: frame.repeat_first_field,
                });
                Ok(true)
            })?;
            let info = source::probe(source)?;
            let fps = if info.fps.0 == 0 {
                (30_000, 1_001)
            } else {
                reduce_rate(info.fps.0, info.fps.1)
            };
            (decoded, Vec::new(), fps)
        }
        other => {
            return Err(format!(
                "The telecine operation reads an MP4, a program stream/VOB, or a bare MPEG-2 \
                 stream; this source is {:?}",
                other
            ))
        }
    };

    if frames.is_empty() {
        return Err("The source holds no pictures".into());
    }

    // Stable English-first ordering so players default to the English track.
    audio.sort_by_key(|track| if track.language == *b"eng" { 0u8 } else { 1u8 });

    let report = analyze(&frames, settings.field_order)?;
    let reconstruction = reconstruct(frames, &report, &settings, input_fps)?;
    write_movie(output, &reconstruction, &audio, settings.bitrate_kbps)?;

    let audio_report: Vec<Value> = audio
        .iter()
        .enumerate()
        .map(|(index, track)| {
            json!({
                "track": index + 1,
                "language": String::from_utf8_lossy(&track.language).trim().to_owned(),
                "codec": if matches!(track.spec.codec, AudioCodec::Ac3) { "ac3" } else { "aac" },
                "source_codec": track.source_codec,
                "sample_rate": track.spec.sample_rate,
                "channels": track.spec.channels,
                "samples": track.samples.len(),
            })
        })
        .collect();

    Ok(json!({
        "source": source_text,
        "output": output_text,
        "mode": settings.mode.key(),
        "mode_label": settings.mode.label(),
        "cadence": reconstruction.cadence.key(),
        "cadence_label": reconstruction.cadence.label(),
        "cadence_flags": report.flag_cadence.map(|(period, repeats)| json!([period, repeats])),
        "field_order": reconstruction.field_order.map(|order| order.key()),
        "field_order_label": reconstruction.field_order.map(|order| order.label()),
        "field_order_source": report.field_order_source,
        "cadence_phase": report.cadence_phase,
        "confidence": report.confidence,
        "interlaced_fraction": report.interlaced_fraction,
        "combing_before": reconstruction.combing_before,
        "combing_after": reconstruction.combing_after,
        "measured_combing": report.mean_combing,
        "action": reconstruction.action,
        "input_frames": report.frame_count,
        "output_frames": reconstruction.frames.len(),
        "input_fps": [input_fps.0, input_fps.1],
        "output_fps": [reconstruction.output_fps.0, reconstruction.output_fps.1],
        "audio_tracks": audio_report,
        "notes": reconstruction.notes,
    }))
}

// ---------------------------------------------------------------- unit tests

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic progressive film picture with a sharp horizontal moving
    /// block spanning full line pairs so progressive combing is zero and any
    /// cross-frame field weave shows unmistakable combing.
    fn film_frame(index: usize, width: usize, height: usize) -> SourceFrame {
        let mut luma = vec![80u8; width * height];
        let block_w = 24;
        let span = width.saturating_sub(block_w + 4).max(1);
        let block_x = 2 + (index * 7) % span;
        for y in 6..(height - 6) {
            for x in block_x..(block_x + block_w).min(width) {
                luma[y * width + x] = 220;
            }
        }
        let cw = width / 2;
        let ch = height / 2;
        SourceFrame {
            width,
            height,
            luma,
            cb: vec![128u8; cw * ch],
            cr: vec![128u8; cw * ch],
            top_field_first: None,
            repeat_first_field: false,
        }
    }

    /// True physical 3:2 pulldown keeping Top fields on even lines and Bottom
    /// fields on odd lines. `pattern_23` = true produces FFmpeg's default 2:3
    /// cadence (`[AA, BB, BC, CD, DD]`); false produces 3:2 (`[AA, AB, BC, CC, DD]`).
    fn real_pulldown_32(
        film: &[SourceFrame],
        top_first: bool,
        pattern_23: bool,
        set_flags: bool,
    ) -> Vec<SourceFrame> {
        let mut out = Vec::new();
        let flag = if set_flags { Some(top_first) } else { None };
        let mut i = 0;
        while i + 3 < film.len() {
            let a = split_spatial(&film[i]);
            let b = split_spatial(&film[i + 1]);
            let c = split_spatial(&film[i + 2]);
            let d = split_spatial(&film[i + 3]);
            let (w, h) = (film[i].width, film[i].height);
            let make = |top: &SpatialFields, bot: &SpatialFields| {
                let woven = weave_fields(top, bot, w, h);
                SourceFrame {
                    width: w,
                    height: h,
                    luma: woven.luma,
                    cb: woven.cb,
                    cr: woven.cr,
                    top_field_first: flag,
                    repeat_first_field: false,
                }
            };
            if top_first {
                if pattern_23 {
                    // TFF 2:3 -> (At,Ab), (Bt,Bb), (Bt,Cb), (Ct,Db), (Dt,Db)
                    out.push(make(&a, &a));
                    out.push(make(&b, &b));
                    out.push(make(&b, &c));
                    out.push(make(&c, &d));
                    out.push(make(&d, &d));
                } else {
                    // TFF 3:2 -> (At,Ab), (At,Bb), (Bt,Cb), (Ct,Cb), (Dt,Db)
                    out.push(make(&a, &a));
                    out.push(make(&a, &b));
                    out.push(make(&b, &c));
                    out.push(make(&c, &c));
                    out.push(make(&d, &d));
                }
            } else if pattern_23 {
                // BFF 2:3 -> (At,Ab), (Bt,Bb), (Ct,Bb), (Dt,Cb), (Dt,Db)
                out.push(make(&a, &a));
                out.push(make(&b, &b));
                out.push(make(&c, &b));
                out.push(make(&d, &c));
                out.push(make(&d, &d));
            } else {
                // BFF 3:2 -> (At,Ab), (Bt,Ab), (Ct,Bb), (Ct,Cb), (Dt,Db)
                out.push(make(&a, &a));
                out.push(make(&b, &a));
                out.push(make(&c, &b));
                out.push(make(&c, &c));
                out.push(make(&d, &d));
            }
            i += 4;
        }
        out
    }

    fn pulldown_22(film: &[SourceFrame]) -> Vec<SourceFrame> {
        let mut out = Vec::new();
        for frame in film {
            out.push(frame.clone());
            out.push(frame.clone());
        }
        out
    }

    fn interlaced(film: &[SourceFrame], top_first: bool) -> Vec<SourceFrame> {
        let mut out = Vec::new();
        for idx in 0..film.len() {
            let a = split_spatial(&film[idx]);
            let b = split_spatial(&film[(idx + 1) % film.len()]);
            let woven = if top_first {
                weave_fields(&a, &b, film[idx].width, film[idx].height)
            } else {
                weave_fields(&b, &a, film[idx].width, film[idx].height)
            };
            out.push(SourceFrame {
                width: woven.width,
                height: woven.height,
                luma: woven.luma,
                cb: woven.cb,
                cr: woven.cr,
                top_field_first: Some(top_first),
                repeat_first_field: false,
            });
        }
        out
    }

    fn planes_equal(left: &ReconstructedFrame, right: &SourceFrame) -> bool {
        left.luma == right.luma && left.cb == right.cb && left.cr == right.cr
    }

    #[test]
    fn modes_and_field_orders_parse_and_label_neutrally() {
        assert_eq!(TelecineMode::parse("auto").unwrap(), TelecineMode::Auto);
        assert_eq!(TelecineMode::parse("IVTC").unwrap(), TelecineMode::ForceIvtc);
        assert_eq!(
            TelecineMode::parse("force_deinterlace").unwrap(),
            TelecineMode::ForceDeinterlace
        );
        assert_eq!(
            TelecineMode::parse("passthrough").unwrap(),
            TelecineMode::Passthrough
        );
        assert!(TelecineMode::parse("weave").is_err());
        assert_eq!(
            FieldOrderPreference::parse("tff").unwrap(),
            FieldOrderPreference::TopFieldFirst
        );
        assert_eq!(
            FieldOrderPreference::parse("BFF").unwrap(),
            FieldOrderPreference::BottomFieldFirst
        );
        assert!(FieldOrderPreference::parse("interlaced").is_err());
        for mode in [
            TelecineMode::Auto,
            TelecineMode::ForceIvtc,
            TelecineMode::ForceDeinterlace,
            TelecineMode::Passthrough,
        ] {
            assert!(crate::design_widgets::version_number(mode.label()).is_none());
        }
        for cadence in [
            Cadence::Progressive,
            Cadence::Interlaced,
            Cadence::Telecine32,
            Cadence::Pulldown22,
            Cadence::Mixed,
        ] {
            assert!(crate::design_widgets::version_number(cadence.label()).is_none());
        }
    }

    #[test]
    fn settings_read_request_and_preserve_defaults() {
        let settings = TelecineSettings::from_request(&json!({"mode": "ivtc"})).unwrap();
        assert_eq!(settings.mode, TelecineMode::ForceIvtc);
        assert_eq!(settings.field_order, FieldOrderPreference::Auto);
        assert!(!settings.bob);
        let settings = TelecineSettings::from_request(&json!({
            "mode": "passthrough",
            "field_order": "bff",
            "bob": true,
            "bitrate_kbps": 8000,
        }))
        .unwrap();
        assert_eq!(settings.mode, TelecineMode::Passthrough);
        assert_eq!(settings.field_order, FieldOrderPreference::BottomFieldFirst);
        assert!(settings.bob);
        assert_eq!(settings.bitrate_kbps, 8000);
        assert!(TelecineSettings::from_request(&json!({"bitrate_kbps": 0})).is_err());
    }

    #[test]
    fn tff_23_and_32_pulldown_are_rebuilt_bit_exact_at_23976() {
        for pattern_23 in [true, false] {
            for set_flags in [true, false] {
                let film: Vec<SourceFrame> = (0..12).map(|i| film_frame(i, 64, 32)).collect();
                let video = real_pulldown_32(&film, true, pattern_23, set_flags);
                assert_eq!(video.len(), 15);
                let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
                assert_eq!(report.cadence, Cadence::Telecine32, "p23={pattern_23}");
                assert_eq!(report.field_order, Some(FieldOrder::TopFieldFirst));
                assert_eq!(report.cadence_phase, Some(if pattern_23 { 1 } else { 0 }));

                let rec = reconstruct(
                    video,
                    &report,
                    &TelecineSettings::default(),
                    (30_000, 1_001),
                )
                .unwrap();
                assert_eq!(rec.action, "inverse telecine");
                assert_eq!(rec.output_fps, (24_000, 1_001));
                assert_eq!(rec.frames.len(), 12);
                assert!(rec.combing_after < 0.01 && rec.combing_before > 5.0);
                for (i, frame) in rec.frames.iter().enumerate() {
                    assert!(
                        planes_equal(frame, &film[i]),
                        "p23={pattern_23} flags={set_flags}: film frame {i} mismatch"
                    );
                }
                assert!(rec.sample_durations.iter().all(|&d| d == 1001));
            }
        }
    }

    #[test]
    fn bff_23_and_32_pulldown_are_detected_and_rebuilt_bit_exact() {
        for pattern_23 in [true, false] {
            let film: Vec<SourceFrame> = (0..12).map(|i| film_frame(i, 64, 32)).collect();
            let video = real_pulldown_32(&film, false, pattern_23, false);
            assert_eq!(video.len(), 15);
            let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
            assert_eq!(report.cadence, Cadence::Telecine32, "bff p23={pattern_23}");
            assert_eq!(report.field_order, Some(FieldOrder::BottomFieldFirst));

            let rec = reconstruct(
                video,
                &report,
                &TelecineSettings::default(),
                (30_000, 1_001),
            )
            .unwrap();
            assert_eq!(rec.output_fps, (24_000, 1_001));
            assert_eq!(rec.frames.len(), 12);
            for (i, frame) in rec.frames.iter().enumerate() {
                assert!(
                    planes_equal(frame, &film[i]),
                    "bff p23={pattern_23}: film frame {i} mismatch"
                );
            }
        }
    }

    #[test]
    fn misleading_progressive_flags_do_not_break_hard_32_field_order() {
        let film: Vec<SourceFrame> = (0..12).map(|i| film_frame(i, 64, 32)).collect();
        let mut video = real_pulldown_32(&film, true, true, false);
        // Simulate an encoder that stamped top_field_first=false on TFF pixels.
        for f in &mut video {
            f.top_field_first = Some(false);
        }
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Telecine32);
        assert_eq!(report.field_order, Some(FieldOrder::TopFieldFirst));
        assert_eq!(report.field_order_source, "telecine cadence");
        let rec = reconstruct(
            video,
            &report,
            &TelecineSettings::default(),
            (30_000, 1_001),
        )
        .unwrap();
        assert_eq!(rec.frames.len(), 12);
        for (i, frame) in rec.frames.iter().enumerate() {
            assert!(planes_equal(frame, &film[i]));
        }
    }

    #[test]
    fn two_to_two_pulldown_is_detected_and_decimated() {
        let film: Vec<SourceFrame> = (0..6).map(|i| film_frame(i, 64, 32)).collect();
        let video = pulldown_22(&film);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Pulldown22);
        let rec = reconstruct(
            video,
            &report,
            &TelecineSettings::default(),
            (30_000, 1_001),
        )
        .unwrap();
        assert_eq!(rec.action, "pulldown decimation");
        assert_eq!(rec.output_fps, (15_000, 1_001));
        assert_eq!(rec.frames.len(), 6);
        for (i, frame) in rec.frames.iter().enumerate() {
            assert!(planes_equal(frame, &film[i]));
        }
    }

    #[test]
    fn progressive_material_with_sharp_lines_passes_through() {
        let mut frames: Vec<SourceFrame> = (0..8).map(|i| film_frame(i, 64, 32)).collect();
        // Add a 1-pixel horizontal progressive line to verify excess combing ignores it.
        for f in &mut frames {
            for x in 0..f.width {
                f.luma[16 * f.width + x] = 240;
            }
        }
        let report = analyze(&frames, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Progressive);
        let rec = reconstruct(
            frames,
            &report,
            &TelecineSettings::default(),
            (30_000, 1_001),
        )
        .unwrap();
        assert_eq!(rec.action, "passthrough");
        assert_eq!(rec.frames.len(), 8);
        assert_eq!(rec.output_fps, (30_000, 1_001));
    }

    #[test]
    fn interlaced_material_is_deinterlaced_and_combing_drops() {
        let film: Vec<SourceFrame> = (0..8).map(|i| film_frame(i, 64, 32)).collect();
        let video = interlaced(&film, true);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Interlaced);
        assert!(report.interlaced_fraction > 0.5);

        let rec = reconstruct(
            video,
            &report,
            &TelecineSettings::default(),
            (30_000, 1_001),
        )
        .unwrap();
        assert_eq!(rec.action, "deinterlace");
        assert_eq!(rec.output_fps, (30_000, 1_001));
        assert_eq!(rec.frames.len(), 8);
        assert!(
            rec.combing_after < rec.combing_before,
            "combing must drop: {} vs {}",
            rec.combing_after,
            rec.combing_before
        );
    }

    #[test]
    fn mixed_cadence_reconstructs_film_cycles_and_deinterlaces_tail() {
        let film: Vec<SourceFrame> = (0..18).map(|i| film_frame(i, 64, 32)).collect();
        let mut video = real_pulldown_32(&film[..8], true, false, true);
        video.extend(interlaced(&film[8..14], true));
        assert_eq!(video.len(), 16);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Mixed);
        let rec = reconstruct(
            video,
            &report,
            &TelecineSettings::default(),
            (30_000, 1_001),
        )
        .unwrap();
        assert_eq!(rec.action, "inverse telecine");
        assert_eq!(rec.frames.len(), 14);
        for (i, frame) in rec.frames.iter().take(8).enumerate() {
            assert!(planes_equal(frame, &film[i]), "film picture {i} mismatch");
        }
        assert!(rec.sample_durations[..8].iter().all(|&d| d == 5005));
        assert!(rec.sample_durations[8..].iter().all(|&d| d == 4004));
    }

    #[test]
    fn soft_telecine_rff_flags_preserve_all_film_frames_at_23976() {
        let mut frames: Vec<SourceFrame> = (0..12).map(|i| film_frame(i, 64, 32)).collect();
        for (idx, frame) in frames.iter_mut().enumerate() {
            let (tff, rff) = match idx % 4 {
                0 => (true, false),
                1 => (true, true),
                2 => (false, false),
                _ => (false, true),
            };
            frame.top_field_first = Some(tff);
            frame.repeat_first_field = rff;
        }
        let report = analyze(&frames, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Telecine32);
        assert_eq!(report.flag_cadence, Some((4, 2)));
        let rec = reconstruct(
            frames,
            &report,
            &TelecineSettings::default(),
            (30_000, 1_001),
        )
        .unwrap();
        assert_eq!(rec.action, "inverse telecine");
        assert_eq!(rec.frames.len(), 12);
        assert_eq!(rec.output_fps, (24_000, 1_001));
    }

    #[test]
    fn forced_modes_and_bob_behave_as_requested() {
        let film: Vec<SourceFrame> = (0..8).map(|i| film_frame(i, 64, 32)).collect();
        let video = interlaced(&film, true);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();

        let rec = reconstruct(
            video.clone(),
            &report,
            &TelecineSettings {
                mode: TelecineMode::ForceIvtc,
                ..Default::default()
            },
            (30_000, 1_001),
        )
        .unwrap();
        assert_eq!(rec.action, "deinterlace");
        assert!(rec.notes.iter().any(|n| n.contains("deinterlaced instead")));

        let rec = reconstruct(
            video.clone(),
            &report,
            &TelecineSettings {
                mode: TelecineMode::Passthrough,
                ..Default::default()
            },
            (30_000, 1_001),
        )
        .unwrap();
        assert_eq!(rec.action, "passthrough");
        assert_eq!(rec.frames.len(), 8);

        let rec = reconstruct(
            video,
            &report,
            &TelecineSettings {
                bob: true,
                ..Default::default()
            },
            (30_000, 1_001),
        )
        .unwrap();
        assert_eq!(rec.output_fps, (30_000, 1_001));
        assert!(rec.frames.iter().all(|f| f.height == 64));
        assert_eq!(rec.frames.len(), 8);
    }

    #[test]
    fn clock_and_ticks_keep_all_rates_exact() {
        assert_eq!(clock_and_ticks(&[(24_000, 1_001)]), (24, vec![1001]));
        assert_eq!(clock_and_ticks(&[(30_000, 1_001)]), (30, vec![1001]));
        assert_eq!(clock_and_ticks(&[(25, 1)]), (1, vec![40]));
        assert_eq!(clock_and_ticks(&[(60_000, 1_001)]), (60, vec![1001]));
        assert_eq!(clock_and_ticks(&[(15_000, 1_001)]), (15, vec![1001]));
        assert_eq!(
            clock_and_ticks(&[(24_000, 1_001), (30_000, 1_001)]),
            (120, vec![5005, 4004])
        );
    }

    #[test]
    fn empty_and_mixed_geometry_sources_are_refused() {
        assert!(analyze(&[], FieldOrderPreference::Auto)
            .unwrap_err()
            .contains("no pictures"));
        let mixed = vec![film_frame(0, 64, 32), film_frame(1, 64, 34)];
        assert!(analyze(&mixed, FieldOrderPreference::Auto)
            .unwrap_err()
            .contains("geometry"));
    }
}
