//! The telecine and pulldown detection and inverse telecine operation.
//!
//! A film recorded for television is carried as video in one of two ways. A
//! three-to-two cadence records four film pictures as five video pictures,
//! two of the five holding a field repeated from a neighbour. A two-to-two
//! cadence, the shape a double-rate recording takes, writes every film
//! picture twice. The engine measures which of the two the source carries,
//! rebuilds the film pictures the cadence hid, and writes the result as a
//! finished movie.
//!
//! The cadence is measured from the pictures themselves. Every picture is
//! split into its two fields, and the difference between each field and the
//! field before it is read: a field that repeats the field before it is a
//! held field, and the positions of the held fields name the cadence and the
//! window of the source it starts in. The repeat flags MPEG-2 pictures carry
//! are read as the cadence as well, so a source that was recorded with the
//! flags left in is recognised even when its pictures carry no field
//! repeats.
//!
//! The rebuild is exact. The two fields of every film picture are put back
//! on the lines they were recorded on, in the order the source showed them,
//! so a cadence that is measured correctly is rebuilt without a single
//! picture lost and without a single line invented. A cadence that breaks
//! inside the source is rebuilt where it carries and the pictures outside
//! it are deinterlaced by the owned motion-adaptive deinterlacer.
//!
//! The rate is kept exact across a mixed output. One clock serves every rate
//! the finished file holds, and every picture carries the length that makes
//! its own rate exact, so a source whose cadence breaks keeps the film
//! length of the cadenced pictures and the length of the pictures outside
//! the cadence at the same time.
//!
//! The owned H.264 encoder codes the rebuilt pictures and the owned MP4
//! writer finishes the file, so every sound track of the source is carried
//! unchanged.

use serde_json::{json, Value};
use std::path::Path;

use crate::media_pipeline::analysis;
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::deinterlace::{Deinterlacer, OutputMode, Parity};
use crate::media_pipeline::h264::{H264EncoderConfig, RealH264Encoder};
use crate::media_pipeline::mp4::{AudioCodec, AudioTrackSpec, Mp4Writer};
use crate::media_pipeline::ps::{EsKind, PsDemuxer};
use crate::media_pipeline::source::{self, SourceKind};
use crate::media_pipeline::types::{MediaTags, MemoryPolicy};
use crate::media_pipeline::{ac3, metadata};

type R<T> = Result<T, String>;

/// The difference below which a field is a repeat of the field before it.
///
/// Two readings of the same field differ only by the noise of the recording,
/// and the noise of a digital recording is far below this threshold. A
/// picture that moved shows a difference far above it.
const REPEAT_THRESHOLD: f64 = 4.0;

/// The mode the operation runs under.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TelecineMode {
    /// Read the cadence from the source and act on what is measured.
    #[default]
    Auto,
    /// Force the inverse telecine rebuild whatever the measurement says.
    ForceIvtc,
    /// Force the motion-adaptive deinterlace whatever the measurement says.
    ForceDeinterlace,
    /// Carry the source through without rebuilding.
    Passthrough,
}

impl TelecineMode {
    /// Read one mode key.
    pub fn parse(key: &str) -> R<Self> {
        match key.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "ivtc" | "force_ivtc" | "inverse_telecine" => Ok(Self::ForceIvtc),
            "force_deinterlace" | "deinterlace" => Ok(Self::ForceDeinterlace),
            "passthrough" | "pass_through" | "none" => Ok(Self::Passthrough),
            other => Err(format!("Unknown telecine mode {other:?}")),
        }
    }

    /// The words the mode is shown by.
    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto",
            Self::ForceIvtc => "Force inverse telecine",
            Self::ForceDeinterlace => "Force deinterlace",
            Self::Passthrough => "Passthrough",
        }
    }

    /// The key the mode is stored and sent by.
    pub fn key(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::ForceIvtc => "force_ivtc",
            Self::ForceDeinterlace => "force_deinterlace",
            Self::Passthrough => "passthrough",
        }
    }
}

/// The field order the operation is told to read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum FieldOrderPreference {
    /// Read the order from the source itself.
    #[default]
    Auto,
    /// Read the first field as the top field.
    TopFieldFirst,
    /// Read the first field as the bottom field.
    BottomFieldFirst,
}

impl FieldOrderPreference {
    /// Read one field order key.
    pub fn parse(key: &str) -> R<Self> {
        match key.trim().to_ascii_lowercase().as_str() {
            "auto" | "" => Ok(Self::Auto),
            "tff" | "top" | "top_first" => Ok(Self::TopFieldFirst),
            "bff" | "bottom" | "bottom_first" => Ok(Self::BottomFieldFirst),
            other => Err(format!("Unknown field order {other:?}")),
        }
    }
}

/// The cadence a source carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Cadence {
    /// The pictures carry no field structure.
    #[default]
    Progressive,
    /// The pictures are interlaced and carry no cadence.
    Interlaced,
    /// A three-to-two cadence: four film pictures as five video pictures.
    Telecine32,
    /// A two-to-two cadence: every film picture written twice.
    Pulldown22,
    /// A cadence that breaks inside the source.
    Mixed,
}

impl Cadence {
    /// The words the cadence is shown by.
    pub fn label(self) -> &'static str {
        match self {
            Self::Progressive => "Progressive",
            Self::Interlaced => "Interlaced",
            Self::Telecine32 => "Three-to-two telecine",
            Self::Pulldown22 => "Two-to-two pulldown",
            Self::Mixed => "Mixed cadence",
        }
    }

    /// The key the cadence is stored and sent by.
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

/// The field order one source was recorded in.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldOrder {
    /// The first field of a picture is the top field.
    TopFieldFirst,
    /// The first field of a picture is the bottom field.
    BottomFieldFirst,
}

impl FieldOrder {
    /// The words the field order is shown by.
    pub fn label(self) -> &'static str {
        match self {
            Self::TopFieldFirst => "Top field first",
            Self::BottomFieldFirst => "Bottom field first",
        }
    }

    /// The key the field order is stored and sent by.
    pub fn key(self) -> &'static str {
        match self {
            Self::TopFieldFirst => "tff",
            Self::BottomFieldFirst => "bff",
        }
    }
}

/// The settings of one telecine operation.
#[derive(Debug, Clone)]
pub struct TelecineSettings {
    /// The mode the operation runs under.
    pub mode: TelecineMode,
    /// The field order the operation reads, or auto.
    pub field_order: FieldOrderPreference,
    /// Whether the deinterlacer keeps both fields as a double-height
    /// picture instead of merging them into one picture.
    pub bob: bool,
    /// The bitrate of the finished picture stream, in kilobits per second.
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
    /// Read one operation request.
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

/// What the measurement of one source found.
#[derive(Debug, Clone)]
pub struct CadenceReport {
    /// The cadence the source carries.
    pub cadence: Cadence,
    /// The field order the source was read in.
    pub field_order: Option<FieldOrder>,
    /// Where the field order came from.
    pub field_order_source: &'static str,
    /// The window of the source the cadence starts in, when one was found.
    pub cadence_phase: Option<usize>,
    /// The period and the repeats of the cadence the repeat flags name,
    /// when the flags were read as the cadence.
    pub flag_cadence: Option<(usize, usize)>,
    /// How sure the measurement is.
    pub confidence: f64,
    /// How many pictures were measured.
    pub frame_count: usize,
    /// The share of the pictures that show combing.
    pub interlaced_fraction: f64,
    /// The notes the measurement carries.
    pub notes: Vec<String>,
}

/// One picture of a source, as the engine holds it.
#[derive(Debug, Clone)]
pub struct SourceFrame {
    /// The width of the picture in pixels.
    pub width: usize,
    /// The height of the picture in lines.
    pub height: usize,
    /// The luma plane.
    pub luma: Vec<u8>,
    /// The blue difference chroma plane.
    pub cb: Vec<u8>,
    /// The red difference chroma plane.
    pub cr: Vec<u8>,
    /// Whether the first field of the picture is the top field, when the
    /// source says so.
    pub top_field_first: Option<bool>,
    /// Whether the picture repeats the first field, when the source says so.
    pub repeat_first_field: bool,
}

/// One picture of a reconstruction.
#[derive(Debug, Clone)]
pub struct ReconstructedFrame {
    /// The width of the picture in pixels.
    pub width: usize,
    /// The height of the picture in lines.
    pub height: usize,
    /// The luma plane.
    pub luma: Vec<u8>,
    /// The blue difference chroma plane.
    pub cb: Vec<u8>,
    /// The red difference chroma plane.
    pub cr: Vec<u8>,
}

/// The result of one reconstruction.
#[derive(Debug, Clone)]
pub struct Reconstruction {
    /// The pictures the source was rebuilt into.
    pub frames: Vec<ReconstructedFrame>,
    /// The action the operation took.
    pub action: &'static str,
    /// The cadence the source was measured to carry.
    pub cadence: Cadence,
    /// The field order the pictures were read in.
    pub field_order: Option<FieldOrder>,
    /// The frame rate the output runs at, as an exact rational.
    pub output_fps: (u32, u32),
    /// The frame rate the finished file records as its clock.
    pub writer_fps: u32,
    /// The length of every output picture, in the units of the clock.
    pub sample_durations: Vec<u32>,
    /// The notes the reconstruction carries.
    pub notes: Vec<String>,
}

/// The two fields of one picture, held apart.
#[derive(Debug, Clone)]
struct Fields {
    first_luma: Vec<u8>,
    second_luma: Vec<u8>,
    first_cb: Vec<u8>,
    second_cb: Vec<u8>,
    first_cr: Vec<u8>,
    second_cr: Vec<u8>,
}

/// Split one picture into its two fields.
///
/// The first field holds the even lines of the picture when the picture is
/// read top first, and the odd lines when it is read bottom first. The
/// chroma planes are split the same way, at half the line count.
fn split_fields(frame: &SourceFrame, top_first: bool) -> Fields {
    let width = frame.width;
    let height = frame.height;
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let mut first_luma = Vec::with_capacity(width * height / 2);
    let mut second_luma = Vec::with_capacity(width * height / 2);
    let mut first_cb = Vec::with_capacity(chroma_width * chroma_height / 2);
    let mut second_cb = Vec::with_capacity(chroma_width * chroma_height / 2);
    let mut first_cr = Vec::with_capacity(chroma_width * chroma_height / 2);
    let mut second_cr = Vec::with_capacity(chroma_width * chroma_height / 2);
    for line in 0..height {
        let start = line * width;
        let target = if (line % 2 == 0) == top_first {
            &mut first_luma
        } else {
            &mut second_luma
        };
        target.extend_from_slice(&frame.luma[start..start + width]);
    }
    for line in 0..chroma_height {
        let start = line * chroma_width;
        let target = if (line % 2 == 0) == top_first {
            &mut first_cb
        } else {
            &mut second_cb
        };
        target.extend_from_slice(&frame.cb[start..start + chroma_width]);
    }
    for line in 0..chroma_height {
        let start = line * chroma_width;
        let target = if (line % 2 == 0) == top_first {
            &mut first_cr
        } else {
            &mut second_cr
        };
        target.extend_from_slice(&frame.cr[start..start + chroma_width]);
    }
    Fields {
        first_luma,
        second_luma,
        first_cb,
        second_cb,
        first_cr,
        second_cr,
    }
}

/// Join two fields into one picture, the first field on the even lines.
///
/// A field holds one line for every two lines of the picture, so the field
/// row of a picture line is the line halved: the even lines of the picture
/// read the first field and the odd lines read the second.
fn join_luma(first: &[u8], second: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(width * height);
    for line in 0..height {
        let start = (line / 2) * width;
        let source = if line % 2 == 0 { first } else { second };
        out.extend_from_slice(&source[start..start + width]);
    }
    out
}

/// The combing of one picture: the mean difference between neighbouring
/// lines.
///
/// A progressive picture carries the same scene on neighbouring lines, so
/// its combing is small. An interlaced picture carries two moments of time on
/// neighbouring lines, so anything that moved combs and its combing is high.
fn combing(frame: &SourceFrame) -> f64 {
    let width = frame.width;
    let height = frame.height;
    if width < 2 || height < 3 {
        return 0.0;
    }
    let mut total = 0u64;
    let mut count = 0u64;
    for line in (0..height - 1).step_by(2) {
        for x in (0..width).step_by(4) {
            let above = frame.luma[line * width + x] as i64;
            let below = frame.luma[(line + 1) * width + x] as i64;
            total += (above - below).unsigned_abs();
            count += 1;
        }
    }
    if count == 0 {
        0.0
    } else {
        total as f64 / count as f64
    }
}

/// The mean absolute difference between two planes of the same geometry.
fn plane_difference(left: &[u8], right: &[u8]) -> f64 {
    if left.is_empty() || right.is_empty() || left.len() != right.len() {
        return f64::from(u32::MAX);
    }
    let mut total = 0u64;
    for (a, b) in left.iter().zip(right.iter()) {
        total += u64::from(a.abs_diff(*b));
    }
    total as f64 / left.len() as f64
}

/// The median of a set of readings.
fn median(mut values: Vec<f64>) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    values[values.len() / 2]
}

/// The greatest common divisor of two numbers.
fn gcd(left: u32, right: u32) -> u32 {
    let (mut a, mut b) = (left.max(right), left.min(right));
    while b != 0 {
        let next = a % b;
        a = b;
        b = next;
    }
    a.max(1)
}

/// The greatest common divisor of two numbers, in wide arithmetic.
fn gcd_u64(left: u64, right: u64) -> u64 {
    let (mut a, mut b) = (left.max(right), left.min(right));
    while b != 0 {
        let next = a % b;
        a = b;
        b = next;
    }
    a.max(1)
}

/// The least common multiple of two numbers.
fn lcm_u64(left: u64, right: u64) -> u64 {
    left / gcd_u64(left, right) * right
}

/// Reduce one rate to its smallest whole numbers.
fn reduce_rate(numerator: u32, denominator: u32) -> (u32, u32) {
    let numerator = numerator.max(1);
    let denominator = denominator.max(1);
    let shared = gcd(numerator, denominator);
    (numerator / shared, denominator / shared)
}

/// One clock for every rate the output carries, and the length of every
/// picture under that clock.
///
/// The file records a whole number of frames per second as its clock, and
/// every picture carries the length that makes its own rate exact. One clock
/// serves every rate when it is a multiple of the smallest whole rate of
/// every rate once the greatest common divisor of that rate and one thousand
/// is taken out. A mixed output — film pictures at twenty-four thousand one
/// thousand and first over one thousand and first beside recorded pictures at
/// thirty thousand one thousand and first over one thousand and first —
/// therefore runs on a clock of one hundred and twenty with pictures of five
/// thousand and five ticks and four thousand and four ticks, and every rate
/// stays exact under it.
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

/// Every reading the measurement of one source takes.
struct Measurements {
    /// The combing of every picture.
    combs: Vec<f64>,
    /// The difference between the first fields of neighbouring pictures.
    first_difference: Vec<f64>,
    /// The difference between the second fields of neighbouring pictures.
    second_difference: Vec<f64>,
    /// The share of the pictures whose combing is above the threshold.
    interlaced_fraction: f64,
    /// The threshold above which a picture is read as interlaced.
    comb_threshold: f64,
    /// The difference below which a field is a repeat of the field before
    /// it.
    repeat_threshold: f64,
    /// Whether the picture repeats the one before it.
    copies: Vec<bool>,
    /// The share of the pictures that repeat the one before them.
    copy_fraction: f64,
    /// The fields of every picture.
    splits: Vec<Fields>,
}

/// Take every reading the measurement needs from one source.
fn measure(frames: &[SourceFrame], order: FieldOrder) -> Measurements {
    let top_first = order == FieldOrder::TopFieldFirst;
    let combs: Vec<f64> = frames.iter().map(combing).collect();
    let comb_threshold = (median(combs.clone()) * 0.5).max(2.0);
    let interlaced_fraction = if combs.is_empty() {
        0.0
    } else {
        combs.iter().filter(|value| **value > comb_threshold).count() as f64 / combs.len() as f64
    };

    let splits: Vec<Fields> = frames
        .iter()
        .map(|frame| split_fields(frame, top_first))
        .collect();
    let mut first_difference = Vec::new();
    let mut second_difference = Vec::new();
    for pair in splits.windows(2) {
        first_difference.push(plane_difference(&pair[0].first_luma, &pair[1].first_luma));
        second_difference.push(plane_difference(&pair[0].second_luma, &pair[1].second_luma));
    }
    let mut all_differences = first_difference.clone();
    all_differences.extend_from_slice(&second_difference);
    let repeat_threshold = (median(all_differences) * 0.1).max(REPEAT_THRESHOLD);
    let copies: Vec<bool> = first_difference
        .iter()
        .zip(second_difference.iter())
        .map(|(first, second)| *first < repeat_threshold && *second < repeat_threshold)
        .collect();
    let copy_fraction = if copies.is_empty() {
        0.0
    } else {
        copies.iter().filter(|copy| **copy).count() as f64 / copies.len() as f64
    };

    Measurements {
        combs,
        first_difference,
        second_difference,
        interlaced_fraction,
        comb_threshold,
        repeat_threshold,
        copies,
        copy_fraction,
        splits,
    }
}

/// Read the field order of one source.
///
/// The picture flags are read when every picture of the source carries the
/// same flag, because a flag the source itself states is the strongest
/// reading there is. Otherwise the continuity of the fields is measured: the
/// field that continues the one before it without a jump is the field the
/// pictures were recorded in.
fn detect_field_order(
    frames: &[SourceFrame],
    preference: FieldOrderPreference,
) -> (FieldOrder, &'static str) {
    match preference {
        FieldOrderPreference::TopFieldFirst => {
            return (FieldOrder::TopFieldFirst, "requested")
        }
        FieldOrderPreference::BottomFieldFirst => {
            return (FieldOrder::BottomFieldFirst, "requested")
        }
        FieldOrderPreference::Auto => {}
    }

    let mut uniform = true;
    let mut flagged = None;
    for frame in frames {
        match frame.top_field_first {
            Some(flag) => match flagged {
                None => flagged = Some(flag),
                Some(previous) if previous == flag => {}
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

    // Measure the continuity of the fields: split every picture into its two
    // fields and read which reading continues the one before it.
    let mut top_score = 0.0f64;
    let mut bottom_score = 0.0f64;
    for window in frames.windows(3) {
        let [first, second, third] = window else {
            continue;
        };
        let top_first = split_fields(first, true);
        let top_second = split_fields(second, true);
        let top_third = split_fields(third, true);
        let bottom_first = split_fields(first, false);
        let bottom_second = split_fields(second, false);
        let bottom_third = split_fields(third, false);
        top_score += order_score(
            &top_first.first_luma,
            &top_second.second_luma,
            &top_second.first_luma,
            &top_third.first_luma,
        );
        bottom_score += order_score(
            &bottom_first.first_luma,
            &bottom_second.second_luma,
            &bottom_second.first_luma,
            &bottom_third.first_luma,
        );
    }
    if top_score > bottom_score * 1.25 {
        (FieldOrder::TopFieldFirst, "field continuity")
    } else if bottom_score > top_score * 1.25 {
        (FieldOrder::BottomFieldFirst, "field continuity")
    } else {
        (FieldOrder::TopFieldFirst, "measured, ambiguous")
    }
}

/// One vote of the field continuity reading.
fn order_score(first: &[u8], held: &[u8], next: &[u8], after: &[u8]) -> f64 {
    let jump = plane_difference(first, held);
    let step = plane_difference(held, next);
    let after_step = plane_difference(next, after);
    1.0 / (1.0 + jump - (step + after_step) * 0.5).max(0.001)
}

/// The cadence the repeat flags of the pictures name.
///
/// MPEG-2 pictures carry the flags that say whether a picture repeats the
/// one before it and which field comes first. A source that carries the
/// flags of a cadence is a film source that was recorded with the flags left
/// in, and the flags are read as the cadence itself: the period the flags
/// cycle through and the number of pictures of one period that repeat the
/// picture before them.
fn flag_cadence(frames: &[SourceFrame]) -> Option<(usize, usize)> {
    let count = frames.len();
    if count < 8 {
        return None;
    }
    for period in [4usize, 5] {
        let mut flags = Vec::with_capacity(count);
        let mut known = true;
        for frame in frames {
            match frame.top_field_first {
                Some(first) => flags.push((first, frame.repeat_first_field)),
                None => {
                    known = false;
                    break;
                }
            }
        }
        if !known {
            continue;
        }
        let mut consistent = true;
        for (index, flag) in flags.iter().enumerate() {
            if *flag != flags[index % period] {
                consistent = false;
                break;
            }
        }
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

/// Score the cadence phase of one source: for every window of the source,
/// read whether the fields repeat on the three-to-two pattern.
///
/// A window that carries the cadence repeats the first field of its second
/// picture with the first field of the window, and repeats the second field
/// of its fourth picture with the second field of the third. The windows of
/// one phase sit five pictures apart, so every phase is scored over the
/// windows it names.
fn cadence_phase_scores(measurements: &Measurements) -> (usize, f64, usize) {
    let count = measurements.splits.len();
    let mut best = (0usize, 0.0f64, 0usize);
    for offset in 0..5 {
        let mut matches = 0usize;
        let mut windows = 0usize;
        let mut start = offset;
        while start + 4 < count {
            windows += 1;
            let first_repeat = measurements.first_difference[start]
                < measurements.repeat_threshold;
            let second_repeat = measurements.second_difference[start + 2]
                < measurements.repeat_threshold;
            if first_repeat && second_repeat {
                matches += 1;
            }
            start += 5;
        }
        if windows == 0 {
            continue;
        }
        let score = matches as f64 / windows as f64;
        if score > best.1 || (score == best.1 && windows > best.2) {
            best = (offset, score, windows);
        }
    }
    best
}

/// Score the two-to-two cadence of one source: the picture that repeats the
/// one before it sits at an even or at an odd place.
fn pulldown22_score(measurements: &Measurements) -> Option<(usize, f64)> {
    let copies = &measurements.copies;
    if copies.is_empty() {
        return None;
    }
    let mut best = None;
    for alignment in [0usize, 1] {
        let mut matches = 0usize;
        for (index, copy) in copies.iter().enumerate() {
            if *copy == (index % 2 == alignment) {
                matches += 1;
            }
        }
        let score = matches as f64 / copies.len() as f64;
        if best.map_or(true, |(_, best_score)| score > best_score) {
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

/// Measure the cadence of one source.
///
/// The field order is read first, because the fields are split by it, and
/// every reading of the cadence is taken under that order. The cadence the
/// repeat flags name is read before the pictures are measured, so a source
/// that was recorded with the flags left in is recognised as a film source
/// even when its pictures carry no field repeats.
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
    let (order, order_source) = detect_field_order(frames, preference);
    let measurements = measure(frames, order);

    let mut notes = Vec::new();
    let mut flags_cadence = None;
    let (cadence, phase, confidence) =
        if let Some((alignment, score)) = pulldown22_score(&measurements) {
            notes.push(format!(
                "Every second picture repeats the one before it; the cadence is decimated by two \
                 at alignment {alignment}."
            ));
            (Cadence::Pulldown22, Some(alignment), score)
        } else if let Some(cadence_flags) = flag_cadence(frames) {
            flags_cadence = Some(cadence_flags);
            notes.push(
                "The pictures carry the repeat flags of a three-to-two cadence; the flags are \
                 read as the cadence."
                    .into(),
            );
            (Cadence::Telecine32, None, 0.9)
        } else if measurements.copy_fraction >= 0.9 {
            notes.push(
                "Almost every picture repeats the one before it; the cadence is decimated by \
                 two."
                    .into(),
            );
            (Cadence::Pulldown22, None, 1.0)
        } else if measurements.interlaced_fraction >= 0.3 {
            let (offset, score, windows) = cadence_phase_scores(&measurements);
            if windows == 0 {
                (Cadence::Interlaced, None, 1.0)
            } else if score < 0.35 {
                (Cadence::Interlaced, None, 0.5)
            } else if score < 0.75 {
                notes.push(
                    "The cadence breaks inside the source; the pictures are rebuilt where the \
                     cadence carries and deinterlaced where it does not."
                        .into(),
                );
                (Cadence::Mixed, Some(offset), score)
            } else {
                notes.push(
                    "The source carries a three-to-two cadence; the pictures are rebuilt as film \
                     pictures."
                        .into(),
                );
                (Cadence::Telecine32, Some(offset), score)
            }
        } else {
            notes.push(
                "The pictures carry no field structure; the source is progressive."
                    .into(),
            );
            (Cadence::Progressive, None, 1.0 - measurements.interlaced_fraction)
        };

    Ok(CadenceReport {
        cadence,
        field_order: Some(order),
        field_order_source: order_source,
        cadence_phase: phase,
        flag_cadence: flags_cadence,
        confidence: confidence.clamp(0.0, 1.0),
        frame_count: frames.len(),
        interlaced_fraction: measurements.interlaced_fraction,
        notes,
    })
}

// ----------------------------------------------------------- reconstruct

/// The fate of one picture in a reconstruction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Segment {
    /// A whole three-to-two window, rebuilt as four film pictures.
    Film(usize),
    /// Pictures that carry no cadence, deinterlaced as they stand.
    Raw(usize, usize),
}

/// Run the owned motion-adaptive deinterlacer over a run of pictures.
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
    let mut out = Vec::new();
    for index in indices {
        let frame = &frames[*index];
        let top_first = frame
            .top_field_first
            .unwrap_or(order == FieldOrder::TopFieldFirst);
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

/// Stack one picture into a picture of twice the height, with the picture
/// filling both halves, so a bobbed picture and a stacked picture share one
/// geometry.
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

/// Rebuild the pictures of one source under the measured cadence.
///
/// The pictures are consumed. The plan names the action taken, the rate the
/// output runs at and the length of every output picture, so the finished
/// file keeps the duration of the source.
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
    let measurements = measure(&frames, order);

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
            "Inverse telecine was asked for and no cadence was found; the pictures are \
             deinterlaced instead."
                .into(),
        );
    }

    let parity = match settings.field_order {
        FieldOrderPreference::TopFieldFirst => Parity::Top,
        FieldOrderPreference::BottomFieldFirst => Parity::Bottom,
        FieldOrderPreference::Auto => Parity::Auto,
    };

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
            let phase = report.cadence_phase.unwrap_or(0).min(4);
            // Work out the fate of every picture: a window of five pictures
            // that carries the cadence becomes four film pictures, and the
            // pictures outside the cadence are deinterlaced.
            let mut segments: Vec<Segment> = Vec::new();
            let mut run_start = 0usize;
            let mut start = phase;
            while start + 4 < n {
                let repeat = measurements.first_difference[start]
                    < measurements.repeat_threshold
                    && measurements.second_difference[start + 2]
                        < measurements.repeat_threshold;
                if repeat {
                    if run_start < start {
                        segments.push(Segment::Raw(run_start, start));
                    }
                    segments.push(Segment::Film(start));
                    run_start = start + 5;
                    start += 5;
                } else {
                    start += 1;
                }
            }
            if run_start < n {
                segments.push(Segment::Raw(run_start, n));
            }
            let carries_cadence = segments
                .iter()
                .any(|segment| matches!(segment, Segment::Film(_)));
            if carries_cadence {
                let mut had_tail = false;
                for segment in &segments {
                    match *segment {
                        Segment::Film(start) => {
                            let splits = &measurements.splits;
                            // The window holds four film pictures: the whole
                            // picture at its start, the pictures whose fields
                            // span the boundary, and the whole picture at its
                            // end.
                            out_frames.push(join_fields(
                                &splits[start],
                                width,
                                height,
                                order,
                            ));
                            out_frames.push(join_across_fields(
                                &splits[start + 1],
                                &splits[start + 2],
                                width,
                                height,
                            ));
                            out_frames.push(join_across_fields(
                                &splits[start + 2],
                                &splits[start + 3],
                                width,
                                height,
                            ));
                            out_frames.push(join_fields(
                                &splits[start + 4],
                                width,
                                height,
                                order,
                            ));
                            for _ in 0..4 {
                                out_rates.push(film_fps);
                            }
                        }
                        Segment::Raw(from, to) => {
                            had_tail = true;
                            let indices: Vec<usize> = (from..to).collect();
                            let deinterlaced =
                                deinterlace_run(&frames, &indices, order, parity, settings.bob);
                            out_frames.extend(deinterlaced);
                            for _ in from..to {
                                out_rates.push(input_fps);
                            }
                        }
                    }
                }
                if had_tail {
                    notes.push(
                        "Part of the source carries no cadence; those pictures are deinterlaced \
                         and keep the length they had."
                            .into(),
                    );
                }
            } else {
                // No window of the source carries field repeats: the pictures
                // are film pictures already, so every picture is kept and the
                // rate of the source is kept, so the length does not change.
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
                notes.push(
                    "No window of the source carries field repeats; every picture is a film \
                     picture, so every picture is kept as it is."
                        .into(),
                );
            }
        }
        "pulldown decimation" => {
            // Keep every second picture. The alignment that keeps the
            // pictures that are not copies of the one before them is
            // preferred, so a cadence that starts mid-pair still keeps whole
            // film pictures.
            let alignment = (0..2usize)
                .map(|candidate| {
                    // A kept picture is a copy when it repeats the picture
                    // before it, and the first picture of the source has no
                    // picture before it.
                    let copies_kept = (candidate..n)
                        .step_by(2)
                        .filter(|index| {
                            *index > 0
                                && measurements
                                    .copies
                                    .get(*index - 1)
                                    .copied()
                                    .unwrap_or(false)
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
            let mean_comb: f64 =
                kept.iter().map(|index| measurements.combs[*index]).sum::<f64>()
                    / kept.len() as f64;
            if mean_comb > measurements.comb_threshold {
                // The kept pictures still comb: the cadence doubled
                // interlaced pictures, so the combing is taken out as well.
                let deinterlaced = deinterlace_run(&frames, &kept, order, parity, settings.bob);
                out_frames = deinterlaced;
                for _ in 0..out_frames.len() {
                    out_rates.push(half_fps);
                }
                notes.push(
                    "The doubled pictures still combed; the combing was taken out as well."
                        .into(),
                );
            } else {
                for index in &kept {
                    let frame = &frames[*index];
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
                    "The source holds an odd number of pictures; the last picture has no pair \
                     and the duration is off by half a picture."
                        .into(),
                );
            }
        }
        _ => {
            // deinterlace
            let indices: Vec<usize> = (0..n).collect();
            out_frames = deinterlace_run(&frames, &indices, order, parity, settings.bob);
            for _ in 0..out_frames.len() {
                out_rates.push(input_fps);
            }
        }
    }

    // Bob keeps both fields of every picture inside one picture of twice the
    // height, so the pictures that did not come from the deinterlacer are
    // stacked to the same height. The rate does not change.
    if settings.bob {
        let target = height * 2;
        for frame in out_frames.iter_mut() {
            if frame.height != target {
                *frame = stacked(frame);
            }
        }
    }

    // One clock keeps every rate of the output exact, so a source whose
    // cadence breaks keeps the film length of the cadenced pictures and the
    // length of the pictures outside the cadence at the same time.
    let mut distinct: Vec<(u32, u32)> = Vec::new();
    for rate in &out_rates {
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
            let position = distinct
                .iter()
                .position(|candidate| *candidate == reduced)
                .unwrap_or(0);
            ticks[position]
        })
        .collect();

    let output_fps = out_rates.first().copied().unwrap_or(input_fps);

    Ok(Reconstruction {
        frames: out_frames,
        action,
        cadence: report.cadence,
        field_order: report.field_order,
        output_fps,
        writer_fps,
        sample_durations,
        notes: {
            notes.extend(report.notes.iter().cloned());
            notes
        },
    })
}

/// Join the two fields of one picture back into a progressive picture.
///
/// The first field of the picture is placed on the even lines when the
/// pictures are read top first, and on the odd lines when they are read
/// bottom first, so the rebuilt picture carries the fields in the order the
/// source showed them.
fn join_fields(
    fields: &Fields,
    width: usize,
    height: usize,
    order: FieldOrder,
) -> ReconstructedFrame {
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    let (top_luma, bottom_luma, top_cb, bottom_cb, top_cr, bottom_cr) = match order {
        FieldOrder::TopFieldFirst => (
            &fields.first_luma,
            &fields.second_luma,
            &fields.first_cb,
            &fields.second_cb,
            &fields.first_cr,
            &fields.second_cr,
        ),
        FieldOrder::BottomFieldFirst => (
            &fields.second_luma,
            &fields.first_luma,
            &fields.second_cb,
            &fields.first_cb,
            &fields.second_cr,
            &fields.first_cr,
        ),
    };
    ReconstructedFrame {
        width,
        height,
        luma: join_luma(top_luma, bottom_luma, width, height),
        cb: join_luma(top_cb, bottom_cb, chroma_width, chroma_height),
        cr: join_luma(top_cr, bottom_cr, chroma_width, chroma_height),
    }
}

/// Join the second field of one picture with the first field of the next.
fn join_across_fields(
    previous: &Fields,
    next: &Fields,
    width: usize,
    height: usize,
) -> ReconstructedFrame {
    let chroma_width = width / 2;
    let chroma_height = height / 2;
    ReconstructedFrame {
        width,
        height,
        luma: join_luma(&previous.second_luma, &next.first_luma, width, height),
        cb: join_luma(
            &previous.second_cb,
            &next.first_cb,
            chroma_width,
            chroma_height,
        ),
        cr: join_luma(
            &previous.second_cr,
            &next.first_cr,
            chroma_width,
            chroma_height,
        ),
    }
}

/// The action the mode and the cadence together name.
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

// ----------------------------------------------------------------- audio

/// One sound track of a source, held ready to be written.
struct OwnedAudio {
    /// The track specification the finished file carries.
    spec: AudioTrackSpec,
    /// The samples of the track, unchanged.
    samples: Vec<Vec<u8>>,
    /// How many samples one sample of the track carries.
    samples_per_channel: u32,
    /// The language of the track, in the three letter code.
    language: [u8; 3],
}

/// The words a language code is shown by.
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

/// Read every sound track of a finished movie, unchanged.
fn mp4_audio_tracks(path: &Path) -> R<Vec<OwnedAudio>> {
    let tracks = crate::media_pipeline::mp4::read_tracks(path)?;
    let mut file = std::fs::File::open(path).map_err(|e| format!("Cannot read the movie: {e}"))?;
    let mut out = Vec::new();
    for track in tracks.iter().filter(|track| !track.is_video()) {
        let language = track.language_iso639_2;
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
            track.sample_delta.max(1)
        };
        let mut samples = Vec::with_capacity(track.sizes.len());
        for index in 0..track.sizes.len() {
            samples.push(crate::media_pipeline::mp4::read_sample(
                &mut file, track, index,
            )?);
        }
        out.push(OwnedAudio {
            spec,
            samples,
            samples_per_channel,
            language,
        });
    }
    Ok(out)
}

/// The sound stream identifiers a program stream carries.
///
/// The demuxer locks onto the first sound stream it meets, so the streams are
/// enumerated by walking the pack and packet structure of the file itself.
fn program_stream_audio_ids(path: &Path) -> R<Vec<u8>> {
    let data = std::fs::read(path).map_err(|e| format!("Cannot read the source: {e}"))?;
    let mut ids: Vec<u8> = Vec::new();
    let mut pos = 0usize;
    while pos + 14 <= data.len() {
        if data[pos] != 0 || data[pos + 1] != 0 || data[pos + 2] != 1 || data[pos + 3] != 0xBA {
            pos += 1;
            continue;
        }
        let pack_length = u16::from_be_bytes([data[pos + 12], data[pos + 13]]) as usize & 0x1FFF;
        let stuffing = usize::from(data[pos + 13] & 7);
        let pack_end = (pos + 14 + pack_length).min(data.len());
        let mut cursor = pos + 14 + stuffing;
        while cursor + 9 <= pack_end {
            if data[cursor] != 0 || data[cursor + 1] != 0 || data[cursor + 2] != 1 {
                // Not a packet boundary; walk to the next pack.
                break;
            }
            let stream_id = data[cursor + 3];
            let packet_length = u16::from_be_bytes([data[cursor + 4], data[cursor + 5]]) as usize;
            if !(0xC0..=0xDF).contains(&stream_id) && stream_id != 0xBD {
                cursor += 1;
                continue;
            }
            if data.get(cursor + 6).copied().unwrap_or(0) & 0xC0 != 0x80 {
                cursor += 1;
                continue;
            }
            if stream_id == 0xBD {
                // A DVD private stream: the substream byte names the audio.
                let payload =
                    cursor + 9 + usize::from(data.get(cursor + 8).copied().unwrap_or(0));
                if let Some(&sub) = data.get(payload) {
                    if (0x80..=0x8F).contains(&sub) && !ids.contains(&sub) {
                        ids.push(sub);
                    }
                }
            } else if !ids.contains(&stream_id) {
                ids.push(stream_id);
            }
            if packet_length == 0 {
                break;
            }
            cursor += 9 + packet_length;
        }
        pos = pack_end.max(pos + 1);
    }
    Ok(ids)
}

/// Read every sound track of a program stream.
///
/// A program stream carries its sound as bare elementary streams, and a
/// finished movie carries sound as finished samples, so the tracks are read
/// as Dolby Digital syncframes and carried unchanged.
fn ps_audio_tracks(path: &Path) -> R<Vec<OwnedAudio>> {
    let ids = program_stream_audio_ids(path)?;
    let mut out = Vec::new();
    for id in ids {
        let mut demuxer = PsDemuxer::open(path)?.only_audio(id);
        let mut data = Vec::new();
        while let Some(chunk) = demuxer.next_chunk()? {
            if chunk.kind == EsKind::Audio {
                data.extend_from_slice(&chunk.data);
            }
        }
        let split = ac3::split_syncframes(&data);
        if split.frames.is_empty() {
            continue;
        }
        let info = ac3::parse_frame_header(&split.frames[0]);
        let (sample_rate, channels) = match info {
            Some(info) => (info.sample_rate.max(1), info.channels.max(1)),
            None => (48_000, 2),
        };
        out.push(OwnedAudio {
            spec: AudioTrackSpec::ac3("Unknown", *b"und", sample_rate, channels),
            samples: split.frames,
            samples_per_channel: 1536,
            language: *b"und",
        });
    }
    Ok(out)
}

// ---------------------------------------------------------------- output

/// Write the reconstructed pictures and the sound tracks as a finished movie.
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
    // Every track is declared before the first sample is written.
    let mut audio_tracks = Vec::with_capacity(audio.len());
    for track in audio {
        audio_tracks.push(writer.add_audio(track.spec.clone()));
    }

    // The encoder is built once and asked for its configuration record
    // before the first picture is written, so the finished file carries the
    // record of the pictures it holds.
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let encoder_fps = ((reconstruction.output_fps.0 as f64)
        / (reconstruction.output_fps.1.max(1) as f64))
        .round()
        .max(1.0) as u32;
    let mut encoder = RealH264Encoder::with_config(H264EncoderConfig::new(
        first.width,
        first.height,
        encoder_fps,
        bitrate_kbps.max(200),
    ));
    writer.set_video_config(encoder.avcc_record());

    // The media clock of the file is the clock of the reconstruction, and
    // every picture carries the length that makes its own rate exact under
    // that clock, so the finished file keeps the duration of the source.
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
            index == 0,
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

// -------------------------------------------------------------- operation

/// The frame rate a source runs at, as an exact rational.
fn source_fps(path: &Path, kind: &SourceKind) -> R<(u32, u32)> {
    match kind {
        SourceKind::Mp4 => {
            let tracks = crate::media_pipeline::mp4::read_tracks(path)?;
            let video = tracks
                .iter()
                .find(|track| track.is_video())
                .ok_or("The movie has no picture track")?;
            if video.sample_delta == 0 {
                return Err("The picture track of the movie carries no clock".into());
            }
            Ok((video.timescale, video.sample_delta))
        }
        SourceKind::ProgramStream => {
            let info = PsDemuxer::probe(path)?;
            Ok(info.fps)
        }
        _ => {
            let info = source::probe(path)?;
            Ok(info.fps)
        }
    }
}

/// Run the telecine operation over one source.
///
/// The source is read, its cadence is measured, the pictures are rebuilt
/// under the measured cadence and the result is written as a finished movie
/// with every sound track of the source carried unchanged.
pub fn operation(input: &Value) -> R<Value> {
    let settings = TelecineSettings::from_request(input)?;
    let source_text = input
        .get("source")
        .and_then(Value::as_str)
        .ok_or("Supply the source file with \"source\"")?;
    let output_text = input
        .get("output")
        .and_then(Value::as_str)
        .ok_or("Supply the output file with \"output\"")?;
    let source = Path::new(source_text);
    let output = Path::new(output_text);
    let kind = source::detect(source)?;

    let mut frames: Vec<SourceFrame> = Vec::new();
    let mut audio = match kind {
        SourceKind::Mp4 => {
            let track = analysis::decode_video(source)?;
            for frame in track.frames {
                frames.push(SourceFrame {
                    width: frame.width,
                    height: frame.height,
                    luma: frame.y,
                    cb: frame.u,
                    cr: frame.v,
                    top_field_first: None,
                    repeat_first_field: false,
                });
            }
            mp4_audio_tracks(source)?
        }
        SourceKind::ProgramStream => {
            analysis::program_pictures(source, 0, |frame| {
                frames.push(SourceFrame {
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
            ps_audio_tracks(source)?
        }
        SourceKind::Mpeg2Elementary => {
            analysis::elementary_pictures(source, |frame| {
                frames.push(SourceFrame {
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
            Vec::new()
        }
        other => {
            return Err(format!(
                "The telecine operation reads a movie, a program stream or a bare MPEG-2 stream; \
                 this source is a {:?}",
                other
            ))
        }
    };
    // English leads the sound tracks, so the finished file opens on it: the
    // first track a player meets is the one it picks, and the writer marks
    // the first track as the default. The sort is stable, so every other
    // track keeps the order the source carried it in.
    audio.sort_by(|a, b| {
        let rank = |track: &OwnedAudio| {
            if track.language == *b"eng" {
                0
            } else {
                1
            }
        };
        rank(a).cmp(&rank(b))
    });
    if frames.is_empty() {
        return Err("The source holds no pictures".into());
    }
    let input_fps = source_fps(source, &kind)?;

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
        "action": reconstruction.action,
        "input_frames": report.frame_count,
        "output_frames": reconstruction.frames.len(),
        "input_fps": [input_fps.0, input_fps.1],
        "output_fps": [reconstruction.output_fps.0, reconstruction.output_fps.1],
        "audio_tracks": audio_report,
        "notes": reconstruction.notes,
    }))
}

// ----------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic film picture that differs from every other: a plain
    /// background with one block that moves by a fixed step in every
    /// picture. The block spans whole line pairs, so a progressive picture
    /// of this content shows no combing, and two pictures of it read as
    /// interlaced when their blocks sit at different places.
    fn film_frame(index: usize, width: usize, height: usize) -> SourceFrame {
        let mut luma = vec![100u8; width * height];
        let block_width = 25;
        let span = width.saturating_sub(block_width + 4).max(1);
        let block_x = 2 + (index * 7) % span;
        for y in 6..24 {
            for x in block_x..(block_x + block_width).min(width) {
                luma[y * width + x] = 220;
            }
        }
        let chroma_width = width / 2;
        let chroma_height = height / 2;
        let cb = vec![128u8; chroma_width * chroma_height];
        let cr = vec![128u8; chroma_width * chroma_height];
        SourceFrame {
            width,
            height,
            luma,
            cb,
            cr,
            top_field_first: None,
            repeat_first_field: false,
        }
    }

    /// Build one picture from two fields, placing the first field on the
    /// lines the picture flag names: the even lines when top first, the odd
    /// lines otherwise.
    fn assemble(
        first_luma: &[u8],
        second_luma: &[u8],
        first_cb: &[u8],
        second_cb: &[u8],
        first_cr: &[u8],
        second_cr: &[u8],
        width: usize,
        height: usize,
        top_first: bool,
    ) -> SourceFrame {
        let (luma_first, luma_second) = if top_first {
            (first_luma, second_luma)
        } else {
            (second_luma, first_luma)
        };
        let (cb_first, cb_second) = if top_first {
            (first_cb, second_cb)
        } else {
            (second_cb, first_cb)
        };
        let (cr_first, cr_second) = if top_first {
            (first_cr, second_cr)
        } else {
            (second_cr, first_cr)
        };
        SourceFrame {
            width,
            height,
            luma: join_luma(luma_first, luma_second, width, height),
            cb: join_luma(cb_first, cb_second, width / 2, height / 2),
            cr: join_luma(cr_first, cr_second, width / 2, height / 2),
            top_field_first: Some(top_first),
            repeat_first_field: false,
        }
    }

    /// Interleave two fields into one picture, the first field on the lines
    /// the picture flag names.
    fn interleave(first: &SourceFrame, second: &SourceFrame, top_first: bool) -> SourceFrame {
        let a = split_fields(first, top_first);
        let b = split_fields(second, top_first);
        assemble(
            &a.first_luma,
            &b.first_luma,
            &a.first_cb,
            &b.first_cb,
            &a.first_cr,
            &b.first_cr,
            first.width,
            first.height,
            top_first,
        )
    }

    /// Build a three-to-two pulldown from film pictures.
    ///
    /// Every window of five pictures holds four film pictures: the whole
    /// first, the first field of the window repeated with the first field of
    /// the second picture, two pictures that each span a field boundary, and
    /// the whole fourth. The first field of the second picture repeats the
    /// first field of the window, and the second field of the fourth picture
    /// repeats the second field of the third, which is the signature the
    /// analysis reads.
    fn pulldown_32(film: &[SourceFrame], top_first: bool) -> Vec<SourceFrame> {
        let mut out = Vec::new();
        let mut index = 0;
        while index + 3 < film.len() {
            let a = split_fields(&film[index], top_first);
            let b = split_fields(&film[index + 1], top_first);
            let c = split_fields(&film[index + 2], top_first);
            let d = split_fields(&film[index + 3], top_first);
            let (width, height) = (film[index].width, film[index].height);
            // The whole picture at the start of the window.
            out.push(assemble(
                &a.first_luma,
                &a.second_luma,
                &a.first_cb,
                &a.second_cb,
                &a.first_cr,
                &a.second_cr,
                width,
                height,
                top_first,
            ));
            // The first field of the window, repeated, with the first field
            // of the second picture.
            out.push(assemble(
                &a.first_luma,
                &b.first_luma,
                &a.first_cb,
                &b.first_cb,
                &a.first_cr,
                &b.first_cr,
                width,
                height,
                top_first,
            ));
            // The second field of the second picture with the first field of
            // the third picture.
            out.push(assemble(
                &b.second_luma,
                &c.first_luma,
                &b.second_cb,
                &c.first_cb,
                &b.second_cr,
                &c.first_cr,
                width,
                height,
                top_first,
            ));
            // The second field of the third picture, repeated, with the
            // second field of the third picture.
            out.push(assemble(
                &c.second_luma,
                &c.first_luma,
                &c.second_cb,
                &c.first_cb,
                &c.second_cr,
                &c.first_cr,
                width,
                height,
                top_first,
            ));
            // The whole picture at the end of the window.
            out.push(assemble(
                &d.first_luma,
                &d.second_luma,
                &d.first_cb,
                &d.second_cb,
                &d.first_cr,
                &d.second_cr,
                width,
                height,
                top_first,
            ));
            index += 4;
        }
        out
    }

    /// Build a two-to-two pulldown: every film picture written twice.
    fn pulldown_22(film: &[SourceFrame]) -> Vec<SourceFrame> {
        let mut out = Vec::new();
        for frame in film {
            out.push(frame.clone_source());
            out.push(frame.clone_source());
        }
        out
    }

    impl SourceFrame {
        fn clone_source(&self) -> SourceFrame {
            SourceFrame {
                width: self.width,
                height: self.height,
                luma: self.luma.clone(),
                cb: self.cb.clone(),
                cr: self.cr.clone(),
                top_field_first: self.top_field_first,
                repeat_first_field: self.repeat_first_field,
            }
        }
    }

    /// Build interlaced pictures: the first field of one film picture with
    /// the second field of the next.
    fn interlaced(film: &[SourceFrame], top_first: bool) -> Vec<SourceFrame> {
        let mut out = Vec::new();
        for index in 0..film.len() - 1 {
            out.push(interleave(&film[index], &film[index + 1], top_first));
        }
        out.push(interleave(
            &film[film.len() - 1],
            &film[0],
            top_first,
        ));
        out
    }

    fn planes_equal(left: &ReconstructedFrame, right: &SourceFrame) -> bool {
        left.luma == right.luma && left.cb == right.cb && left.cr == right.cr
    }

    #[test]
    fn the_modes_and_the_field_orders_parse_and_label() {
        assert_eq!(TelecineMode::parse("auto").unwrap(), TelecineMode::Auto);
        assert_eq!(
            TelecineMode::parse("IVTC").unwrap(),
            TelecineMode::ForceIvtc
        );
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
    fn the_settings_read_a_request_and_keep_their_defaults() {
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
    fn a_three_to_two_cadence_is_detected_and_rebuilt() {
        let film: Vec<SourceFrame> = (0..10).map(|index| film_frame(index, 64, 32)).collect();
        let video = pulldown_32(&film, true);
        assert_eq!(video.len(), 10);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Telecine32);
        assert_eq!(report.cadence_phase, Some(0));
        assert_eq!(report.field_order, Some(FieldOrder::TopFieldFirst));
        assert!(report.confidence > 0.7);

        let settings = TelecineSettings {
            mode: TelecineMode::Auto,
            ..Default::default()
        };
        let reconstruction =
            reconstruct(video, &report, &settings, (30_000, 1_001)).unwrap();
        assert_eq!(reconstruction.action, "inverse telecine");
        assert_eq!(reconstruction.output_fps, (24_000, 1_001));
        assert_eq!(reconstruction.frames.len(), 8);
        for (index, frame) in reconstruction.frames.iter().enumerate() {
            assert!(
                planes_equal(frame, &film[index]),
                "film picture {index} was not rebuilt exactly"
            );
        }
        assert!(reconstruction
            .sample_durations
            .iter()
            .all(|duration| *duration == 1001));
    }

    #[test]
    fn a_bottom_first_cadence_is_detected_and_rebuilt() {
        let film: Vec<SourceFrame> = (0..10).map(|index| film_frame(index, 64, 32)).collect();
        let video = pulldown_32(&film, false);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Telecine32);
        assert_eq!(report.field_order, Some(FieldOrder::BottomFieldFirst));
        let settings = TelecineSettings::default();
        let reconstruction =
            reconstruct(video, &report, &settings, (30_000, 1_001)).unwrap();
        assert_eq!(reconstruction.frames.len(), 8);
        for (index, frame) in reconstruction.frames.iter().enumerate() {
            assert!(planes_equal(frame, &film[index]));
        }
    }

    #[test]
    fn a_two_to_two_cadence_is_detected_and_decimated() {
        let film: Vec<SourceFrame> = (0..6).map(|index| film_frame(index, 64, 32)).collect();
        let video = pulldown_22(&film);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Pulldown22);
        let settings = TelecineSettings::default();
        let reconstruction =
            reconstruct(video, &report, &settings, (30_000, 1_001)).unwrap();
        assert_eq!(reconstruction.action, "pulldown decimation");
        assert_eq!(reconstruction.output_fps, (15_000, 1_001));
        assert_eq!(reconstruction.frames.len(), 6);
        for (index, frame) in reconstruction.frames.iter().enumerate() {
            assert!(planes_equal(frame, &film[index]));
        }
    }

    #[test]
    fn progressive_material_passes_through() {
        let frames: Vec<SourceFrame> = (0..6).map(|index| film_frame(index, 64, 32)).collect();
        let report = analyze(&frames, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Progressive);
        let settings = TelecineSettings::default();
        let reconstruction =
            reconstruct(frames, &report, &settings, (30_000, 1_001)).unwrap();
        assert_eq!(reconstruction.action, "passthrough");
        assert_eq!(reconstruction.frames.len(), 6);
        assert_eq!(reconstruction.output_fps, (30_000, 1_001));
    }

    #[test]
    fn interlaced_material_is_deinterlaced_and_the_combing_goes() {
        let film: Vec<SourceFrame> = (0..8).map(|index| film_frame(index, 64, 32)).collect();
        let video = interlaced(&film, true);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Interlaced);
        assert!(report.interlaced_fraction > 0.5);
        // The combing of the pictures that were recorded.
        let before: f64 = video
            .iter()
            .map(|frame| {
                let source = SourceFrame {
                    width: frame.width,
                    height: frame.height,
                    luma: frame.luma.clone(),
                    cb: frame.cb.clone(),
                    cr: frame.cr.clone(),
                    top_field_first: frame.top_field_first,
                    repeat_first_field: false,
                };
                combing(&source)
            })
            .sum::<f64>()
            / video.len() as f64;
        let settings = TelecineSettings::default();
        let reconstruction =
            reconstruct(video, &report, &settings, (30_000, 1_001)).unwrap();
        assert_eq!(reconstruction.action, "deinterlace");
        assert_eq!(reconstruction.output_fps, (30_000, 1_001));
        assert_eq!(reconstruction.frames.len(), 8);
        // The combing of the rebuilt pictures.
        let after: f64 = reconstruction
            .frames
            .iter()
            .map(|frame| {
                let source = SourceFrame {
                    width: frame.width,
                    height: frame.height,
                    luma: frame.luma.clone(),
                    cb: frame.cb.clone(),
                    cr: frame.cr.clone(),
                    top_field_first: None,
                    repeat_first_field: false,
                };
                combing(&source)
            })
            .sum::<f64>()
            / reconstruction.frames.len() as f64;
        assert!(
            after < before,
            "the deinterlaced pictures still comb: {after} is not below {before}"
        );
    }

    #[test]
    fn a_cadence_break_is_rebuilt_and_the_rest_is_deinterlaced() {
        let film: Vec<SourceFrame> = (0..18).map(|index| film_frame(index, 64, 32)).collect();
        // The first ten pictures carry a three-to-two cadence; the next six
        // are plain interlaced pictures.
        let mut video = pulldown_32(&film[..10], true);
        video.extend(interlaced(&film[10..16], true));
        assert_eq!(video.len(), 16);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Mixed);
        assert_eq!(report.cadence_phase, Some(0));
        let settings = TelecineSettings::default();
        let reconstruction =
            reconstruct(video, &report, &settings, (30_000, 1_001)).unwrap();
        assert_eq!(reconstruction.action, "inverse telecine");
        // Eight film pictures from the cadence, then the interlaced tail.
        assert_eq!(reconstruction.frames.len(), 14);
        for (index, frame) in reconstruction.frames.iter().take(8).enumerate() {
            assert!(planes_equal(frame, &film[index]));
        }
        // The film pictures carry the film length and the tail carries the
        // length of the pictures it came from, under one clock that keeps
        // both exact.
        assert!(reconstruction.sample_durations[..8].iter().all(|d| *d == 5005));
        assert!(reconstruction.sample_durations[8..].iter().all(|d| *d == 4004));
    }

    #[test]
    fn a_flagged_cadence_without_field_repeats_is_kept() {
        // The pictures carry the repeat flags of a three-to-two cadence and
        // no field repeats in their content, so every picture is a film
        // picture already.
        let mut frames: Vec<SourceFrame> =
            (0..12).map(|index| film_frame(index, 64, 32)).collect();
        for (index, frame) in frames.iter_mut().enumerate() {
            let slot = index % 5;
            frame.top_field_first = Some(matches!(slot, 0 | 1 | 4));
            frame.repeat_first_field = matches!(slot, 1 | 3);
        }
        let report = analyze(&frames, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Telecine32);
        assert_eq!(report.flag_cadence, Some((5, 2)));
        let settings = TelecineSettings::default();
        let reconstruction = reconstruct(frames, &report, &settings, (30_000, 1_001)).unwrap();
        assert_eq!(reconstruction.action, "inverse telecine");
        // Every picture is kept: no window of the source carries field
        // repeats.
        assert_eq!(reconstruction.frames.len(), 12);
        // The source rate is kept, so the length of the output does not
        // change.
        assert_eq!(reconstruction.output_fps, (30_000, 1_001));
        assert!(reconstruction
            .notes
            .iter()
            .any(|note| note.contains("kept as it is")));
    }

    #[test]
    fn forced_modes_override_the_cadence() {
        let film: Vec<SourceFrame> = (0..8).map(|index| film_frame(index, 64, 32)).collect();
        let video = interlaced(&film, true);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        assert_eq!(report.cadence, Cadence::Interlaced);
        let settings = TelecineSettings {
            mode: TelecineMode::ForceIvtc,
            ..Default::default()
        };
        let reconstruction =
            reconstruct(video.clone(), &report, &settings, (30_000, 1_001)).unwrap();
        // No cadence was found, so the pictures are deinterlaced instead.
        assert_eq!(reconstruction.action, "deinterlace");
        assert!(reconstruction
            .notes
            .iter()
            .any(|note| note.contains("deinterlaced instead")));

        let settings = TelecineSettings {
            mode: TelecineMode::Passthrough,
            ..Default::default()
        };
        let reconstruction =
            reconstruct(video, &report, &settings, (30_000, 1_001)).unwrap();
        assert_eq!(reconstruction.action, "passthrough");
        assert_eq!(reconstruction.frames.len(), 8);
    }

    #[test]
    fn bob_keeps_both_fields_and_the_height_doubles() {
        let film: Vec<SourceFrame> = (0..8).map(|index| film_frame(index, 64, 32)).collect();
        let video = interlaced(&film, true);
        let report = analyze(&video, FieldOrderPreference::Auto).unwrap();
        let settings = TelecineSettings {
            bob: true,
            ..Default::default()
        };
        let reconstruction =
            reconstruct(video, &report, &settings, (30_000, 1_001)).unwrap();
        // The fields are kept inside one picture of twice the height; the
        // rate does not change.
        assert_eq!(reconstruction.output_fps, (30_000, 1_001));
        assert!(reconstruction.frames.iter().all(|frame| frame.height == 64));
        assert_eq!(reconstruction.frames.len(), 8);
    }

    #[test]
    fn the_clock_keeps_every_rate_exact() {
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
    fn an_empty_source_is_refused() {
        let error = analyze(&[], FieldOrderPreference::Auto).expect_err("empty is refused");
        assert!(error.contains("no pictures"), "{error}");
    }

    #[test]
    fn mixed_geometry_is_refused() {
        let frames = vec![film_frame(0, 64, 32), film_frame(1, 64, 34)];
        let error = analyze(&frames, FieldOrderPreference::Auto).expect_err("mixed is refused");
        assert!(error.contains("geometry"), "{error}");
    }
}