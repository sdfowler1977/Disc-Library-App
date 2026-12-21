//! Sub-line time-base refinement and chroma edge lock over bounded field
//! strips.
//!
//! A tape transport does not hold a line still. The capstan and the control
//! track leave every line of a field a fraction of a pixel away from the
//! line above it, and the amount differs from line to line and from segment
//! to segment within a line. This module measures that time-base error and
//! corrects it: whole-line steps are matched with an integer sum of absolute
//! differences and refined to subpixel accuracy, the steps are integrated
//! into a correction per line and per sub-line segment, and the correction
//! is applied with a fixed-point cubic resampler. The chroma planes are
//! carried along with the line correction and then locked onto the luma
//! detail they carry by a per-row edge match.
//!
//! Legacy support is carried forward, never dropped. An interlaced capture
//! is corrected field by field: every line is measured against the line of
//! its own field two rows above it, the offsets integrate within the field,
//! and each field recentres on its own mean, because the two fields of a
//! capture carry different transport error. A progressive or unconfirmed
//! capture keeps the frame treatment the earlier engine used: every line
//! against the line above it, one integration recentred on the picture mean.
//! The measurement always runs and the report is always truthful; the
//! correction is applied when the limits and strength allow it.
//!
//! Precision. All sample arithmetic is 16-bit fixed point (R7): a picture
//! sample is held as a 16-bit value centred on zero at one two-hundred and
//! fifty-sixths of a code value, the resampler runs on integer shifts at
//! that precision, and no floating point value touches a sample. Floating
//! point appears only in the reported measurements and in the correction
//! bookkeeping between the measurement and the shift it becomes.
//!
//! Memory. The correction runs in bounded field strips (R16): the picture is
//! corrected strip by strip, every strip of one plane holds at most
//! [`Settings::strip_budget_bytes`] beyond the picture planes themselves,
//! and an interlaced capture never splits a line pair across strips. A
//! banded run writes the same bytes as a single-threaded one, and the strip
//! budget does not change a single output byte.
//!
//! Everything is plain Rust over byte planes: no pointer, no operating
//! system call beyond the thread count, no third-party runtime.

use std::thread;

// ---------------------------------------------------------------- layout

/// The field layout of a capture.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum FieldOrder {
    /// The layout was not recorded and could not be confirmed. The frame
    /// treatment of the earlier engine applies.
    #[default]
    Unknown,
    /// Every picture is one progressive frame.
    Progressive,
    /// The first field of each picture carries the even lines.
    TopFieldFirst,
    /// The first field of each picture carries the odd lines.
    BottomFieldFirst,
}

impl FieldOrder {
    /// True when the picture's lines alternate between two fields.
    pub fn interlaced(self) -> bool {
        matches!(self, Self::TopFieldFirst | Self::BottomFieldFirst)
    }
}

// ---------------------------------------------------------------- settings

/// Settings for one refinement pass.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Worker bands for the measurement and correction passes. Zero picks
    /// the usable core count.
    pub workers: usize,
    /// Sub-line segment length in pixels. Every line is measured and
    /// corrected in segments of this length.
    pub segment: usize,
    /// Largest horizontal correction searched for one measurement, in
    /// pixels.
    pub search_limit: usize,
    /// Largest total correction applied to one line, in pixels. Below one
    /// leaves the lines alone.
    pub jitter_limit: f64,
    /// Correction strength, 0 to 1. One applies the full measured
    /// correction.
    pub jitter_strength: f64,
    /// Match margin below which a measurement is distrusted and replaced by
    /// the median of the trusted measurements around it.
    pub confidence_floor: f64,
    /// Byte budget for one field strip of one plane. The refinement holds
    /// no more than this per strip beyond the picture planes themselves.
    pub strip_budget_bytes: usize,
    /// Field layout of the capture. An interlaced capture is corrected
    /// field by field; a progressive or unconfirmed capture keeps the frame
    /// treatment of the earlier engine.
    pub field_order: FieldOrder,
    /// Align the chroma edges with the luma detail they carry after the
    /// time base is corrected.
    pub chroma_lock: bool,
    /// Largest chroma edge misalignment searched, in chroma samples.
    pub chroma_limit: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            workers: 0,
            segment: 64,
            search_limit: 4,
            jitter_limit: 8.0,
            jitter_strength: 1.0,
            confidence_floor: 0.05,
            strip_budget_bytes: 256 * 1024,
            field_order: FieldOrder::Unknown,
            chroma_lock: true,
            chroma_limit: 4,
        }
    }
}

// ---------------------------------------------------------------- report

/// The measured time-base error of one picture.
#[derive(Clone, Debug, Default)]
pub struct Measurement {
    /// Correction per picture line, in pixels, relative to the tape
    /// reference. A positive value moves that line's content to the left.
    pub line_offsets: Vec<f64>,
    /// Sub-line residual offset per line and segment, in pixels, relative
    /// to the line offset, row-major.
    pub segment_offsets: Vec<f64>,
    /// Segments per line.
    pub segments_per_line: usize,
    /// Match margin per line, from 0 to 1.
    pub confidence: Vec<f64>,
}

/// Measured condition of one refined picture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    /// Standard deviation of the measured line offsets before the pass, in
    /// pixels.
    pub jitter_before: f64,
    /// The same after the pass.
    pub jitter_after: f64,
    /// Largest absolute measured line offset before the pass, in pixels.
    pub jitter_peak_before: f64,
    /// The same after the pass.
    pub jitter_peak_after: f64,
    /// Mean absolute chroma edge misalignment before the pass, in chroma
    /// samples.
    pub chroma_misalignment_before: f64,
    /// The same after the pass.
    pub chroma_misalignment_after: f64,
    /// Field strips the luma correction pass used.
    pub strips: usize,
    /// Mean match margin of the time-base measurement, from 0 to 1. The
    /// margin the pass trusted when it corrected the picture.
    pub confidence: f64,
}

/// Outcome of one 16-bit Q8 (`code << 8`) refinement pass.
#[derive(Clone, Debug)]
pub struct Refined16 {
    pub luma: Vec<u16>,
    pub cb: Vec<u16>,
    pub cr: Vec<u16>,
    pub metrics: Metrics,
}

/// Outcome of one refinement pass.
#[cfg(test)]
#[derive(Clone, Debug)]
pub struct Refined {
    /// The time-base corrected luma plane.
    pub luma: Vec<u8>,
    /// The corrected and edge-locked Cb plane.
    pub cb: Vec<u8>,
    /// The corrected and edge-locked Cr plane.
    pub cr: Vec<u8>,
    /// Measured condition of the picture.
    pub metrics: Metrics,
}

// ---------------------------------------------------------------- resampling

/// The cubic interpolation kernel at Q8, evaluated at a Q15 phase.
///
/// The kernel is exact at integer positions and reproduces a linear ramp
/// within one quantisation unit, so it adds no bias of its own.
fn cubic_q8(p0: i32, p1: i32, p2: i32, p3: i32, t: i64) -> i32 {
    let t2 = (t * t) >> 15;
    let t3 = (t2 * t) >> 15;
    let total = (2 * (p1 as i64))
        + ((((p2 as i64) - (p0 as i64)) * t) >> 15)
        + ((((2 * (p0 as i64) - 5 * (p1 as i64) + 4 * (p2 as i64) - (p3 as i64)) * t2) >> 15))
        + ((((p3 as i64) - (p0 as i64)) + 3 * ((p1 as i64) - (p2 as i64))) * t3 >> 15);
    ((total + 1) >> 1) as i32
}

#[cfg(test)]
pub fn resample_line(source: &[u8], width: usize, shift_q8: i32, out: &mut [u8]) {
    assert!(
        !source.is_empty() && out.len() >= width,
        "the resampler needs a line and a matching output"
    );
    let src16: Vec<u16> = source[..width].iter().map(|&v| (v as u16) << 8).collect();
    let mut dst16 = vec![0u16; width];
    resample_line_16(&src16, width, shift_q8, &mut dst16);
    for x in 0..width {
        out[x] = (((dst16[x] as u32) + 128) >> 8).min(255) as u8;
    }
}

fn sample_q8_u16(source: &[u16], width: usize, index: i32) -> i32 {
    let clamped = index.clamp(0, width as i32 - 1) as usize;
    (source[clamped] as i32) - (128 << 8)
}

fn resample_line_16(source: &[u16], width: usize, shift_q8: i32, out: &mut [u16]) {
    const CENTER_Q8: i32 = 128 << 8;
    const MAX_Q8: i32 = 255 << 8;
    for x in 0..width {
        let pos_q8 = (x as i32) * 256 + shift_q8;
        let base = pos_q8 >> 8;
        let phase = ((pos_q8 & 255) as i64) * 128;
        let p0 = sample_q8_u16(source, width, base - 1);
        let p1 = sample_q8_u16(source, width, base);
        let p2 = sample_q8_u16(source, width, base + 1);
        let p3 = sample_q8_u16(source, width, base + 2);
        let value = cubic_q8(p0, p1, p2, p3, phase);
        out[x] = (value + CENTER_Q8).clamp(0, MAX_Q8) as u16;
    }
}

fn resample_profile_16(
    source: &[u16],
    width: usize,
    profile: &[i32],
    segment: usize,
    out: &mut [u16],
) {
    const CENTER_Q8: i32 = 128 << 8;
    const MAX_Q8: i32 = 255 << 8;
    for x in 0..width {
        let index = (x / segment).min(profile.len() - 1);
        let pos_q8 = (x as i32) * 256 + profile[index];
        let base = pos_q8 >> 8;
        let phase = ((pos_q8 & 255) as i64) * 128;
        let p0 = sample_q8_u16(source, width, base - 1);
        let p1 = sample_q8_u16(source, width, base);
        let p2 = sample_q8_u16(source, width, base + 1);
        let p3 = sample_q8_u16(source, width, base + 2);
        let value = cubic_q8(p0, p1, p2, p3, phase);
        out[x] = (value + CENTER_Q8).clamp(0, MAX_Q8) as u16;
    }
}

// ---------------------------------------------------------------- matching

/// The line a measurement takes as its reference. An interlaced capture
/// measures against the line of its own field two rows above; a progressive
/// or unconfirmed capture measures against the line above.
fn reference_line(y: usize, interlaced: bool) -> Option<usize> {
    if interlaced {
        y.checked_sub(2)
    } else {
        y.checked_sub(1)
    }
}

/// Match one centred line segment against the same segment of a reference
/// line and return the measured shift of the line relative to the reference
/// and its match margin. The match is an integer sum of absolute differences
/// refined to subpixel accuracy by a parabola through the three costs around
/// the best shift, and the match margin is the fraction of the mean cost the
/// best shift saves.
///
/// The cost compares the interior of the range, where every shifted sample
/// stays inside the picture. At the range ends a clamped read repeats the
/// edge sample and drops a pattern crossing the opposite shift keeps, which
/// reads as a step where there is none; comparing the interior keeps the
/// cost symmetric between the two search directions. A range too narrow for
/// an interior falls back to its full span.
fn matched_step_core(
    line: &[i32],
    reference: &[i32],
    first: usize,
    last: usize,
    limit: usize,
) -> (f64, f64) {
    let span = 2 * limit + 1;
    let (from, to) = if last - first > 2 * limit {
        (first + limit, last - limit)
    } else {
        (first, last)
    };
    let count = (to - from).max(1) as f64;
    let mut line_mad = 0u64;
    let mut ref_mad = 0u64;
    for x in from..to {
        line_mad += line[x].unsigned_abs() as u64;
        ref_mad += reference[x].unsigned_abs() as u64;
    }
    let scale = 0.5 * (line_mad as f64 + ref_mad as f64) / count;
    if scale < 1e-6 {
        return (0.0, 0.0);
    }

    let mut cost = vec![f64::INFINITY; span];
    for (index, shift) in (-(limit as i64)..=(limit as i64)).enumerate() {
        let mut total = 0u64;
        for x in from..to {
            let source = (x as i64 + shift).clamp(0, (line.len() - 1) as i64) as usize;
            total += (line[x] - reference[source]).unsigned_abs() as u64;
        }
        cost[index] = total as f64 / count;
    }
    let mut best = limit;
    let mut best_cost = f64::INFINITY;
    let mut mean_cost = 0f64;
    for (index, &value) in cost.iter().enumerate() {
        mean_cost += value;
        if value < best_cost {
            best_cost = value;
            best = index;
        }
    }
    mean_cost /= span as f64;
    // Reject mismatched scene/object boundaries where even the best shift
    // leaves large residual error relative to the row's signal amplitude.
    if best_cost > 0.45 * scale {
        return (0.0, 0.0);
    }
    // Prefer zero shift when shift 0 already matches within a tiny tolerance
    // of the minimum cost.
    let zero_cost = cost[limit];
    if zero_cost <= best_cost + 0.02 * scale && best != limit {
        best = limit;
        best_cost = zero_cost;
    }
    let (left, middle, right) = (
        cost[best.saturating_sub(1)],
        cost[best],
        cost[(best + 1).min(span - 1)],
    );
    let denominator = left - 2.0 * middle + right;
    let delta = if best == limit && (left - right).abs() <= 0.05 * scale {
        0.0
    } else if denominator.abs() > 1e-9 {
        (0.5 * (left - right) / denominator).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let step = -((best as i64 - limit as i64) as f64 + delta);
    let step = if best == limit && step.abs() < 0.05 { 0.0 } else { step };
    let raw_conf = if mean_cost > 1e-9 {
        ((mean_cost - best_cost) / mean_cost).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let fit_quality = (1.0 - best_cost / (0.5 * scale)).clamp(0.0, 1.0);
    let confidence = raw_conf * fit_quality;
    (step, confidence)
}

/// Correlate horizontal edge magnitudes `|d(row)/dx|` against `|d(ref)/dx|`
/// via zero-meaned normalized cross-correlation. Edge magnitude alignment is
/// polarity-invariant (blue/yellow opposite-sign transitions match luma edges
/// at zero lag) and scale-invariant (subtle chroma saturation matches strong
/// luma edges accurately).
fn match_edge_magnitude_row(row: &[f64], reference: &[f64], limit: usize) -> (f64, f64) {
    let n = row.len().min(reference.len());
    if n < 4 {
        return (0.0, 0.0);
    }
    let mut er = vec![0f64; n - 1];
    let mut ey = vec![0f64; n - 1];
    for x in 0..n - 1 {
        er[x] = (row[x + 1] - row[x]).abs();
        ey[x] = (reference[x + 1] - reference[x]).abs();
    }
    let mean_r = er.iter().sum::<f64>() / er.len() as f64;
    let mean_y = ey.iter().sum::<f64>() / ey.len() as f64;
    let mut var_r = 0.0;
    let mut var_y = 0.0;
    for x in 0..er.len() {
        er[x] -= mean_r;
        ey[x] -= mean_y;
        var_r += er[x] * er[x];
        var_y += ey[x] * ey[x];
    }
    if var_r < 1e-6 || var_y < 1e-6 {
        return (0.0, 0.0);
    }
    let span = 2 * limit + 1;
    let (from, to) = if er.len() > 2 * limit + 2 {
        (limit, er.len() - limit)
    } else {
        (0, er.len())
    };
    let mut scores = vec![0f64; span];
    for (index, shift) in (-(limit as i64)..=(limit as i64)).enumerate() {
        let mut dot = 0.0;
        let mut na = 0.0;
        let mut nb = 0.0;
        for x in from..to {
            let src = (x as i64 + shift).clamp(0, (ey.len() - 1) as i64) as usize;
            let a = er[x];
            let b = ey[src];
            dot += a * b;
            na += a * a;
            nb += b * b;
        }
        scores[index] = if na > 1e-9 && nb > 1e-9 {
            dot / (na * nb).sqrt()
        } else {
            0.0
        };
    }
    let mut best = limit;
    let mut best_score = f64::NEG_INFINITY;
    for (index, &val) in scores.iter().enumerate() {
        let dist_cur = index.abs_diff(limit);
        let dist_best = best.abs_diff(limit);
        if val > best_score + 0.01
            || ((val - best_score).abs() <= 0.01 && dist_cur < dist_best)
        {
            best_score = val;
            best = index;
        }
    }
    if best_score < 0.25 {
        return (0.0, 0.0);
    }
    let zero_score = scores[limit];
    if zero_score >= best_score - 0.02 && best != limit {
        best = limit;
        best_score = zero_score;
    }
    let (left, middle, right) = if best == 0 {
        (scores[0], scores[0], scores[1])
    } else if best == span - 1 {
        (scores[span - 2], scores[span - 1], scores[span - 1])
    } else {
        (scores[best - 1], scores[best], scores[best + 1])
    };
    let denom = left - 2.0 * middle + right;
    let delta = if denom.abs() > 1e-9 {
        (0.5 * (left - right) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let step = -((best as i64 - limit as i64) as f64 + delta);
    let step = if best == limit && step.abs() < 0.15 { 0.0 } else { step };
    (step, best_score.clamp(0.0, 1.0))
}

/// The median of a set of values, in place.
fn median(values: &mut [f64]) -> f64 {
    values.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let mid = values.len() / 2;
    if values.len() % 2 == 0 {
        (values[mid - 1] + values[mid]) / 2.0
    } else {
        values[mid]
    }
}

/// The standard deviation of a set of values.
fn std_dev(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    (values
        .iter()
        .map(|v| (v - mean) * (v - mean))
        .sum::<f64>()
        / values.len() as f64)
        .sqrt()
}

/// The number of worker bands the passes use. Zero asks the machine. The
/// requested count and the core count are the caller's runtime configuration:
/// neither carries an artificial ceiling, and the only bound is the picture
/// itself — one band per row at most.
fn worker_bands(requested: usize, rows: usize) -> usize {
    if requested != 0 {
        return requested.max(1);
    }
    let cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    cores.max(1).min(rows.max(1))
}

// ---------------------------------------------------------------- measurement

/// Measure one band of lines of a centred picture: the whole-line steps and
/// the sub-line segment steps against the reference line of each line.
fn match_band(
    centred: &[i32],
    width: usize,
    limit: usize,
    segment: usize,
    segments: usize,
    interlaced: bool,
    steps: &mut [f64],
    confidence: &mut [f64],
    segment_steps: &mut [f64],
    segment_confidence: &mut [f64],
    first: usize,
    last: usize,
) {
    // The step and confidence slices are the band's own slice of the
    // picture-wide arrays, so every write is at the line's local position.
    for y in first..last {
        let local = y - first;
        let Some(reference) = reference_line(y, interlaced) else {
            continue;
        };
        let line = &centred[y * width..(y + 1) * width];
        let reference_row = &centred[reference * width..(reference + 1) * width];
        let (step, margin) = matched_step_core(line, reference_row, 0, width, limit);
        steps[local] = step;
        confidence[local] = margin;
        for s in 0..segments {
            let from = s * segment;
            let to = (from + segment).min(width);
            let (segment_step, segment_margin) =
                matched_step_core(line, reference_row, from, to, limit);
            segment_steps[local * segments + s] = segment_step;
            segment_confidence[local * segments + s] = segment_margin;
        }
    }
}

#[cfg(test)]
pub fn measure(luma: &[u8], width: usize, height: usize, settings: &Settings) -> Measurement {
    assert!(
        width >= 8 && height >= 3,
        "the time-base measurement needs at least 8 by 3"
    );
    let l16: Vec<u16> = luma.iter().map(|&v| (v as u16) << 8).collect();
    measure_16(&l16, width, height, settings)
}

#[cfg(test)]
pub fn refine(
    luma: &[u8],
    width: usize,
    height: usize,
    cb: &[u8],
    cr: &[u8],
    chroma_width: usize,
    chroma_height: usize,
    settings: &Settings,
) -> Refined {
    let l16: Vec<u16> = luma.iter().map(|&v| (v as u16) << 8).collect();
    let cb16: Vec<u16> = cb.iter().map(|&v| (v as u16) << 8).collect();
    let cr16: Vec<u16> = cr.iter().map(|&v| (v as u16) << 8).collect();
    let r = refine_16(&l16, width, height, &cb16, &cr16, chroma_width, chroma_height, settings);
    let down = |p: &[u16]| p.iter().map(|&v| (((v as u32) + 128) >> 8).min(255) as u8).collect();
    Refined {
        luma: down(&r.luma),
        cb: down(&r.cb),
        cr: down(&r.cr),
        metrics: r.metrics,
    }
}

fn strip_lines(width: usize, height: usize, budget: usize, interlaced: bool) -> usize {
    let lines = (budget / width.max(1)).clamp(1, height);
    if !interlaced {
        return lines;
    }
    let pairs = (lines / 2).max(1);
    (pairs * 2).min(height)
}

fn measure_centred(centred: &[i32], width: usize, height: usize, settings: &Settings) -> Measurement {
    let interlaced = settings.field_order.interlaced();
    let limit = settings.search_limit.max(1);
    let segment = settings.segment.max(8);
    let segments = width.div_ceil(segment);
    let mut steps = vec![0f64; height];
    let mut confidence = vec![0f64; height];
    let mut segment_steps = vec![0f64; height * segments];
    let mut segment_confidence = vec![0f64; height * segments];
    let bands = worker_bands(settings.workers, height);
    if bands <= 1 {
        match_band(
            centred, width, limit, segment, segments, interlaced,
            &mut steps, &mut confidence, &mut segment_steps, &mut segment_confidence,
            0, height,
        );
    } else {
        thread::scope(|scope| {
            let mut steps_rest = &mut steps[..];
            let mut confidence_rest = &mut confidence[..];
            let mut segment_steps_rest = &mut segment_steps[..];
            let mut segment_confidence_rest = &mut segment_confidence[..];
            let mut first = 0usize;
            for index in 0..bands {
                let last = if index + 1 == bands {
                    height
                } else {
                    height * (index + 1) / bands
                };
                let count = last - first;
                let (steps_head, steps_tail) = steps_rest.split_at_mut(count);
                let (confidence_head, confidence_tail) = confidence_rest.split_at_mut(count);
                let (segment_steps_head, segment_steps_tail) =
                    segment_steps_rest.split_at_mut(count * segments);
                let (segment_confidence_head, segment_confidence_tail) =
                    segment_confidence_rest.split_at_mut(count * segments);
                steps_rest = steps_tail;
                confidence_rest = confidence_tail;
                segment_steps_rest = segment_steps_tail;
                segment_confidence_rest = segment_confidence_tail;
                scope.spawn(move || {
                    match_band(
                        centred, width, limit, segment, segments, interlaced,
                        steps_head, confidence_head, segment_steps_head,
                        segment_confidence_head, first, last,
                    );
                });
                first = last;
            }
        });
    }

    let window = 4usize;
    let floor = settings.confidence_floor;
    let mut trusted_steps = steps.clone();
    for y in 1..height {
        if confidence[y] >= floor {
            continue;
        }
        let mut trusted: Vec<f64> = Vec::new();
        for offset in -(window as i64)..=(window as i64) {
            let index = (y as i64 + offset).clamp(1, height as i64 - 1) as usize;
            if confidence[index] >= floor {
                trusted.push(steps[index]);
            }
        }
        trusted_steps[y] = if !trusted.is_empty() {
            median(&mut trusted)
        } else {
            0.0
        };
    }
    let seg_floor = floor.max(0.25);
    let mut trusted_segment_steps = segment_steps.clone();
    for y in 1..height {
        if confidence[y] < floor {
            // Across an untrusted scene/object boundary or crosstalk row, do
            // not let individual local segments inject sub-line shear.
            for s in 0..segments {
                trusted_segment_steps[y * segments + s] = trusted_steps[y];
            }
            continue;
        }
        for s in 0..segments {
            let index = y * segments + s;
            if segment_confidence[index] >= seg_floor {
                continue;
            }
            let mut trusted: Vec<f64> = Vec::new();
            for offset in -(window as i64)..=(window as i64) {
                let row = y as i64 + offset;
                if row < 1 || row >= height as i64 {
                    continue;
                }
                let neighbour = row as usize * segments + s;
                if segment_confidence[neighbour] >= seg_floor {
                    trusted.push(segment_steps[neighbour]);
                }
            }
            trusted_segment_steps[index] = if !trusted.is_empty() {
                median(&mut trusted)
            } else {
                trusted_steps[y]
            };
        }
    }

    let mut offsets = vec![0f64; height];
    let mut running = [0f64; 2];
    for y in 0..height {
        let field = if interlaced { y % 2 } else { 0 };
        if y == 0 || (interlaced && y == 1) {
            running[field] = 0.0;
            continue;
        }
        running[field] += trusted_steps[y];
        offsets[y] = running[field];
    }
    if interlaced {
        for field in 0..2 {
            let indices: Vec<usize> = (field..height).step_by(2).collect();
            let field_mean =
                indices.iter().map(|&y| offsets[y]).sum::<f64>() / indices.len() as f64;
            for &y in &indices {
                offsets[y] -= field_mean;
            }
        }
    } else {
        let mean = offsets.iter().sum::<f64>() / height as f64;
        for value in offsets.iter_mut() {
            *value -= mean;
        }
    }

    let mut segment_offsets = vec![0f64; height * segments];
    if std_dev(&offsets) >= 0.25 {
        let mut segment_running = vec![vec![0f64; segments]; 2];
        for y in 0..height {
            let field = if interlaced { y % 2 } else { 0 };
            if y == 0 || (interlaced && y == 1) {
                for s in 0..segments {
                    segment_running[field][s] = 0.0;
                }
                continue;
            }
            let mut row_mean = 0.0f64;
            for s in 0..segments {
                let deviation = (trusted_segment_steps[y * segments + s] - trusted_steps[y])
                    .clamp(-1.5, 1.5);
                segment_running[field][s] = segment_running[field][s] * 0.5 + deviation;
                row_mean += segment_running[field][s];
            }
            row_mean /= segments.max(1) as f64;
            for s in 0..segments {
                segment_offsets[y * segments + s] = segment_running[field][s] - row_mean;
            }
        }
    }

    Measurement {
        line_offsets: offsets,
        segment_offsets,
        segments_per_line: segments,
        confidence,
    }
}

fn measure_16(luma: &[u16], width: usize, height: usize, settings: &Settings) -> Measurement {
    let mut centred = vec![0i32; width * height];
    for (y, row) in centred.chunks_mut(width).enumerate() {
        let source = &luma[y * width..(y + 1) * width];
        let mean = source.iter().map(|&v| v as i64).sum::<i64>() / width as i64;
        for (slot, &value) in row.iter_mut().zip(source) {
            *slot = (value as i64 - mean) as i32;
        }
    }
    measure_centred(&centred, width, height, settings)
}

#[allow(clippy::too_many_arguments)]
fn load_and_correct_16(
    plane: &[u16],
    width: usize,
    first: usize,
    last: usize,
    buffer: &mut [u16],
    profile: &mut [i32],
    measurement: &Measurement,
    segment: usize,
    limit: f64,
    strength: f64,
    out: &mut [u16],
    base: usize,
) {
    let rows = last - first;
    buffer[..rows * width].copy_from_slice(&plane[first * width..last * width]);
    let segments = measurement.segments_per_line;
    for y in first..last {
        for s in 0..segments {
            let total = measurement.line_offsets[y] + measurement.segment_offsets[y * segments + s];
            let correction = ((total * strength).clamp(-limit, limit) * 256.0).round() as i32;
            profile[s] = correction;
        }
        let from = (y - base) * width;
        let local = (y - first) * width;
        resample_profile_16(
            &buffer[local..local + width],
            width,
            profile,
            segment,
            &mut out[from..from + width],
        );
    }
}

fn apply_luma_correction_16(
    plane: &[u16],
    width: usize,
    height: usize,
    measurement: &Measurement,
    settings: &Settings,
    out: &mut [u16],
) -> usize {
    let limit = settings.jitter_limit;
    let strength = settings.jitter_strength;
    let segment = settings.segment.max(8);
    let segments = measurement.segments_per_line;
    let interlaced = settings.field_order.interlaced();
    let strip = strip_lines(width, height, settings.strip_budget_bytes, interlaced);
    let strips = height.div_ceil(strip);
    let bands = worker_bands(settings.workers, strips).min(strips).max(1);
    let measurement_ref: &Measurement = measurement;

    if bands <= 1 {
        let mut buffer = vec![0u16; strip * width];
        let mut profile = vec![0i32; segments];
        let mut rest = out;
        for index in 0..strips {
            let first = index * strip;
            let last = (first + strip).min(height);
            let rows = last - first;
            let (head, tail) = rest.split_at_mut(rows * width);
            rest = tail;
            load_and_correct_16(
                plane, width, first, last, &mut buffer, &mut profile,
                measurement_ref, segment, limit, strength, head, first,
            );
        }
        return strips;
    }

    thread::scope(|scope| {
        let mut rest = out;
        let mut first_strip = 0usize;
        for index in 0..bands {
            let last_strip = if index + 1 == bands {
                strips
            } else {
                strips * (index + 1) / bands
            };
            let band_first = first_strip * strip;
            let band_last = (last_strip * strip).min(height);
            let rows = band_last - band_first;
            let (head, tail) = rest.split_at_mut(rows * width);
            rest = tail;
            scope.spawn(move || {
                let mut buffer = vec![0u16; strip * width];
                let mut profile = vec![0i32; segments];
                for index in first_strip..last_strip {
                    let first = index * strip;
                    let last = (first + strip).min(height);
                    load_and_correct_16(
                        plane, width, first, last, &mut buffer, &mut profile,
                        measurement_ref, segment, limit, strength, head, band_first,
                    );
                }
            });
            first_strip = last_strip;
        }
    });
    strips
}

fn downsample_16(plane: &[u16], width: usize, height: usize) -> Vec<f64> {
    let cw = (width + 1) / 2;
    let ch = (height + 1) / 2;
    let mut out = vec![0f64; cw * ch];
    for r in 0..ch {
        for x in 0..cw {
            let x0 = (2 * x).min(width - 1);
            let y0 = (2 * r).min(height - 1);
            let x1 = (2 * x + 1).min(width - 1);
            let y1 = (2 * r + 1).min(height - 1);
            let sum = plane[y0 * width + x0] as f64
                + plane[y0 * width + x1] as f64
                + plane[y1 * width + x0] as f64
                + plane[y1 * width + x1] as f64;
            out[r * cw + x] = sum / (4.0 * 256.0);
        }
    }
    out
}

fn measure_misalignment_16(
    plane: &[u16],
    reference: &[f64],
    width: usize,
    height: usize,
    limit: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut steps = vec![0f64; height];
    let mut confidence = vec![0f64; height];
    let mut row_f = vec![0f64; width];
    for r in 0..height {
        for x in 0..width {
            row_f[x] = plane[r * width + x] as f64 / 256.0;
        }
        let ref_row = &reference[r * width..(r + 1) * width];
        let (step, margin) = match_edge_magnitude_row(&row_f, ref_row, limit);
        steps[r] = step;
        confidence[r] = margin;
    }
    (steps, confidence)
}

fn chroma_edge_lock_16(
    plane: &mut [u16],
    reference: &[f64],
    width: usize,
    height: usize,
    settings: &Settings,
) {
    let limit = settings.chroma_limit.max(1);
    let (misalignment, confidence) = measure_misalignment_16(plane, reference, width, height, limit);
    let window = 4usize;
    let floor = settings.confidence_floor.max(0.30);
    let mut corrected = misalignment.clone();
    for r in 0..height {
        if confidence[r] >= floor {
            continue;
        }
        let mut trusted: Vec<f64> = Vec::new();
        for offset in -(window as i64)..=(window as i64) {
            let index = (r as i64 + offset).clamp(0, height as i64 - 1) as usize;
            if confidence[index] >= floor {
                trusted.push(misalignment[index]);
            }
        }
        corrected[r] = if !trusted.is_empty() {
            median(&mut trusted)
        } else {
            0.0
        };
    }
    let mut scratch = vec![0u16; width];
    for r in 0..height {
        if corrected[r].abs() < 0.2 {
            continue;
        }
        let shift_q8 = (corrected[r] * 256.0).round() as i32;
        scratch.copy_from_slice(&plane[r * width..(r + 1) * width]);
        resample_line_16(
            &scratch,
            width,
            shift_q8,
            &mut plane[r * width..(r + 1) * width],
        );
    }
}

fn apply_chroma_rows_16(
    plane: &mut [u16],
    width: usize,
    height: usize,
    measurement: &Measurement,
    settings: &Settings,
) {
    let limit = settings.jitter_limit;
    let strength = settings.jitter_strength;
    let mut scratch = vec![0u16; width];
    for r in 0..height {
        let a = (2 * r).min(measurement.line_offsets.len() - 1);
        let b = (2 * r + 1).min(measurement.line_offsets.len() - 1);
        let correction = ((measurement.line_offsets[a] + measurement.line_offsets[b])
            * 0.5
            * strength)
            .clamp(-limit, limit);
        if correction.abs() < 1e-4 {
            continue;
        }
        let shift_q8 = (correction * 256.0).round() as i32;
        scratch.copy_from_slice(&plane[r * width..(r + 1) * width]);
        resample_line_16(
            &scratch,
            width,
            shift_q8,
            &mut plane[r * width..(r + 1) * width],
        );
    }
}

/// Refine one 4:2:0 tape picture directly on 16-bit Q8 (`code << 8`) internal planes
/// without quantizing to 8-bit between TBC stages.
pub fn refine_16(
    luma: &[u16],
    width: usize,
    height: usize,
    cb: &[u16],
    cr: &[u16],
    chroma_width: usize,
    chroma_height: usize,
    settings: &Settings,
) -> Refined16 {
    assert!(
        width >= 16 && height >= 8,
        "tape pictures must be at least 16 by 8"
    );
    assert!(
        chroma_width == (width + 1) / 2 && chroma_height == (height + 1) / 2,
        "the chroma planes must be half-rate 4:2:0"
    );
    assert!(
        settings.segment >= 8,
        "the sub-line segment must be at least 8 pixels"
    );
    assert!(
        settings.search_limit >= 1,
        "the search limit must be at least one pixel"
    );

    let measurement = measure_16(luma, width, height, settings);
    let jitter_before = std_dev(&measurement.line_offsets);
    let peak_before = measurement
        .line_offsets
        .iter()
        .fold(0.0f64, |peak, v| peak.max(v.abs()));
    let confidence = measurement.confidence.iter().sum::<f64>()
        / measurement.confidence.len().max(1) as f64;
    let mean_active = |steps: &[f64], conf: &[f64]| -> f64 {
        let mut sum = 0.0;
        let mut count = 0usize;
        for (&s, &c) in steps.iter().zip(conf.iter()) {
            if c > 0.0 {
                sum += s.abs();
                count += 1;
            }
        }
        if count == 0 {
            0.0
        } else {
            sum / count as f64
        }
    };
    let reference_before = downsample_16(luma, width, height);
    let mis_before = {
        let (cb_steps, cb_conf) = measure_misalignment_16(
            cb,
            &reference_before,
            chroma_width,
            chroma_height,
            settings.chroma_limit.max(1),
        );
        let (cr_steps, cr_conf) = measure_misalignment_16(
            cr,
            &reference_before,
            chroma_width,
            chroma_height,
            settings.chroma_limit.max(1),
        );
        (mean_active(&cb_steps, &cb_conf) + mean_active(&cr_steps, &cr_conf)) * 0.5
    };

    let correction_enabled = settings.jitter_limit >= 1.0 && settings.jitter_strength > 0.0;
    let mut luma_out = vec![0u16; width * height];
    let strips = if correction_enabled {
        apply_luma_correction_16(luma, width, height, &measurement, settings, &mut luma_out)
    } else {
        luma_out.copy_from_slice(luma);
        0
    };

    let mut cb_out = cb.to_vec();
    let mut cr_out = cr.to_vec();
    if correction_enabled {
        apply_chroma_rows_16(&mut cb_out, chroma_width, chroma_height, &measurement, settings);
        apply_chroma_rows_16(&mut cr_out, chroma_width, chroma_height, &measurement, settings);
    }
    if settings.chroma_lock {
        let reference = downsample_16(&luma_out, width, height);
        chroma_edge_lock_16(&mut cb_out, &reference, chroma_width, chroma_height, settings);
        chroma_edge_lock_16(&mut cr_out, &reference, chroma_width, chroma_height, settings);
    }

    let residual = measure_16(&luma_out, width, height, settings);
    let jitter_after = std_dev(&residual.line_offsets);
    let peak_after = residual
        .line_offsets
        .iter()
        .fold(0.0f64, |peak, v| peak.max(v.abs()));
    let reference_after = downsample_16(&luma_out, width, height);
    let mis_after = {
        let (cb_steps, cb_conf) = measure_misalignment_16(
            &cb_out,
            &reference_after,
            chroma_width,
            chroma_height,
            settings.chroma_limit.max(1),
        );
        let (cr_steps, cr_conf) = measure_misalignment_16(
            &cr_out,
            &reference_after,
            chroma_width,
            chroma_height,
            settings.chroma_limit.max(1),
        );
        (mean_active(&cb_steps, &cb_conf) + mean_active(&cr_steps, &cr_conf)) * 0.5
    };

    Refined16 {
        luma: luma_out,
        cb: cb_out,
        cr: cr_out,
        metrics: Metrics {
            jitter_before,
            jitter_after,
            jitter_peak_before: peak_before,
            jitter_peak_after: peak_after,
            chroma_misalignment_before: mis_before,
            chroma_misalignment_after: mis_after,
            strips,
            confidence,
        },
    }
}