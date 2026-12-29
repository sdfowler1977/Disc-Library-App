//! VHS time-base, chroma-delay, head-switching, dot-crawl and dropout engine.
//!
//! Six stages run over the 8-bit 4:2:0 planar pictures of a capture, in this
//! order:
//!
//! 1. Head-switching crop and inpaint. The head switch at a field join leaves
//!    a band of wide-band noise at a picture edge. The band is detected from
//!    per-line energy against the quiet floor of the picture middle, then the
//!    damaged rows are cropped out and rebuilt from the clean rows above and
//!    below them with a smoothstep blend.
//! 2. Dropout concealment. Short runs of lost signal are detected against a
//!    running local median and replaced by interpolation across the run; a
//!    line that is lost whole is rebuilt from the rows around it. Where a
//!    temporal reference is given and the scene is static around the run, the
//!    reference sample is used instead, because a dropout is random from
//!    picture to picture while the scene underneath it is not.
//! 3. Time-base correction. Each line horizontal offset is measured against
//!    the line above it with a subpixel matched filter, untrusted matches are
//!    replaced by the median of the trusted steps around them, the steps are
//!    integrated into a per-line offset and recentred on the picture mean, and
//!    every line is resampled by its correction with a cubic kernel. A
//!    periodicity measure reports the repeat distance of the helical-scan
//!    component of the error.
//! 4. Sub-line refinement, when `subline_refine` is set. The sibling engine
//!    of the [`comb`] module measures every line segment against the segments
//!    around it and applies the sub-line correction the whole-line matched
//!    filter of stage three cannot see, then locks the chroma edges with the
//!    luma detail they carry.
//! 5. Dot-crawl separation, when `dot_crawl` is set. The two-line cancellation
//!    of the [`comb`] module removes the subcarrier riding on the luma. The
//!    cancellation presumes the line alignment stages three and four provide,
//!    so it runs after them.
//! 6. Chroma-delay alignment. The chroma planes are matched against the luma
//!    detail they carry, the residual horizontal delay is measured to subpixel
//!    accuracy by normalised cross-correlation, and both chroma planes are
//!    resampled by it.
//!
//! The stages run in this order on purpose: the band and the dropouts are
//! removed first so the time-base measurement sees clean lines, the time base
//! is corrected next so the chroma measurement sees the corrected luma, the
//! dot crawl is separated once the lines are aligned, and the chroma delay is
//! aligned last against that corrected luma.
//!
//! Everything is plain Rust over byte planes: no pointer, no operating system
//! call beyond the thread count, no third-party runtime. A banded run writes
//! the same bytes as a single-threaded one.

type R<T> = Result<T, String>;
use crate::vhs_restore::Clip;
use std::thread;

pub mod comb;
pub mod line_refine;

// ---------------------------------------------------------------- settings

/// Settings for one correction pass.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Worker bands for the row stages. Zero picks the usable core count.
    pub workers: usize,
    /// Largest horizontal correction, in pixels, the time-base stage may
    /// apply. Below one leaves the lines alone.
    pub jitter_limit: f64,
    /// Correction strength, 0 to 1. One applies the full measured correction.
    pub jitter_strength: f64,
    /// Match margin below which a line own step is distrusted and replaced by
    /// the median of the trusted steps around it.
    pub jitter_confidence: f64,
    /// Measure and remove the horizontal delay between chroma and luma.
    pub chroma_align: bool,
    /// Largest delay searched on either side, in chroma samples.
    pub chroma_delay_limit: usize,
    /// Detect the head-switching band at the picture edges.
    pub head_switch: bool,
    /// Rebuild the detected band. False leaves the rows as recorded.
    pub head_switch_inpaint: bool,
    /// Largest band accepted per edge, in lines.
    pub head_switch_max_lines: usize,
    /// Detect and conceal short signal dropouts and lost whole lines.
    pub dropouts: bool,
    /// Deviation from the local median, in code values, that marks a dropout
    /// sample.
    pub dropout_threshold: f64,
    /// Longest run of samples, in pixels, treated as one dropout. Longer runs
    /// are picture content.
    pub dropout_max_run: usize,
    /// Use the previous picture as a temporal reference where the scene is
    /// static around a dropout.
    pub temporal_reference: bool,
    /// Drift, in code values, between the temporal reference and the current
    /// picture that still counts as a static scene.
    pub temporal_motion_limit: f64,
    /// Refine the time base below whole lines after the time-base stage. The
    /// segment measurement of the [`line_refine`] engine removes the sub-line
    /// component the whole-line matched filter cannot see, and locks the
    /// chroma edges with the luma detail they carry. The stage takes its
    /// correction limit and strength from `jitter_limit` and
    /// `jitter_strength`.
    pub subline_refine: bool,
    /// Separate the dot crawl from the luma after the time base is corrected.
    /// The two-line cancellation needs the line alignment the time-base and
    /// sub-line stages provide, so it runs after them.
    pub dot_crawl: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            workers: 0,
            jitter_limit: 8.0,
            jitter_strength: 1.0,
            jitter_confidence: 0.05,
            chroma_align: true,
            chroma_delay_limit: 4,
            head_switch: true,
            head_switch_inpaint: true,
            head_switch_max_lines: 16,
            dropouts: true,
            dropout_threshold: 48.0,
            dropout_max_run: 8,
            temporal_reference: true,
            temporal_motion_limit: 24.0,
            subline_refine: false,
            dot_crawl: false,
        }
    }
}

// ---------------------------------------------------------------- report

/// Measured condition of one picture or of a whole capture. The damage counts
/// describe what a pass found and repaired, so they appear on the after
/// measurement of the pass that repaired them.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    /// Root mean square of the measured horizontal corrections, in pixels.
    pub jitter: f64,
    /// Largest absolute measured correction, in pixels.
    pub jitter_peak: f64,
    /// Mean absolute measured chroma delay, in chroma samples.
    pub chroma_delay: f64,
    /// Pictures carrying a head-switching band.
    pub head_switch_frames: usize,
    /// Band rows found across the capture.
    pub head_switch_lines: usize,
    /// Dropout runs concealed across the capture.
    pub dropouts: usize,
    /// Samples replaced by dropout concealment across the capture.
    pub dropout_samples: usize,
    /// Luma deviation from the plane mean, in code values.
    pub luma_noise: f64,
    /// Chroma deviation from the plane mean, in code values.
    pub chroma_noise: f64,
    /// Standard deviation of the sub-line time-base error at the boundary of
    /// the refinement stage, in pixels.
    pub subline_jitter: f64,
    /// Largest absolute sub-line line offset at the boundary of the
    /// refinement stage, in pixels.
    pub subline_peak: f64,
    /// Mean absolute chroma edge misalignment at the boundary of the
    /// refinement stage, in chroma samples.
    pub chroma_misalignment: f64,
    /// Mean match confidence the sub-line refinement trusted, from 0 to 1.
    /// Carried by the before measurement of the pass.
    pub subline_confidence: f64,
    /// Field strips the refinement stage processed across the capture.
    pub refinement_strips: usize,
    /// Subcarrier-band amplitude of the dot crawl at the boundary of the
    /// separation stage, in code values.
    pub dot_crawl: f64,
    /// Pixels the comb stage separated across the capture.
    pub combed_pixels: usize,
    /// Frames whose luma the comb stage carried through unchanged for want
    /// of crosstalk.
    pub comb_backed_off: usize,
    /// Mean absolute crosstalk the comb stage removed, in code values.
    pub crosstalk_removed: f64,
}

/// Outcome of one correction pass.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// Pictures in the capture.
    pub frames: usize,
    /// Worker bands the row stages used.
    pub workers: usize,
    /// Measured condition of the capture before the pass.
    pub before: Metrics,
    /// Measured condition of the capture after the pass.
    pub after: Metrics,
}

#[derive(Default)]
struct Totals {
    frames: usize,
    jitter: f64,
    jitter_peak: f64,
    chroma_delay: f64,
    head_switch_frames: usize,
    head_switch_lines: usize,
    dropouts: usize,
    dropout_samples: usize,
    luma_noise: f64,
    chroma_noise: f64,
    subline_jitter: f64,
    subline_peak: f64,
    chroma_misalignment: f64,
    subline_confidence: f64,
    refinement_strips: usize,
    dot_crawl: f64,
    combed_pixels: usize,
    comb_backed_off: usize,
    crosstalk_removed: f64,
}

impl Totals {
    fn add(&mut self, measured: &Metrics) {
        self.frames += 1;
        self.jitter += measured.jitter;
        self.jitter_peak = self.jitter_peak.max(measured.jitter_peak);
        self.chroma_delay += measured.chroma_delay;
        self.head_switch_frames += measured.head_switch_frames;
        self.head_switch_lines += measured.head_switch_lines;
        self.dropouts += measured.dropouts;
        self.dropout_samples += measured.dropout_samples;
        self.luma_noise += measured.luma_noise;
        self.chroma_noise += measured.chroma_noise;
        self.subline_jitter += measured.subline_jitter;
        self.subline_peak = self.subline_peak.max(measured.subline_peak);
        self.chroma_misalignment += measured.chroma_misalignment;
        self.subline_confidence += measured.subline_confidence;
        self.refinement_strips += measured.refinement_strips;
        self.dot_crawl += measured.dot_crawl;
        self.combed_pixels += measured.combed_pixels;
        self.comb_backed_off += measured.comb_backed_off;
        self.crosstalk_removed += measured.crosstalk_removed;
    }
    fn finish(self) -> Metrics {
        let n = self.frames.max(1) as f64;
        Metrics {
            jitter: self.jitter / n,
            jitter_peak: self.jitter_peak,
            chroma_delay: self.chroma_delay / n,
            head_switch_frames: self.head_switch_frames,
            head_switch_lines: self.head_switch_lines,
            dropouts: self.dropouts,
            dropout_samples: self.dropout_samples,
            luma_noise: self.luma_noise / n,
            chroma_noise: self.chroma_noise / n,
            subline_jitter: self.subline_jitter / n,
            subline_peak: self.subline_peak,
            chroma_misalignment: self.chroma_misalignment / n,
            subline_confidence: self.subline_confidence / n,
            refinement_strips: self.refinement_strips,
            dot_crawl: self.dot_crawl / n,
            combed_pixels: self.combed_pixels,
            comb_backed_off: self.comb_backed_off,
            crosstalk_removed: self.crosstalk_removed / n,
        }
    }
}

// ---------------------------------------------------------------- resampling

/// Resample one line by a fractional pixel offset.
///
/// The output takes the input at `x + shift`, so a positive shift moves the
/// picture to the left. A Catmull-Rom cubic kernel is used and the samples are
/// clamped at the line ends. An integer shift reproduces the input exactly,
/// and a linear ramp is reproduced exactly at any shift, so the kernel adds no
/// bias of its own.
pub fn resample(source: &[u8], width: usize, shift: f64, out: &mut [u8]) {
    assert!(out.len() >= width && !source.is_empty());
    let last = width as i64 - 1;
    for x in 0..width {
        let pos = x as f64 + shift;
        let base = pos.floor() as i64;
        let t = pos - base as f64;
        let at = |index: i64| source[index.clamp(0, last) as usize] as f64;
        let p0 = at(base - 1);
        let p1 = at(base);
        let p2 = at(base + 1);
        let p3 = at(base + 2);
        let value = 0.5
            * (2.0 * p1
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t * t
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t * t * t);
        out[x] = value.round().clamp(0.0, 255.0) as u8;
    }
}

// ---------------------------------------------------------------- periodicity

/// The dominant repeat distance and strength of a correction profile.
///
/// The profile is recentred and its normalised autocorrelation is searched
/// over lags of two lines up to half the profile. The lag with the strongest
/// correlation above three tenths is the repeat distance; a zero distance with
/// the strongest correlation means no repeat stands out.
pub fn dominant_period(signal: &[f64]) -> (usize, f64) {
    let n = signal.len();
    if n < 8 {
        return (0, 0.0);
    }
    let mean = signal.iter().sum::<f64>() / n as f64;
    let centred: Vec<f64> = signal.iter().map(|v| v - mean).collect();
    let energy: f64 = centred.iter().map(|v| v * v).sum();
    if energy <= 1e-12 {
        return (0, 0.0);
    }
    let mut best_lag = 0usize;
    let mut best_value = 0.0f64;
    let mut lag = 2usize;
    while lag <= n / 2 {
        let mut sum = 0f64;
        for i in 0..n - lag {
            sum += centred[i] * centred[i + lag];
        }
        let value = sum / energy;
        if value > best_value {
            best_value = value;
            best_lag = lag;
        }
        lag += 1;
    }
    if best_value < 0.3 {
        (0, best_value)
    } else {
        (best_lag, best_value)
    }
}

// ---------------------------------------------------------------- time base

/// The measured horizontal error of one picture.
#[derive(Clone, Debug, Default)]
pub struct JitterMeasure {
    /// Correction per picture line, in pixels, relative to the picture mean.
    /// A positive value moves that line content to the left.
    pub shifts: Vec<f64>,
    /// Match margin per line, from 0 to 1. A line below the confidence floor
    /// has its own match distrusted.
    pub confidence: Vec<f64>,
    /// Dominant repeat distance of the correction profile, in lines. Zero
    /// when no repeat stands out.
    pub period: usize,
    /// Strength of that repeat, from 0 to 1.
    pub periodicity: f64,
}

/// Match every line of `[first, last)` against the line above it and write the
/// measured step and its match margin into the two band slices.
fn match_bands(
    centred: &[i32],
    width: usize,
    limit: usize,
    steps: &mut [f64],
    conf: &mut [f64],
    first: usize,
    last: usize,
) {
    let span = 2 * limit + 1;
    for y in first..last {
        if y == 0 {
            continue;
        }
        let mut cost = vec![f64::INFINITY; span];
        for (index, shift) in (-(limit as i64)..=(limit as i64)).enumerate() {
            let mut total = 0u64;
            for x in 0..width {
                let source = (x as i64 + shift).clamp(0, width as i64 - 1) as usize;
                total += (centred[y * width + x] - centred[(y - 1) * width + source]).unsigned_abs()
                    as u64;
            }
            cost[index] = total as f64 / width as f64;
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
        // Parabolic subpixel refinement of the integer match.
        let (left, middle, right) = (
            cost[best.saturating_sub(1)],
            cost[best],
            cost[(best + 1).min(span - 1)],
        );
        let denominator = left - 2.0 * middle + right;
        let delta = if denominator.abs() > 1e-9 {
            (0.5 * (left - right) / denominator).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        // A positive step moves the line content to the right relative to the
        // line above it.
        steps[y - first] = -((best as i64 - limit as i64) as f64 + delta);
        // Match margin: how far the best match stands out from the whole
        // search field. A flat line carries no timing information and reads
        // as zero.
        conf[y - first] = if mean_cost > 1e-9 {
            ((mean_cost - best_cost) / mean_cost).clamp(0.0, 1.0)
        } else {
            0.0
        };
    }
}

/// Median of a slice, leaving it sorted.
fn median(values: &mut [f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

/// Measure the horizontal time-base error of one luma plane.
///
/// Every line is matched against the line above it over shifts of up to
/// `limit` pixels, with a parabolic subpixel refinement of the integer match.
/// A step whose match margin falls below `confidence_floor` is replaced by the
/// median of the trusted steps around it before the steps are integrated, so
/// one untrustworthy line cannot drag the whole picture. The integrated
/// offsets are recentred on the picture mean, which is the tape reference.
pub fn measure_jitter(
    luma: &[u8],
    width: usize,
    height: usize,
    limit: usize,
    confidence_floor: f64,
    bands: usize,
) -> JitterMeasure {
    let mut measure = JitterMeasure {
        shifts: vec![0.0; height],
        confidence: vec![0.0; height],
        ..Default::default()
    };
    if width < 8 || height < 3 {
        return measure;
    }
    let limit = limit.clamp(1, 32);
    // Centre every line so a brightness ramp does not read as a shift.
    let mut centred = vec![0i32; width * height];
    for (y, row) in centred.chunks_mut(width).enumerate() {
        let source = &luma[y * width..(y + 1) * width];
        let mean = source.iter().map(|&v| v as i32).sum::<i32>() / width as i32;
        for (slot, &value) in row.iter_mut().zip(source) {
            *slot = value as i32 - mean;
        }
    }
    let mut steps = vec![0f64; height];
    let mut conf = vec![0f64; height];
    let bands = bands.clamp(1, height);
    let centred_ref: &[i32] = &centred;
    if bands <= 1 {
        match_bands(centred_ref, width, limit, &mut steps, &mut conf, 0, height);
    } else {
        thread::scope(|scope| {
            let mut steps_rest = &mut steps[..];
            let mut conf_rest = &mut conf[..];
            let mut first = 0usize;
            for index in 0..bands {
                let last = if index + 1 == bands {
                    height
                } else {
                    height * (index + 1) / bands
                };
                let count = last - first;
                let (steps_head, steps_tail) = steps_rest.split_at_mut(count);
                let (conf_head, conf_tail) = conf_rest.split_at_mut(count);
                steps_rest = steps_tail;
                conf_rest = conf_tail;
                scope.spawn(move || {
                    match_bands(
                        centred_ref,
                        width,
                        limit,
                        steps_head,
                        conf_head,
                        first,
                        last,
                    )
                });
                first = last;
            }
        });
    }
    measure.confidence = conf.clone();
    // Replace a distrusted step with the median of the trusted steps around
    // it, so one untrustworthy line cannot drag the integration.
    let window = 4usize;
    let mut fixed = steps.clone();
    for y in 1..height {
        if conf[y] >= confidence_floor {
            continue;
        }
        let mut trusted: Vec<f64> = Vec::new();
        for offset in -(window as i64)..=(window as i64) {
            let index = (y as i64 + offset).clamp(1, height as i64 - 1) as usize;
            if conf[index] >= confidence_floor {
                trusted.push(steps[index]);
            }
        }
        if !trusted.is_empty() {
            fixed[y] = median(&mut trusted);
        }
    }
    // Integrate the steps into a per-line offset and recentre it.
    let mut running = 0f64;
    for y in 1..height {
        running += fixed[y];
        measure.shifts[y] = running;
    }
    let mean = measure.shifts.iter().sum::<f64>() / height as f64;
    for v in measure.shifts.iter_mut() {
        *v -= mean;
    }
    let (period, periodicity) = dominant_period(&measure.shifts);
    measure.period = period;
    measure.periodicity = periodicity;
    measure
}

/// The correction each chroma row takes: the mean of the luma corrections of
/// the two picture lines it carries, so the time base moves the whole line and
/// not the luma alone.
fn chroma_corrections(shifts: &[f64], chroma_height: usize, luma_height: usize) -> Vec<f64> {
    (0..chroma_height)
        .map(|row| {
            let a = (2 * row).min(luma_height - 1);
            let b = (2 * row + 1).min(luma_height - 1);
            (shifts[a] + shifts[b]) * 0.5
        })
        .collect()
}

/// Resample every row of one plane by its own correction. A banded run writes
/// the same bytes as a single-threaded one.
fn apply_corrections(
    plane: &[u8],
    width: usize,
    height: usize,
    corrections: &[f64],
    limit: f64,
    strength: f64,
    bands: usize,
    out: &mut [u8],
) {
    parallel_rows(height, width, bands, out, &|first, last, band, base| {
        for y in first..last {
            let correction = (corrections[y] * strength).clamp(-limit, limit);
            resample(
                &plane[y * width..(y + 1) * width],
                width,
                correction,
                &mut band[(y - base) * width..(y - base + 1) * width],
            );
        }
    });
}

/// Run `work` over disjoint bands of rows of one plane. Every band reads the
/// shared input and writes its own slice, so a banded run produces the same
/// bytes as a single-threaded one.
fn parallel_rows(
    rows: usize,
    stride: usize,
    bands: usize,
    out: &mut [u8],
    work: &(impl Fn(usize, usize, &mut [u8], usize) + Sync),
) {
    let bands = bands.clamp(1, rows.max(1)).max(1);
    if bands <= 1 || rows <= 1 {
        work(0, rows, out, 0);
        return;
    }
    thread::scope(|scope| {
        let mut rest = out;
        let mut first = 0usize;
        for index in 0..bands {
            let last = if index + 1 == bands {
                rows
            } else {
                rows * (index + 1) / bands
            };
            let count = last - first;
            let (head, tail) = rest.split_at_mut(count * stride);
            scope.spawn(move || work(first, last, head, first));
            rest = tail;
            first = last;
        }
    });
}

// ---------------------------------------------------------------- chroma delay

/// The measured chroma delay of one picture.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ChromaDelay {
    /// Residual horizontal delay before alignment, in chroma samples. A
    /// positive value means the chroma sits to the right of the luma detail it
    /// carries.
    pub delay: f64,
    /// Normalised match strength of the estimate, from -1 to 1.
    pub confidence: f64,
}

/// Zero-meaned horizontal gradient of one plane.
fn gradient(plane: &[f64], width: usize, height: usize) -> Vec<f64> {
    let mut out = vec![0f64; width * height];
    for y in 0..height {
        for x in 0..width.saturating_sub(1) {
            let i = y * width + x;
            out[i] = plane[i + 1] - plane[i];
        }
    }
    let mut total = 0f64;
    let mut count = 0f64;
    for y in 1..height.saturating_sub(1) {
        for x in 1..width.saturating_sub(1) {
            total += out[y * width + x];
            count += 1.0;
        }
    }
    let mean = total / count.max(1.0);
    for v in out.iter_mut() {
        *v -= mean;
    }
    out
}

/// Measure the horizontal delay between the chroma plane and the luma detail
/// it carries.
///
/// The luma is reduced to the chroma geometry with a 2x2 box average, both
/// planes are reduced to zero-meaned horizontal gradients, and the delay that
/// maximises their normalised cross-correlation is found to subpixel accuracy
/// by a parabolic refinement of the integer peak. A flat chroma plane reads as
/// zero delay.
pub fn measure_chroma_delay(
    luma: &[u8],
    luma_width: usize,
    luma_height: usize,
    chroma: &[u8],
    chroma_width: usize,
    chroma_height: usize,
    limit: usize,
) -> ChromaDelay {
    if luma_width < 4 || luma_height < 4 || chroma_width < 4 || chroma_height < 4 {
        return ChromaDelay::default();
    }
    let limit = limit.clamp(1, 16);
    // Reduce the luma to the chroma geometry.
    let mut reduced = vec![0f64; chroma_width * chroma_height];
    for y in 0..chroma_height {
        for x in 0..chroma_width {
            let x0 = (2 * x).min(luma_width - 1);
            let y0 = (2 * y).min(luma_height - 1);
            let x1 = (2 * x + 1).min(luma_width - 1);
            let y1 = (2 * y + 1).min(luma_height - 1);
            let sum = luma[y0 * luma_width + x0] as f64
                + luma[y0 * luma_width + x1] as f64
                + luma[y1 * luma_width + x0] as f64
                + luma[y1 * luma_width + x1] as f64;
            reduced[y * chroma_width + x] = sum / 4.0;
        }
    }
    let gx = gradient(&reduced, chroma_width, chroma_height);
    let chroma_f64: Vec<f64> = chroma.iter().map(|&v| v as f64).collect();
    let gc = gradient(&chroma_f64, chroma_width, chroma_height);
    // Cross-correlate the two gradient fields over candidate delays.
    let span = 2 * limit + 1;
    let mut scores = vec![0f64; span];
    for (index, delay) in (-(limit as i64)..=(limit as i64)).enumerate() {
        let mut sum = 0f64;
        let mut norm_a = 0f64;
        let mut norm_b = 0f64;
        for y in 2..chroma_height.saturating_sub(2) {
            for x in 2..chroma_width.saturating_sub(2) {
                let source = x as i64 + delay;
                if source < 0 || source as usize >= chroma_width {
                    continue;
                }
                let a = gx[y * chroma_width + x];
                let b = gc[y * chroma_width + source as usize];
                sum += a * b;
                norm_a += a * a;
                norm_b += b * b;
            }
        }
        scores[index] = if norm_a > 1e-9 && norm_b > 1e-9 {
            sum / (norm_a * norm_b).sqrt()
        } else {
            0.0
        };
    }
    let mut best = 0usize;
    let mut best_value = f64::NEG_INFINITY;
    for (index, &value) in scores.iter().enumerate() {
        if value > best_value {
            best_value = value;
            best = index;
        }
    }
    if best_value <= 1e-9 {
        return ChromaDelay {
            delay: 0.0,
            confidence: 0.0,
        };
    }
    // Parabolic subpixel refinement of the integer peak.
    let (left, middle, right) = if best == 0 {
        (scores[0], scores[0], scores[1])
    } else if best == span - 1 {
        (scores[span - 2], scores[span - 1], scores[span - 1])
    } else {
        (scores[best - 1], scores[best], scores[best + 1])
    };
    let denominator = left - 2.0 * middle + right;
    let delta = if denominator.abs() > 1e-9 {
        (0.5 * (left - right) / denominator).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    ChromaDelay {
        delay: (best as i64 - limit as i64) as f64 + delta,
        confidence: best_value,
    }
}

/// Resample both chroma planes by the measured delay, so the chroma sits under
/// the luma detail it carries.
fn apply_chroma_delay(
    plane: &[u8],
    width: usize,
    height: usize,
    delay: f64,
    bands: usize,
    out: &mut [u8],
) {
    parallel_rows(height, width, bands, out, &|first, last, band, base| {
        for y in first..last {
            resample(
                &plane[y * width..(y + 1) * width],
                width,
                delay,
                &mut band[(y - base) * width..(y - base + 1) * width],
            );
        }
    });
}

// ---------------------------------------------------------------- head switching

/// One detected head-switching band, by inclusive picture row range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Band {
    /// First damaged row.
    pub first: usize,
    /// Last damaged row.
    pub last: usize,
}

/// Lines of tolerance between a band and the picture edge it belongs to.
const HEAD_SWITCH_ANCHOR: usize = 8;
/// Rows below which a detected band is picture content, not tape damage.
const HEAD_SWITCH_MIN_LINES: usize = 2;
/// Energy multiple of the quiet floor that marks a band row.
const HEAD_SWITCH_RATIO: f64 = 2.0;

/// Mean absolute high-frequency energy of one picture row.
fn line_energy(plane: &[u8], width: usize, y: usize) -> f64 {
    let mut total = 0f64;
    for x in 1..width.saturating_sub(1) {
        let i = y * width + x;
        total += (2.0 * plane[i] as f64 - plane[i - 1] as f64 - plane[i + 1] as f64).abs();
    }
    total / (width - 2).max(1) as f64
}

/// The longest run of over-threshold rows anchored near one picture edge.
fn edge_band(
    energies: &[f64],
    threshold: f64,
    window: usize,
    max_lines: usize,
    from_top: bool,
) -> Option<Band> {
    let height = energies.len();
    let (start, stop) = if from_top {
        (0usize, window.min(height))
    } else {
        (height.saturating_sub(window), height)
    };
    let mut best: Option<(usize, usize)> = None;
    let mut run: Option<usize> = None;
    for y in start..stop {
        if energies[y] > threshold {
            if run.is_none() {
                run = Some(y);
            }
        } else if let Some(first) = run.take() {
            let candidate = (first, y - 1);
            let better = match best {
                Some((best_first, best_last)) => candidate.1 - candidate.0 > best_last - best_first,
                None => true,
            };
            if better {
                best = Some(candidate);
            }
        }
    }
    if let Some(first) = run {
        let candidate = (first, stop - 1);
        let better = match best {
            Some((best_first, best_last)) => candidate.1 - candidate.0 > best_last - best_first,
            None => true,
        };
        if better {
            best = Some(candidate);
        }
    }
    let (first, last) = best?;
    // The band must reach to near the edge it belongs to.
    let anchored = if from_top {
        first <= HEAD_SWITCH_ANCHOR
    } else {
        last + HEAD_SWITCH_ANCHOR + 1 >= height
    };
    if !anchored || last + 1 - first < HEAD_SWITCH_MIN_LINES {
        return None;
    }
    // Cap the band at the largest accepted length, keeping the end that
    // reaches the edge.
    let band = if from_top {
        Band {
            first,
            last: (first + max_lines - 1).min(last),
        }
    } else {
        Band {
            first: last.saturating_sub(max_lines - 1).max(first),
            last,
        }
    };
    Some(band)
}

/// Detect the head-switching bands at the top and bottom picture edges.
///
/// Every row high-frequency energy is measured against the quiet floor of the
/// middle of the picture. A band is a run of at least
/// [`HEAD_SWITCH_MIN_LINES`] rows over the floor multiple that reaches to
/// within [`HEAD_SWITCH_ANCHOR`] rows of an edge, capped at `max_lines` rows.
/// A picture whose middle carries no energy at all reads as no band, because
/// there is no quiet floor to compare against.
pub fn detect_head_switch(
    luma: &[u8],
    width: usize,
    height: usize,
    max_lines: usize,
) -> (Option<Band>, Option<Band>) {
    if width < 4 || height < 8 {
        return (None, None);
    }
    let max_lines = if max_lines == 0 {
        16
    } else {
        max_lines.clamp(1, height / 2)
    };
    let energies: Vec<f64> = (0..height).map(|y| line_energy(luma, width, y)).collect();
    let mut quiet = energies[height / 4..3 * height / 4].to_vec();
    let floor = median(&mut quiet);
    let threshold = floor * HEAD_SWITCH_RATIO;
    let window = (max_lines * 2).min(height / 2);
    let top = edge_band(&energies, threshold, window, max_lines, true);
    let bottom = edge_band(&energies, threshold, window, max_lines, false);
    (top, bottom)
}

/// The chroma rows a luma band touches. Chroma row `r` carries luma rows `2r`
/// and `2r + 1`, so a luma band of `[first, last]` contaminates chroma rows
/// `[first / 2, last / 2]`.
pub fn chroma_band(band: &Band, chroma_height: usize) -> Band {
    Band {
        first: (band.first / 2).min(chroma_height.saturating_sub(1)),
        last: (band.last / 2).min(chroma_height.saturating_sub(1)),
    }
}

/// Rebuild one plane band rows from the clean rows around them.
///
/// Every band row takes a smoothstep blend of the nearest clean row above and
/// the nearest clean row below it, so the join to the clean picture has no
/// step and no corner. A band that reaches a picture edge is extended from the
/// clean side that exists.
pub fn inpaint_band(plane: &[u8], width: usize, height: usize, band: &Band, out: &mut [u8]) {
    out.copy_from_slice(plane);
    let have_above = band.first > 0;
    let above = band.first.saturating_sub(1);
    let have_below = band.last + 1 < height;
    let below = (band.last + 1).min(height - 1);
    for y in band.first..=band.last {
        for x in 0..width {
            let i = y * width + x;
            let value = match (have_above, have_below) {
                (true, true) => {
                    let a = plane[above * width + x] as f64;
                    let b = plane[below * width + x] as f64;
                    let span = (below - above) as f64;
                    let t = ((y - above) as f64 / span).clamp(0.0, 1.0);
                    let smooth = t * t * (3.0 - 2.0 * t);
                    a + (b - a) * smooth
                }
                (true, false) => plane[above * width + x] as f64,
                (false, true) => plane[below * width + x] as f64,
                (false, false) => plane[i] as f64,
            };
            out[i] = value.round().clamp(0.0, 255.0) as u8;
        }
    }
}

// ---------------------------------------------------------------- dropouts

/// One short run of lost signal, by row and inclusive column range.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DropoutRun {
    /// The picture row that holds the run.
    pub row: usize,
    /// First sample of the run.
    pub first: usize,
    /// Last sample of the run.
    pub last: usize,
}

/// The dropouts found in one plane.
#[derive(Clone, Debug, Default)]
pub struct Dropouts {
    /// Short runs of lost signal, in row order.
    pub runs: Vec<DropoutRun>,
    /// Rows that are lost whole.
    pub rows: Vec<usize>,
}

/// Samples in the local median analysis window of the dropout detector.
const DROPOUT_WINDOW: usize = 17;
/// Energy multiple of the quiet floor that marks a lost whole row.
const DROPOUT_ROW_RATIO: f64 = 3.0;
/// Fraction of a row samples that, with the energy test, marks the row as lost
/// whole.
const DROPOUT_ROW_FRACTION: f64 = 0.5;

/// Detect short signal dropouts and lost whole rows in one plane.
///
/// Every sample is compared against the median of its local window of
/// [`DROPOUT_WINDOW`] samples. A sample further from the median than
/// `threshold` code values is a dropout sample; runs of at most `max_run`
/// samples are reported as runs. A row whose energy stands above
/// [`DROPOUT_ROW_RATIO`] times the quiet floor of the plane and whose flagged
/// samples reach [`DROPOUT_ROW_FRACTION`] of its width is reported as lost
/// whole. A run longer than `max_run` is picture content and is left alone.
pub fn detect_dropouts(
    plane: &[u8],
    width: usize,
    height: usize,
    threshold: f64,
    max_run: usize,
) -> Dropouts {
    let mut found = Dropouts::default();
    if width < 3 || height < 1 {
        return found;
    }
    let energies: Vec<f64> = (0..height).map(|y| line_energy(plane, width, y)).collect();
    let mut quiet = energies.clone();
    let floor = median(&mut quiet);
    let row_threshold = floor * DROPOUT_ROW_RATIO;
    let half = DROPOUT_WINDOW / 2;
    for y in 0..height {
        let row = &plane[y * width..(y + 1) * width];
        let mut marked = 0usize;
        let mut run_start: Option<usize> = None;
        let mut window = [0f64; DROPOUT_WINDOW];
        for x in 0..width {
            let lo = x.saturating_sub(half);
            let hi = (x + half + 1).min(width);
            for (slot, &value) in window[..hi - lo].iter_mut().zip(&row[lo..hi]) {
                *slot = value as f64;
            }
            let med = median(&mut window[..hi - lo]);
            let flagged = (row[x] as f64 - med).abs() > threshold;
            if flagged {
                marked += 1;
                if run_start.is_none() {
                    run_start = Some(x);
                }
            } else if let Some(first) = run_start.take() {
                let last = x - 1;
                if last + 1 - first <= max_run {
                    found.runs.push(DropoutRun {
                        row: y,
                        first,
                        last,
                    });
                }
            }
        }
        if let Some(first) = run_start {
            let last = width - 1;
            if last + 1 - first <= max_run {
                found.runs.push(DropoutRun {
                    row: y,
                    first,
                    last,
                });
            }
        }
        let fraction = marked as f64 / width as f64;
        if energies[y] > row_threshold && fraction >= DROPOUT_ROW_FRACTION {
            found.rows.push(y);
        }
    }
    found
}

/// Replace one lost whole row from the rows around it.
fn conceal_row(plane: &[u8], width: usize, height: usize, y: usize, out: &mut [u8]) {
    let have_above = y > 0;
    let above = y.saturating_sub(1);
    let have_below = y + 1 < height;
    let below = (y + 1).min(height - 1);
    for x in 0..width {
        let i = y * width + x;
        let value = match (have_above, have_below) {
            (true, true) => {
                let a = plane[above * width + x] as f64;
                let b = plane[below * width + x] as f64;
                (a + b) * 0.5
            }
            (true, false) => plane[above * width + x] as f64,
            (false, true) => plane[below * width + x] as f64,
            (false, false) => plane[i] as f64,
        };
        out[i] = value.round().clamp(0.0, 255.0) as u8;
    }
}

/// Replace one short run. Where a temporal reference is given and the scene is
/// static around the run, the reference sample is used instead, because a
/// dropout is random from picture to picture while the scene underneath it is
/// not.
fn conceal_run(
    plane: &[u8],
    width: usize,
    height: usize,
    reference: Option<&[u8]>,
    motion_limit: f64,
    run: &DropoutRun,
    out: &mut [u8],
) {
    let y = run.row;
    let row = y * width;
    if let Some(reference) = reference {
        // The scene is static where the reference and the current picture
        // agree outside the run. A dropout is random from picture to picture
        // while the scene underneath it is not, so a static reference carries
        // the true content under the run.
        let lo = run.first.saturating_sub(DROPOUT_WINDOW / 2);
        let hi = (run.last + DROPOUT_WINDOW / 2 + 1).min(width);
        let mut drift = 0f64;
        let mut count = 0f64;
        for x in lo..hi {
            if x >= run.first && x <= run.last {
                continue;
            }
            drift += (reference[row + x] as f64 - plane[row + x] as f64).abs();
            count += 1.0;
        }
        if count > 0.0 {
            drift /= count;
            if drift <= motion_limit {
                for x in run.first..=run.last {
                    out[row + x] = reference[row + x];
                }
                return;
            }
        }
    }
    let have_left = run.first > 0;
    let have_right = run.last + 1 < width;
    for x in run.first..=run.last {
        let value = match (have_left, have_right) {
            (true, true) => {
                let a = plane[row + run.first - 1] as f64;
                let b = plane[row + run.last + 1] as f64;
                let span = (run.last + 1 - (run.first - 1)) as f64;
                let t = (x - (run.first - 1)) as f64 / span;
                a + (b - a) * t
            }
            (true, false) => plane[row + run.first - 1] as f64,
            (false, true) => plane[row + run.last + 1] as f64,
            (false, false) => {
                let above = y.checked_sub(1).map(|r| plane[r * width + x] as f64);
                let below = (y + 1 < height).then(|| plane[(y + 1) * width + x] as f64);
                match (above, below) {
                    (Some(a), Some(b)) => (a + b) * 0.5,
                    (Some(a), None) => a,
                    (None, Some(b)) => b,
                    (None, None) => plane[row + x] as f64,
                }
            }
        };
        out[row + x] = value.round().clamp(0.0, 255.0) as u8;
    }
}

/// Conceal the detected dropouts in one plane. A lost whole row is rebuilt
/// from the rows around it; a short run is replaced by the temporal reference
/// where the scene is static there, and by interpolation across the run
/// otherwise.
pub fn conceal_dropouts(
    plane: &[u8],
    width: usize,
    height: usize,
    found: &Dropouts,
    reference: Option<&[u8]>,
    motion_limit: f64,
    out: &mut [u8],
) {
    out.copy_from_slice(plane);
    for &y in &found.rows {
        conceal_row(plane, width, height, y, out);
    }
    for run in &found.runs {
        if found.rows.contains(&run.row) {
            continue;
        }
        conceal_run(plane, width, height, reference, motion_limit, run, out);
    }
}

// ---------------------------------------------------------------- engine

/// How many worker bands a pass may use. Zero asks the machine.
fn worker_bands(requested: usize, rows: usize) -> usize {
    if requested != 0 {
        return requested.clamp(1, 64);
    }
    let cores = thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(2);
    cores.clamp(1, 64).min(rows.max(1))
}

fn rms(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    (values.iter().map(|v| v * v).sum::<f64>() / values.len() as f64).sqrt()
}

/// Correct one capture in place.
///
/// The four stages run in the documented order over every picture. The time
/// base and the chroma delay are measured before their stage repairs the
/// picture and measured again afterwards, so the report carries the real
/// before and after condition of the capture and not a claim.
pub fn correct(frames: &mut [Clip], settings: &Settings) -> R<Report> {
    let Some(first) = frames.first() else {
        return Err("The capture holds no pictures".into());
    };
    let (w, h) = (first.width, first.height);
    if w < 16 || h < 16 {
        return Err("Tape pictures must be at least 16 by 16".into());
    }
    for frame in frames.iter().skip(1) {
        if frame.width != w || frame.height != h {
            return Err("Every picture of a capture shares one geometry".into());
        }
    }
    let bands = worker_bands(settings.workers, h);
    let mut report = Report {
        frames: frames.len(),
        workers: bands,
        ..Default::default()
    };
    let jitter_enabled = settings.jitter_limit >= 1.0 && settings.jitter_strength > 0.0;
    let jitter_limit = settings.jitter_limit.clamp(1.0, 32.0);
    let mut reference: Option<Vec<u8>> = None;
    let mut before = Totals::default();
    let mut after = Totals::default();
    for clip in frames.iter_mut() {
        let (cw, ch) = (clip.chroma_width(), clip.chroma_height());
        let mut pre = Metrics {
            luma_noise: Clip::plane_noise(&clip.luma),
            chroma_noise: (Clip::plane_noise(&clip.cb) + Clip::plane_noise(&clip.cr)) * 0.5,
            ..Default::default()
        };
        let mut post = pre;

        // Stage one: the head-switching band is cropped and rebuilt first, so
        // the time-base measurement sees clean lines.
        let mut band_rows = 0usize;
        let mut band_frames = 0usize;
        if settings.head_switch {
            let (top, bottom) =
                detect_head_switch(&clip.luma, w, h, settings.head_switch_max_lines);
            let mut found: Vec<Band> = Vec::new();
            found.extend(top);
            found.extend(bottom);
            band_frames = if found.is_empty() { 0 } else { 1 };
            band_rows = found.iter().map(|band| band.last + 1 - band.first).sum();
            if settings.head_switch_inpaint {
                for band in &found {
                    let mut plane = vec![0u8; w * h];
                    inpaint_band(&clip.luma, w, h, band, &mut plane);
                    clip.luma = plane;
                    let damaged = chroma_band(band, ch);
                    let mut cb = vec![0u8; cw * ch];
                    inpaint_band(&clip.cb, cw, ch, &damaged, &mut cb);
                    clip.cb = cb;
                    let mut cr = vec![0u8; cw * ch];
                    inpaint_band(&clip.cr, cw, ch, &damaged, &mut cr);
                    clip.cr = cr;
                }
            }
        }

        // Stage two: the dropouts are concealed next, with the previous
        // picture as a temporal reference where one exists.
        let mut runs = 0usize;
        let mut samples = 0usize;
        if settings.dropouts {
            let found = detect_dropouts(
                &clip.luma,
                w,
                h,
                settings.dropout_threshold,
                settings.dropout_max_run,
            );
            runs = found.runs.len();
            samples = found
                .runs
                .iter()
                .map(|run| run.last + 1 - run.first)
                .sum::<usize>()
                + found.rows.len() * w;
            let mut plane = vec![0u8; w * h];
            conceal_dropouts(
                &clip.luma,
                w,
                h,
                &found,
                reference.as_deref(),
                settings.temporal_motion_limit,
                &mut plane,
            );
            clip.luma = plane;
        }
        if settings.temporal_reference {
            reference = Some(clip.luma.clone());
        }

        // Stage three: the time base is measured on the cleaned picture,
        // applied to the luma and the chroma together, and measured again so
        // the report carries the residual rather than a claim.
        if jitter_enabled {
            let measure = measure_jitter(
                &clip.luma,
                w,
                h,
                jitter_limit.round() as usize,
                settings.jitter_confidence,
                bands,
            );
            pre.jitter = rms(&measure.shifts);
            pre.jitter_peak = measure
                .shifts
                .iter()
                .fold(0.0f64, |peak, v| peak.max(v.abs()));
            let mut plane = vec![0u8; w * h];
            apply_corrections(
                &clip.luma,
                w,
                h,
                &measure.shifts,
                jitter_limit,
                settings.jitter_strength,
                bands,
                &mut plane,
            );
            clip.luma = plane;
            let corrections = chroma_corrections(&measure.shifts, ch, h);
            let mut cb = vec![0u8; cw * ch];
            apply_corrections(
                &clip.cb,
                cw,
                ch,
                &corrections,
                jitter_limit,
                settings.jitter_strength,
                bands,
                &mut cb,
            );
            clip.cb = cb;
            let mut cr = vec![0u8; cw * ch];
            apply_corrections(
                &clip.cr,
                cw,
                ch,
                &corrections,
                jitter_limit,
                settings.jitter_strength,
                bands,
                &mut cr,
            );
            clip.cr = cr;
            let residual = measure_jitter(
                &clip.luma,
                w,
                h,
                jitter_limit.round() as usize,
                settings.jitter_confidence,
                bands,
            );
            post.jitter = rms(&residual.shifts);
            post.jitter_peak = residual
                .shifts
                .iter()
                .fold(0.0f64, |peak, v| peak.max(v.abs()));
        }

        // Stage four: the sub-line refinement removes the component of the
        // time-base error that lives inside a line, which the whole-line
        // matched filter of stage three cannot see. It runs on the corrected
        // picture, so its segment measurement starts from the coarse state,
        // and the residual the report carries is measured after it.
        if settings.subline_refine {
            let refine_settings = line_refine::Settings {
                workers: settings.workers,
                jitter_limit,
                jitter_strength: settings.jitter_strength,
                field_order: refine_field_order(clip.field_order),
                ..Default::default()
            };
            let refined = line_refine::refine(
                &clip.luma,
                w,
                h,
                &clip.cb,
                &clip.cr,
                cw,
                ch,
                &refine_settings,
            );
            // The refinement's own measurement of the stage boundary reaches
            // the report: the sub-line error before and after the pass, the
            // chroma misalignment the edge lock found, how much the
            // measurement that drove the correction was trusted, and the
            // field strips the pass processed.
            pre.subline_jitter = refined.metrics.jitter_before;
            pre.subline_peak = refined.metrics.jitter_peak_before;
            pre.chroma_misalignment = refined.metrics.chroma_misalignment_before;
            pre.subline_confidence = refined.metrics.confidence;
            post.subline_jitter = refined.metrics.jitter_after;
            post.subline_peak = refined.metrics.jitter_peak_after;
            post.chroma_misalignment = refined.metrics.chroma_misalignment_after;
            post.refinement_strips = refined.metrics.strips;
            clip.luma = refined.luma;
            clip.cb = refined.cb;
            clip.cr = refined.cr;
            if jitter_enabled {
                let residual = measure_jitter(
                    &clip.luma,
                    w,
                    h,
                    jitter_limit.round() as usize,
                    settings.jitter_confidence,
                    bands,
                );
                post.jitter = rms(&residual.shifts);
                post.jitter_peak = residual
                    .shifts
                    .iter()
                    .fold(0.0f64, |peak, v| peak.max(v.abs()));
            }
        }

        // Stage five: the dot crawl rides on the luma as a subcarrier. The
        // two-line cancellation of the comb removes it once the lines are
        // aligned, which stages three and four have done.
        if settings.dot_crawl {
            let comb_settings = comb::Settings {
                workers: settings.workers,
                ..Default::default()
            };
            // The subcarrier amplitude the picture carries at the stage
            // boundary, measured with the comb's own instrument before the
            // stage touches it.
            pre.dot_crawl = comb::dot_crawl_energy(
                &clip.luma,
                w,
                h,
                comb_settings.subcarrier_period,
                &comb_settings,
            );
            let separated =
                comb::separate_planar(&clip.luma, w, h, &clip.cb, &clip.cr, cw, ch, &comb_settings);
            // The comb's measurement of the stage boundary reaches the
            // report: the subcarrier energy that remains after the
            // separation, the pixels the comb separated, the frames it
            // carried through unchanged, and the crosstalk amplitude it
            // removed, measured from the plane it wrote.
            post.dot_crawl = separated.luma_metrics.after;
            post.combed_pixels =
                separated.luma_metrics.combed_pixels + separated.chroma_metrics.combed_pixels;
            post.comb_backed_off = usize::from(separated.luma_metrics.backed_off);
            post.crosstalk_removed = separated
                .luma_crosstalk
                .iter()
                .map(|value| (*value as i64 - 128).unsigned_abs())
                .sum::<u64>() as f64
                / separated.luma_crosstalk.len().max(1) as f64;
            clip.luma = separated.luma;
            clip.cb = separated.cb;
            clip.cr = separated.cr;
        }

        // Stage six: the chroma delay is measured against the corrected luma
        // and removed last.
        if settings.chroma_align {
            let delay = measure_chroma_delay(
                &clip.luma,
                w,
                h,
                &clip.cb,
                cw,
                ch,
                settings.chroma_delay_limit,
            );
            pre.chroma_delay = delay.delay.abs();
            let mut cb = vec![0u8; cw * ch];
            apply_chroma_delay(&clip.cb, cw, ch, delay.delay, bands, &mut cb);
            clip.cb = cb;
            let mut cr = vec![0u8; cw * ch];
            apply_chroma_delay(&clip.cr, cw, ch, delay.delay, bands, &mut cr);
            clip.cr = cr;
            let residual = measure_chroma_delay(
                &clip.luma,
                w,
                h,
                &clip.cb,
                cw,
                ch,
                settings.chroma_delay_limit,
            );
            post.chroma_delay = residual.delay.abs();
        }

        post.luma_noise = Clip::plane_noise(&clip.luma);
        post.chroma_noise = (Clip::plane_noise(&clip.cb) + Clip::plane_noise(&clip.cr)) * 0.5;
        post.head_switch_frames = band_frames;
        post.head_switch_lines = band_rows;
        post.dropouts = runs;
        post.dropout_samples = samples;
        before.add(&pre);
        after.add(&post);
    }
    report.before = before.finish();
    report.after = after.finish();
    Ok(report)
}

/// The field layout of the capture in the vocabulary of the refinement
/// engine, which keeps its own copy of the enum so the two engines stay
/// independently compilable.
fn refine_field_order(order: crate::vhs_restore::FieldOrder) -> line_refine::FieldOrder {
    match order {
        crate::vhs_restore::FieldOrder::Unknown => line_refine::FieldOrder::Unknown,
        crate::vhs_restore::FieldOrder::Progressive => line_refine::FieldOrder::Progressive,
        crate::vhs_restore::FieldOrder::TopFieldFirst => line_refine::FieldOrder::TopFieldFirst,
        crate::vhs_restore::FieldOrder::BottomFieldFirst => {
            line_refine::FieldOrder::BottomFieldFirst
        }
    }
}
// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vhs_restore::FieldOrder;

    /// Deterministic values in 0..1, so every case is reproducible.
    fn noise(index: u64) -> f64 {
        let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x >> 11) as f64 / (1u64 << 53) as f64
    }

    /// A picture with horizontal structure on every line and no vertical
    /// structure, so the time-base tracker has a sharp match on every line and
    /// the band floor is the texture itself.
    fn textured(width: usize, height: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height);
        for _ in 0..height {
            for x in 0..width {
                let u = x as f64 / width as f64;
                let value = 70.0
                    + 80.0 * u
                    + 35.0 * (12.0 * std::f64::consts::TAU * u).sin()
                    + 20.0 * (5.0 * std::f64::consts::TAU * u + 1.0).sin();
                out.push(value.round().clamp(0.0, 255.0) as u8);
            }
        }
        out
    }

    /// Four flat vertical bars, so the dropout detector reads flat runs and
    /// hard edges with no texture in between.
    fn bars(width: usize, height: usize) -> Vec<u8> {
        let mut out = Vec::with_capacity(width * height);
        for _ in 0..height {
            for x in 0..width {
                let bar = (x * 4) / width;
                out.push(if bar % 2 == 0 { 200 } else { 60 });
            }
        }
        out
    }

    /// Peak signal to noise ratio of one plane against a reference.
    fn psnr(reference: &[u8], measured: &[u8]) -> f64 {
        let mut total = 0f64;
        for (a, b) in reference.iter().zip(measured) {
            let d = *a as f64 - *b as f64;
            total += d * d;
        }
        let mse = total / reference.len().max(1) as f64;
        if mse <= 0.0 {
            f64::INFINITY
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    fn flat_clip(width: usize, height: usize, luma: Vec<u8>) -> Clip {
        Clip {
            width,
            height,
            luma,
            cb: vec![128; (width / 2) * (height / 2)],
            cr: vec![128; (width / 2) * (height / 2)],
            field_order: FieldOrder::Progressive,
        }
    }

    // ------------------------------------------------------------ resampling

    #[test]
    fn resample_reproduces_an_integer_shift_exactly() {
        let row: Vec<u8> = (0..64).map(|x| (x * 3 + 10) as u8).collect();
        let mut out = vec![0u8; 64];
        resample(&row, 64, 0.0, &mut out);
        assert_eq!(out, row, "A zero shift must be the identity");
        resample(&row, 64, 2.0, &mut out);
        for x in 0..62 {
            assert_eq!(out[x], row[x + 2], "Shift {x}");
        }
        assert_eq!(out[62], row[63], "The right end clamps");
        assert_eq!(out[63], row[63], "The right end clamps");
        resample(&row, 64, -3.0, &mut out);
        for x in 3..64 {
            assert_eq!(out[x], row[x - 3], "Shift {x}");
        }
        for x in 0..3 {
            assert_eq!(out[x], row[0], "The left end clamps");
        }
    }

    #[test]
    fn resample_reproduces_a_ramp_at_a_fractional_shift() {
        // The cubic kernel reproduces a linear ramp exactly, so a half sample
        // shift of a ramp is the ramp sampled at a half sample.
        let row: Vec<u8> = (0..64).map(|x| (x * 2) as u8).collect();
        let mut out = vec![0u8; 64];
        resample(&row, 64, 0.5, &mut out);
        for x in 1..62 {
            assert_eq!(out[x], (2 * x + 1) as u8, "Ramp sample {x}");
        }
    }

    // ------------------------------------------------------------ periodicity

    #[test]
    fn dominant_period_finds_a_repeat_and_ignores_a_flat_signal() {
        let signal: Vec<f64> = (0..64)
            .map(|y| if y % 8 < 4 { 1.0 } else { -1.0 })
            .collect();
        let (period, strength) = dominant_period(&signal);
        assert_eq!(period, 8, "The repeat of a period eight wave is eight");
        // The repeat of a square wave reads at most (n - lag) / n, which for
        // this signal is 56/64, so the floor sits below it.
        assert!(strength > 0.8, "The repeat must stand out, got {strength}");

        let flat = vec![5.0; 64];
        let (period, strength) = dominant_period(&flat);
        assert_eq!(period, 0, "A flat signal has no repeat");
        assert!(strength < 0.3, "A flat signal reads weak, got {strength}");
    }

    // ------------------------------------------------------------ time base

    #[test]
    fn measure_jitter_recovers_a_known_step() {
        let (w, h) = (96, 64);
        let base = textured(w, h);
        // Every line from the half way down is displaced two samples to the
        // right, so the correction carries a step of two there.
        let mut luma = base.clone();
        for y in h / 2..h {
            let row = &base[y * w..(y + 1) * w];
            for x in 0..w {
                luma[y * w + x] = row[x.saturating_sub(2)];
            }
        }
        let measure = measure_jitter(&luma, w, h, 8, 0.05, 1);
        let step = measure.shifts[h / 2] - measure.shifts[h / 2 - 1];
        assert!(
            (step - 2.0).abs() < 0.75,
            "The step must be recovered, got {step}"
        );
        let mean: f64 = measure.shifts.iter().sum::<f64>() / h as f64;
        assert!(
            mean.abs() < 1e-9,
            "The profile must be recentred, got {mean}"
        );
    }

    #[test]
    fn measure_jitter_recovers_a_subpixel_step() {
        let (w, h) = (96, 64);
        let base = textured(w, h);
        // Every line from the half way down is displaced one and a half
        // samples to the right with the cubic kernel.
        let mut luma = base.clone();
        let mut row_buf = vec![0u8; w];
        for y in h / 2..h {
            resample(&base[y * w..(y + 1) * w], w, -1.5, &mut row_buf);
            luma[y * w..(y + 1) * w].copy_from_slice(&row_buf);
        }
        let measure = measure_jitter(&luma, w, h, 8, 0.05, 1);
        let step = measure.shifts[h / 2] - measure.shifts[h / 2 - 1];
        assert!(
            (step - 1.5).abs() < 0.5,
            "The subpixel step must be recovered, got {step}"
        );
    }

    #[test]
    fn measure_jitter_contains_an_untrusted_line() {
        let (w, h) = (96, 64);
        let base = textured(w, h);
        let k = h / 2;
        // A single line displaced three samples, and that line is pure noise,
        // so its own match carries no information.
        let mut luma = base.clone();
        for y in k..h {
            let row = &base[y * w..(y + 1) * w];
            for x in 0..w {
                luma[y * w + x] = row[x.saturating_sub(3)];
            }
        }
        for x in 0..w {
            luma[k * w + x] = (noise(k as u64 * 31 + x as u64) * 255.0) as u8;
        }
        let measure = measure_jitter(&luma, w, h, 8, 0.05, 1);
        let peak = measure
            .shifts
            .iter()
            .fold(0.0f64, |peak, v| peak.max(v.abs()));
        assert!(
            peak < 2.0,
            "An untrusted line must not drag the picture, peak {peak}"
        );
    }

    #[test]
    fn measure_jitter_trusts_a_clean_spike() {
        // The control for the case above: the same spike on a clean line must
        // be recovered, so the containment above is the confidence machinery
        // and not a tracker that never moves.
        let (w, h) = (96, 64);
        let base = textured(w, h);
        let k = h / 2;
        let mut luma = base.clone();
        for y in k..h {
            let row = &base[y * w..(y + 1) * w];
            for x in 0..w {
                luma[y * w + x] = row[x.saturating_sub(3)];
            }
        }
        let measure = measure_jitter(&luma, w, h, 8, 0.05, 1);
        let step = measure.shifts[k] - measure.shifts[k - 1];
        assert!(
            (step - 3.0).abs() < 0.75,
            "A trusted spike must be recovered, got {step}"
        );
    }

    #[test]
    fn apply_corrections_removes_the_measured_jitter() {
        let (w, h) = (96, 64);
        let base = textured(w, h);
        let mut luma = base.clone();
        for y in h / 2..h {
            let row = &base[y * w..(y + 1) * w];
            for x in 0..w {
                luma[y * w + x] = row[x.saturating_sub(2)];
            }
        }
        let measure = measure_jitter(&luma, w, h, 8, 0.05, 1);
        let mut fixed = vec![0u8; w * h];
        apply_corrections(&luma, w, h, &measure.shifts, 8.0, 1.0, 1, &mut fixed);
        // A fresh measurement on the corrected picture must find little left.
        let residual = measure_jitter(&fixed, w, h, 8, 0.05, 1);
        let rms = (residual.shifts.iter().map(|v| v * v).sum::<f64>() / h as f64).sqrt();
        assert!(rms < 0.5, "The correction must remove the jitter, {rms}");
        // And every line of the corrected picture must carry the same
        // structure, which is what alignment means.
        let first = &fixed[0..w];
        for y in 1..h {
            assert!(
                psnr(first, &fixed[y * w..(y + 1) * w]) > 30.0,
                "Line {y} must align with line 0"
            );
        }
    }

    #[test]
    fn chroma_corrections_average_their_two_lines() {
        let shifts = vec![1.0, 3.0, -1.0, 5.0];
        let corrections = chroma_corrections(&shifts, 2, 4);
        assert_eq!(corrections, vec![2.0, 2.0]);
        // An odd luma height leaves the last chroma row on the final line
        // alone, so it carries that line's own correction.
        let corrections = chroma_corrections(&[1.0, 3.0, 7.0], 2, 3);
        assert_eq!(corrections, vec![2.0, 7.0]);
    }

    // ------------------------------------------------------------ chroma delay

    /// The luma reduced to the chroma geometry with a 2x2 box average, the way
    /// the engine reduces it.
    fn reduce_luma(luma: &[u8], w: usize, _h: usize, cw: usize, ch: usize) -> Vec<f64> {
        let mut reduced = vec![0f64; cw * ch];
        for y in 0..ch {
            for x in 0..cw {
                let sum = luma[(2 * y) * w + 2 * x] as f64
                    + luma[(2 * y) * w + 2 * x + 1] as f64
                    + luma[(2 * y + 1) * w + 2 * x] as f64
                    + luma[(2 * y + 1) * w + 2 * x + 1] as f64;
                reduced[y * cw + x] = sum / 4.0;
            }
        }
        reduced
    }

    /// A chroma plane carrying the reduced luma displaced `shift` samples to
    /// the right, interpolated so a fractional shift is exact.
    fn displaced_chroma(reduced: &[f64], cw: usize, ch: usize, shift: f64) -> Vec<u8> {
        let mut chroma = vec![0u8; cw * ch];
        for y in 0..ch {
            for x in 0..cw {
                let pos = x as f64 - shift;
                let lo = pos.floor() as i64;
                let t = pos - lo as f64;
                let a = reduced[y * cw + lo.clamp(0, cw as i64 - 1) as usize];
                let b = reduced[y * cw + (lo + 1).clamp(0, cw as i64 - 1) as usize];
                chroma[y * cw + x] = (a + (b - a) * t).round().clamp(0.0, 255.0) as u8;
            }
        }
        chroma
    }

    /// A smooth picture with one dominant low frequency, so the gradient
    /// autocorrelation has a single peak across the delay search and a
    /// fractional shift is recovered without aliasing.
    fn smooth_luma(width: usize, height: usize) -> Vec<u8> {
        (0..height)
            .flat_map(|_y| {
                (0..width).map(move |x| {
                    let u = x as f64 / width as f64;
                    let value = 128.0
                        + 90.0 * (2.0 * std::f64::consts::TAU * u).sin()
                        + 18.0 * (4.0 * std::f64::consts::TAU * u + 0.6).sin();
                    value.round().clamp(0.0, 255.0) as u8
                })
            })
            .collect()
    }

    #[test]
    fn measure_chroma_delay_recovers_an_integer_shift() {
        let (w, h) = (64, 32);
        let (cw, ch) = (w / 2, h / 2);
        let luma = smooth_luma(w, h);
        let reduced = reduce_luma(&luma, w, h, cw, ch);
        let chroma = displaced_chroma(&reduced, cw, ch, 2.0);
        let delay = measure_chroma_delay(&luma, w, h, &chroma, cw, ch, 4);
        assert!(
            (delay.delay - 2.0).abs() < 0.35,
            "The delay must be recovered, got {}",
            delay.delay
        );
        assert!(delay.confidence > 0.5, "The match must stand out");
    }

    #[test]
    fn measure_chroma_delay_recovers_a_subpixel_shift() {
        let (w, h) = (64, 32);
        let (cw, ch) = (w / 2, h / 2);
        let luma = smooth_luma(w, h);
        let reduced = reduce_luma(&luma, w, h, cw, ch);
        let chroma = displaced_chroma(&reduced, cw, ch, 1.5);
        let delay = measure_chroma_delay(&luma, w, h, &chroma, cw, ch, 4);
        assert!(
            (delay.delay - 1.5).abs() < 0.5,
            "The subpixel delay must be recovered, got {}",
            delay.delay
        );
    }

    #[test]
    fn measure_chroma_delay_returns_zero_for_flat_chroma() {
        let (w, h) = (64, 32);
        let luma = textured(w, h);
        let chroma = vec![128u8; (w / 2) * (h / 2)];
        let delay = measure_chroma_delay(&luma, w, h, &chroma, w / 2, h / 2, 4);
        assert_eq!(delay.delay, 0.0, "A flat chroma carries no delay");
        assert_eq!(delay.confidence, 0.0);
    }

    #[test]
    fn aligning_the_chroma_removes_the_measured_delay() {
        let (w, h) = (64, 32);
        let (cw, ch) = (w / 2, h / 2);
        let luma = smooth_luma(w, h);
        let reduced = reduce_luma(&luma, w, h, cw, ch);
        let chroma = displaced_chroma(&reduced, cw, ch, 2.0);
        let delay = measure_chroma_delay(&luma, w, h, &chroma, cw, ch, 4);
        let mut aligned = vec![0u8; cw * ch];
        apply_chroma_delay(&chroma, cw, ch, delay.delay, 1, &mut aligned);
        let residual = measure_chroma_delay(&luma, w, h, &aligned, cw, ch, 4);
        assert!(
            residual.delay.abs() < 0.4,
            "Alignment must remove the delay, got {}",
            residual.delay
        );
    }

    // ------------------------------------------------------------ head switching

    /// Add a heavy noise band of `lines` rows at one edge of a plane.
    fn damage_band(plane: &mut [u8], w: usize, h: usize, from_top: bool, lines: usize, seed: u64) {
        let range: Vec<usize> = if from_top {
            (0..lines).collect()
        } else {
            (h - lines..h).collect()
        };
        for &y in &range {
            for x in 0..w {
                let i = y * w + x;
                let n = (noise(seed + i as u64) - 0.5) * 90.0;
                plane[i] = (plane[i] as f64 + n).round().clamp(0.0, 255.0) as u8;
            }
        }
    }

    #[test]
    fn detect_head_switch_finds_both_bands() {
        let (w, h) = (96, 64);
        let mut luma = textured(w, h);
        damage_band(&mut luma, w, h, true, 5, 11);
        damage_band(&mut luma, w, h, false, 5, 977);
        let (top, bottom) = detect_head_switch(&luma, w, h, 16);
        let top = top.expect("The top band must be found");
        let bottom = bottom.expect("The bottom band must be found");
        assert!(top.first <= 1, "The top band must reach the edge, {top:?}");
        assert!(top.last >= 3 && top.last <= 7, "The top band, {top:?}");
        assert!(
            bottom.last >= h - 2,
            "The bottom band must reach the edge, {bottom:?}"
        );
        assert!(
            bottom.first >= h - 8 && bottom.first <= h - 4,
            "The bottom band, {bottom:?}"
        );
    }

    #[test]
    fn detect_head_switch_finds_one_edge_band() {
        let (w, h) = (96, 64);
        let mut luma = textured(w, h);
        damage_band(&mut luma, w, h, true, 5, 11);
        let (top, bottom) = detect_head_switch(&luma, w, h, 16);
        assert!(top.is_some(), "The damaged edge must be found");
        assert!(bottom.is_none(), "The clean edge must read as clean");
    }

    #[test]
    fn detect_head_switch_ignores_a_clean_picture() {
        let (w, h) = (96, 64);
        let luma = textured(w, h);
        let (top, bottom) = detect_head_switch(&luma, w, h, 16);
        assert!(top.is_none(), "A clean picture has no top band");
        assert!(bottom.is_none(), "A clean picture has no bottom band");
    }

    #[test]
    fn inpaint_band_keeps_the_clean_rows_and_blends_the_band() {
        let (w, h) = (32, 32);
        // A vertical ramp, so the blend has a known value at every point.
        let plane: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (4 * y + 2 * x) as u8))
            .collect();
        let band = Band {
            first: 10,
            last: 14,
        };
        let mut out = vec![0u8; w * h];
        inpaint_band(&plane, w, h, &band, &mut out);
        // The clean rows are kept exactly.
        for y in 0..h {
            if band.first <= y && y <= band.last {
                continue;
            }
            assert_eq!(
                out[y * w..(y + 1) * w],
                plane[y * w..(y + 1) * w],
                "Row {y}"
            );
        }
        // The band rows sit between the two clean rows beside them and rise
        // smoothly across the band.
        for x in 0..w {
            let above = plane[9 * w + x] as i32;
            let below = plane[15 * w + x] as i32;
            let mut previous = above;
            for y in band.first..=band.last {
                let value = out[y * w + x] as i32;
                assert!(value > above && value < below, "Band row {y} at {x}");
                assert!(value >= previous, "The blend must rise, row {y} at {x}");
                previous = value;
            }
        }
    }

    #[test]
    fn inpaint_band_extends_an_edge_band_from_the_clean_side() {
        let (w, h) = (32, 32);
        let plane: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (4 * y + 2 * x) as u8))
            .collect();
        let band = Band { first: 0, last: 4 };
        let mut out = vec![0u8; w * h];
        inpaint_band(&plane, w, h, &band, &mut out);
        // A band at the edge has no clean row above, so every band row takes
        // the first clean row below it.
        for y in 0..=4 {
            assert_eq!(out[y * w..(y + 1) * w], plane[5 * w..6 * w], "Row {y}");
        }
        for y in 5..h {
            assert_eq!(
                out[y * w..(y + 1) * w],
                plane[y * w..(y + 1) * w],
                "Row {y}"
            );
        }
    }

    #[test]
    fn inpaint_band_raises_the_quality_over_the_damaged_band() {
        let (w, h) = (64, 48);
        let plane: Vec<u8> = (0..h)
            .flat_map(|y| (0..w).map(move |x| (4 * y + 2 * x).min(255) as u8))
            .collect();
        let band = Band { first: 0, last: 5 };
        let mut damaged = plane.clone();
        damage_band(&mut damaged, w, h, true, 6, 5);
        let mut repaired = vec![0u8; w * h];
        inpaint_band(&damaged, w, h, &band, &mut repaired);
        assert!(
            psnr(&plane, &repaired) > psnr(&plane, &damaged),
            "The rebuild must beat the damage, {} against {}",
            psnr(&plane, &repaired),
            psnr(&plane, &damaged)
        );
    }

    #[test]
    fn chroma_band_maps_luma_rows_to_chroma_rows() {
        let mapped = chroma_band(&Band { first: 6, last: 11 }, 32);
        assert_eq!(mapped, Band { first: 3, last: 5 });
        let mapped = chroma_band(&Band { first: 0, last: 5 }, 32);
        assert_eq!(mapped, Band { first: 0, last: 2 });
        // The mapping never leaves the chroma plane.
        let mapped = chroma_band(
            &Band {
                first: 62,
                last: 63,
            },
            32,
        );
        assert_eq!(
            mapped,
            Band {
                first: 31,
                last: 31
            }
        );
    }

    // ------------------------------------------------------------ dropouts

    #[test]
    fn detect_dropouts_finds_a_short_run_and_an_impulse() {
        let (w, h) = (64, 32);
        let mut plane = vec![128u8; w * h];
        // A run of three lost samples and a single lost sample, each far from
        // any edge, so the local window of every flagged sample holds nothing
        // but background and the loss itself.
        for x in 20..23 {
            plane[(h / 2) * w + x] = 0;
        }
        plane[(h / 4) * w + 40] = 255;
        let found = detect_dropouts(&plane, w, h, 48.0, 8);
        assert_eq!(found.runs.len(), 2, "Both losses must be found, {found:?}");
        assert!(
            found.runs.contains(&DropoutRun {
                row: h / 2,
                first: 20,
                last: 22
            }),
            "The run must be located, {found:?}"
        );
        assert!(
            found.runs.contains(&DropoutRun {
                row: h / 4,
                first: 40,
                last: 40
            }),
            "The impulse must be located, {found:?}"
        );
        assert!(found.rows.is_empty(), "No row is lost whole, {found:?}");
    }

    #[test]
    fn detect_dropouts_leaves_a_long_run_alone() {
        let (w, h) = (64, 32);
        let mut plane = vec![128u8; w * h];
        let y = h / 2;
        // A twenty sample block of content, far above the run ceiling. Every
        // sample of the block sits in a window the block dominates, so the
        // local median locks onto the block and the detector leaves it alone.
        for x in 20..40 {
            plane[y * w + x] = 0;
        }
        let found = detect_dropouts(&plane, w, h, 48.0, 8);
        assert!(found.runs.is_empty(), "Content is not a dropout, {found:?}");
        assert!(
            found.rows.is_empty(),
            "Content is not a lost row, {found:?}"
        );
    }

    #[test]
    fn detect_dropouts_finds_a_lost_whole_row() {
        let (w, h) = (64, 32);
        let mut plane = bars(w, h);
        let y = h / 2;
        for x in 0..w {
            plane[y * w + x] = (noise(y as u64 * 131 + x as u64) * 255.0) as u8;
        }
        let found = detect_dropouts(&plane, w, h, 48.0, 8);
        assert!(
            found.rows.contains(&y),
            "The lost row must be found, {found:?}"
        );
    }

    #[test]
    fn detect_dropouts_ignores_a_clean_picture() {
        let (w, h) = (64, 32);
        let plane = bars(w, h);
        let found = detect_dropouts(&plane, w, h, 48.0, 8);
        assert!(found.runs.is_empty(), "A clean picture, {found:?}");
        assert!(found.rows.is_empty(), "A clean picture, {found:?}");
    }

    #[test]
    fn conceal_replaces_a_run_with_its_neighbours() {
        let (w, h) = (64, 32);
        let mut plane = bars(w, h);
        let y = h / 2;
        for x in 20..23 {
            plane[y * w + x] = 0;
        }
        let found = detect_dropouts(&plane, w, h, 48.0, 8);
        let mut out = vec![0u8; w * h];
        conceal_dropouts(&plane, w, h, &found, None, 24.0, &mut out);
        // Both samples beside the run carry the bar value, so the interpolation
        // restores it across the run.
        for x in 20..23 {
            assert_eq!(out[y * w + x], 60, "Sample {x}");
        }
        for x in 0..w {
            if (20..23).contains(&x) {
                continue;
            }
            assert_eq!(out[y * w + x], plane[y * w + x], "Sample {x}");
        }
    }

    /// A picture whose true content carries a hard edge at column 16, with a
    /// dropout swallowing the samples around the edge.
    fn edge_with_dropout() -> (Vec<u8>, Vec<u8>, usize, DropoutRun) {
        let (w, h) = (32, 16);
        let true_row: Vec<u8> = (0..w).map(|x| if x < 16 { 0 } else { 200 }).collect();
        let mut clean = Vec::with_capacity(w * h);
        for _ in 0..h {
            clean.extend_from_slice(&true_row);
        }
        let y = h / 2;
        let mut damaged = clean.clone();
        for x in 15..18 {
            damaged[y * w + x] = 255;
        }
        (
            clean,
            damaged,
            y,
            DropoutRun {
                row: y,
                first: 15,
                last: 17,
            },
        )
    }

    #[test]
    fn conceal_uses_a_static_temporal_reference() {
        let w = 32;
        let (clean, damaged, y, run) = edge_with_dropout();
        let found = Dropouts {
            runs: vec![run],
            rows: Vec::new(),
        };
        let mut out = vec![0u8; w * 16];
        // The reference is the clean picture, so the scene is static and the
        // reference carries the true content under the run: the hard edge
        // survives instead of being smeared across it.
        conceal_dropouts(&damaged, w, 16, &found, Some(&clean), 24.0, &mut out);
        assert_eq!(out[y * w + 15], 0, "The temporal reference must win");
        assert_eq!(out[y * w + 16], 200, "The temporal reference must win");
        assert_eq!(out[y * w + 17], 200, "The temporal reference must win");
    }

    #[test]
    fn conceal_falls_back_when_the_scene_moves() {
        let w = 32;
        let (clean, damaged, y, run) = edge_with_dropout();
        let _ = clean;
        // The reference is a picture of a different scene, so the reference
        // and the current picture disagree outside the run and the reference
        // is distrusted. The run falls back to interpolation, which smears the
        // edge on purpose.
        let moved: Vec<u8> = vec![200; w * 16];
        let found = Dropouts {
            runs: vec![run],
            rows: Vec::new(),
        };
        let mut out = vec![0u8; w * 16];
        conceal_dropouts(&damaged, w, 16, &found, Some(&moved), 24.0, &mut out);
        // Interpolation between the sample before the run (0) and the sample
        // after it (200).
        assert_eq!(out[y * w + 15], 50, "The fallback must interpolate");
        assert_eq!(out[y * w + 16], 100, "The fallback must interpolate");
        assert_eq!(out[y * w + 17], 150, "The fallback must interpolate");
    }

    #[test]
    fn conceal_rebuilds_a_lost_whole_row() {
        let (w, h) = (32, 16);
        let true_row: Vec<u8> = (0..w).map(|x| (4 * x) as u8).collect();
        let mut plane = Vec::with_capacity(w * h);
        for _ in 0..h {
            plane.extend_from_slice(&true_row);
        }
        let y = h / 2;
        for x in 0..w {
            plane[y * w + x] = (noise(y as u64 * 131 + x as u64) * 255.0) as u8;
        }
        let found = detect_dropouts(&plane, w, h, 48.0, 8);
        assert!(found.rows.contains(&y));
        let mut out = vec![0u8; w * h];
        conceal_dropouts(&plane, w, h, &found, None, 24.0, &mut out);
        // The lost row is rebuilt from the rows around it, which both carry
        // the same ramp, so the ramp is restored.
        for x in 0..w {
            assert!(
                (out[y * w + x] as i32 - true_row[x] as i32).abs() <= 1,
                "Row sample {x} must be rebuilt, got {}",
                out[y * w + x]
            );
        }
    }

    // ------------------------------------------------------------ engine

    /// A degraded capture: a textured picture with a per line time base error,
    /// head switching bands at both edges, a dropout run, a lost whole row and
    /// a chroma delay.
    fn degraded(width: usize, height: usize) -> Clip {
        let w = width;
        let h = height;
        let base = textured(w, h);
        let mut luma = base.clone();
        // Four runs of a constant sideways offset, the way a tape wanders.
        let truth: Vec<usize> = (0..h)
            .map(|y| match y / (h / 4) {
                0 => 0,
                1 => 3,
                2 => 1,
                _ => 2,
            })
            .collect();
        for (y, row) in luma.chunks_mut(w).enumerate() {
            let shift = truth[y];
            let source = base[y * w..(y + 1) * w].to_vec();
            for x in 0..w {
                row[x] = source[x.saturating_sub(shift)];
            }
        }
        // Reduce the jittered luma to the chroma geometry before the bands and
        // the dropouts damage it, so the chroma carries the same time base as
        // the luma and the only offset between them is the chroma delay.
        let (cw, ch) = ((w + 1) / 2, (h + 1) / 2);
        let reduced = reduce_luma(&luma, w, h, cw, ch);
        // Head switching bands at both edges.
        damage_band(&mut luma, w, h, true, 5, 11);
        damage_band(&mut luma, w, h, false, 5, 977);
        // A dropout run and a lost whole row.
        for x in 10..13 {
            luma[(h / 3) * w + x] = 255;
        }
        let lost = h / 2;
        for x in 0..w {
            luma[lost * w + x] = (noise(lost as u64 * 131 + x as u64) * 255.0) as u8;
        }
        // A chroma delay of two samples on both chroma planes.
        let cb = displaced_chroma(&reduced, cw, ch, 2.0);
        Clip {
            width: w,
            height: h,
            luma,
            cb: cb.clone(),
            cr: cb,
            field_order: FieldOrder::Progressive,
        }
    }

    #[test]
    fn correct_recovers_a_degraded_capture() {
        let (w, h) = (96, 64);
        let base = textured(w, h);
        let mut clip = degraded(w, h);
        let before = psnr(&base, &clip.luma);
        let report = correct(std::slice::from_mut(&mut clip), &Settings::default()).unwrap();
        let after = psnr(&base, &clip.luma);
        assert!(
            after > before,
            "The pass must raise the picture quality, {before} to {after}"
        );
        assert_eq!(report.frames, 1);
        assert!(
            report.after.head_switch_lines > 0,
            "The band must be found and rebuilt"
        );
        assert_eq!(report.after.head_switch_frames, 1);
        assert!(report.after.dropouts > 0, "The dropouts must be found");
        assert!(report.after.dropout_samples > 0);
        assert!(
            report.before.jitter > 0.5,
            "The time base error must be measured, got {}",
            report.before.jitter
        );
        assert!(
            report.after.jitter < report.before.jitter,
            "The correction must reduce the residual, {} to {}",
            report.before.jitter,
            report.after.jitter
        );
        assert!(
            report.before.chroma_delay > 1.0,
            "The chroma delay must be measured, got {}",
            report.before.chroma_delay
        );
        assert!(
            report.after.chroma_delay < report.before.chroma_delay,
            "Alignment must reduce the delay, {} to {}",
            report.before.chroma_delay,
            report.after.chroma_delay
        );
    }

    #[test]
    fn correct_is_deterministic_and_matches_across_worker_counts() {
        let (w, h) = (96, 64);
        let mut one = degraded(w, h);
        let mut two = degraded(w, h);
        let mut many = degraded(w, h);
        correct(
            std::slice::from_mut(&mut one),
            &Settings {
                workers: 1,
                ..Default::default()
            },
        )
        .unwrap();
        correct(
            std::slice::from_mut(&mut two),
            &Settings {
                workers: 1,
                ..Default::default()
            },
        )
        .unwrap();
        correct(
            std::slice::from_mut(&mut many),
            &Settings {
                workers: 4,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(one.luma, two.luma, "Two runs must agree line for line");
        assert_eq!(one.cb, two.cb);
        assert_eq!(one.cr, two.cr);
        assert_eq!(
            one.luma, many.luma,
            "Worker bands must not change the result"
        );
        assert_eq!(one.cb, many.cb);
        assert_eq!(one.cr, many.cr);
    }

    #[test]
    fn correct_rejects_a_capture_it_cannot_work_on() {
        let empty: Vec<Clip> = Vec::new();
        assert!(correct(&mut empty.clone(), &Settings::default()).is_err());
        let small = flat_clip(8, 8, vec![128; 64]);
        assert!(correct(&mut [small], &Settings::default()).is_err());
        let mut mixed = vec![
            flat_clip(64, 48, vec![128; 64 * 48]),
            flat_clip(64, 32, vec![128; 64 * 32]),
        ];
        assert!(correct(&mut mixed, &Settings::default()).is_err());
    }

    #[test]
    fn correct_leaves_the_picture_alone_when_every_stage_is_off() {
        let settings = Settings {
            head_switch: false,
            dropouts: false,
            jitter_limit: 0.0,
            chroma_align: false,
            temporal_reference: false,
            ..Default::default()
        };
        let mut clip = degraded(96, 64);
        let luma = clip.luma.clone();
        let cb = clip.cb.clone();
        let cr = clip.cr.clone();
        let report = correct(std::slice::from_mut(&mut clip), &settings).unwrap();
        assert_eq!(clip.luma, luma, "No stage may touch the picture");
        assert_eq!(clip.cb, cb);
        assert_eq!(clip.cr, cr);
        assert_eq!(report.after.head_switch_lines, 0);
        assert_eq!(report.after.head_switch_frames, 0);
        assert_eq!(report.after.dropouts, 0);
        assert_eq!(report.after.dropout_samples, 0);
        assert_eq!(report.before.jitter, 0.0);
        assert_eq!(report.after.jitter, 0.0);
        assert_eq!(report.before.chroma_delay, 0.0);
        assert_eq!(report.after.chroma_delay, 0.0);
    }

    #[test]
    fn correct_reports_a_band_it_is_told_to_leave() {
        let settings = Settings {
            head_switch_inpaint: false,
            dropouts: false,
            jitter_limit: 0.0,
            chroma_align: false,
            ..Default::default()
        };
        let mut clip = degraded(96, 64);
        let band: Vec<u8> = clip.luma[0..5 * 96].to_vec();
        let report = correct(std::slice::from_mut(&mut clip), &settings).unwrap();
        assert_eq!(clip.luma[0..5 * 96], band, "The band rows must be kept");
        assert_eq!(report.after.head_switch_frames, 1);
        assert!(report.after.head_switch_lines > 0);
    }
}
