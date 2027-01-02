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
                total += (centred[y * width + x] - centred[(y - 1) * width + source])
                    .unsigned_abs() as u64;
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
                        centred_ref, width, limit, steps_head, conf_head, first, last,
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
                Some((best_first, best_last)) => {
                    candidate.1 - candidate.0 > best_last - best_first
                }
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
            Some((best_first, best_last)) => {
                candidate.1 - candidate.0 > best_last - best_first
            }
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
            samples = found.runs.iter().map(|run| run.last + 1 - run.first).sum::<usize>()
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
            let separated = comb::separate_planar(
                &clip.luma,
                w,
                h,
                &clip.cb,
                &clip.cr,
                cw,
                ch,
                &comb_settings,
            );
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

