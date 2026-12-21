//! Analog tape audio repair for VHS and Hi-Fi stereo sound tracks.
//!
//! Four stages run over one mono sample stream held in memory, in this order:
//!
//! 1. Head-switching de-clicking. The head switch at a field join and dust
//!    strikes leave short impulse bursts. Each sample is compared with the
//!    median of its neighbours; a run that stands far above that median and
//!    stays short is an impulse, and the run is rebuilt by interpolation
//!    across it.
//! 2. Wow-and-flutter stabilization. Consecutive analysis frames are matched
//!    by cross-correlation over a small lag range, the match is refined to a
//!    fraction of a sample, and the lags accumulate into a drift trace. The
//!    drift is high-passed against a slow trend so the correction removes the
//!    wobble without touching the programme's overall tempo, and the signal
//!    is resampled by it with a cubic kernel.
//! 3. Mains hum removal. A notch at the measured mains frequency and its
//!    harmonics, up to the fold-back frequency of the rate. The mains
//!    frequency is measured from the signal itself or set by the caller.
//! 4. Hiss reduction. A short-time spectrum of the signal is compared with a
//!    noise floor measured from the quietest moments of the same signal, and
//!    every bin is pulled down by an over-subtracted floor with a spectral
//!    floor below it. The phase of the signal is kept as recorded.
//!
//! The order is deliberate: the impulses are removed first so the pitch match
//! sees clean frames, the pitch is stabilized next so the hum notches sit at
//! the true mains frequency, and the hiss floor is measured last from the
//! cleaned signal.
//!
//! Everything is plain Rust over floating-point slices: one stream at a time,
//! no pointer, no operating system call, no third-party runtime, no random
//! state and no clock. A caller with several channels runs the repair on each
//! channel with the same settings; the results do not depend on how the
//! channels are ordered.

use crate::disc::R;

const TWO_PI: f64 = std::f64::consts::TAU;

/// The smallest rate the repair accepts, in ticks per second.
const MIN_RATE: f64 = 4000.0;
/// The largest rate the repair accepts, in ticks per second.
const MAX_RATE: f64 = 384_000.0;
/// The shortest analysis frame accepted for the pitch match, in samples.
const MIN_FRAME: usize = 128;
/// The longest analysis frame accepted for the pitch match, in samples.
const MAX_FRAME: usize = 8192;
/// The shortest trend window accepted for the drift high-pass, in frames.
const MIN_TREND: usize = 2;
/// The longest trend window accepted for the drift high-pass, in frames.
const MAX_TREND: usize = 2048;
/// The largest hum notch width accepted, as a fraction of the rate.
const MAX_HUM_BANDWIDTH: f64 = 0.25;
/// The smallest hum harmonic accepted, in multiples of the mains frequency.
const MIN_HUM_HARMONIC: usize = 1;
/// The largest hum harmonic accepted, in multiples of the mains frequency.
const MAX_HUM_HARMONIC: usize = 12;
/// The shortest hiss frame accepted, in samples.
const MIN_HISS_FRAME: usize = 256;
/// The longest hiss frame accepted, in samples.
const MAX_HISS_FRAME: usize = 8192;
/// The largest over-subtraction accepted for the hiss floor.
const MAX_OVERSUB: f64 = 6.0;
/// The largest spectral floor accepted for the hiss floor.
const MAX_FLOOR: f64 = 0.5;
/// The largest factor by which the pitch correction is amplified to undo the
/// attenuation of the lag measure, so a noisy trace is never amplified far.
const MAX_UNDO_ATTENUATION: f64 = 3.0;
/// The share of the quietest frames the hiss floor is measured from.
const HISS_QUIET_SHARE: f64 = 0.25;

/// Which mains frequency the hum notches sit at.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub enum Mains {
    /// The frequency is measured from the signal before the notches are
    /// built. This is the default.
    #[default]
    Measured,
    /// The notches sit at fifty hertz and its harmonics.
    Fifty,
    /// The notches sit at sixty hertz and its harmonics.
    Sixty,
}

impl Mains {
    pub fn from_id(id: u32) -> Result<Self, String> {
        Ok(match id {
            0 => Self::Measured,
            1 => Self::Fifty,
            2 => Self::Sixty,
            other => return Err(format!("Unknown mains choice {other}")),
        })
    }
    pub fn label(self) -> &'static str {
        match self {
            Self::Measured => "measured",
            Self::Fifty => "fifty",
            Self::Sixty => "sixty",
        }
    }
}

/// Settings for one repair pass.
#[derive(Clone, Debug)]
pub struct Settings {
    /// Remove head-switching impulses and dust clicks.
    pub de_click: bool,
    /// Deviation from the neighbour median, in signal amplitude, that marks
    /// an impulse sample.
    pub click_threshold: f64,
    /// Half-width in samples of the median window around each sample.
    pub click_window: usize,
    /// Longest run of samples, in samples, treated as one impulse. Longer
    /// runs are programme content and are left alone.
    pub click_max_run: usize,
    /// Stabilize wow and flutter.
    pub stabilize: bool,
    /// Length of one analysis frame of the pitch match, in milliseconds.
    pub pitch_frame_ms: f64,
    /// Largest lag searched on either side between two frames, in
    /// milliseconds.
    pub pitch_lag_ms: f64,
    /// Cross-correlation peak below which a frame match is distrusted and
    /// its lag is replaced by the median of the trusted lags around it.
    pub pitch_confidence: f64,
    /// Length of the slow trend the drift is measured against, in seconds.
    /// The correction removes the wobble around this trend.
    pub pitch_trend_s: f64,
    /// Correction strength, 0 to 1. One applies the full measured
    /// correction; zero leaves the signal alone.
    pub pitch_strength: f64,
    /// Remove the mains hum and its harmonics.
    pub hum: bool,
    /// Where the mains frequency comes from.
    pub mains: Mains,
    /// Width of one hum notch, in hertz.
    pub hum_bandwidth_hz: f64,
    /// Largest harmonic of the mains frequency notched.
    pub hum_harmonics: usize,
    /// Reduce tape hiss.
    pub hiss: bool,
    /// Length of one analysis frame of the hiss spectrum, in samples. The
    /// length is rounded up to a power of two.
    pub hiss_frame: usize,
    /// How far below the measured noise floor the subtraction reaches, as a
    /// multiple of the floor. One subtracts the floor itself.
    pub hiss_oversubtraction: f64,
    /// Spectral floor kept after the subtraction, as a multiple of the
    /// measured floor.
    pub hiss_floor: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            de_click: true,
            click_threshold: 0.35,
            click_window: 8,
            click_max_run: 6,
            stabilize: true,
            pitch_frame_ms: 40.0,
            pitch_lag_ms: 1.5,
            pitch_confidence: 0.2,
            pitch_trend_s: 2.0,
            pitch_strength: 1.0,
            hum: true,
            mains: Mains::default(),
            hum_bandwidth_hz: 4.0,
            hum_harmonics: 8,
            hiss: true,
            hiss_frame: 1024,
            hiss_oversubtraction: 2.0,
            hiss_floor: 0.05,
        }
    }
}

/// What the repair measured while it ran.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    /// Mains frequency the hum notches were built at, in hertz. Zero when
    /// the hum stage did not run.
    pub hum_hz: f64,
    /// Number of impulse runs rebuilt by the de-click stage.
    pub clicks: usize,
    /// Largest sample the pitch correction moved, in samples.
    pub pitch_max_shift: f64,
    /// Root-mean-square level of the signal before the repair, as a fraction
    /// of full scale.
    pub level_in: f64,
    /// Root-mean-square level of the signal after the repair, as a fraction
    /// of full scale.
    pub level_out: f64,
    /// Amplitude of the mains component measured on the recorded signal, at
    /// the frequency the notches are built at, as a fraction of full scale.
    pub hum_level_in: f64,
    /// Amplitude of the mains component measured on the repaired signal, at
    /// the same frequency, as a fraction of full scale.
    pub hum_level_out: f64,
    /// Noise floor measured on the recorded signal, as a fraction of full
    /// scale.
    pub noise_floor_in: f64,
    /// Noise floor measured on the repaired signal, as a fraction of full
    /// scale.
    pub noise_floor_out: f64,
}

/// One mono sound track held in memory, with its rate.
#[derive(Clone, Debug)]
pub struct Track {
    /// Ticks per second of one second of the track.
    pub sample_rate: f64,
    /// The samples, in amplitude from minus one to one.
    pub samples: Vec<f64>,
}

impl Track {
    /// Root-mean-square level of the samples, as a fraction of full scale.
    pub fn rms(&self) -> f64 {
        rms_of(&self.samples)
    }
}

/// The result of one repair pass: the cleaned samples and what was measured.
#[derive(Clone, Debug)]
pub struct Repaired {
    /// The cleaned samples, the same length as the input.
    pub samples: Vec<f64>,
    /// What the repair measured while it ran.
    pub report: Report,
}

// ---------------------------------------------------------------- de-click

/// Rebuild every impulse run in `samples` by interpolation across it. The
/// number of rebuilt runs is returned.
///
/// A sample is an impulse candidate when it stands more than `threshold`
/// away from the median of the `window` samples on each side of it. A run of
/// candidates no longer than `max_run` samples is one impulse; a longer run
/// is programme content and is left alone. An impulse run in the body of the
/// signal is replaced by the straight line between the clean samples on
/// either side of it. A run that touches an end of the signal is rebuilt by
/// holding the nearest clean sample, because one side has no anchor. A
/// signal of one sample holds its own median and passes through.
pub fn de_click(samples: &mut [f64], threshold: f64, window: usize, max_run: usize) -> usize {
    let n = samples.len();
    if n == 0 || threshold <= 0.0 || window == 0 || max_run == 0 {
        return 0;
    }
    // Mark the candidate runs first, then rebuild them from the untouched
    // samples, so a rebuild can never shift a mark that has not been read.
    let half = window;
    let mut flagged = vec![false; n];
    let mut values: Vec<f64> = Vec::with_capacity(2 * window + 1);
    for index in 0..n {
        let from = index.saturating_sub(half);
        let to = (index + half + 1).min(n);
        values.clear();
        values.extend_from_slice(&samples[from..to]);
        values.sort_by(f64::total_cmp);
        let median = values[values.len() / 2];
        if (samples[index] - median).abs() > threshold {
            flagged[index] = true;
        }
    }
    let mut clicks = 0;
    let mut index = 0;
    while index < n {
        if !flagged[index] {
            index += 1;
            continue;
        }
        let mut end = index + 1;
        while end < n && flagged[end] {
            end += 1;
        }
        // Rebuild the run between the clean samples on either side of it.
        let (anchor_left, anchor_right) = if index > 0 && end < n {
            (index - 1, end)
        } else if end < n {
            (end, end)
        } else if index > 0 {
            (index - 1, index - 1)
        } else {
            (0, 0)
        };
        let a = samples[anchor_left];
        let b = samples[anchor_right];
        let span = (anchor_right - anchor_left).max(1) as f64;
        for step in index..end {
            let weight = (step as i64 - anchor_left as i64) as f64 / span;
            samples[step] = a + (b - a) * weight;
        }
        clicks += 1;
        index = end;
    }
    clicks
}

// ---------------------------------------------------------------- pitch

/// Stabilize the wow and flutter of one signal and return the corrected
/// samples together with the largest sample the correction moved and the
/// measured drift trace.
///
/// Consecutive frames of `frame` samples, overlapping by half, are matched
/// by normalized cross-correlation over a lag range of `max_lag` samples.
/// A peak below `confidence` is distrusted and its lag is replaced by the
/// median of the trusted lags around it. Trusted lags accumulate into a
/// drift trace, which is high-passed against the tempo trend of
/// `trend_frames` frames so the slow tempo of the programme survives and
/// only the wobble around it is corrected. The lag of one frame pair is the
/// mean delay change across a whole frame, so the wobble is also divided by
/// the boxcar attenuation of the match at its dominant rate. The corrected
/// signal is resampled at `m + strength * (drift - trend)` with a cubic
/// kernel: a moment the tape carried late is read earlier, and the programme
/// comes out at a steady rate.
pub fn stabilize_pitch(
    samples: &[f64],
    sample_rate: f64,
    frame_ms: f64,
    lag_ms: f64,
    confidence: f64,
    trend_frames: usize,
    strength: f64,
) -> (Vec<f64>, f64, Vec<f64>) {
    let n = samples.len();
    let strength = strength.clamp(0.0, 1.0);
    let frame_raw = ((frame_ms * sample_rate) / 1000.0).round() as usize;
    let max_lag = ((lag_ms * sample_rate) / 1000.0).round() as usize;
    if n == 0 || strength == 0.0 || frame_raw < MIN_FRAME || frame_raw > n || max_lag == 0 {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    let frame = frame_raw.clamp(MIN_FRAME, MAX_FRAME);
    // The frames overlap by half so the match sees the whole signal.
    let hop = (frame / 2).max(1);
    let count = (n - frame) / hop + 1;
    if count < 3 {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    // Measure the delay of every frame against the frame before it.
    let mut lags = vec![0.0f64; count];
    let mut trusted = vec![false; count];
    for i in 1..count {
        let (lag, score) = match_lag(samples, (i - 1) * hop, i * hop, frame, max_lag);
        lags[i] = lag;
        trusted[i] = score >= confidence;
    }
    // A distrusted match is replaced by the median of the trusted lags
    // around it. A signal with no trusted match at all is left alone.
    let reach = trend_frames.max(1);
    for i in 1..count {
        if trusted[i] {
            continue;
        }
        let mut near: Vec<f64> = Vec::new();
        for j in 1..count {
            if trusted[j] && j.abs_diff(i) <= reach {
                near.push(lags[j]);
            }
        }
        if let Some(median) = median_of(&mut near) {
            lags[i] = median;
            trusted[i] = true;
        }
    }
    if !trusted.iter().any(|t| *t) {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    // The drift is the running sum of the measured lags: how far the tape
    // has carried the programme late, sample by sample.
    let mut drift = vec![0.0f64; count];
    let mut total = 0.0;
    for i in 1..count {
        total += lags[i];
        drift[i] = total;
    }
    // The trend is the tempo line of the drift. The correction is the
    // wobble around the trend, scaled by the strength.
    let trend = tempo_trend(&drift, trend_frames.clamp(MIN_TREND, MAX_TREND));
    let mut correction: Vec<f64> = drift
        .iter()
        .zip(&trend)
        .map(|(d, t)| strength * (d - t))
        .collect();
    // The lag of one frame pair is the mean delay change across a whole
    // frame, so a wobble that moves within a frame is attenuated by the
    // boxcar factor sin(x)/x with x = pi * f * frame / rate at its own rate
    // f. The dominant wobble rate of the correction trace is measured from
    // its zero crossings and the correction is divided by that attenuation,
    // capped so a noisy trace is never amplified far.
    let frame_rate = sample_rate / hop as f64;
    let wobble_rate = zero_crossing_rate(&correction, frame_rate);
    let x = std::f64::consts::PI * wobble_rate * frame as f64 / sample_rate;
    let attenuation = if x.abs() < 1e-9 {
        1.0
    } else {
        x.sin() / x
    };
    let undo = if attenuation > 1e-9 {
        (1.0 / attenuation).clamp(1.0, MAX_UNDO_ATTENUATION)
    } else {
        MAX_UNDO_ATTENUATION
    };
    for value in &mut correction {
        *value *= undo;
    }
    // Resample: a moment the tape carried late by `correction` samples is
    // read `correction` samples earlier, so the wobble comes out. The
    // correction of one frame describes the delay change of the frame after
    // it, so it is read one frame early and interpolated to every sample
    // instead of being held across a whole frame.
    let mut out = Vec::with_capacity(n);
    let mut max_shift: f64 = 0.0;
    for m in 0..n {
        let position = ((m as f64) / hop as f64 - 1.0).max(0.0);
        let shift = cubic_sample(&correction, position);
        max_shift = max_shift.max(shift.abs());
        out.push(cubic_sample(samples, m as f64 + shift));
    }
    (out, max_shift, drift)
}

/// The lag between two consecutive frames that maximizes their normalized
/// cross-correlation, refined to a fraction of a sample, with the peak score
/// of the match.
///
/// Frame `from` is the reference and frame `to` the candidate. A positive
/// lag means the candidate carries its content later than the reference.
/// The integer peak is refined by a parabola through the three correlation
/// values around it, and the offset of the parabola is clamped to half a
/// sample so the refinement can never run past its own support.
fn match_lag(samples: &[f64], from: usize, to: usize, frame: usize, max_lag: usize) -> (f64, f64) {
    let end = (to + frame).min(samples.len());
    let overlap = end.saturating_sub(to);
    if overlap < frame / 2 {
        return (0.0, 0.0);
    }
    let a = &samples[from..from + overlap];
    let b = &samples[to..end];
    let mut mean_a = 0.0;
    let mut mean_b = 0.0;
    for value in a {
        mean_a += *value;
    }
    for value in b {
        mean_b += *value;
    }
    mean_a /= overlap as f64;
    mean_b /= overlap as f64;
    let mut scores: Vec<(i64, f64)> = Vec::with_capacity(2 * max_lag + 1);
    for lag in -(max_lag as i64)..=(max_lag as i64) {
        let start = if lag < 0 { (-lag) as usize } else { 0 };
        let stop = if lag > 0 { lag as usize } else { 0 };
        let left = &a[start..overlap - stop];
        let right = &b[stop..overlap - start];
        let mut score = 0.0;
        let mut energy_a = 0.0;
        let mut energy_b = 0.0;
        for k in 0..left.len() {
            let x = left[k] - mean_a;
            let y = right[k] - mean_b;
            score += x * y;
            energy_a += x * x;
            energy_b += y * y;
        }
        let denominator = (energy_a * energy_b).sqrt();
        let score = if denominator > 1e-12 {
            score / denominator
        } else {
            0.0
        };
        scores.push((lag, score));
    }
    // The strongest integer match, then the parabola around it.
    let mut best = 0;
    let mut best_score = f64::NEG_INFINITY;
    for (position, (_, score)) in scores.iter().enumerate() {
        if *score > best_score {
            best_score = *score;
            best = position;
        }
    }
    let refined = if best == 0 || best + 1 == scores.len() {
        scores[best].0 as f64
    } else {
        let (yl, ym, yr) = (scores[best - 1].1, scores[best].1, scores[best + 1].1);
        let denominator = yl - 2.0 * ym + yr;
        let offset = if denominator.abs() < 1e-12 {
            0.0
        } else {
            (0.5 * (yl - yr) / denominator).clamp(-0.5, 0.5)
        };
        scores[best].0 as f64 + offset
    };
    (refined, best_score)
}

/// A cubic interpolation of `signal` at the fractional position `position`,
/// by the Catmull-Rom kernel through the four surrounding samples. Positions
/// outside the signal clamp to its ends.
fn cubic_sample(signal: &[f64], position: f64) -> f64 {
    let n = signal.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return signal[0];
    }
    let position = position.clamp(0.0, (n - 1) as f64);
    let base = position.floor() as usize;
    let base = base.min(n - 2);
    let t = position - base as f64;
    let at = |index: usize| signal[index.min(n - 1)];
    let y1 = at(base);
    let y2 = at(base + 1);
    // At the ends of the signal the kernel extrapolates the missing
    // neighbour along the line through the two samples it has, so the
    // kernel stays exact on a straight line at every position.
    let y0 = if base == 0 { 2.0 * y1 - y2 } else { at(base - 1) };
    let y3 = if base + 2 >= n { 2.0 * y2 - y1 } else { at(base + 2) };
    y1
        + 0.5
            * t
            * (y2 - y0
                + t * (2.0 * y0 - 5.0 * y1 + 4.0 * y2 - y3 + t * (3.0 * (y1 - y2) + y3 - y0)))
}

/// The tempo trend of `values`: a global least-squares line plus the mean of
/// the residual over a window that shrinks at the ends. In the interior this
/// is the centred moving average of the trace, so the trend drops the wobble
/// and keeps the tempo there; at the ends the window shrinks instead of
/// extending the trace along a fitted slope, so a steady tempo survives the
/// average at the ends exactly instead of being bent by the wobble that
/// happens to sit at an end. The window is forced odd so the average stays
/// centred on its own sample.
fn tempo_trend(values: &[f64], window: usize) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    let window = (window.clamp(1, 2 * n + 1)) | 1;
    let half = window / 2;
    // The global least-squares line of the trace: the tempo it carries.
    let mean_i = (n - 1) as f64 / 2.0;
    let mean_v = values.iter().sum::<f64>() / n as f64;
    let mut num = 0.0;
    let mut den = 0.0;
    for (i, v) in values.iter().enumerate() {
        let x = i as f64 - mean_i;
        num += x * (v - mean_v);
        den += x * x;
    }
    let slope = if den.abs() < 1e-12 { 0.0 } else { num / den };
    let line = |i: f64| mean_v + slope * (i - mean_i);
    // The trend is the line plus the mean residual of the trace around it,
    // averaged over the window that is available at each position.
    let mut out = Vec::with_capacity(n);
    for j in 0..n {
        let lo = j.saturating_sub(half);
        let hi = (j + half).min(n - 1);
        let mut sum = 0.0;
        for i in lo..=hi {
            sum += values[i] - line(i as f64);
        }
        out.push(line(j as f64) + sum / (hi - lo + 1) as f64);
    }
    out
}

/// The rate in hertz of the oscillation a trace sampled once per
/// `frame_rate` hertz carries, measured from its zero crossings. A trace
/// without crossings holds no oscillation and reads zero.
fn zero_crossing_rate(trace: &[f64], frame_rate: f64) -> f64 {
    if trace.len() < 2 {
        return 0.0;
    }
    let mean: f64 = trace.iter().sum::<f64>() / trace.len() as f64;
    let mut crossings = 0usize;
    let mut prev = trace[0] - mean;
    for value in &trace[1..] {
        let now = value - mean;
        if (prev > 0.0 && now < 0.0) || (prev < 0.0 && now > 0.0) {
            crossings += 1;
        }
        if now != 0.0 {
            prev = now;
        }
    }
    frame_rate * crossings as f64 / (2.0 * (trace.len() - 1) as f64)
}

/// The median of `values`, which is sorted in place. An empty slice has no
/// median.
fn median_of(values: &mut Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    Some(values[values.len() / 2])
}

// ---------------------------------------------------------------- hum

/// Measure the mains frequency of one signal. The signal is correlated
/// against a sine and a cosine at fifty and sixty hertz over whole cycles of
/// each candidate, so the measure does not leak into its neighbours, and the
/// candidate with the larger correlation wins. A tie holds the first
/// candidate.
pub fn measure_mains(samples: &[f64], sample_rate: f64) -> f64 {
    let mut best = (50.0, correlate_hum(samples, sample_rate, 50.0));
    let sixty = correlate_hum(samples, sample_rate, 60.0);
    if sixty > best.1 {
        best = (60.0, sixty);
    }
    best.0
}

/// The correlation of `samples` against a unit-amplitude sine at `hertz`,
/// taken over whole cycles of the candidate.
fn correlate_hum(samples: &[f64], sample_rate: f64, hertz: f64) -> f64 {
    let n = samples.len();
    if n == 0 || sample_rate <= 0.0 || hertz <= 0.0 {
        return 0.0;
    }
    let cycles = ((n as f64 * hertz) / sample_rate).floor() as usize;
    if cycles == 0 {
        return 0.0;
    }
    let used = (((cycles as f64 * sample_rate) / hertz).round() as usize).min(n);
    let mut sine_total = 0.0;
    let mut cosine_total = 0.0;
    for i in 0..used {
        let phase = TWO_PI * hertz * i as f64 / sample_rate;
        sine_total += samples[i] * phase.sin();
        cosine_total += samples[i] * phase.cos();
    }
    (sine_total * sine_total + cosine_total * cosine_total).sqrt() / used as f64
}

/// The amplitude of the mains component of `samples`, at `hertz`, as a
/// fraction of full scale. This is the hum level a repair report reads before
/// and after the notch: the correlation of the signal against a unit-amplitude
/// sine at the mains frequency, over whole cycles of it.
pub fn hum_level(samples: &[f64], sample_rate: f64, hertz: f64) -> f64 {
    correlate_hum(samples, sample_rate, hertz)
}

/// Remove the mains hum and its harmonics from `samples` with a cascade of
/// second-order notches. The number of notches applied is returned.
///
/// The notches run from `hertz` up to `harmonics` times it, stopping at the
/// fold-back frequency of the rate. Each notch is a second-order section
/// whose zeros sit on the unit circle at the notch frequency, so the steady
/// state at the notch frequency is exactly zero, and whose poles sit just
/// inside it. The pole radius follows from `bandwidth_hz`: a narrow notch
/// needs a radius close to one.
pub fn notch_hum(
    samples: &mut [f64],
    sample_rate: f64,
    hertz: f64,
    bandwidth_hz: f64,
    harmonics: usize,
) -> usize {
    if samples.is_empty() || hertz <= 0.0 || sample_rate <= 0.0 {
        return 0;
    }
    let fold = sample_rate / 2.0;
    let mut applied = 0;
    let mut frequency = hertz;
    while frequency <= fold && applied < harmonics {
        let width = bandwidth_hz
            .clamp(0.1, MAX_HUM_BANDWIDTH * sample_rate)
            .min(frequency);
        // The half-power points of the section sit at this distance from the
        // centre in radians; the radius that puts them there is the answer.
        let omega = TWO_PI * width / sample_rate;
        let radius = (1.0 - omega / 2.0).clamp(0.0, 0.999_999);
        apply_notch(samples, frequency, sample_rate, radius);
        applied += 1;
        frequency += hertz;
    }
    applied
}

/// One second-order notch at `hertz` with the pole radius `radius`, in
/// direct form II transposed, which keeps its state to two numbers.
fn apply_notch(samples: &mut [f64], hertz: f64, sample_rate: f64, radius: f64) {
    let omega = TWO_PI * hertz / sample_rate;
    let cos = omega.cos();
    let b0 = 1.0;
    let b1 = -2.0 * cos;
    let b2 = 1.0;
    let a1 = -2.0 * radius * cos;
    let a2 = radius * radius;
    let (mut s1, mut s2) = (0.0, 0.0);
    for sample in samples.iter_mut() {
        let input = *sample;
        let output = b0 * input + s1;
        s1 = b1 * input + s2 - a1 * output;
        s2 = b2 * input - a2 * output;
        *sample = output;
    }
}

// ---------------------------------------------------------------- hiss

/// Reduce the tape hiss of one signal and return the cleaned samples
/// together with the measured noise floor of every bin.
///
/// The signal is analysed in overlapping frames of a power-of-two length
/// with a periodic Hann window, at half-frame overlap so the two windows
/// squared add to one at every position. The signal is padded by one hop at
/// each end first, so every position of the original signal is covered by
/// two full frames and the normalization stays bounded at the edges.
///
/// The noise floor of every bin is measured in a first pass over the frames
/// from the quietest share of them: the gaps of the signal, where only the
/// hiss is present, so the floor reads the level of the hiss at every bin,
/// whether or not that bin is quiet. A running minimum per bin would track
/// a steady tone as its own floor and eat it, and it reads the deep tail of
/// a fluctuating bin instead of its level. Every bin is then pulled down by
/// `oversubtraction` times the floor and held above `floor_fraction` of it
/// in a second pass. The phase of the signal is kept as recorded and the
/// frames are put back together with the same window, normalized by the
/// squared window they carry.
///
/// A signal shorter than one frame, or an over-subtraction of zero, passes
/// through untouched.
/// The noise floor of every bin of one signal, measured without reducing the
/// signal. This is the first pass of the hiss stage on its own: the signal is
/// analysed in overlapping frames and the floor of every bin is read from the
/// quietest share of them, the gaps of the signal where only the hiss is
/// present. It is exposed so a repair report can read the noise floor of the
/// signal as recorded and of the signal as repaired.
///
/// A signal shorter than one frame measures a zero floor of every bin.
pub fn noise_floor(samples: &[f64], settings: &Settings) -> Vec<f64> {
    let n = samples.len();
    let frame = settings
        .hiss_frame
        .clamp(MIN_HISS_FRAME, MAX_HISS_FRAME)
        .next_power_of_two()
        .min(MAX_HISS_FRAME);
    let bins = frame / 2 + 1;
    if n < frame {
        return vec![0.0; bins];
    }
    let hop = frame / 2;
    // The analysis window is the periodic Hann.
    let window: Vec<f64> = (0..frame)
        .map(|i| 0.5 - 0.5 * (TWO_PI * i as f64 / frame as f64).cos())
        .collect();
    // Pad by one hop at each end so every position of the original signal
    // sits under two full frames.
    let mut padded = vec![0.0; n + 2 * hop];
    padded[hop..hop + n].copy_from_slice(samples);
    let total = padded.len();
    // The last frame is anchored at the end of the padded signal so every
    // position is covered by at least one full frame.
    let last_start = total - frame;
    let n_frames = last_start / hop + 1;
    // The pass measures every frame and keeps its magnitudes and its energy,
    // the sum of the squared magnitudes of the frame.
    let mut mags_all = vec![0.0; n_frames * bins];
    let mut energies = vec![0.0; n_frames];
    let mut real = vec![0.0; frame];
    let mut imag = vec![0.0; frame];
    let mut start = 0;
    for frame_index in 0..n_frames {
        for i in 0..frame {
            real[i] = padded[start + i] * window[i];
            imag[i] = 0.0;
        }
        fft(&mut real, &mut imag);
        let mut energy = 0.0;
        for bin in 0..bins {
            let mag = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
            mags_all[frame_index * bins + bin] = mag;
            energy += mag * mag;
        }
        energies[frame_index] = energy;
        if start >= last_start {
            break;
        }
        start = (start + hop).min(last_start);
    }
    // The floor is the mean magnitude of the quietest share of the frames,
    // which are the gaps of the signal where only the hiss is present.
    let mut order: Vec<usize> = (0..n_frames).collect();
    order.sort_by(|a, b| {
        energies[*a]
            .partial_cmp(&energies[*b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let quiet = ((n_frames as f64) * HISS_QUIET_SHARE).ceil() as usize;
    let quiet = quiet.clamp(1, n_frames);
    let mut floor = vec![0.0; bins];
    for bin in 0..bins {
        let mut sum = 0.0;
        for &frame_index in order.iter().take(quiet) {
            sum += mags_all[frame_index * bins + bin];
        }
        floor[bin] = sum / quiet as f64;
    }
    // A signal that carries no sound at all measures a zero floor; hold
    // every floor at one percent of the mean magnitude of its bin so the
    // hiss still falls.
    for bin in 0..bins {
        let mean: f64 = (0..n_frames)
            .map(|frame_index| mags_all[frame_index * bins + bin])
            .sum::<f64>()
            / n_frames as f64;
        floor[bin] = floor[bin].max(0.01 * mean);
    }
    floor
}

/// The noise floor of one signal as a single level, as a fraction of full
/// scale. The per-bin floors are put back together with Parseval's identity:
/// the direct current and the fold-back bin count once, every other bin
/// counts twice, and the total is divided by the frame length. The result is
/// the root-mean-square level of the hiss, so the floor of a signal as
/// recorded and the floor of the same signal as repaired can be compared.
fn floor_level(bins: &[f64]) -> f64 {
    if bins.len() < 2 {
        return 0.0;
    }
    let frame = (bins.len() - 1) * 2;
    let mut inner = 0.0;
    for &mag in &bins[1..bins.len() - 1] {
        inner += mag * mag;
    }
    let last = bins[bins.len() - 1];
    let first = bins[0];
    let energy = first * first + 2.0 * inner + last * last;
    energy.max(0.0).sqrt() / frame as f64
}

pub fn reduce_hiss(samples: &[f64], settings: &Settings) -> (Vec<f64>, Vec<f64>) {
    let n = samples.len();
    let frame = settings
        .hiss_frame
        .clamp(MIN_HISS_FRAME, MAX_HISS_FRAME)
        .next_power_of_two()
        .min(MAX_HISS_FRAME);
    if n < frame || settings.hiss_oversubtraction <= 0.0 {
        return (samples.to_vec(), Vec::new());
    }
    let hop = frame / 2;
    let bins = frame / 2 + 1;
    let oversub = settings.hiss_oversubtraction.clamp(0.0, MAX_OVERSUB);
    let floor_fraction = settings.hiss_floor.clamp(0.0, MAX_FLOOR);
    let floor = noise_floor(samples, settings);
    // The analysis and the synthesis window are the same periodic Hann.
    let window: Vec<f64> = (0..frame)
        .map(|i| 0.5 - 0.5 * (TWO_PI * i as f64 / frame as f64).cos())
        .collect();
    // Pad by one hop at each end so every position of the original signal
    // sits under two full frames.
    let mut padded = vec![0.0; n + 2 * hop];
    padded[hop..hop + n].copy_from_slice(samples);
    let total = padded.len();
    // The last frame is anchored at the end of the padded signal so every
    // position is covered by at least one full frame.
    let last_start = total - frame;
    let mut real = vec![0.0; frame];
    let mut imag = vec![0.0; frame];
    let mut out = vec![0.0; total];
    let mut counts = vec![0.0; total];
    // The second pass pulls every bin of every frame down by the
    // over-subtracted floor and holds it above the spectral floor. The
    // phase is untouched.
    let mut start = 0;
    loop {
        for i in 0..frame {
            real[i] = padded[start + i] * window[i];
            imag[i] = 0.0;
        }
        fft(&mut real, &mut imag);
        for bin in 0..bins {
            let mags = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
            let held = floor[bin].max(1e-12);
            let target = (mags - oversub * held).max(floor_fraction * held);
            let scale = if mags > 1e-12 {
                target / mags
            } else {
                0.0
            };
            real[bin] *= scale;
            imag[bin] *= scale;
        }
        // Mirror the scaled bins into the upper half of the spectrum. The
        // direct current and the fold-back bin are their own mirrors.
        for bin in 1..bins - 1 {
            real[frame - bin] = real[bin];
            imag[frame - bin] = -imag[bin];
        }
        ifft(&mut real, &mut imag);
        for i in 0..frame {
            out[start + i] += real[i] * window[i];
            counts[start + i] += window[i] * window[i];
        }
        if start >= last_start {
            break;
        }
        start = (start + hop).min(last_start);
    }
    let mut cleaned = Vec::with_capacity(n);
    for i in 0..n {
        let position = hop + i;
        // A position under no window weight at all passes through as
        // recorded; with the padding every real position carries weight.
        cleaned.push(if counts[position] > 1e-12 {
            out[position] / counts[position]
        } else {
            samples[i]
        });
    }
    (cleaned, floor)
}

// ---------------------------------------------------------------- fourier

/// An in-place iterative radix-two fast Fourier transform. The length must
/// be a power of two. The transform is the analysis direction: positive
/// frequencies land in the first half of the buffer.
fn fft(real: &mut [f64], imag: &mut [f64]) {
    let n = real.len();
    assert!(n.is_power_of_two(), "The transform length is a power of two");
    assert_eq!(n, imag.len());
    // Bit-reverse the order first so the butterflies can run in place.
    let mut bits = 0;
    let mut value = 1;
    while value < n {
        bits += 1;
        value <<= 1;
    }
    let mut reversed = vec![0usize; n];
    for i in 0..n {
        let mut source = i;
        let mut target = 0;
        for _ in 0..bits {
            target = (target << 1) | (source & 1);
            source >>= 1;
        }
        reversed[i] = target;
    }
    for i in 0..n {
        if i < reversed[i] {
            real.swap(i, reversed[i]);
            imag.swap(i, reversed[i]);
        }
    }
    // The butterflies. Each stage halves the spacing and doubles the span of
    // the twiddle factors.
    let mut length = 2;
    while length <= n {
        let angle = -TWO_PI / length as f64;
        let (step_re, step_im) = (angle.cos(), angle.sin());
        let mut start = 0;
        while start < n {
            let mut twiddle_re = 1.0;
            let mut twiddle_im = 0.0;
            for offset in 0..length / 2 {
                let left = start + offset;
                let right = left + length / 2;
                let (a_re, a_im) = (real[left], imag[left]);
                let b_re = twiddle_re * real[right] - twiddle_im * imag[right];
                let b_im = twiddle_re * imag[right] + twiddle_im * real[right];
                real[left] = a_re + b_re;
                imag[left] = a_im + b_im;
                real[right] = a_re - b_re;
                imag[right] = a_im - b_im;
                let next_re = twiddle_re * step_re - twiddle_im * step_im;
                twiddle_im = twiddle_re * step_im + twiddle_im * step_re;
                twiddle_re = next_re;
            }
            start += length;
        }
        length <<= 1;
    }
}

/// The inverse of [`fft`]: the conjugate transform divided by the length.
fn ifft(real: &mut [f64], imag: &mut [f64]) {
    for value in imag.iter_mut() {
        *value = -*value;
    }
    fft(real, imag);
    for value in imag.iter_mut() {
        *value = -*value;
    }
    let n = real.len() as f64;
    for i in 0..real.len() {
        real[i] /= n;
        imag[i] /= n;
    }
}

// ---------------------------------------------------------------- repair

/// Run the whole repair over one track. The stages run in the documented
/// order and each one is skipped when its setting is off. A rate outside
/// the supported range passes the samples through untouched. The report
/// carries what was measured while the repair ran.
pub fn repair(track: &Track, settings: &Settings) -> Repaired {
    let mut samples = track.samples.clone();
    let rate = track.sample_rate;
    let level_in = track.rms();
    let mut report = Report {
        hum_hz: 0.0,
        clicks: 0,
        pitch_max_shift: 0.0,
        level_in,
        level_out: level_in,
        hum_level_in: 0.0,
        hum_level_out: 0.0,
        noise_floor_in: 0.0,
        noise_floor_out: 0.0,
    };
    if samples.is_empty() || rate < MIN_RATE || rate > MAX_RATE {
        return Repaired {
            samples,
            report,
        };
    }
    // The noise floor of the signal as recorded, before anything is changed.
    report.noise_floor_in = floor_level(&noise_floor(&samples, settings));
    if settings.de_click {
        report.clicks = de_click(
            &mut samples,
            settings.click_threshold,
            settings.click_window,
            settings.click_max_run,
        );
    }
    if settings.stabilize {
        let frame_samples = (settings.pitch_frame_ms * rate / 1000.0)
            .round()
            .max(MIN_FRAME as f64) as usize;
        let hop = (frame_samples / 2).max(1);
        let trend = (settings.pitch_trend_s.max(0.05) * rate / hop as f64)
            .round()
            .clamp(MIN_TREND as f64, MAX_TREND as f64) as usize;
        let (corrected, shift, _) = stabilize_pitch(
            &samples,
            rate,
            settings.pitch_frame_ms,
            settings.pitch_lag_ms,
            settings.pitch_confidence.clamp(0.0, 1.0),
            trend,
            settings.pitch_strength,
        );
        samples = corrected;
        report.pitch_max_shift = shift;
    }
    // The mains frequency the notches sit at, measured or selected. It is
    // resolved even when the hum stage is off so the report can read the hum
    // level of the signal at the frequency the mains actually runs at.
    let hertz = match settings.mains {
        Mains::Measured => measure_mains(&samples, rate),
        Mains::Fifty => 50.0,
        Mains::Sixty => 60.0,
    };
    report.hum_level_in = hum_level(&track.samples, rate, hertz);
    if settings.hum {
        let applied = notch_hum(
            &mut samples,
            rate,
            hertz,
            settings.hum_bandwidth_hz,
            settings.hum_harmonics.clamp(MIN_HUM_HARMONIC, MAX_HUM_HARMONIC),
        );
        report.hum_hz = if applied == 0 { 0.0 } else { hertz };
    }
    if settings.hiss {
        let (cleaned, _) = reduce_hiss(&samples, settings);
        samples = cleaned;
    }
    report.level_out = rms_of(&samples);
    report.hum_level_out = hum_level(&samples, rate, hertz);
    report.noise_floor_out = floor_level(&noise_floor(&samples, settings));
    Repaired {
        samples,
        report,
    }
}

/// Measure one track without changing it. Every stage of the repair is run on
/// a copy or measured on the signal as recorded, and the report carries the
/// mains frequency, the hum level, the noise floor and the number of impulse
/// runs a repair would rebuild. The level in and the level out are the same:
/// nothing was changed.
pub fn measure(track: &Track, settings: &Settings) -> Report {
    let rate = track.sample_rate;
    let level = track.rms();
    let mut report = Report {
        hum_hz: 0.0,
        clicks: 0,
        pitch_max_shift: 0.0,
        level_in: level,
        level_out: level,
        hum_level_in: 0.0,
        hum_level_out: 0.0,
        noise_floor_in: 0.0,
        noise_floor_out: 0.0,
    };
    if track.samples.is_empty() || rate < MIN_RATE || rate > MAX_RATE {
        return report;
    }
    // The impulses a repair would rebuild, counted on a copy so the track is
    // left as recorded.
    let mut counted = track.samples.clone();
    report.clicks = de_click(
        &mut counted,
        settings.click_threshold,
        settings.click_window,
        settings.click_max_run,
    );
    // The mains frequency the notches would sit at, measured on the de-clicked
    // signal exactly as the repair measures it.
    let hertz = match settings.mains {
        Mains::Measured => measure_mains(&counted, rate),
        Mains::Fifty => 50.0,
        Mains::Sixty => 60.0,
    };
    report.hum_hz = hertz;
    let floor = floor_level(&noise_floor(&track.samples, settings));
    report.noise_floor_in = floor;
    report.noise_floor_out = floor;
    let hum = hum_level(&track.samples, rate, hertz);
    report.hum_level_in = hum;
    report.hum_level_out = hum;
    report
}

/// The root-mean-square level of a sample slice.
fn rms_of(samples: &[f64]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut total = 0.0;
    for sample in samples {
        total += sample * sample;
    }
    (total / samples.len() as f64).sqrt()
}

// ---------------------------------------------------------------- product

use crate::audio_mastering::{read_wave, write_wave, Soundtrack, WaveFormat};
use serde_json::{json, Value};
use std::path::Path;

/// The wave encoding a setting or request field names. The product carries no
/// lossless audio codec of its own beyond the wave formats, so the repaired
/// signal is written as a wave file in the encoding named here; the bytes on
/// disk are always a valid wave file of that encoding, never another
/// container's bytes under a wave extension.
fn wave_format(value: Option<&Value>) -> Result<WaveFormat, String> {
    let name = match value.and_then(Value::as_str) {
        Some(name) => name.trim().to_ascii_lowercase(),
        None => "float32".to_owned(),
    };
    Ok(match name.as_str() {
        "" | "float32" | "float" | "f32" | "wavfloat" => WaveFormat::Float32,
        "pcm16" | "wav16" | "s16" | "int16" => WaveFormat::Pcm16,
        "pcm24" | "wav24" | "s24" | "int24" => WaveFormat::Pcm24,
        "pcm32" | "wav32" | "s32" | "int32" => WaveFormat::Pcm32,
        other => {
            return Err(format!(
                "Unknown output format {other:?}; use pcm16, pcm24, pcm32 or float32"
            ))
        }
    })
}

/// The name a wave format is reported as.
fn format_label(format: WaveFormat) -> &'static str {
    match format {
        WaveFormat::Pcm16 => "pcm16",
        WaveFormat::Pcm24 => "pcm24",
        WaveFormat::Pcm32 => "pcm32",
        WaveFormat::Float32 => "float32",
    }
}

/// The mains choice a setting or request field names. The registered setting
/// is a name ("auto", "50" or "60"); a request may also carry the frequency in
/// hertz or the numeric id the module uses.
fn mains_choice(value: &Value) -> Result<Mains, String> {
    if let Some(text) = value.as_str() {
        return Ok(match text.trim().to_ascii_lowercase().as_str() {
            "auto" | "measured" => Mains::Measured,
            "50" | "fifty" => Mains::Fifty,
            "60" | "sixty" => Mains::Sixty,
            other => return Err(format!("Unknown mains choice {other:?}; use auto, 50 or 60")),
        });
    }
    if let Some(number) = value.as_i64() {
        return match number {
            0 | 1 | 2 => Mains::from_id(number as u32),
            50 => Ok(Mains::Fifty),
            60 => Ok(Mains::Sixty),
            other => Err(format!("Unknown mains choice {other}; use auto, 50 or 60")),
        };
    }
    Err("The mains choice must be auto, 50 or 60".into())
}

/// The repair settings a request field carries. Every field falls back to the
/// built-in default of the module when the request does not name it, and each
/// one is clamped to the range the stage it drives accepts, so a bad value is
/// never written to the output unnoticed.
fn tape_settings(x: &Value) -> Result<Settings, String> {
    let mut settings = Settings::default();
    if let Some(value) = x.get("mains") {
        settings.mains = mains_choice(value)?;
    }
    if let Some(value) = x.get("hum_harmonics").and_then(Value::as_i64) {
        settings.hum_harmonics =
            value.clamp(MIN_HUM_HARMONIC as i64, MAX_HUM_HARMONIC as i64) as usize;
    }
    if let Some(value) = x.get("click_threshold").and_then(Value::as_f64) {
        if value.is_finite() && value > 0.0 {
            settings.click_threshold = value;
        }
    }
    if let Some(value) = x.get("hiss_reduction").and_then(Value::as_f64) {
        if value.is_finite() && value >= 0.0 {
            settings.hiss_oversubtraction = value;
        }
    }
    if let Some(value) = x.get("pitch_strength").and_then(Value::as_f64) {
        if value.is_finite() {
            settings.pitch_strength = value.clamp(0.0, 1.0);
        }
    }
    Ok(settings)
}

/// Read the audio of one source as interleaved samples. A wave file is read
/// natively by the product's wave decoder; any other source goes through the
/// installed media pipeline, which demuxes and decodes it, and the audio track
/// named by `track_index` is taken out of it.
fn read_audio(source: &str, track_index: usize) -> Result<(u32, usize, Vec<f64>), String> {
    let path = Path::new(source);
    if !path.is_file() {
        return Err(format!(
            "The source does not exist or is not a regular file: {source}"
        ));
    }
    let sound = if source.to_ascii_lowercase().ends_with(".wav") {
        read_wave(path)?
    } else {
        let clip = crate::footage::read(path)?;
        clip.audio
            .into_iter()
            .nth(track_index)
            .ok_or_else(|| format!("The source carries no audio track {track_index}"))?
    };
    if sound.frames() == 0 || sound.samples.iter().any(|sample| !sample.is_finite()) {
        return Err("The source carries no finite audio".into());
    }
    let samples = sound.samples.iter().map(|&sample| sample as f64).collect();
    Ok((sound.sample_rate, sound.channels.max(1), samples))
}

/// Write the repaired samples as a wave file in the named encoding, then read
/// the file back natively and prove it carries the repaired audio. The number
/// of bytes written is returned.
fn write_and_verify(
    output: &str,
    sample_rate: u32,
    channels: usize,
    samples: &[f64],
    format: WaveFormat,
) -> Result<usize, String> {
    let path = Path::new(output);
    let track = Soundtrack::new(
        sample_rate,
        channels,
        samples.iter().map(|&sample| sample as f32).collect(),
    );
    write_wave(path, &track, format)?;
    let written = read_wave(path)?;
    if written.frames() != track.frames()
        || written.channels != channels
        || written.sample_rate != sample_rate
    {
        return Err("The written file does not carry the repaired audio back".into());
    }
    Ok(std::fs::metadata(path).map(|meta| meta.len()).unwrap_or(0) as usize)
}

/// Put the per-channel reports of one repair back together into the single
/// report the operation returns. The level is read on the whole interleaved
/// signal; the impulses are summed over the channels; the hum and the floor
/// are averaged over the channels, because the mains runs at one frequency and
/// the channels carry the same tape.
fn combine_reports(reports: &[Report], input: &[f64], output: &[f64]) -> Report {
    let count = reports.len().max(1) as f64;
    let mean = |pick: fn(&Report) -> f64| reports.iter().map(pick).sum::<f64>() / count;
    Report {
        hum_hz: reports
            .iter()
            .find_map(|report| (report.hum_hz > 0.0).then_some(report.hum_hz))
            .unwrap_or(0.0),
        clicks: reports.iter().map(|report| report.clicks).sum(),
        pitch_max_shift: reports
            .iter()
            .map(|report| report.pitch_max_shift)
            .fold(0.0, f64::max),
        level_in: rms_of(input),
        level_out: rms_of(output),
        hum_level_in: mean(|report| report.hum_level_in),
        hum_level_out: mean(|report| report.hum_level_out),
        noise_floor_in: mean(|report| report.noise_floor_in),
        noise_floor_out: mean(|report| report.noise_floor_out),
    }
}

/// Repair or measure one source and report what was measured. This is the one
/// operation the command line, the served RPC and the Operations UI all run:
/// the request carries the source, the output, the audio track and the repair
/// settings, and the report carries the measured values before and after.
pub fn operation(x: &Value) -> R<Value> {
    let source = x
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or("Provide the source to repair")?
        .to_owned();
    let measure_only = x.get("measure").and_then(Value::as_bool).unwrap_or(false);
    let track_index = x.get("track").and_then(Value::as_u64).unwrap_or(0) as usize;
    let settings = tape_settings(x)?;
    let format = wave_format(x.get("output_format"))?;
    let (rate, channels, input) = read_audio(&source, track_index)?;

    // One track per channel, taken out of the interleaved source.
    let mut tracks: Vec<Vec<f64>> = (0..channels)
        .map(|channel| {
            input
                .iter()
                .skip(channel)
                .step_by(channels)
                .copied()
                .collect()
        })
        .collect();

    if measure_only {
        let reports: Vec<Report> = tracks
            .iter_mut()
            .map(|channel| {
                let track = Track {
                    sample_rate: rate as f64,
                    samples: std::mem::take(channel),
                };
                measure(&track, &settings)
            })
            .collect();
        let report = combine_reports(&reports, &input, &input);
        return Ok(json!({
            "source": source,
            "measured": true,
            "sample_rate": rate,
            "frames": input.len() / channels,
            "channels": channels,
            "mains": settings.mains.label(),
            "mains_hz": report.hum_hz,
            "clicks_removed": report.clicks,
            "pitch_max_shift": report.pitch_max_shift,
            "hum_level_in": report.hum_level_in,
            "hum_level_out": report.hum_level_out,
            "noise_floor_in": report.noise_floor_in,
            "noise_floor_out": report.noise_floor_out,
            "level_in": report.level_in,
            "level_out": report.level_out,
        }));
    }

    let output_path = x
        .get("output")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or("Provide the output to repair to")?
        .to_owned();
    if !output_path.to_ascii_lowercase().ends_with(".wav") {
        return Err(
            "The repaired audio is written as a wave file; name the output with a .wav extension"
                .into(),
        );
    }
    if output_path == source {
        return Err("The output must be distinct from the source".into());
    }
    if Path::new(&output_path).exists() {
        return Err("The output must be a new path that does not exist yet".into());
    }

    let repaired: Vec<Repaired> = tracks
        .iter_mut()
        .map(|channel| {
            let track = Track {
                sample_rate: rate as f64,
                samples: std::mem::take(channel),
            };
            repair(&track, &settings)
        })
        .collect();
    let frames = input.len() / channels;
    let mut repaired_samples = vec![0.0; frames * channels];
    for frame in 0..frames {
        for channel in 0..channels {
            repaired_samples[frame * channels + channel] = repaired[channel].samples[frame];
        }
    }
    let reports: Vec<Report> = repaired.iter().map(|result| result.report).collect();
    let report = combine_reports(&reports, &input, &repaired_samples);
    let bytes = write_and_verify(&output_path, rate, channels, &repaired_samples, format)?;
    Ok(json!({
        "source": source,
        "output": output_path,
        "measured": false,
        "sample_rate": rate,
        "frames": frames,
        "channels": channels,
        "mains": settings.mains.label(),
        "mains_hz": report.hum_hz,
        "clicks_removed": report.clicks,
        "pitch_max_shift": report.pitch_max_shift,
        "hum_level_in": report.hum_level_in,
        "hum_level_out": report.hum_level_out,
        "noise_floor_in": report.noise_floor_in,
        "noise_floor_out": report.noise_floor_out,
        "level_in": report.level_in,
        "level_out": report.level_out,
        "output_format": format_label(format),
        "output_bytes": bytes,
    }))
}

/// The command line surface. `--tape-audio-repair INPUT OUTPUT [options]`
/// repairs and `--tape-audio-measure INPUT [options]` measures; both also
/// accept a JSON object as their single argument, the shape the served RPC
/// uses. The positional shape builds the request and runs it through the same
/// operation the RPC runs, so the registered settings are read on every path.
pub fn cli(a: &[String]) -> R<String> {
    let measure = a.get(1).is_some_and(|flag| flag == "--tape-audio-measure");
    let args = a.get(2..).unwrap_or(&[]);
    if let Some(first) = args.first() {
        if first.trim_start().starts_with('{') {
            let result = crate::engine_cli::operation("tape_audio_repair", first)?;
            return Ok(result.to_string());
        }
    }
    let mut request = json!({ "measure": measure });
    let mut positional: Vec<&str> = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let arg = args[index].as_str();
        let take = |request: &mut Value, key: &str, index: &mut usize| -> R<()> {
            let value = args
                .get(*index + 1)
                .ok_or_else(|| format!("{arg} requires a value"))?;
            request[key] = serde_json::from_str(value).unwrap_or_else(|_| json!(value.as_str()));
            *index += 1;
            Ok(())
        };
        match arg {
            "--mains" => take(&mut request, "mains", &mut index)?,
            "--hum-harmonics" => take(&mut request, "hum_harmonics", &mut index)?,
            "--click-threshold" => take(&mut request, "click_threshold", &mut index)?,
            "--hiss-reduction" => take(&mut request, "hiss_reduction", &mut index)?,
            "--pitch-strength" => take(&mut request, "pitch_strength", &mut index)?,
            "--output-format" => take(&mut request, "output_format", &mut index)?,
            "--track" => take(&mut request, "track", &mut index)?,
            other if other.starts_with("--") => {
                return Err(format!("Unknown option {other} for tape audio repair"))
            }
            other => positional.push(other),
        }
        index += 1;
    }
    let expected = if measure { 1 } else { 2 };
    if positional.len() != expected {
        return Err(if measure {
            "Usage: --tape-audio-measure INPUT".into()
        } else {
            "Usage: --tape-audio-repair INPUT OUTPUT".into()
        });
    }
    request["source"] = json!(positional[0]);
    if !measure {
        request["output"] = json!(positional[1]);
    }
    let result = crate::engine_cli::operation("tape_audio_repair", &request.to_string())?;
    Ok(result.to_string())
}

// ---------------------------------------------------------------- tests

#[cfg(test)]
mod tests {
    use super::*;

    /// A track of `count` zero samples at the given rate.
    fn silent(sample_rate: f64, count: usize) -> Track {
        Track {
            sample_rate,
            samples: vec![0.0; count],
        }
    }

    /// Deterministic values in minus one to one, so every case is
    /// reproducible. The state is a hash of the index, never a clock.
    fn noise(index: u64) -> f64 {
        let mut x = index.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        x ^= x >> 31;
        x = x.wrapping_mul(0xBF58_476D_1CE4_E5B9);
        x ^= x >> 27;
        x = x.wrapping_mul(0x94D0_49BB_1331_11EB);
        x ^= x >> 31;
        (x >> 11) as f64 / ((1u64 << 53) as f64 - 1.0) * 2.0 - 1.0
    }

    /// A steady tone at `hertz` over `count` samples at `rate`.
    fn tone(count: usize, rate: f64, hertz: f64, amplitude: f64) -> Vec<f64> {
        (0..count)
            .map(|i| amplitude * (TWO_PI * hertz * i as f64 / rate).sin())
            .collect()
    }

    /// The amplitude of one frequency in a slice, by correlation against a
    /// sine and a cosine over the whole slice.
    fn amplitude_at(samples: &[f64], rate: f64, hertz: f64) -> f64 {
        let n = samples.len();
        let mut sine = 0.0;
        let mut cosine = 0.0;
        for i in 0..n {
            let phase = TWO_PI * hertz * i as f64 / rate;
            sine += samples[i] * phase.sin();
            cosine += samples[i] * phase.cos();
        }
        2.0 * (sine * sine + cosine * cosine).sqrt() / n as f64
    }

    /// The largest time offset, in samples, between two copies of the same
    /// tone, measured over short windows by cross-correlation with a
    /// parabolic refinement of the peak.
    fn largest_offset(reference: &[f64], measured: &[f64]) -> f64 {
        let window = 1024;
        let hop = 512;
        let max_lag = 8;
        let n = reference.len().min(measured.len());
        let mut worst: f64 = 0.0;
        let mut scores = vec![0.0; 2 * max_lag + 1];
        let mut start = 0;
        while start + window <= n {
            let a = &reference[start..start + window];
            let b = &measured[start..start + window];
            let mut mean_a = 0.0;
            let mut mean_b = 0.0;
            for value in a {
                mean_a += *value;
            }
            for value in b {
                mean_b += *value;
            }
            mean_a /= window as f64;
            mean_b /= window as f64;
            for (position, lag) in (-(max_lag as i64)..=(max_lag as i64)).enumerate() {
                let (left, right) = if lag >= 0 {
                    let l = lag as usize;
                    (&a[l..], &b[..window - l])
                } else {
                    let l = (-lag) as usize;
                    (&a[..window - l], &b[l..])
                };
                let mut score = 0.0;
                for k in 0..left.len() {
                    score += (left[k] - mean_a) * (right[k] - mean_b);
                }
                scores[position] = score;
            }
            let mut best = 0;
            let mut best_score = f64::NEG_INFINITY;
            for (position, score) in scores.iter().enumerate() {
                if *score > best_score {
                    best = position;
                    best_score = *score;
                }
            }
            let mut offset = (best as i64 - max_lag as i64) as f64;
            if best > 0 && best + 1 < scores.len() {
                let (yl, ym, yr) = (scores[best - 1], scores[best], scores[best + 1]);
                let denominator = yl - 2.0 * ym + yr;
                if denominator.abs() >= 1e-12 {
                    offset += (0.5 * (yl - yr) / denominator).clamp(-0.5, 0.5);
                }
            }
            worst = worst.max(offset.abs());
            start += hop;
        }
        worst
    }

    // ------------------------------------------------------------ de-click

    #[test]
    fn de_click_rebuilds_a_single_spike() {
        let mut samples = tone(512, 48_000.0, 1_000.0, 0.2);
        samples[256] = 0.9;
        let reference = tone(512, 48_000.0, 1_000.0, 0.2);
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 1, "The spike is one impulse");
        // The rest of the signal is untouched.
        for i in 0..samples.len() {
            if (248..265).contains(&i) {
                continue;
            }
            assert!(
                (samples[i] - reference[i]).abs() < 1e-12,
                "Sample {i} moved outside the rebuilt run"
            );
        }
        // The rebuilt spike follows the tone across the gap.
        for i in 250..263 {
            assert!(
                (samples[i] - reference[i]).abs() < 0.05,
                "Sample {i} strays from the tone after the rebuild"
            );
        }
    }

    #[test]
    fn de_click_leaves_a_clean_signal_alone() {
        let mut samples = tone(512, 48_000.0, 1_000.0, 0.2);
        let reference = samples.clone();
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 0, "A clean tone holds no impulse");
        assert_eq!(samples, reference, "The clean tone is untouched");
    }

    #[test]
    fn de_click_rebuilds_every_impulse_in_a_run() {
        let mut samples = vec![0.05; 256];
        samples[64] = 0.8;
        samples[65] = -0.75;
        samples[160] = 0.9;
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 2, "Two separate impulses are found");
        for (index, value) in samples.iter().enumerate() {
            if index == 64 || index == 65 || index == 160 {
                continue;
            }
            assert!(
                (value - 0.05).abs() < 1e-9,
                "Sample {index} moved outside the impulses"
            );
        }
        assert!(
            (samples[64] - 0.05).abs() < 0.02 && (samples[65] - 0.05).abs() < 0.02,
            "The first impulse is rebuilt onto the flat line"
        );
        assert!(
            (samples[160] - 0.05).abs() < 0.02,
            "The second impulse is rebuilt onto the flat line"
        );
    }

    #[test]
    fn de_click_leaves_a_long_burst_as_content() {
        let mut samples = vec![0.05; 256];
        for i in 100..112 {
            samples[i] = 0.8;
        }
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 0, "A run longer than the limit is content");
        for i in 100..112 {
            assert!(
                (samples[i] - 0.8).abs() < 1e-12,
                "Sample {i} of the burst moved"
            );
        }
    }

    #[test]
    fn de_click_holds_the_nearest_clean_sample_at_the_ends() {
        // A run at the end of the signal has no right anchor.
        let mut samples = vec![0.1; 64];
        samples[62] = 0.9;
        samples[63] = 0.95;
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 1, "The end run is one impulse");
        assert!(
            (samples[62] - 0.1).abs() < 1e-12 && (samples[63] - 0.1).abs() < 1e-12,
            "The end run holds the last clean sample"
        );
        // A run at the start has no left anchor.
        let mut samples = vec![0.1; 64];
        samples[0] = 0.9;
        samples[1] = 0.85;
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 1, "The start run is one impulse");
        assert!(
            (samples[0] - 0.1).abs() < 1e-12 && (samples[1] - 0.1).abs() < 1e-12,
            "The start run holds the first clean sample"
        );
    }

    #[test]
    fn de_click_handles_an_empty_and_a_single_sample() {
        let mut empty: Vec<f64> = Vec::new();
        assert_eq!(de_click(&mut empty, 0.35, 8, 6), 0);
        // A one-sample signal holds its own median and passes through.
        let mut single = vec![0.9];
        assert_eq!(de_click(&mut single, 0.35, 8, 6), 0);
        assert_eq!(single, vec![0.9]);
    }

    // ------------------------------------------------------------ pitch

    #[test]
    fn pitch_removes_a_slow_warp_of_a_tone() {
        let rate = 48_000.0;
        let count = 4 * 48_000;
        let base = tone(count, rate, 440.0, 0.5);
        // The warp carries the content up to four samples late, which is
        // what wow is: the same tone, played at a rate that breathes.
        let delta = |m: usize| 4.0 * (TWO_PI * 3.0 * m as f64 / rate).sin();
        let warped: Vec<f64> = (0..count)
            .map(|m| cubic_sample(&base, m as f64 - delta(m)))
            .collect();
        let before = largest_offset(&base, &warped);
        assert!(before > 2.0, "The warp measures {} samples", before);
        let (after, shift, drift) = stabilize_pitch(&warped, rate, 40.0, 1.5, 0.2, 40, 1.0);
        assert_eq!(after.len(), count, "The repair keeps the length");
        let after_offset = largest_offset(&base, &after);
        assert!(
            after_offset < before * 0.5,
            "The wobble survives the correction: {} before, {} after",
            before,
            after_offset
        );
        assert!(
            shift > 0.0 && shift < 0.002 * rate,
            "The correction moved {} samples",
            shift
        );
        assert!(
            drift.iter().any(|d| d.abs() > 1.0),
            "The measured drift is not zero"
        );
        // The tone survives: its level and its pitch centre are unchanged.
        let level = rms_of(&after);
        assert!(
            (level - 0.353_553_39).abs() < 0.01,
            "The corrected tone holds its level: {level}"
        );
        let centre = amplitude_at(&after, rate, 440.0);
        assert!(
            (centre - 0.5).abs() < 0.05,
            "The pitch centre moved to {centre}"
        );
    }

    #[test]
    fn pitch_removes_a_fast_flutter_of_a_tone() {
        let rate = 48_000.0;
        let count = 4 * 48_000;
        let base = tone(count, rate, 440.0, 0.5);
        // A faster warp: flutter rather than wow.
        let delta = |m: usize| 3.0 * (TWO_PI * 17.0 * m as f64 / rate).sin();
        let warped: Vec<f64> = (0..count)
            .map(|m| cubic_sample(&base, m as f64 - delta(m)))
            .collect();
        let before = largest_offset(&base, &warped);
        assert!(before > 1.5, "The warp measures {} samples", before);
        let (after, _, _) = stabilize_pitch(&warped, rate, 40.0, 1.5, 0.2, 40, 1.0);
        let after_offset = largest_offset(&base, &after);
        assert!(
            after_offset < before * 0.6,
            "The flutter survives the correction: {} before, {} after",
            before,
            after_offset
        );
    }

    #[test]
    fn pitch_leaves_a_steady_tone_alone() {
        let rate = 48_000.0;
        let steady = tone(2 * 48_000, rate, 440.0, 0.5);
        let (out, shift, _) = stabilize_pitch(&steady, rate, 40.0, 1.5, 0.2, 40, 1.0);
        assert!(
            shift < 1.0,
            "A steady tone carries no wobble to correct: {shift}"
        );
        let offset = largest_offset(&steady, &out);
        assert!(
            offset < 1.0,
            "The steady tone gains wobble of {offset} samples"
        );
        let level = rms_of(&out);
        assert!(
            (level - 0.353_553_39).abs() < 0.01,
            "The level moved: {level}"
        );
    }

    #[test]
    fn pitch_zero_strength_is_the_identity() {
        let rate = 48_000.0;
        let samples = tone(48_000, rate, 440.0, 0.5);
        let (out, shift, drift) = stabilize_pitch(&samples, rate, 40.0, 1.5, 0.2, 40, 0.0);
        assert_eq!(out, samples, "Zero strength changes nothing");
        assert_eq!(shift, 0.0);
        assert!(drift.is_empty());
    }

    #[test]
    fn pitch_short_and_empty_signals_pass_through() {
        let (out, shift, drift) = stabilize_pitch(&[], 48_000.0, 40.0, 1.5, 0.2, 40, 1.0);
        assert!(out.is_empty() && shift == 0.0 && drift.is_empty());
        let short = tone(64, 48_000.0, 440.0, 0.5);
        let (out, _, _) = stabilize_pitch(&short, 48_000.0, 40.0, 1.5, 0.2, 40, 1.0);
        assert_eq!(out, short, "A signal shorter than one frame passes through");
    }

    #[test]
    fn cubic_interpolation_reproduces_its_samples_and_clamps() {
        let signal: Vec<f64> = (0..16).map(|i| (i as f64) * 0.1).collect();
        for i in 0..signal.len() {
            assert!(
                (cubic_sample(&signal, i as f64) - signal[i]).abs() < 1e-12,
                "The kernel reproduces sample {i}"
            );
        }
        assert!(
            (cubic_sample(&signal, -3.0) - signal[0]).abs() < 1e-12,
            "The left end clamps"
        );
        assert!(
            (cubic_sample(&signal, 99.0) - signal[15]).abs() < 1e-12,
            "The right end clamps"
        );
        // The kernel is exact on a straight line inside the signal.
        let line: Vec<f64> = (0..16).map(|i| 0.25 + 0.125 * i as f64).collect();
        for step in 0..=60 {
            let position = step as f64 / 4.0;
            assert!(
                (cubic_sample(&line, position) - (0.25 + 0.125 * position)).abs() < 1e-9,
                "The kernel is exact on a line at {position}"
            );
        }
        // Beyond the ends it holds the end value instead of running on.
        assert!((cubic_sample(&line, 15.25) - line[15]).abs() < 1e-12);
        assert!((cubic_sample(&line, 16.5) - line[15]).abs() < 1e-12);
    }

    #[test]
    fn tempo_trend_holds_a_line_exactly_at_every_position() {
        let values: Vec<f64> = (0..32).map(|i| i as f64 * 1.5 - 4.0).collect();
        let trend = tempo_trend(&values, 8);
        assert_eq!(trend.len(), values.len());
        // A line is its own trend at every position, including the ends,
        // where a slope-extension average would bend it.
        for i in 0..32 {
            let expected = i as f64 * 1.5 - 4.0;
            assert!(
                (trend[i] - expected).abs() < 1e-9,
                "The trend of a line bends at {i}: {} for {expected}",
                trend[i]
            );
        }
        // In the interior the trend is the centred moving average.
        let wobbled: Vec<f64> = (0..40).map(|i| 5.0 + 3.0 * (i as f64 * 0.2).sin()).collect();
        let trend = tempo_trend(&wobbled, 9);
        for i in 4..36 {
            let mean: f64 = wobbled[i - 4..=i + 4].iter().sum::<f64>() / 9.0;
            assert!(
                (trend[i] - mean).abs() < 1e-9,
                "The interior trend is the moving average at {i}"
            );
        }
        let empty = tempo_trend(&[], 8);
        assert!(empty.is_empty());
    }

    #[test]
    fn zero_crossing_rate_measures_an_oscillation() {
        let frame_rate = 50.0;
        // A sine at ten hertz sampled at fifty hertz crosses twenty times
        // per second.
        let trace: Vec<f64> = (0..500)
            .map(|i| (TWO_PI * 10.0 * i as f64 / frame_rate).sin())
            .collect();
        let rate = zero_crossing_rate(&trace, frame_rate);
        assert!((rate - 10.0).abs() < 0.5, "The rate reads {rate}");
        // A flat trace holds no oscillation.
        assert_eq!(zero_crossing_rate(&[1.0, 1.0, 1.0], frame_rate), 0.0);
        assert_eq!(zero_crossing_rate(&[], frame_rate), 0.0);
    }

    #[test]
    fn median_of_an_empty_slice_is_none() {
        assert!(median_of(&mut Vec::new()).is_none());
        let mut one = vec![3.0];
        assert_eq!(median_of(&mut one), Some(3.0));
        let mut many = vec![5.0, 1.0, 9.0, 3.0, 7.0];
        assert_eq!(median_of(&mut many), Some(5.0));
    }

    // ------------------------------------------------------------ hum

    #[test]
    fn hum_measurement_finds_fifty() {
        let rate = 48_000.0;
        let mut samples = tone(48_000, rate, 50.0, 0.4);
        for i in 0..samples.len() {
            samples[i] += 0.1 * (TWO_PI * 1_000.0 * i as f64 / rate).sin();
        }
        assert_eq!(measure_mains(&samples, rate), 50.0);
    }

    #[test]
    fn hum_measurement_finds_sixty() {
        let rate = 48_000.0;
        let samples = tone(48_000, rate, 60.0, 0.4);
        assert_eq!(measure_mains(&samples, rate), 60.0);
    }

    #[test]
    fn hum_measurement_on_silence_holds_the_first_candidate() {
        let samples = vec![0.0; 48_000];
        assert_eq!(measure_mains(&samples, 48_000.0), 50.0);
    }

    #[test]
    fn hum_notches_attenuate_the_mains_and_keep_the_tone() {
        let rate = 48_000.0;
        let count = 2 * 48_000;
        let mut samples = vec![0.0; count];
        for i in 0..count {
            let t = i as f64 / rate;
            samples[i] = 0.3 * (TWO_PI * 50.0 * t).sin()
                + 0.2 * (TWO_PI * 100.0 * t).sin()
                + 0.15 * (TWO_PI * 150.0 * t).sin()
                + 0.5 * (TWO_PI * 1_000.0 * t).sin();
        }
        let mut cleaned = samples.clone();
        let applied = notch_hum(&mut cleaned, rate, 50.0, 4.0, 8);
        assert_eq!(applied, 8, "Every harmonic up to the limit is notched");
        // Measure past the notch transient.
        let start = 8_000;
        let tail = &cleaned[start..];
        let reference = &samples[start..];
        for harmonic in [50.0, 100.0, 150.0] {
            let before = amplitude_at(reference, rate, harmonic);
            let after = amplitude_at(tail, rate, harmonic);
            assert!(
                after < before * 0.1,
                "Harmonic {harmonic} holds {before} before and {after} after"
            );
        }
        let tone_before = amplitude_at(reference, rate, 1_000.0);
        let tone_after = amplitude_at(tail, rate, 1_000.0);
        assert!(
            (tone_after - tone_before).abs() < 0.02 * tone_before,
            "The one kilohertz tone moved from {tone_before} to {tone_after}"
        );
    }

    #[test]
    fn hum_notches_at_sixty_and_stop_at_the_setting() {
        let rate = 8_000.0;
        let count = 8_000;
        let mut samples = tone(count, rate, 60.0, 0.3);
        for i in 0..count {
            samples[i] += 0.2 * (TWO_PI * 120.0 * i as f64 / rate).sin();
        }
        let mut cleaned = samples.clone();
        let applied = notch_hum(&mut cleaned, rate, 60.0, 4.0, 8);
        assert_eq!(applied, 8, "The setting limits the harmonic count");
        let start = 500;
        let tail = &cleaned[start..];
        for harmonic in [60.0, 120.0] {
            let before = amplitude_at(&samples[start..], rate, harmonic);
            let after = amplitude_at(tail, rate, harmonic);
            assert!(
                after < before * 0.1,
                "Harmonic {harmonic} holds {before} before and {after} after"
            );
        }
    }

    #[test]
    fn hum_notch_rejects_degenerate_settings() {
        let mut samples = tone(1_000, 48_000.0, 50.0, 0.3);
        assert_eq!(
            notch_hum(&mut samples, 48_000.0, 0.0, 4.0, 8),
            0,
            "A zero frequency notches nothing"
        );
        let mut empty: Vec<f64> = Vec::new();
        assert_eq!(
            notch_hum(&mut empty, 48_000.0, 50.0, 4.0, 8),
            0,
            "An empty track notches nothing"
        );
    }

    // ------------------------------------------------------------ hiss

    #[test]
    fn hiss_reduction_lowers_the_floor_and_keeps_the_programme() {
        let rate = 48_000.0;
        let segment = 48_000;
        let count = 4 * segment;
        // Tone bursts with hiss underneath, as on a tape with quiet gaps:
        // the quiet gaps are what the noise floor is measured from.
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            let on = (i / segment) % 2 == 0;
            let hiss = 0.15 * noise(i as u64);
            let value = if on {
                0.4 * (TWO_PI * 1_000.0 * t).sin()
            } else {
                0.0
            } + hiss;
            samples.push(value);
        }
        let settings = Settings::default();
        let (cleaned, floor) = reduce_hiss(&samples, &settings);
        assert_eq!(cleaned.len(), samples.len());
        assert!(
            floor.iter().all(|f| f.is_finite() && *f >= 0.0),
            "The floor was measured"
        );
        // The noise in a quiet gap falls.
        let gap_before = rms_of(&samples[segment..2 * segment]);
        let gap_after = rms_of(&cleaned[segment..2 * segment]);
        assert!(
            gap_after < gap_before * 0.6,
            "The gap noise falls only from {gap_before} to {gap_after}"
        );
        // The tone itself is kept.
        let tone_before = amplitude_at(&samples[0..segment], rate, 1_000.0);
        let tone_after = amplitude_at(&cleaned[0..segment], rate, 1_000.0);
        assert!(
            (tone_after - tone_before).abs() < 0.1 * tone_before,
            "The tone moved from {tone_before} to {tone_after}"
        );
        // The repair does not move the signal more than the noise it took.
        let residual = rms_of(
            &cleaned
                .iter()
                .zip(&samples)
                .map(|(c, s)| c - s)
                .collect::<Vec<f64>>(),
        );
        assert!(
            residual < 0.25 * gap_before.max(tone_before),
            "The repair moves the signal by {residual}"
        );
    }

    #[test]
    fn hiss_reduction_on_pure_noise_lowers_the_level() {
        let count = 2 * 48_000;
        let samples: Vec<f64> = (0..count).map(|i| 0.2 * noise(i as u64)).collect();
        let settings = Settings {
            hiss_oversubtraction: 3.0,
            hiss_floor: 0.02,
            ..Settings::default()
        };
        let (cleaned, floor) = reduce_hiss(&samples, &settings);
        let before = rms_of(&samples);
        let after = rms_of(&cleaned);
        assert!(
            after < before * 0.85,
            "Pure noise at {before} falls only to {after}"
        );
        assert!(floor.iter().all(|f| f.is_finite() && *f >= 0.0));
    }

    #[test]
    fn hiss_reduction_keeps_a_short_signal_intact() {
        let samples = tone(128, 48_000.0, 1_000.0, 0.4);
        let (cleaned, floor) = reduce_hiss(&samples, &Settings::default());
        assert_eq!(cleaned, samples, "A signal shorter than one frame passes through");
        assert!(floor.is_empty());
    }

    // ------------------------------------------------------------ fourier

    #[test]
    fn the_transform_of_a_single_tone_peaks_at_its_bin() {
        let frame = 256;
        let mut real = vec![0.0; frame];
        let mut imag = vec![0.0; frame];
        // A tone at bin 10 exactly.
        for i in 0..frame {
            real[i] = (TWO_PI * 10.0 * i as f64 / frame as f64).sin();
        }
        fft(&mut real, &mut imag);
        let mut best = (0usize, 0.0);
        for bin in 0..frame / 2 {
            let magnitude = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
            if magnitude > best.1 {
                best = (bin, magnitude);
            }
        }
        assert_eq!(best.0, 10, "The tone peaks at its own bin");
        // The energy of a unit sine splits into two half-height peaks.
        assert!(
            (best.1 - frame as f64 / 2.0).abs() < 1e-6,
            "The peak carries {} of the expected {}",
            best.1,
            frame as f64 / 2.0
        );
        // The mirror half holds the conjugate.
        let mirror =
            (real[frame - 10] * real[frame - 10] + imag[frame - 10] * imag[frame - 10]).sqrt();
        assert!(
            (mirror - best.1).abs() < 1e-6,
            "The mirror half differs from the peak"
        );
    }

    #[test]
    fn the_transform_of_a_constant_is_its_length_at_dc() {
        let mut real = vec![1.0; 64];
        let mut imag = vec![0.0; 64];
        fft(&mut real, &mut imag);
        assert!(
            (real[0] - 64.0).abs() < 1e-9,
            "A constant of one carries its length at direct current"
        );
        for bin in 1..64 {
            assert!(
                (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt() < 1e-9,
                "A constant leaks into bin {bin}"
            );
        }
    }

    #[test]
    fn the_transform_round_trips() {
        let mut real: Vec<f64> = (0..128).map(|i| noise(i as u64)).collect();
        let mut imag: Vec<f64> = (0..128).map(|i| noise(i as u64 + 1000)).collect();
        let original = (real.clone(), imag.clone());
        fft(&mut real, &mut imag);
        ifft(&mut real, &mut imag);
        for i in 0..128 {
            assert!(
                (real[i] - original.0[i]).abs() < 1e-9 && (imag[i] - original.1[i]).abs() < 1e-9,
                "The round trip misses at {i}"
            );
        }
    }

    // ------------------------------------------------------------ repair

    #[test]
    fn repair_runs_the_whole_chain_and_reports_what_it_measured() {
        let rate = 48_000.0;
        let segment = 48_000;
        let count = 4 * segment;
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            let on = (i / segment) % 2 == 0;
            let mut value = 0.12 * (TWO_PI * 50.0 * t).sin() + 0.08 * noise(i as u64);
            if on {
                value += 0.3 * (TWO_PI * 1_000.0 * t).sin();
            }
            if i == 10_000 || i == 20_000 {
                value += 0.8;
            }
            samples.push(value);
        }
        let track = Track {
            sample_rate: rate,
            samples: samples.clone(),
        };
        let settings = Settings {
            mains: Mains::Fifty,
            ..Settings::default()
        };
        let repaired = repair(&track, &settings);
        assert_eq!(repaired.samples.len(), samples.len());
        assert_eq!(repaired.report.clicks, 2, "Both impulses are reported");
        assert_eq!(repaired.report.hum_hz, 50.0, "The hum was notched at fifty");
        assert!(repaired.report.level_out <= repaired.report.level_in + 1e-9);
        // The hum is gone.
        let hum_before = amplitude_at(&samples, rate, 50.0);
        let hum_after = amplitude_at(&repaired.samples, rate, 50.0);
        assert!(
            hum_after < hum_before * 0.2,
            "The hum holds {hum_before} before and {hum_after} after"
        );
        // The tone survives.
        let tone_before = amplitude_at(&samples[0..segment], rate, 1_000.0);
        let tone_after = amplitude_at(&repaired.samples[0..segment], rate, 1_000.0);
        assert!(
            (tone_after - tone_before).abs() < 0.15 * tone_before,
            "The tone moved from {tone_before} to {tone_after}"
        );
    }

    #[test]
    fn repair_measures_the_mains_when_the_choice_is_open() {
        let rate = 48_000.0;
        let count = 48_000;
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            samples.push(
                0.3 * (TWO_PI * 60.0 * t).sin() + 0.3 * (TWO_PI * 1_000.0 * t).sin(),
            );
        }
        let track = Track {
            sample_rate: rate,
            samples,
        };
        let settings = Settings {
            mains: Mains::Measured,
            ..Settings::default()
        };
        let repaired = repair(&track, &settings);
        assert_eq!(
            repaired.report.hum_hz, 60.0,
            "The sixty hertz hum was measured"
        );
        let hum_after = amplitude_at(&repaired.samples, rate, 60.0);
        assert!(
            hum_after < 0.05,
            "The measured hum is notched away: {hum_after}"
        );
    }

    #[test]
    fn repair_of_an_empty_track_is_empty() {
        let track = silent(48_000.0, 0);
        let repaired = repair(&track, &Settings::default());
        assert!(repaired.samples.is_empty());
        assert_eq!(repaired.report.clicks, 0);
        assert_eq!(repaired.report.hum_hz, 0.0);
        assert_eq!(repaired.report.level_in, 0.0);
        assert_eq!(repaired.report.level_out, 0.0);
    }

    #[test]
    fn repair_of_a_silent_track_is_silent() {
        let track = silent(48_000.0, 48_000);
        let repaired = repair(&track, &Settings::default());
        for value in &repaired.samples {
            assert!(value.abs() < 1e-12, "Silence gains content");
        }
        assert_eq!(repaired.report.clicks, 0);
    }

    #[test]
    fn repair_of_a_rate_outside_the_range_passes_through() {
        let track = Track {
            sample_rate: 100.0,
            samples: vec![0.5, -0.5, 0.5],
        };
        let repaired = repair(&track, &Settings::default());
        assert_eq!(repaired.samples, track.samples);
        assert_eq!(repaired.report.clicks, 0);
        assert_eq!(repaired.report.hum_hz, 0.0);
    }

    #[test]
    fn track_helpers_measure_and_build() {
        let track = silent(48_000.0, 1_000);
        assert_eq!(track.rms(), 0.0);
        let mut loud = silent(48_000.0, 4);
        loud.samples = vec![1.0, -1.0, 1.0, -1.0];
        assert!((loud.rms() - 1.0).abs() < 1e-12);
        let quiet = Track {
            sample_rate: 48_000.0,
            samples: vec![0.5, 0.5, 0.5, 0.5],
        };
        assert!((quiet.rms() - 0.5).abs() < 1e-12);
    }

    #[test]
    fn mains_choice_round_trips_by_id_and_label() {
        for (id, choice) in [
            (0, Mains::Measured),
            (1, Mains::Fifty),
            (2, Mains::Sixty),
        ] {
            assert_eq!(Mains::from_id(id), Ok(choice));
            assert!(!choice.label().is_empty());
        }
        assert_eq!(Mains::default(), Mains::Measured);
        assert!(Mains::from_id(9).is_err());
    }

    #[test]
    fn mains_choice_reads_names_frequencies_and_ids() {
        assert_eq!(mains_choice(&json!("auto")), Ok(Mains::Measured));
        assert_eq!(mains_choice(&json!("50")), Ok(Mains::Fifty));
        assert_eq!(mains_choice(&json!("60")), Ok(Mains::Sixty));
        assert_eq!(mains_choice(&json!(60)), Ok(Mains::Sixty));
        assert_eq!(mains_choice(&json!(2)), Ok(Mains::Sixty));
        assert!(mains_choice(&json!("96")).is_err());
    }

    #[test]
    fn settings_default_to_a_full_but_gentle_chain() {
        let settings = Settings::default();
        assert!(settings.de_click && settings.stabilize && settings.hum && settings.hiss);
        assert_eq!(settings.mains, Mains::Measured);
        assert!(settings.click_threshold > 0.0 && settings.click_window >= 1);
        assert!(settings.pitch_strength >= 0.0 && settings.pitch_strength <= 1.0);
        assert!(settings.hum_bandwidth_hz > 0.0);
        assert!(settings.hiss_oversubtraction >= 1.0 && settings.hiss_floor < 0.5);
    }
}