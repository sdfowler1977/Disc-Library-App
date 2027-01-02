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
    pub fn id(self) -> u32 {
        match self {
            Self::Measured => 0,
            Self::Fifty => 1,
            Self::Sixty => 2,
        }
    }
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
    /// A track of `count` zero samples at the given rate.
    pub fn silent(sample_rate: f64, count: usize) -> Self {
        Self {
            sample_rate,
            samples: vec![0.0; count],
        }
    }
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
        if end - index > max_run {
            index = end;
            continue;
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

/// Remove the mains hum and its harmonics from `samples` with a cascade of
/// second-order notches. The number of notches applied is returned.
///
/// The notches run from `hertz` up to `harmonics` times it, stopping at the
/// fold-back frequency of the rate. Each notch is a second-order section
/// whose zeros sit on the unit circle at the notch frequency, so the steady
/// state at the notch frequency is exactly zero, and whose poles sit just
/// inside it. The pole radius follows from `bandwidth_hz`: a narrow notch
/// needs a radius close to one. Every section runs zero-phase, forward and
/// then backward over a periodic extension of the signal, so the removal
/// leaves no start-up transient behind in the notched output.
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

/// One second-order notch at `hertz` with the pole radius `radius`, run
/// zero-phase for every non-empty length (including short tracks of fewer than
/// eight samples): the section is filtered forward and then backward, which
/// squares its magnitude response and leaves the programme phase untouched.
///
/// Tracks covering at least one full notch period are wrapped at the notch
/// period on both sides so a mains hum sinusoid and its harmonics stay
/// phase-continuous across the boundaries. Shorter tracks (including
/// single-sample and sub-period inputs) are extended with half-sample
/// symmetric reflection so both boundaries stay continuous and exact
/// time-reversal symmetry (zero phase) holds without distorting the first
/// sample. Each pass starts from the section's DC steady state for the first
/// padded sample so constant signals carry zero start-up transient.
fn apply_notch(samples: &mut [f64], hertz: f64, sample_rate: f64, radius: f64) {
    let n = samples.len();
    if n == 0 {
        return;
    }
    let omega = TWO_PI * hertz / sample_rate;
    let cos = omega.cos();
    let b1 = -2.0 * cos;
    let a1 = -2.0 * radius * cos;
    let a2 = radius * radius;

    let period_raw = ((sample_rate / hertz).round() as usize).max(2);
    let pad = ((sample_rate * 0.45) as usize).clamp(32, 32_768);
    let total = n + 2 * pad;
    let mut buf = vec![0.0f64; total];
    if n >= period_raw {
        let period = period_raw;
        for i in 0..pad {
            buf[pad - 1 - i] = samples[(period - 1 - (i % period)).min(n - 1)];
            buf[pad + n + i] = samples[(n - period + (i % period)).min(n - 1)];
        }
    } else {
        // Half-sample symmetric reflection around both endpoints keeps every
        // short track continuous at the boundaries and strictly zero-phase
        // under forward-backward filtering, down to n == 1.
        let mirror_period = 2 * n;
        for i in 0..pad {
            let m = i % mirror_period;
            let left_idx = if m < n { m } else { mirror_period - 1 - m };
            let right_idx = if m < n { n - 1 - m } else { m - n };
            buf[pad - 1 - i] = samples[left_idx];
            buf[pad + n + i] = samples[right_idx];
        }
    }
    buf[pad..pad + n].copy_from_slice(samples);
    if n >= period_raw {
        notch_section(&mut buf, b1, a1, a2);
        buf.reverse();
        notch_section(&mut buf, b1, a1, a2);
        buf.reverse();
        samples.copy_from_slice(&buf[pad..pad + n]);
    } else {
        // Combining forward-then-backward and backward-then-forward over the
        // mirrored short-track buffer makes the response strictly symmetric
        // (zero-phase to machine precision) even when the pole radius decays
        // slowly relative to the pad length.
        let mut fb = buf.clone();
        notch_section(&mut fb, b1, a1, a2);
        fb.reverse();
        notch_section(&mut fb, b1, a1, a2);
        fb.reverse();

        let mut bf = buf;
        bf.reverse();
        notch_section(&mut bf, b1, a1, a2);
        bf.reverse();
        notch_section(&mut bf, b1, a1, a2);

        for i in 0..n {
            samples[i] = 0.5 * (fb[pad + i] + bf[pad + i]);
        }
    }
}

/// One forward pass of the notch section in direct form II transposed, which
/// keeps its state to two numbers. The numerator is the fixed unit-circle zero
/// pair of the notch, so only the feedback coefficients vary. State starts at
/// the exact DC steady state for `samples[0]` so constant signals incur zero
/// start-up transient.
fn notch_section(samples: &mut [f64], b1: f64, a1: f64, a2: f64) {
    let denom = 1.0 + a1 + a2;
    let (mut s1, mut s2) = if !samples.is_empty() && denom.abs() > 1e-12 {
        let x0 = samples[0];
        let y_ss = ((2.0 + b1) / denom) * x0;
        (y_ss - x0, x0 - a2 * y_ss)
    } else {
        (0.0, 0.0)
    };
    for sample in samples.iter_mut() {
        let input = *sample;
        let output = input + s1;
        s1 = b1 * input + s2 - a1 * output;
        s2 = input - a2 * output;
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
    let n_frames = last_start / hop + 1;
    // The first pass measures every frame and keeps its magnitudes and its
    // energy, the sum of the squared magnitudes of the frame.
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
    // The second pass pulls every bin of every frame down by the
    // over-subtracted floor and holds it above the spectral floor. The
    // phase is untouched.
    let mut out = vec![0.0; total];
    let mut counts = vec![0.0; total];
    start = 0;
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
    };
    if samples.is_empty() || rate < MIN_RATE || rate > MAX_RATE {
        return Repaired {
            samples,
            report,
        };
    }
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
    if settings.hum {
        let hertz = match settings.mains {
            Mains::Measured => measure_mains(&samples, rate),
            Mains::Fifty => 50.0,
            Mains::Sixty => 60.0,
        };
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
    Repaired {
        samples,
        report,
    }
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

// ---------------------------------------------------------------- tests

