//! Analog tape audio repair for VHS and Hi-Fi stereo sound tracks.
//!
//! Four stages run over one mono sample stream held in memory, in this order:
//!
//! 1. Head-switching de-clicking. The head switch at a field join and dust
//!    strikes leave short impulse bursts. Each sample is compared with the
//!    median of its neighbours; a run that stands far above that median and
//!    stays short is an impulse, and the run is rebuilt by interpolation
//!    across it.
//! 2. Mains hum removal. A cascade of second-order notches at the measured
//!    mains frequency (50 or 60 Hz) and its harmonics, up to the fold-back
//!    frequency of the rate. Removing mains hum before pitch stabilization
//!    prevents steady power-line hum from biasing wow-and-flutter tracking.
//! 3. Wow-and-flutter stabilization. Prominent tonal partials above the mains
//!    band are tracked across short zero-phase STFT frames using phase
//!    derivatives, producing a cycle-slip-free speed deviation curve. The
//!    integrated drift is high-passed against a slow tempo trend and inverted
//!    monotonically with cubic resampling so steady tones stay steady and real
//!    wow and flutter narrow cleanly.
//! 4. Hiss reduction. A short-time spectrum of the signal is compared with a
//!    broadband noise floor estimated from the quietest active frames and
//!    capped by a local spectral valley filter across frequency bins so
//!    continuous tonal programme energy is never mistaken for broadband hiss.
//!    Every bin is pulled down by an over-subtracted floor with a spectral
//!    floor below it, never amplifying quiet bins and keeping the recorded
//!    phase intact.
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
/// The share of the quietest active frames the hiss floor is measured from.
const HISS_QUIET_SHARE: f64 = 0.25;
/// Half-width in frequency bins of the spectral valley filter that separates
/// broadband tape hiss from narrowband tonal programme components.
const HISS_VALLEY_RADIUS: usize = 16;
/// Lowest tonal partial frequency tracked for wow-and-flutter estimation, in Hz,
/// strictly above both 50 Hz and 60 Hz mains fundamentals.
const PITCH_MIN_HZ: f64 = 85.0;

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
    /// Confidence threshold in 0..=1 controlling peak prominence required for
    /// partial tracking.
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

struct SpectralPeak {
    freq: f64,
    mag: f64,
    phase_valid: bool,
}

struct PartialTrack {
    last_freq: f64,
    last_mag: f64,
    points: Vec<(usize, f64, f64, bool)>,
}

/// Stabilize the wow and flutter of one signal and return the corrected
/// samples together with the largest sample the correction moved and the
/// measured drift trace.
///
/// Short zero-phase Hann STFT frames (around 21 ms with 75% overlap) detect
/// prominent narrowband tonal partials above the mains band (`>= 85 Hz`).
/// Each partial's instantaneous frequency is refined by phase derivative
/// between consecutive frames, linked into continuous tracks across frames,
/// and compared against each track's own median frequency so quiet gaps and
/// distinct musical notes never create spurious drift or cycle slips.
/// Per-frame relative speed deviations combine across active tracks by
/// magnitude-weighted median, integrate into a time-warp drift curve, are
/// high-passed against `tempo_trend` so slow tempo survives, and are inverted
/// monotonically with cubic interpolation.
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
    if n == 0
        || strength == 0.0
        || sample_rate <= 0.0
        || frame_raw < MIN_FRAME
        || frame_raw > n
        || max_lag == 0
    {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    let win = ((0.021_333 * sample_rate).round() as usize)
        .next_power_of_two()
        .clamp(256, 4096);
    if n < win {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    let hop = (win / 4).max(1);
    let n_frames = (n - win) / hop + 1;
    if n_frames < 5 {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    let bins = win / 2 + 1;
    let half_win = win / 2;
    let window: Vec<f64> = (0..win)
        .map(|i| 0.5 - 0.5 * (TWO_PI * i as f64 / win as f64).cos())
        .collect();
    let min_bin = 2usize.min(bins.saturating_sub(3));
    let max_bin = ((0.42 * win as f64).floor() as usize).min(bins.saturating_sub(3));
    if min_bin >= max_bin {
        return (samples.to_vec(), 0.0, Vec::new());
    }
    let min_prominence = 3.0 + 5.0 * confidence.clamp(0.0, 1.0);
    let max_speed_dev = (lag_ms / (frame_ms * 0.5).max(1.0)).clamp(0.02, 0.15);
    let max_hop_ratio = (max_speed_dev * 0.6).clamp(0.025, 0.048);
    let bin_hz = sample_rate / win as f64;

    let mut real = vec![0.0; win];
    let mut imag = vec![0.0; win];
    let mut mag = vec![0.0; bins];
    let mut phase = vec![0.0; bins];
    let mut prev_mag = vec![0.0; bins];
    let mut prev_phase = vec![0.0; bins];
    let mut bg_scratch = Vec::with_capacity(24);
    let mut active_tracks: Vec<PartialTrack> = Vec::new();
    let mut finished_tracks: Vec<PartialTrack> = Vec::new();

    for frame_idx in 0..n_frames {
        let start = frame_idx * hop;
        // Zero-phase (fft-shifted) Hann window centered at `start + half_win`
        // so the window transform is strictly real and positive across its main
        // lobe and the bin phase equals the signal phase at the frame center.
        for m in 0..half_win {
            real[m] = samples[start + half_win + m] * window[half_win + m];
            imag[m] = 0.0;
        }
        for m in 0..half_win {
            real[half_win + m] = samples[start + m] * window[m];
            imag[half_win + m] = 0.0;
        }
        fft(&mut real, &mut imag);

        let mut frame_max = 0.0f64;
        for bin in 0..bins {
            let m = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
            mag[bin] = m;
            phase[bin] = imag[bin].atan2(real[bin]);
            if bin >= min_bin && bin <= max_bin && m > frame_max {
                frame_max = m;
            }
        }

        let mut peaks: Vec<SpectralPeak> = Vec::new();
        if frame_max > 1e-6 * win as f64 {
            let floor_gate = 0.05 * frame_max;
            for k in min_bin..=max_bin {
                let m = mag[k];
                if m < floor_gate || m <= mag[k - 1] || m < mag[k + 1] {
                    continue;
                }
                bg_scratch.clear();
                let lo = k.saturating_sub(10);
                let hi = (k + 10).min(bins - 1);
                for j in lo..=hi {
                    if j.abs_diff(k) >= 3 {
                        bg_scratch.push(mag[j]);
                    }
                }
                let local_bg = median_of(&mut bg_scratch).unwrap_or(0.0);
                if m <= min_prominence * local_bg {
                    continue;
                }
                let lm = mag[k - 1].max(1e-30).ln();
                let mc = m.max(1e-30).ln();
                let lp = mag[k + 1].max(1e-30).ln();
                let denom = lm - 2.0 * mc + lp;
                let offset = if denom.abs() > 1e-12 {
                    (0.5 * (lm - lp) / denom).clamp(-0.5, 0.5)
                } else {
                    0.0
                };
                let f_para = (k as f64 + offset) * bin_hz;
                let (freq, phase_valid) = if frame_idx > 0
                    && prev_mag[k] > 0.2 * m
                    && prev_mag[k] < 5.0 * m
                {
                    let expected = TWO_PI * (k as f64) * (hop as f64) / (win as f64);
                    let mut dphi = phase[k] - prev_phase[k] - expected;
                    dphi -= TWO_PI * (dphi / TWO_PI).round();
                    let f_phase = ((k as f64) + dphi * (win as f64) / (TWO_PI * hop as f64))
                        * bin_hz;
                    if (f_phase - f_para).abs() <= 1.2 * bin_hz {
                        (f_phase, true)
                    } else {
                        (f_para, false)
                    }
                } else {
                    (f_para, false)
                };
                if freq >= PITCH_MIN_HZ && freq <= 0.42 * sample_rate {
                    peaks.push(SpectralPeak {
                        freq,
                        mag: m,
                        phase_valid,
                    });
                }
            }
            peaks.sort_by(|a, b| b.mag.total_cmp(&a.mag));
            peaks.truncate(16);
        }

        // Greedily link the strongest peaks to existing active tracks within
        // `max_hop_ratio`, closing unmatched tracks and starting new tracks for
        // newly appearing partials.
        let mut used_track = vec![false; active_tracks.len()];
        let mut spawned: Vec<PartialTrack> = Vec::new();
        for peak in peaks {
            let mut best: Option<(usize, f64)> = None;
            for (ti, track) in active_tracks.iter().enumerate() {
                if used_track[ti] {
                    continue;
                }
                let rel = (peak.freq - track.last_freq).abs() / track.last_freq.max(1e-9);
                if rel <= max_hop_ratio && best.is_none_or(|(_, d)| rel < d) {
                    best = Some((ti, rel));
                }
            }
            if let Some((ti, _)) = best {
                used_track[ti] = true;
                let track = &mut active_tracks[ti];
                let amp_stable =
                    peak.mag >= 0.5 * track.last_mag && peak.mag <= 2.0 * track.last_mag;
                track.points.push((
                    frame_idx,
                    peak.freq,
                    peak.mag,
                    peak.phase_valid && amp_stable,
                ));
                track.last_freq = peak.freq;
                track.last_mag = peak.mag;
            } else {
                spawned.push(PartialTrack {
                    last_freq: peak.freq,
                    last_mag: peak.mag,
                    points: vec![(frame_idx, peak.freq, peak.mag, false)],
                });
            }
        }
        let mut next_active = Vec::with_capacity(active_tracks.len() + spawned.len());
        for (ti, track) in active_tracks.into_iter().enumerate() {
            if used_track[ti] {
                next_active.push(track);
            } else {
                finished_tracks.push(track);
            }
        }
        next_active.extend(spawned);
        active_tracks = next_active;

        prev_mag.copy_from_slice(&mag);
        prev_phase.copy_from_slice(&phase);
    }
    finished_tracks.extend(active_tracks);

    let min_track_len = if n_frames >= 12 { 8 } else { 3 };
    let mut frame_votes: Vec<Vec<(f64, f64)>> = vec![Vec::new(); n_frames];
    for track in finished_tracks {
        if track.points.len() < min_track_len {
            continue;
        }
        // Trim two frames from interior track boundaries (where an onset or
        // offset gate straddles the Hann window) while keeping edges that run
        // right up to the start or end of the file.
        let start_trim = if track.points[0].0 == 0 { 0 } else { 2 };
        let end_trim = if track.points.last().is_some_and(|p| p.0 + 1 == n_frames) {
            0
        } else {
            2
        };
        if start_trim + end_trim >= track.points.len() {
            continue;
        }
        let interior = &track.points[start_trim..track.points.len() - end_trim];
        let mut freqs: Vec<f64> = interior
            .iter()
            .filter(|p| p.3)
            .map(|p| p.1)
            .collect();
        if freqs.len() < 4 {
            continue;
        }
        let Some(f_ref) = median_of(&mut freqs) else {
            continue;
        };
        if f_ref <= 0.0 {
            continue;
        }
        for &(f_idx, freq, m, valid) in interior {
            if !valid {
                continue;
            }
            let eps = ((freq - f_ref) / f_ref).clamp(-max_speed_dev, max_speed_dev);
            frame_votes[f_idx].push((eps, m));
        }
    }

    let mut eps_frame = vec![0.0f64; n_frames];
    let mut any_vote = false;
    for (i, votes) in frame_votes.iter_mut().enumerate() {
        if votes.is_empty() {
            continue;
        }
        any_vote = true;
        votes.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total_w: f64 = votes.iter().map(|(_, w)| *w).sum();
        let half_w = 0.5 * total_w;
        let mut acc = 0.0;
        let mut chosen = votes[votes.len() / 2].0;
        for &(eps, w) in votes.iter() {
            acc += w;
            if acc >= half_w {
                chosen = eps;
                break;
            }
        }
        eps_frame[i] = chosen;
    }
    if !any_vote {
        return (samples.to_vec(), 0.0, Vec::new());
    }

    // Integrate relative speed deviations into sample-delay drift aligned to
    // each STFT frame center `i * hop + half_win`.
    let mut drift = vec![0.0f64; n_frames];
    for i in 1..n_frames {
        drift[i] = drift[i - 1] - eps_frame[i] * hop as f64;
    }

    let caller_hop_s = (frame_ms * 0.5 / 1000.0).max(0.001);
    let trend_s = (trend_frames.clamp(MIN_TREND, MAX_TREND) as f64) * caller_hop_s;
    let stft_trend = ((trend_s * sample_rate / hop as f64).round() as usize)
        .clamp(MIN_TREND, n_frames.max(MIN_TREND));
    let trend = tempo_trend(&drift, stft_trend);
    let correction: Vec<f64> = drift
        .iter()
        .zip(&trend)
        .map(|(d, t)| strength * (d - t))
        .collect();

    // Build the monotone warped-time map `tau[u] = u - correction(u)` and
    // invert `tau(u) = m` exactly so both tiny flutter and large slow wow undo
    // cleanly without second-order FM distortion.
    let mut tau = Vec::with_capacity(n);
    for m in 0..n {
        let position = (m as f64 - half_win as f64) / hop as f64;
        let delta = cubic_sample(&correction, position);
        let mut mapped = m as f64 - delta;
        if let Some(&prev) = tau.last() {
            if mapped < prev + 0.25 {
                mapped = prev + 0.25;
            }
        }
        tau.push(mapped);
    }
    let mut out = Vec::with_capacity(n);
    let mut max_shift: f64 = 0.0;
    let mut cursor = 0usize;
    for m in 0..n {
        let target = m as f64;
        let source_pos = if target <= tau[0] {
            0.0
        } else if target >= tau[n - 1] {
            (n - 1) as f64
        } else {
            while cursor + 1 < n && tau[cursor + 1] < target {
                cursor += 1;
            }
            let t0 = tau[cursor];
            let t1 = tau[cursor + 1];
            let frac = if (t1 - t0).abs() > 1e-12 {
                ((target - t0) / (t1 - t0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            cursor as f64 + frac
        };
        max_shift = max_shift.max((source_pos - target).abs());
        out.push(cubic_sample(samples, source_pos));
    }
    (out, max_shift, drift)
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

/// The broadband noise floor of every bin of one signal, measured without
/// modifying the signal.
///
/// The signal is analysed in overlapping Hann frames. The quietest share of
/// active (non-silent) frames gives a raw per-bin magnitude floor, which is
/// then capped by a local spectral valley quantile across neighboring
/// frequency bins (`±HISS_VALLEY_RADIUS`). On gapped material the quiet frames
/// already contain only hiss so the raw floor survives intact; on continuous
/// tonal material with no quiet gaps, narrowband programme peaks stand far
/// above their surrounding frequency bins and are capped down to the local
/// broadband valley so programme tones are never subtracted as hiss.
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
    let window: Vec<f64> = (0..frame)
        .map(|i| 0.5 - 0.5 * (TWO_PI * i as f64 / frame as f64).cos())
        .collect();
    let mut padded = vec![0.0; n + 2 * hop];
    padded[hop..hop + n].copy_from_slice(samples);
    let total = padded.len();
    let last_start = total - frame;
    let n_frames = last_start / hop + 1;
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
    // Exclude digital-zero leader/trailer frames when active frames exist so
    // silent padding never zeroes out the real tape hiss measurement.
    let mut order: Vec<usize> = (0..n_frames)
        .filter(|&idx| energies[idx] > 1e-18)
        .collect();
    if order.is_empty() {
        return vec![0.0; bins];
    }
    order.sort_by(|a, b| {
        energies[*a]
            .partial_cmp(&energies[*b])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let quiet = ((order.len() as f64) * HISS_QUIET_SHARE).ceil() as usize;
    let quiet = quiet.clamp(1, order.len());
    let mut raw_floor = vec![0.0; bins];
    for bin in 0..bins {
        let mut sum = 0.0;
        for &frame_index in order.iter().take(quiet) {
            sum += mags_all[frame_index * bins + bin];
        }
        raw_floor[bin] = sum / quiet as f64;
    }
    // Separate broadband hiss from continuous narrowband tonal programme by
    // capping each bin at the local spectral valley across its neighbouring
    // frequency bins. On pure broadband hiss, every bin sits near the local
    // valley; on continuous tones, sharp tonal peaks exceed the valley by
    // orders of magnitude and are reduced to the true broadband hiss level.
    let mut floor = vec![0.0; bins];
    let mut band = Vec::with_capacity(2 * HISS_VALLEY_RADIUS + 1);
    for bin in 0..bins {
        let lo = bin.saturating_sub(HISS_VALLEY_RADIUS);
        let hi = (bin + HISS_VALLEY_RADIUS).min(bins - 1);
        band.clear();
        band.extend_from_slice(&raw_floor[lo..=hi]);
        band.sort_by(f64::total_cmp);
        // 35th percentile sits cleanly in the broadband valleys even on rich
        // harmonic programme while staying within ~5% of the true hiss mean on
        // broadband noise (compensated by the 1.10 factor).
        let q_idx = ((band.len() - 1) * 35) / 100;
        let valley = band[q_idx] * 1.10;
        floor[bin] = raw_floor[bin].min(valley);
    }
    floor
}

/// The noise floor of one signal as a single level, as a fraction of full
/// scale. The per-bin floors are put back together with Parseval's identity:
/// the direct current and the fold-back bin count once, every other bin
/// counts twice, and the total is divided by the frame length.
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

/// Reduce the tape hiss of one signal and return the cleaned samples
/// together with the measured noise floor of every bin.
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
    let floor = noise_floor(samples, settings);
    let window: Vec<f64> = (0..frame)
        .map(|i| 0.5 - 0.5 * (TWO_PI * i as f64 / frame as f64).cos())
        .collect();
    let mut padded = vec![0.0; n + 2 * hop];
    padded[hop..hop + n].copy_from_slice(samples);
    let total = padded.len();
    let last_start = total - frame;
    let mut real = vec![0.0; frame];
    let mut imag = vec![0.0; frame];
    let mut out = vec![0.0; total];
    let mut counts = vec![0.0; total];
    let mut start = 0;
    loop {
        for i in 0..frame {
            real[i] = padded[start + i] * window[i];
            imag[i] = 0.0;
        }
        fft(&mut real, &mut imag);
        for bin in 0..bins {
            let mags = (real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt();
            let held = floor[bin];
            let scale = if mags > 1e-12 && held > 0.0 {
                let target = (mags - oversub * held)
                    .max(floor_fraction * held)
                    .min(mags);
                target / mags
            } else {
                1.0
            };
            real[bin] *= scale;
            imag[bin] *= scale;
        }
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

/// Run the whole repair over one track. The stages run in order:
/// 1. de-click, 2. mains hum notch, 3. pitch/wow stabilization, 4. hiss
/// reduction. Each stage is skipped when its setting is off. A rate outside
/// the supported range passes the samples through untouched.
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
        return Repaired { samples, report };
    }
    report.noise_floor_in = floor_level(&noise_floor(&samples, settings));
    if settings.de_click {
        report.clicks = de_click(
            &mut samples,
            settings.click_threshold,
            settings.click_window,
            settings.click_max_run,
        );
    }
    // Resolve and notch mains hum before pitch stabilization so steady 50/60 Hz
    // hum cannot bias wow-and-flutter tracking.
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
            settings
                .hum_harmonics
                .clamp(MIN_HUM_HARMONIC, MAX_HUM_HARMONIC),
        );
        report.hum_hz = if applied == 0 { 0.0 } else { hertz };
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
    if settings.hiss {
        let (cleaned, _) = reduce_hiss(&samples, settings);
        samples = cleaned;
    }
    report.level_out = rms_of(&samples);
    report.hum_level_out = hum_level(&samples, rate, hertz);
    report.noise_floor_out = floor_level(&noise_floor(&samples, settings));
    Repaired { samples, report }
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
    let mut counted = track.samples.clone();
    report.clicks = de_click(
        &mut counted,
        settings.click_threshold,
        settings.click_window,
        settings.click_max_run,
    );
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
use std::collections::BTreeSet;
use std::path::Path;

/// Allowed fields on a `tape_audio_repair` operation request.
pub const ALLOWED_FIELDS: &[&str] = &[
    "source",
    "output",
    "measure",
    "track",
    "mains",
    "hum_harmonics",
    "click_threshold",
    "hiss_reduction",
    "pitch_strength",
    "output_format",
];

/// Allowed fields in persisted `tape_audio_repair` operation defaults.
pub const ALLOWED_DEFAULT_FIELDS: &[&str] = &[
    "track",
    "mains",
    "hum_harmonics",
    "click_threshold",
    "hiss_reduction",
    "pitch_strength",
    "output_format",
];

fn validate_non_blank_path(field: &str, value: &Value) -> R<String> {
    let text = value
        .as_str()
        .ok_or_else(|| format!("The {field} path must be text"))?;
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Err(format!("The {field} path must not be blank"));
    }
    if trimmed.chars().any(char::is_control) {
        return Err(format!("The {field} path contains control characters"));
    }
    Ok(trimmed.to_owned())
}

fn parse_measure(value: &Value) -> R<bool> {
    value
        .as_bool()
        .ok_or_else(|| "measure must be true or false".into())
}

fn parse_track(value: &Value) -> R<usize> {
    let index = value
        .as_u64()
        .ok_or_else(|| "track must be a non-negative integer".to_owned())?;
    usize::try_from(index).map_err(|_| "track index is out of range".into())
}

/// Strictly parse the output wave encoding. Refuses `null`, empty strings,
/// wrong types, and unknown format names instead of silently defaulting.
fn wave_format(value: Option<&Value>) -> Result<WaveFormat, String> {
    let Some(value) = value else {
        return Ok(WaveFormat::Float32);
    };
    let text = value
        .as_str()
        .ok_or_else(|| "output_format must be pcm16, pcm24, pcm32 or float32".to_owned())?;
    if text.trim().is_empty() {
        return Err("output_format must not be blank; use pcm16, pcm24, pcm32 or float32".into());
    }
    match text {
        "float32" => Ok(WaveFormat::Float32),
        "pcm16" => Ok(WaveFormat::Pcm16),
        "pcm24" => Ok(WaveFormat::Pcm24),
        "pcm32" => Ok(WaveFormat::Pcm32),
        other => Err(format!(
            "Unknown output format {other:?}; use pcm16, pcm24, pcm32 or float32"
        )),
    }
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

/// Strictly parse the mains choice (`"auto"`, `"50"`, or `"60"`). Refuses
/// wrong types, `null`, blank strings, and unknown choices.
fn mains_choice(value: &Value) -> Result<Mains, String> {
    let text = value
        .as_str()
        .ok_or_else(|| "mains must be \"auto\", \"50\" or \"60\"".to_owned())?;
    if text.trim().is_empty() {
        return Err("mains must not be blank; use auto, 50 or 60".into());
    }
    match text {
        "auto" => Ok(Mains::Measured),
        "50" => Ok(Mains::Fifty),
        "60" => Ok(Mains::Sixty),
        other => Err(format!("Unknown mains choice {other:?}; use auto, 50 or 60")),
    }
}

fn parse_hum_harmonics(value: &Value) -> R<usize> {
    let number = value
        .as_i64()
        .ok_or_else(|| "hum_harmonics must be an integer between 1 and 12".to_owned())?;
    if !(MIN_HUM_HARMONIC as i64..=MAX_HUM_HARMONIC as i64).contains(&number) {
        return Err(format!(
            "hum_harmonics must be between {MIN_HUM_HARMONIC} and {MAX_HUM_HARMONIC}, got {number}"
        ));
    }
    Ok(number as usize)
}

fn parse_click_threshold(value: &Value) -> R<f64> {
    let number = value
        .as_f64()
        .ok_or_else(|| "click_threshold must be a finite number in (0, 1]".to_owned())?;
    if !number.is_finite() || number <= 0.0 || number > 1.0 {
        return Err(format!(
            "click_threshold must be a finite number greater than 0 and at most 1, got {number}"
        ));
    }
    Ok(number)
}

fn parse_hiss_reduction(value: &Value) -> R<f64> {
    let number = value
        .as_f64()
        .ok_or_else(|| "hiss_reduction must be a finite number in [0, 6]".to_owned())?;
    if !number.is_finite() || !(0.0..=MAX_OVERSUB).contains(&number) {
        return Err(format!(
            "hiss_reduction must be a finite number between 0 and {MAX_OVERSUB}, got {number}"
        ));
    }
    Ok(number)
}

fn parse_pitch_strength(value: &Value) -> R<f64> {
    let number = value
        .as_f64()
        .ok_or_else(|| "pitch_strength must be a finite number in [0, 1]".to_owned())?;
    if !number.is_finite() || !(0.0..=1.0).contains(&number) {
        return Err(format!(
            "pitch_strength must be a finite number between 0 and 1, got {number}"
        ));
    }
    Ok(number)
}

/// Strictly parse all repair settings from a request or saved defaults object.
/// Refuses wrong types, `null`, NaN/Inf, blank values, and out-of-range
/// numbers instead of silently ignoring or clamping them.
fn tape_settings(x: &Value) -> Result<Settings, String> {
    let mut settings = Settings::default();
    if let Some(value) = x.get("mains") {
        settings.mains = mains_choice(value)?;
    }
    if let Some(value) = x.get("hum_harmonics") {
        settings.hum_harmonics = parse_hum_harmonics(value)?;
    }
    if let Some(value) = x.get("click_threshold") {
        settings.click_threshold = parse_click_threshold(value)?;
    }
    if let Some(value) = x.get("hiss_reduction") {
        settings.hiss_oversubtraction = parse_hiss_reduction(value)?;
    }
    if let Some(value) = x.get("pitch_strength") {
        settings.pitch_strength = parse_pitch_strength(value)?;
    }
    Ok(settings)
}

/// Strictly validate explicit `tape_audio_repair` operation request fields.
pub fn validate_request_fields(fields: &serde_json::Map<String, Value>) -> R<()> {
    for key in fields.keys() {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown tape_audio_repair field {key:?}"));
        }
    }
    let measure_only = match fields.get("measure") {
        Some(value) => parse_measure(value)?,
        None => false,
    };
    if let Some(value) = fields.get("source") {
        let _ = validate_non_blank_path("source", value)?;
    }
    if let Some(value) = fields.get("output") {
        if measure_only {
            return Err("Do not provide output when measure is true".into());
        }
        let _ = validate_non_blank_path("output", value)?;
    }
    if let Some(value) = fields.get("track") {
        let _ = parse_track(value)?;
    }
    let obj = Value::Object(fields.clone());
    let _ = tape_settings(&obj)?;
    let _ = wave_format(fields.get("output_format"))?;
    Ok(())
}

/// Strictly validate persisted `tape_audio_repair` operation defaults.
pub fn validate_defaults(fields: &serde_json::Map<String, Value>) -> R<()> {
    if fields.contains_key("measure") {
        return Err("Provide measure with the operation, not as a saved default".into());
    }
    for key in fields.keys() {
        if !ALLOWED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown tape_audio_repair field {key:?}"));
        }
    }
    if let Some(value) = fields.get("track") {
        let _ = parse_track(value)?;
    }
    let obj = Value::Object(fields.clone());
    let _ = tape_settings(&obj)?;
    let _ = wave_format(fields.get("output_format"))?;
    Ok(())
}

/// Read the audio of one source as interleaved samples. A wave file carries a
/// single audio track (track 0) read natively by the product's wave decoder;
/// any other source goes through the installed media pipeline, which demuxes
/// and decodes it, and the audio track named by `track_index` is extracted.
fn read_audio(source: &str, track_index: usize) -> Result<(u32, usize, Vec<f64>), String> {
    let path = Path::new(source);
    if !path.is_file() {
        return Err(format!(
            "The source does not exist or is not a regular file: {source}"
        ));
    }
    let sound = if source.to_ascii_lowercase().ends_with(".wav") {
        if track_index != 0 {
            return Err(format!("The source carries no audio track {track_index}"));
        }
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
/// report the operation returns.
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
/// operation the command line, the served RPC and the Operations UI all run.
pub fn operation(x: &Value) -> R<Value> {
    let fields = x
        .as_object()
        .ok_or_else(|| "tape_audio_repair expects a JSON object".to_owned())?;
    validate_request_fields(fields)?;
    let source = match fields.get("source") {
        Some(value) => validate_non_blank_path("source", value)?,
        None => return Err("Provide the source to repair".into()),
    };
    let measure_only = match fields.get("measure") {
        Some(value) => parse_measure(value)?,
        None => false,
    };
    let track_index = match fields.get("track") {
        Some(value) => parse_track(value)?,
        None => 0,
    };
    let settings = tape_settings(x)?;
    let format = wave_format(fields.get("output_format"))?;

    let output_path = if measure_only {
        None
    } else {
        let out = match fields.get("output") {
            Some(value) => validate_non_blank_path("output", value)?,
            None => return Err("Provide the output to repair to".into()),
        };
        if !out.to_ascii_lowercase().ends_with(".wav") {
            return Err(
                "The repaired audio is written as a wave file; name the output with a .wav extension"
                    .into(),
            );
        }
        if out == source {
            return Err("The output must be distinct from the source".into());
        }
        if Path::new(&out).exists() {
            return Err("The output must be a new path that does not exist yet".into());
        }
        Some(out)
    };

    let (rate, channels, input) = read_audio(&source, track_index)?;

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

    let output_path = output_path.expect("validated output path");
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

fn parse_cli_int(flag: &str, value: &str) -> R<Value> {
    if value.trim().is_empty() || value != value.trim() {
        return Err(format!("{flag} expects an integer, got {value:?}"));
    }
    let parsed = value
        .parse::<i64>()
        .map_err(|_| format!("{flag} expects an integer, got {value:?}"))?;
    Ok(json!(parsed))
}

fn parse_cli_uint(flag: &str, value: &str) -> R<Value> {
    if value.trim().is_empty() || value != value.trim() {
        return Err(format!("{flag} expects a non-negative integer, got {value:?}"));
    }
    let parsed = value
        .parse::<u64>()
        .map_err(|_| format!("{flag} expects a non-negative integer, got {value:?}"))?;
    Ok(json!(parsed))
}

fn parse_cli_float(flag: &str, value: &str) -> R<Value> {
    if value.trim().is_empty() || value != value.trim() {
        return Err(format!("{flag} expects a finite number, got {value:?}"));
    }
    let parsed = value
        .parse::<f64>()
        .map_err(|_| format!("{flag} expects a finite number, got {value:?}"))?;
    if !parsed.is_finite() {
        return Err(format!("{flag} expects a finite number, got {value:?}"));
    }
    Ok(json!(parsed))
}

/// The command line surface. `--tape-audio-repair INPUT OUTPUT [options]`
/// repairs and `--tape-audio-measure INPUT [options]` measures; both also
/// accept a JSON object as their single argument, the shape the served RPC
/// uses. `--tape-audio-measure` never writes an output file even when given a
/// JSON argument.
pub fn cli(a: &[String]) -> R<String> {
    let measure = a.get(1).is_some_and(|flag| flag == "--tape-audio-measure");
    let args = a.get(2..).unwrap_or(&[]);
    if let Some(first) = args.first() {
        if first.trim_start().starts_with('{') {
            if args.len() != 1 {
                return Err("Unexpected extra arguments after JSON request".into());
            }
            let mut object = serde_json::from_str::<serde_json::Map<String, Value>>(first)
                .map_err(|e| e.to_string())?;
            if measure {
                if object.contains_key("output") {
                    return Err(
                        "--tape-audio-measure only measures and does not accept an output path"
                            .into(),
                    );
                }
                match object.get("measure") {
                    None => {
                        object.insert("measure".into(), Value::Bool(true));
                    }
                    Some(Value::Bool(true)) => {}
                    Some(Value::Bool(false)) => {
                        return Err(
                            "--tape-audio-measure only measures and cannot run with measure set to false"
                                .into(),
                        );
                    }
                    Some(_) => return Err("measure must be true or false".into()),
                }
            }
            let result = crate::engine_cli::operation(
                "tape_audio_repair",
                &Value::Object(object).to_string(),
            )?;
            return Ok(result.to_string());
        }
    }
    let mut request = json!({ "measure": measure });
    let mut seen: BTreeSet<&'static str> = BTreeSet::new();
    let mut positional: Vec<&str> = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let raw_arg = args[index].as_str();
        if raw_arg.starts_with("--") {
            let (flag, inline_val) = match raw_arg.split_once('=') {
                Some((f, v)) => (f, Some(v)),
                None => (raw_arg, None),
            };
            let (key, parser): (&'static str, fn(&str, &str) -> R<Value>) = match flag {
                "--mains" => ("mains", |_, v| Ok(json!(v))),
                "--hum-harmonics" => ("hum_harmonics", parse_cli_int),
                "--click-threshold" => ("click_threshold", parse_cli_float),
                "--hiss-reduction" => ("hiss_reduction", parse_cli_float),
                "--pitch-strength" => ("pitch_strength", parse_cli_float),
                "--output-format" => ("output_format", |_, v| Ok(json!(v))),
                "--track" => ("track", parse_cli_uint),
                other => {
                    return Err(format!("Unknown option {other} for tape audio repair"));
                }
            };
            if !seen.insert(key) {
                return Err(format!("Duplicate option {flag} for tape audio repair"));
            }
            let value = match inline_val {
                Some(v) => v,
                None => {
                    let next = args
                        .get(index + 1)
                        .ok_or_else(|| format!("{flag} requires a value"))?;
                    index += 1;
                    next.as_str()
                }
            };
            request[key] = parser(flag, value)?;
        } else {
            positional.push(raw_arg);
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

    /// Estimate dominant tone frequency in Hz via windowed FFT + parabolic peak.
    fn dominant_hz(samples: &[f64], rate: f64) -> f64 {
        let n = samples.len().next_power_of_two().min(16384);
        let slice = &samples[..samples.len().min(n)];
        let m = slice.len();
        let mut real = vec![0.0; n];
        let mut imag = vec![0.0; n];
        for i in 0..m {
            let w = 0.5 - 0.5 * (TWO_PI * i as f64 / m as f64).cos();
            real[i] = slice[i] * w;
        }
        fft(&mut real, &mut imag);
        let mut best_bin = 1usize;
        let mut best_mag = 0.0f64;
        for k in 1..n / 2 {
            let mag = (real[k] * real[k] + imag[k] * imag[k]).sqrt();
            if mag > best_mag {
                best_mag = mag;
                best_bin = k;
            }
        }
        let mag_at = |k: usize| (real[k] * real[k] + imag[k] * imag[k]).sqrt().max(1e-30);
        let delta = if best_bin > 1 && best_bin + 1 < n / 2 {
            let lm = mag_at(best_bin - 1).ln();
            let mc = mag_at(best_bin).ln();
            let lp = mag_at(best_bin + 1).ln();
            let denom = lm - 2.0 * mc + lp;
            if denom.abs() > 1e-12 {
                (0.5 * (lm - lp) / denom).clamp(-0.5, 0.5)
            } else {
                0.0
            }
        } else {
            0.0
        };
        (best_bin as f64 + delta) * rate / n as f64
    }

    /// Measure instantaneous frequency spread (std dev in Hz) over interior
    /// zero-crossing intervals of a clean narrowband tone.
    fn freq_spread_hz(samples: &[f64], rate: f64) -> f64 {
        let margin = (0.15 * rate) as usize;
        let body = &samples[margin..samples.len().saturating_sub(margin)];
        let win = 4096usize;
        let hop = 1024usize;
        let mut freqs = Vec::new();
        let mut start = 0;
        while start + win <= body.len() {
            freqs.push(dominant_hz(&body[start..start + win], rate));
            start += hop;
        }
        if freqs.is_empty() {
            return 0.0;
        }
        let mean = freqs.iter().sum::<f64>() / freqs.len() as f64;
        (freqs.iter().map(|f| (f - mean) * (f - mean)).sum::<f64>() / freqs.len() as f64).sqrt()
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
        for i in 0..samples.len() {
            if (248..265).contains(&i) {
                continue;
            }
            assert!(
                (samples[i] - reference[i]).abs() < 1e-12,
                "Sample {i} moved outside the rebuilt run"
            );
        }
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
        let mut samples = vec![0.1; 64];
        samples[62] = 0.9;
        samples[63] = 0.95;
        let clicks = de_click(&mut samples, 0.35, 8, 6);
        assert_eq!(clicks, 1, "The end run is one impulse");
        assert!(
            (samples[62] - 0.1).abs() < 1e-12 && (samples[63] - 0.1).abs() < 1e-12,
            "The end run holds the last clean sample"
        );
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
    fn pitch_reduces_real_wow_vibrato_spread_on_997_hz() {
        let rate = 48_000.0;
        let count = 4 * 48_000;
        let mut phase = 0.0;
        let mut warped = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            let f_inst = 997.0 * (1.0 + 0.028 * (TWO_PI * 1.2 * t).sin());
            phase += TWO_PI * f_inst / rate;
            warped.push(0.4 * phase.sin());
        }
        let spread_before = freq_spread_hz(&warped, rate);
        assert!(
            spread_before > 15.0,
            "fixture must carry real vibrato spread: {spread_before}"
        );
        let repaired = repair(
            &Track {
                sample_rate: rate,
                samples: warped,
            },
            &Settings::default(),
        );
        let spread_after = freq_spread_hz(&repaired.samples, rate);
        assert!(
            spread_after < spread_before * 0.4,
            "wow/flutter spread must decrease cleanly: before {spread_before:.2} Hz -> after {spread_after:.2} Hz"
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
        assert!((cubic_sample(&signal, -3.0) - signal[0]).abs() < 1e-12);
        assert!((cubic_sample(&signal, 99.0) - signal[15]).abs() < 1e-12);
        let line: Vec<f64> = (0..16).map(|i| 0.25 + 0.125 * i as f64).collect();
        for step in 0..=60 {
            let position = step as f64 / 4.0;
            assert!(
                (cubic_sample(&line, position) - (0.25 + 0.125 * position)).abs() < 1e-9,
                "The kernel is exact on a line at {position}"
            );
        }
        assert!((cubic_sample(&line, 15.25) - line[15]).abs() < 1e-12);
        assert!((cubic_sample(&line, 16.5) - line[15]).abs() < 1e-12);
    }

    #[test]
    fn tempo_trend_holds_a_line_exactly_at_every_position() {
        let values: Vec<f64> = (0..32).map(|i| i as f64 * 1.5 - 4.0).collect();
        let trend = tempo_trend(&values, 8);
        assert_eq!(trend.len(), values.len());
        for i in 0..32 {
            let expected = i as f64 * 1.5 - 4.0;
            assert!(
                (trend[i] - expected).abs() < 1e-9,
                "The trend of a line bends at {i}: {} for {expected}",
                trend[i]
            );
        }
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
        assert_eq!(notch_hum(&mut samples, 48_000.0, 0.0, 4.0, 8), 0);
        let mut empty: Vec<f64> = Vec::new();
        assert_eq!(notch_hum(&mut empty, 48_000.0, 50.0, 4.0, 8), 0);
    }

    // ------------------------------------------------------------ hiss

    #[test]
    fn hiss_reduction_lowers_the_floor_and_keeps_the_programme() {
        let rate = 48_000.0;
        let segment = 48_000;
        let count = 4 * segment;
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
        assert!(floor.iter().all(|f| f.is_finite() && *f >= 0.0));
        let gap_before = rms_of(&samples[segment..2 * segment]);
        let gap_after = rms_of(&cleaned[segment..2 * segment]);
        assert!(
            gap_after < gap_before * 0.6,
            "The gap noise falls only from {gap_before} to {gap_after}"
        );
        let tone_before = amplitude_at(&samples[0..segment], rate, 1_000.0);
        let tone_after = amplitude_at(&cleaned[0..segment], rate, 1_000.0);
        assert!(
            (tone_after - tone_before).abs() < 0.1 * tone_before,
            "The tone moved from {tone_before} to {tone_after}"
        );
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
    fn hiss_reduction_preserves_continuous_tone_within_one_db() {
        let rate = 48_000.0;
        let count = 2 * 48_000;
        let samples = tone(count, rate, 1_000.0, 0.35);
        let repaired = repair(
            &Track {
                sample_rate: rate,
                samples: samples.clone(),
            },
            &Settings::default(),
        );
        let before = amplitude_at(&samples, rate, 1_000.0);
        let after = amplitude_at(&repaired.samples, rate, 1_000.0);
        let db = 20.0 * (after / before).log10();
        assert!(
            db.abs() < 1.0,
            "continuous 1000 Hz tone lost too much level: {db:.2} dB ({before} -> {after})"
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
        assert_eq!(cleaned, samples);
        assert!(floor.is_empty());
    }

    // ------------------------------------------------------------ fourier

    #[test]
    fn the_transform_of_a_single_tone_peaks_at_its_bin() {
        let frame = 256;
        let mut real = vec![0.0; frame];
        let mut imag = vec![0.0; frame];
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
        assert_eq!(best.0, 10);
        assert!((best.1 - frame as f64 / 2.0).abs() < 1e-6);
        let mirror =
            (real[frame - 10] * real[frame - 10] + imag[frame - 10] * imag[frame - 10]).sqrt();
        assert!((mirror - best.1).abs() < 1e-6);
    }

    #[test]
    fn the_transform_of_a_constant_is_its_length_at_dc() {
        let mut real = vec![1.0; 64];
        let mut imag = vec![0.0; 64];
        fft(&mut real, &mut imag);
        assert!((real[0] - 64.0).abs() < 1e-9);
        for bin in 1..64 {
            assert!((real[bin] * real[bin] + imag[bin] * imag[bin]).sqrt() < 1e-9);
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
                (real[i] - original.0[i]).abs() < 1e-9 && (imag[i] - original.1[i]).abs() < 1e-9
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
        let hum_before = amplitude_at(&samples, rate, 50.0);
        let hum_after = amplitude_at(&repaired.samples, rate, 50.0);
        assert!(
            hum_after < hum_before * 0.2,
            "The hum holds {hum_before} before and {hum_after} after"
        );
        let tone_before = amplitude_at(&samples[0..segment], rate, 1_000.0);
        let tone_after = amplitude_at(&repaired.samples[0..segment], rate, 1_000.0);
        assert!(
            (tone_after - tone_before).abs() < 0.12 * tone_before,
            "The tone moved from {tone_before} to {tone_after}"
        );
    }

    #[test]
    fn repair_with_60_hz_hum_does_not_shift_gapped_tone_pitch_or_destroy_level() {
        let rate = 48_000.0;
        let segment = 48_000;
        let count = 4 * segment;
        let mut samples = Vec::with_capacity(count);
        for i in 0..count {
            let t = i as f64 / rate;
            let on = (i / segment) % 2 == 0;
            let mut value = 0.25 * (TWO_PI * 60.0 * t).sin() + 0.05 * noise(i as u64);
            if on {
                value += 0.3 * (TWO_PI * 1_000.0 * t).sin();
            }
            samples.push(value);
        }
        let repaired = repair(
            &Track {
                sample_rate: rate,
                samples: samples.clone(),
            },
            &Settings::default(),
        );
        assert_eq!(repaired.report.hum_hz, 60.0);
        assert!(
            repaired.report.pitch_max_shift < 2.0,
            "steady gapped bursts must not drift: shift={}",
            repaired.report.pitch_max_shift
        );
        let before = amplitude_at(&samples[4_000..segment - 4_000], rate, 1_000.0);
        let after = amplitude_at(&repaired.samples[4_000..segment - 4_000], rate, 1_000.0);
        let db = 20.0 * (after / before).log10();
        assert!(
            db.abs() < 1.0,
            "gapped 1000 Hz tone lost too much level: {db:.2} dB ({before} -> {after})"
        );
        let measured_hz = dominant_hz(&repaired.samples[4_000..segment - 4_000], rate);
        let cents = 1200.0 * (measured_hz / 1_000.0).log2();
        assert!(
            cents.abs() < 5.0,
            "60 Hz hum shifted pitch by {cents:.2} cents ({measured_hz:.2} Hz)"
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
        assert_eq!(repaired.report.hum_hz, 60.0);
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
    fn mains_choice_validates_strictly() {
        assert_eq!(Mains::default(), Mains::Measured);
        assert_eq!(Mains::Measured.label(), "measured");
        assert_eq!(Mains::Fifty.label(), "fifty");
        assert_eq!(Mains::Sixty.label(), "sixty");
        assert_eq!(mains_choice(&json!("auto")), Ok(Mains::Measured));
        assert_eq!(mains_choice(&json!("50")), Ok(Mains::Fifty));
        assert_eq!(mains_choice(&json!("60")), Ok(Mains::Sixty));
        for bad in [
            json!("96"),
            json!(""),
            json!("   "),
            json!(null),
            json!(60),
            json!(2),
            json!(true),
        ] {
            assert!(mains_choice(&bad).is_err(), "must reject {bad}");
        }
    }

    #[test]
    fn strict_validation_rejects_bad_types_ranges_and_unknown_fields() {
        for bad in [
            json!({"bogus_field": 1}),
            json!({"action": "repair"}),
            json!({"hum_harmonics": 0}),
            json!({"hum_harmonics": 13}),
            json!({"hum_harmonics": 4.5}),
            json!({"hum_harmonics": "8"}),
            json!({"hum_harmonics": null}),
            json!({"click_threshold": 0.0}),
            json!({"click_threshold": -0.1}),
            json!({"click_threshold": 1.1}),
            json!({"click_threshold": ""}),
            json!({"hiss_reduction": -0.5}),
            json!({"hiss_reduction": 6.5}),
            json!({"hiss_reduction": null}),
            json!({"pitch_strength": -0.1}),
            json!({"pitch_strength": 1.2}),
            json!({"pitch_strength": "0.5"}),
            json!({"output_format": ""}),
            json!({"output_format": "   "}),
            json!({"output_format": null}),
            json!({"output_format": "mp3"}),
            json!({"track": -1}),
            json!({"track": 1.5}),
            json!({"track": "0"}),
            json!({"measure": "true"}),
            json!({"measure": 1}),
            json!({"measure": null}),
            json!({"measure": true, "output": "/tmp/nope.wav"}),
            json!({"source": ""}),
            json!({"source": "   "}),
            json!({"source": null}),
        ] {
            let map = bad.as_object().unwrap();
            assert!(
                validate_request_fields(map).is_err(),
                "validate_request_fields must reject {bad}"
            );
        }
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
