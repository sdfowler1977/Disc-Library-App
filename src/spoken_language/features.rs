//! Per-frame acoustic features for the spoken-language detector.
//!
//! Every frame is measured the same way: a short energy contour, a spectral
//! shape summary, a formant track read from the cepstral envelope and a
//! pitch estimate. The features are raw measurements only; the language
//! models in [`super::models`] interpret them.

use super::dsp;

/// Number of mel bands used for the spectral shape summary.
pub const MEL_BANDS: usize = 26;

/// Lowest band edge of the spectral shape summary.
const MEL_LOW_HZ: f64 = 300.0;

/// Highest band edge of the spectral shape summary.
const MEL_HIGH_HZ: f64 = 7_800.0;

/// Formants tracked per frame.
pub const FORMAT_COUNT: usize = 4;

/// Lowest frequency the formant tracker looks at.
const FORMANT_LOW_HZ: f64 = 200.0;

/// Highest frequency the formant tracker looks at.
const FORMANT_HIGH_HZ: f64 = 7_800.0;

/// Strength of the first order pre-emphasis, used by the alternative
/// front end the fitting tool compares against.
const PRE_EMPHASIS: f64 = 0.97;

/// Normalized autocorrelation above which a frame is read as carrying a
/// pitch. Noise never reaches it, so a noisy frame reports no pitch rather
/// than the strongest of its accidental correlations.
const PITCH_STRENGTH: f64 = 0.35;

/// Frame energy below which the pitch search is skipped.
const PITCH_FLOOR_DB: f64 = -60.0;

/// The shaping the spectrum gets before the formants are read from it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrontEnd {
    /// The twice-differenced frame. It cancels the falling tilt of the
    /// glottal source and leaves the vocal tract standing on a level
    /// spectrum, which is the spectrum the formant tracker can read.
    DoubleDifference,
    /// The frame with a first order pre-emphasis.
    PreEmphasis,
    /// The frame as it was measured.
    Plain,
}

impl FrontEnd {
    /// The name the front end is written down under in the model data.
    #[cfg(test)]
    pub fn name(self) -> &'static str {
        match self {
            FrontEnd::DoubleDifference => "double_difference",
            FrontEnd::PreEmphasis => "pre_emphasis",
            FrontEnd::Plain => "plain",
        }
    }

    /// The front end a name stands for.
    pub fn from_name(name: &str) -> Option<FrontEnd> {
        match name {
            "double_difference" => Some(FrontEnd::DoubleDifference),
            "pre_emphasis" => Some(FrontEnd::PreEmphasis),
            "plain" => Some(FrontEnd::Plain),
            _ => None,
        }
    }
}

/// Measurements taken from one analysis window.
#[derive(Clone, Debug)]
pub struct FrameFeatures {
    /// Offset of the window from the start of the signal in milliseconds.
    pub time_ms: u64,
    /// Frame energy in decibels relative to full scale.
    pub energy_db: f64,
    /// Zero crossings per second.
    pub zcr: f64,
    /// Spectral flatness between zero (a pure tone) and one (white noise).
    pub flatness: f64,
    /// Spectral centroid in hertz.
    pub centroid_hz: f64,
    /// Strength of the strongest pitch harmonic, between zero and one.
    pub voicing: f64,
    /// Fundamental frequency in hertz, zero when no pitch was found.
    pub f0_hz: f64,
    /// Tracked formants in hertz, zero when the frame had no formant.
    pub formants: [f64; FORMAT_COUNT],
    /// Logarithmic band energies, one per mel band.
    pub mel: Vec<f64>,
}

impl FrameFeatures {
    /// Formant `index`, or zero when the frame did not carry one.
    pub fn formant(&self, index: usize) -> f64 {
        self.formants.get(index).copied().unwrap_or(0.0)
    }
}

/// Frames extracted from one signal.
pub struct FrameSet {
    /// The measured frames in time order.
    pub frames: Vec<FrameFeatures>,
}

/// The front end the detector measures through.
///
/// The language models were measured through one front end, and the
/// detector has to measure through the same one, so the choice is
/// written down beside the models rather than repeated here.
pub fn front_end() -> FrontEnd {
    FrontEnd::from_name(super::model_data::FRONT_END).unwrap_or(FrontEnd::DoubleDifference)
}

/// Extract the per-frame features of a mono signal.
pub fn extract(samples: &[f64], rate: u32) -> FrameSet {
    extract_with(samples, rate, front_end())
}

/// Extract the per-frame features of a mono signal through a chosen front
/// end.
pub fn extract_with(samples: &[f64], rate: u32, front_end: FrontEnd) -> FrameSet {
    let rate = rate.max(1);
    let frame_len = ((dsp::FRAME_MS as f64 * f64::from(rate)) / 1000.0).round() as usize;
    let hop = ((dsp::HOP_MS as f64 * f64::from(rate)) / 1000.0).round() as usize;
    let pitch_len = ((dsp::PITCH_MS as f64 * f64::from(rate)) / 1000.0).round() as usize;
    let frame_len = frame_len.max(64);
    let hop = hop.max(1);
    let window = dsp::hann(frame_len);
    let fft_size = dsp::next_power_of_two(frame_len * 2);
    let edges = dsp::mel_edges(MEL_BANDS, rate, MEL_LOW_HZ, MEL_HIGH_HZ);
    let min_lag = (f64::from(rate) / dsp::MAX_F0_HZ).floor() as usize;
    let max_lag = (f64::from(rate) / dsp::MIN_F0_HZ).ceil() as usize;
    let pitch_size = dsp::next_power_of_two(pitch_len * 2);

    let total = if samples.len() < frame_len {
        0
    } else {
        (samples.len() - frame_len) / hop + 1
    };
    let mut frames = Vec::with_capacity(total);
    for index in 0..total {
        let start = index * hop;
        let frame = &samples[start..start + frame_len];
        frames.push(measure(
            frame,
            &window,
            fft_size,
            &edges,
            rate,
            samples,
            start,
            pitch_len,
            pitch_size,
            min_lag,
            max_lag,
            front_end,
        ));
    }
    FrameSet { frames }
}

#[allow(clippy::too_many_arguments)]
fn measure(
    frame: &[f64],
    window: &[f64],
    fft_size: usize,
    edges: &[f64],
    rate: u32,
    samples: &[f64],
    start: usize,
    pitch_len: usize,
    pitch_size: usize,
    min_lag: usize,
    max_lag: usize,
    front_end: FrontEnd,
) -> FrameFeatures {
    let mut energy = 0.0;
    let mut crossings = 0usize;
    for (index, value) in frame.iter().enumerate() {
        energy += value * value;
        if index > 0 && (*value >= 0.0) != (frame[index - 1] >= 0.0) {
            crossings += 1;
        }
    }
    let mean_square = energy / frame.len().max(1) as f64;
    let energy_db = 10.0 * mean_square.max(1e-12).log10();
    let zcr = crossings as f64 * f64::from(rate) / frame.len().max(1) as f64;

    let windowed: Vec<f64> = frame
        .iter()
        .zip(window.iter())
        .map(|(value, weight)| value * weight)
        .collect();
    let power = dsp::power_spectrum(&windowed, fft_size);
    let bin_hz = f64::from(rate) / fft_size as f64;

    let mut total_power = 0.0;
    let mut weighted = 0.0;
    let mut log_sum = 0.0;
    let mut log_count = 0usize;
    for (bin, value) in power.iter().enumerate().skip(1) {
        let frequency = bin as f64 * bin_hz;
        if frequency < 60.0 {
            continue;
        }
        total_power += value;
        weighted += frequency * value;
        log_sum += value.max(1e-20).ln();
        log_count += 1;
    }
    let centroid_hz = if total_power > 0.0 {
        weighted / total_power
    } else {
        0.0
    };
    let flatness = if total_power > 0.0 && log_count > 0 {
        (log_sum / log_count as f64).exp() / (total_power / log_count as f64)
    } else {
        0.0
    }
    .clamp(0.0, 1.0);

    let shaped = shape(&windowed, front_end);
    let envelope = dsp::cepstral_envelope(&shaped, rate, fft_size, dsp::CEPSTRAL_LIFTER);
    let peaks = dsp::envelope_peaks(&envelope, FORMANT_LOW_HZ, FORMANT_HIGH_HZ);
    let formants = select_formants(&peaks);

    let (voicing, f0_hz) = if energy_db > PITCH_FLOOR_DB {
        pitch(
            samples,
            start,
            pitch_len,
            pitch_size,
            min_lag,
            max_lag,
            rate,
        )
    } else {
        (0.0, 0.0)
    };

    let mel = mel_energies(&power, bin_hz, edges);

    FrameFeatures {
        time_ms: (start as f64 * 1000.0 / f64::from(rate)).round() as u64,
        energy_db,
        zcr,
        flatness,
        centroid_hz,
        voicing,
        f0_hz,
        formants,
        mel,
    }
}

/// Shape the windowed frame before the spectrum is read.
fn shape(windowed: &[f64], front_end: FrontEnd) -> Vec<f64> {
    match front_end {
        FrontEnd::DoubleDifference => dsp::double_difference(windowed),
        FrontEnd::PreEmphasis => pre_emphasised(windowed),
        FrontEnd::Plain => windowed.to_vec(),
    }
}

/// Pick the formants out of the peaks of the spectral envelope.
///
/// The first formant is the strongest peak of the first band, and every
/// later formant is the strongest peak above the one before it. A frame
/// that holds no peak in a band reports no formant there.
fn select_formants(peaks: &[(f64, f64)]) -> [f64; FORMAT_COUNT] {
    let mut formants = [0.0f64; FORMAT_COUNT];
    let mut floor = FORMANT_LOW_HZ;
    for index in 0..FORMAT_COUNT {
        let ceiling = match index {
            0 => 1_000.0,
            1 => 2_800.0,
            2 => 3_400.0,
            _ => 6_000.0,
        };
        let mut best: Option<(f64, f64)> = None;
        for (frequency, strength) in peaks {
            if *frequency <= floor || *frequency > ceiling {
                continue;
            }
            match best {
                Some((_, current)) if current >= *strength => {}
                _ => best = Some((*frequency, *strength)),
            }
        }
        match best {
            Some((frequency, _)) => {
                formants[index] = frequency;
                floor = frequency + 250.0;
            }
            None => break,
        }
    }
    formants
}

/// First order pre-emphasis of a windowed frame.
fn pre_emphasised(windowed: &[f64]) -> Vec<f64> {
    let mut out = windowed.to_vec();
    for index in (1..out.len()).rev() {
        out[index] = windowed[index] - PRE_EMPHASIS * windowed[index - 1];
    }
    out
}

fn mel_energies(power: &[f64], bin_hz: f64, edges: &[f64]) -> Vec<f64> {
    let mut out = Vec::with_capacity(edges.len().saturating_sub(1));
    for band in 0..edges.len().saturating_sub(1) {
        let low = edges[band];
        let high = edges[band + 1];
        let centre = (low + high) / 2.0;
        let mut sum = 0.0;
        let first = (low / bin_hz).floor() as usize;
        let last = ((high / bin_hz).ceil() as usize).min(power.len().saturating_sub(1));
        for bin in first..=last {
            let frequency = bin as f64 * bin_hz;
            let weight = if frequency < centre {
                (frequency - low) / (centre - low).max(1e-9)
            } else {
                (high - frequency) / (high - centre).max(1e-9)
            };
            if weight <= 0.0 {
                continue;
            }
            sum += power[bin] * weight;
        }
        out.push(sum.max(1e-20).ln());
    }
    out
}

fn pitch(
    samples: &[f64],
    start: usize,
    pitch_len: usize,
    pitch_size: usize,
    min_lag: usize,
    max_lag: usize,
    rate: u32,
) -> (f64, f64) {
    if start + pitch_len > samples.len() {
        return (0.0, 0.0);
    }
    let slice = &samples[start..start + pitch_len];
    let mean = slice.iter().sum::<f64>() / slice.len().max(1) as f64;
    let window = dsp::hann(slice.len());
    let windowed: Vec<f64> = slice
        .iter()
        .zip(window.iter())
        .map(|(value, weight)| (value - mean) * weight)
        .collect();
    let correlation = dsp::autocorrelation_fft(&windowed, pitch_size);
    let mut best_lag = 0usize;
    let mut best = 0.0f64;
    for lag in min_lag..=max_lag.min(correlation.len().saturating_sub(1)) {
        let value = correlation[lag];
        if value > best {
            best = value;
            best_lag = lag;
        }
    }
    if best_lag == 0 || best <= 0.0 {
        return (0.0, 0.0);
    }
    // Refine the lag with the neighbouring samples so the pitch does not
    // jump between whole-sample steps.
    let previous = if best_lag > 0 {
        correlation[best_lag - 1]
    } else {
        0.0
    };
    let next = correlation.get(best_lag + 1).copied().unwrap_or(0.0);
    let denominator = previous - 2.0 * best + next;
    let offset = if denominator.abs() > 1e-12 {
        (0.5 * (previous - next) / denominator).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let lag = best_lag as f64 + offset;
    let f0 = if lag > 0.0 {
        f64::from(rate) / lag
    } else {
        0.0
    };
    let strength = best.clamp(0.0, 1.0);
    if f0 < dsp::MIN_F0_HZ || f0 > dsp::MAX_F0_HZ || strength < PITCH_STRENGTH {
        return (strength, 0.0);
    }
    (strength, f0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_tone_measures_its_own_pitch_and_centroid() {
        let rate = 16_000u32;
        let frequency = 220.0;
        let samples: Vec<f64> = (0..rate * 2)
            .map(|i| 0.4 * (2.0 * std::f64::consts::PI * frequency * i as f64 / f64::from(rate)).sin())
            .collect();
        let set = extract(&samples, rate);
        assert!(set.frames.len() > 50);
        let steady = &set.frames[40..60];
        for frame in steady {
            assert!((frame.f0_hz - frequency).abs() < 6.0, "f0 {}", frame.f0_hz);
            assert!((frame.centroid_hz - frequency).abs() < 60.0, "centroid {}", frame.centroid_hz);
            assert!(frame.voicing > 0.5, "voicing {}", frame.voicing);
        }
    }

    #[test]
    fn silence_measures_no_pitch_and_low_energy() {
        let rate = 16_000u32;
        let samples = vec![0.0f64; rate as usize];
        let set = extract(&samples, rate);
        for frame in &set.frames {
            assert_eq!(frame.f0_hz, 0.0);
            assert!(frame.energy_db < -100.0);
        }
    }

    #[test]
    fn noise_measures_high_flatness_and_no_pitch() {
        let rate = 16_000u32;
        let mut seed = 0x5eed_1234u64;
        let samples: Vec<f64> = (0..rate as usize)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 33) as f64 / (1u64 << 31) as f64) - 1.0
            })
            .collect();
        let set = extract(&samples, rate);
        let middle = &set.frames[20..40];
        for frame in middle {
            assert!(frame.flatness > 0.25, "flatness {}", frame.flatness);
            assert!(frame.f0_hz == 0.0);
        }
    }
}
