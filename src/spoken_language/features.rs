//! Per-frame acoustic features for the spoken-language detector.
//!
//! Every frame produces a short energy contour, spectral shape summary,
//! pitch estimate, formant track on active frames, and a 32-band overlapping
//! log-mel filterbank vector used directly by the acoustic network.

use super::dsp;
use super::network::NETWORK_MEL_BANDS;

/// Number of mel bands used for the spectral shape summary and acoustic encoder.
pub const MEL_BANDS: usize = NETWORK_MEL_BANDS;

/// Lowest band edge of the log-mel filterbank in hertz.
pub const MEL_LOW_HZ: f64 = 80.0;

/// Highest band edge of the log-mel filterbank in hertz.
pub const MEL_HIGH_HZ: f64 = 7_600.0;

/// Formants tracked per frame.
pub const FORMAT_COUNT: usize = 4;

/// Lowest frequency the formant tracker looks at.
const FORMANT_LOW_HZ: f64 = 200.0;

/// Highest frequency the formant tracker looks at.
const FORMANT_HIGH_HZ: f64 = 7_600.0;

/// First-order pre-emphasis coefficient applied before windowing.
const PRE_EMPHASIS: f64 = 0.97;

/// Normalized autocorrelation above which a frame is read as carrying a pitch.
const PITCH_STRENGTH: f64 = 0.35;

/// Frame energy below which pitch and formant tracking are skipped.
const ACTIVE_FLOOR_DB: f64 = -60.0;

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
    /// Compact single-precision log-mel vector matching the acoustic encoder.
    pub mel_f32: [f32; MEL_BANDS],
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

/// Precomputed sparse triangular filterbank weights for one mel band.
struct MelFilter {
    first_bin: usize,
    weights: Vec<f64>,
}

/// Extract per-frame features using the default multicore CPU worker budget.
#[allow(dead_code)]
pub fn extract(samples: &[f64], rate: u32) -> FrameSet {
    let workers = super::resolve_workers(0, None);
    extract_parallel(samples, rate, workers)
}

/// Extract per-frame features across `workers` CPU threads with deterministic
/// time-ordered frame assembly.
pub fn extract_parallel(samples: &[f64], rate: u32, workers: usize) -> FrameSet {
    extract_with_cancel(samples, rate, workers, None)
}

pub(super) fn extract_with_cancel(
    samples: &[f64],
    rate: u32,
    workers: usize,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> FrameSet {
    let cancelled = || cancel.is_some_and(|flag| flag.load(std::sync::atomic::Ordering::Acquire));
    let rate = rate.max(1);
    let frame_len = ((dsp::FRAME_MS as f64 * f64::from(rate)) / 1000.0).round() as usize;
    let hop = ((dsp::HOP_MS as f64 * f64::from(rate)) / 1000.0).round() as usize;
    let pitch_len = ((dsp::PITCH_MS as f64 * f64::from(rate)) / 1000.0).round() as usize;
    let frame_len = frame_len.max(64);
    let hop = hop.max(1);
    let window = dsp::hann(frame_len);
    let pitch_window = dsp::hann(pitch_len.max(1));
    let fft_size = dsp::next_power_of_two(frame_len);
    let filters = build_mel_filters(MEL_BANDS, rate, fft_size, MEL_LOW_HZ, MEL_HIGH_HZ);
    let min_lag = (f64::from(rate) / dsp::MAX_F0_HZ).floor() as usize;
    let max_lag = (f64::from(rate) / dsp::MIN_F0_HZ).ceil() as usize;
    let pitch_size = dsp::next_power_of_two(pitch_len * 2);

    let total = if samples.len() < frame_len {
        0
    } else {
        (samples.len() - frame_len) / hop + 1
    };
    if total == 0 {
        return FrameSet { frames: Vec::new() };
    }

    let worker_count = workers.max(1).min(total);
    if worker_count == 1 || (cancel.is_none() && total < 64) {
        let mut frames = Vec::with_capacity(total);
        for index in 0..total {
            if cancelled() {
                break;
            }
            let start = index * hop;
            let frame = &samples[start..start + frame_len];
            frames.push(measure(
                frame,
                &window,
                &pitch_window,
                fft_size,
                &filters,
                rate,
                samples,
                start,
                pitch_len,
                pitch_size,
                min_lag,
                max_lag,
            ));
        }
        return FrameSet { frames };
    }

    let chunk_size = total / worker_count;
    let remainder = total % worker_count;
    let chunks: Vec<Vec<FrameFeatures>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(worker_count);
        for worker in 0..worker_count {
            let start_idx = worker * chunk_size + worker.min(remainder);
            let end_idx = start_idx + chunk_size + usize::from(worker < remainder);
            let window_ref = &window;
            let pitch_window_ref = &pitch_window;
            let filters_ref = &filters;
            handles.push(scope.spawn(move || {
                let mut local = Vec::with_capacity(end_idx - start_idx);
                for index in start_idx..end_idx {
                    if cancelled() {
                        break;
                    }
                    let start = index * hop;
                    let frame = &samples[start..start + frame_len];
                    local.push(measure(
                        frame,
                        window_ref,
                        pitch_window_ref,
                        fft_size,
                        filters_ref,
                        rate,
                        samples,
                        start,
                        pitch_len,
                        pitch_size,
                        min_lag,
                        max_lag,
                    ));
                }
                local
            }));
        }
        handles
            .into_iter()
            .map(|handle| handle.join().expect("feature extraction worker panicked"))
            .collect()
    });

    let mut frames = Vec::with_capacity(total);
    for chunk in chunks {
        frames.extend(chunk);
    }
    FrameSet { frames }
}

/// Build overlapping triangular mel filterbank weights spanning `low_hz..=high_hz`.
fn build_mel_filters(
    bands: usize,
    rate: u32,
    fft_size: usize,
    low_hz: f64,
    high_hz: f64,
) -> Vec<MelFilter> {
    let edges = dsp::mel_edges(bands + 1, rate, low_hz, high_hz);
    let bin_hz = f64::from(rate) / fft_size as f64;
    let max_bin = fft_size / 2;
    let mut filters = Vec::with_capacity(bands);
    for b in 0..bands {
        let left = edges[b];
        let centre = edges[b + 1];
        let right = edges[b + 2];
        let first_bin = ((left / bin_hz).floor() as usize).min(max_bin);
        let last_bin = ((right / bin_hz).ceil() as usize).min(max_bin);
        let mut weights = Vec::with_capacity(last_bin.saturating_sub(first_bin) + 1);
        for bin in first_bin..=last_bin {
            let freq = bin as f64 * bin_hz;
            let w = if freq > left && freq < centre {
                (freq - left) / (centre - left).max(1e-9)
            } else if freq >= centre && freq < right {
                (right - freq) / (right - centre).max(1e-9)
            } else {
                0.0
            };
            weights.push(w);
        }
        filters.push(MelFilter { first_bin, weights });
    }
    filters
}

#[allow(clippy::too_many_arguments)]
fn measure(
    frame: &[f64],
    window: &[f64],
    pitch_window: &[f64],
    fft_size: usize,
    filters: &[MelFilter],
    rate: u32,
    samples: &[f64],
    start: usize,
    pitch_len: usize,
    pitch_size: usize,
    min_lag: usize,
    max_lag: usize,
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

    // Pre-emphasis before Hann windowing for exact match with the acoustic encoder.
    let mut pre_windowed = vec![0.0; frame.len()];
    for index in 1..frame.len() {
        pre_windowed[index] = (frame[index] - PRE_EMPHASIS * frame[index - 1]) * window[index];
    }
    let pre_power = dsp::power_spectrum(&pre_windowed, fft_size);
    let (mel, mel_f32) = apply_mel_filters(&pre_power, filters);

    // Un-emphasized windowed spectrum for centroid and spectral flatness.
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

    let (voicing, f0_hz, formants) = if energy_db > ACTIVE_FLOOR_DB {
        let (v, f0) = pitch(
            samples,
            start,
            pitch_len,
            pitch_size,
            pitch_window,
            min_lag,
            max_lag,
            rate,
        );
        let formants = if v >= 0.25 && flatness <= 0.30 {
            let envelope = dsp::cepstral_envelope(&pre_windowed, rate, fft_size, dsp::CEPSTRAL_LIFTER);
            let peaks = dsp::envelope_peaks(&envelope, FORMANT_LOW_HZ, FORMANT_HIGH_HZ);
            select_formants(&peaks)
        } else {
            [0.0; FORMAT_COUNT]
        };
        (v, f0, formants)
    } else {
        (0.0, 0.0, [0.0; FORMAT_COUNT])
    };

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
        mel_f32,
    }
}

fn apply_mel_filters(power: &[f64], filters: &[MelFilter]) -> (Vec<f64>, [f32; MEL_BANDS]) {
    let mut mel = Vec::with_capacity(MEL_BANDS);
    let mut mel_f32 = [0.0f32; MEL_BANDS];
    for (band, filter) in filters.iter().enumerate().take(MEL_BANDS) {
        let mut sum = 0.0;
        for (offset, weight) in filter.weights.iter().enumerate() {
            if *weight > 0.0 {
                sum += power[filter.first_bin + offset] * *weight;
            }
        }
        let logged = sum.max(1e-10).ln();
        mel.push(logged);
        mel_f32[band] = logged as f32;
    }
    (mel, mel_f32)
}

/// Pick formants out of the peaks of the spectral envelope.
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

#[allow(clippy::too_many_arguments)]
fn pitch(
    samples: &[f64],
    start: usize,
    pitch_len: usize,
    pitch_size: usize,
    window: &[f64],
    min_lag: usize,
    max_lag: usize,
    rate: u32,
) -> (f64, f64) {
    if start + pitch_len > samples.len() {
        return (0.0, 0.0);
    }
    let slice = &samples[start..start + pitch_len];
    let mean = slice.iter().sum::<f64>() / slice.len().max(1) as f64;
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
            assert_eq!(frame.f0_hz, 0.0);
        }
    }

    #[test]
    fn parallel_extraction_matches_single_threaded_extraction_bit_for_bit() {
        let rate = 16_000u32;
        let samples: Vec<f64> = (0..rate * 2)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                0.35 * (2.0 * std::f64::consts::PI * 190.0 * t).sin()
                    + 0.15 * (2.0 * std::f64::consts::PI * 950.0 * t).sin()
            })
            .collect();
        let serial = extract_parallel(&samples, rate, 1);
        let parallel = extract_parallel(&samples, rate, 4);
        assert_eq!(serial.frames.len(), parallel.frames.len());
        for (a, b) in serial.frames.iter().zip(parallel.frames.iter()) {
            assert_eq!(a.time_ms, b.time_ms);
            assert_eq!(a.energy_db.to_bits(), b.energy_db.to_bits());
            assert_eq!(a.mel_f32, b.mel_f32);
        }
    }
}
