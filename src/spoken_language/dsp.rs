//! Signal math behind the spoken-language detector: band-limited resampling,
//! windowing, power spectra, autocorrelation, linear prediction and the
//! robust location statistics the scoring stage relies on.

use std::f64::consts::PI;

/// Every spoken-language measurement runs at this rate. Wideband speech
/// measurements (the first two formants, fricative centroids) stay well
/// inside 8 kHz, so a 16 kHz analysis rate keeps the detail that separates
/// languages without carrying movie-rate audio through the pipeline.
pub const ANALYSIS_RATE: u32 = 16_000;

/// Analysis window length in milliseconds.
pub const FRAME_MS: u32 = 25;

/// Hop between analysis windows in milliseconds.
pub const HOP_MS: u32 = 10;

/// Pitch window length in milliseconds. Two periods of the lowest tracked
/// voice fundamental fit inside it.
pub const PITCH_MS: u32 = 40;

/// Lowest voice fundamental the pitch tracker follows.
pub const MIN_F0_HZ: f64 = 60.0;

/// Highest voice fundamental the pitch tracker follows.
pub const MAX_F0_HZ: f64 = 400.0;

/// A Hann window of `n` points.
pub fn hann(n: usize) -> Vec<f64> {
    if n <= 1 {
        return vec![1.0; n.max(1)];
    }
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * i as f64 / (n - 1) as f64).cos())
        .collect()
}

/// Mix interleaved samples down to one channel.
pub fn to_mono(samples: &[f32], channels: usize) -> Vec<f64> {
    let channels = channels.max(1);
    if channels == 1 {
        return samples.iter().map(|&s| f64::from(s)).collect();
    }
    let frames = samples.len() / channels;
    let mut mono = Vec::with_capacity(frames);
    for frame in samples.chunks_exact(channels) {
        let sum: f64 = frame.iter().map(|&s| f64::from(s)).sum();
        mono.push(sum / channels as f64);
    }
    mono
}

/// Band-limited resampling with a windowed sinc kernel.
///
/// The kernel cutoff follows the smaller of the two rates, so downsampling
/// low-passes before it decimates and no alias energy folds back into the
/// speech band the formant tracker reads.
pub fn resample(input: &[f64], from: u32, to: u32) -> Vec<f64> {
    if from == to || from == 0 || to == 0 {
        return input.to_vec();
    }
    if input.is_empty() {
        return Vec::new();
    }
    let ratio = f64::from(to) / f64::from(from);
    // The kernel is a sinc whose zero crossings sit at the new Nyquist, so a
    // downsampling kernel is scaled by the ratio and an upsampling kernel
    // keeps the full band. The limit of the kernel at zero distance is that
    // same scale, which is what keeps the passband flat.
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    resample_range(input, from, to, 0..out_len)
}

/// Evaluate only the requested output clocks, with the same filter context
/// on either side of each worker boundary as a single continuous pass.
pub(crate) fn resample_range(input: &[f64], from: u32, to: u32, range: std::ops::Range<usize>) -> Vec<f64> {
    if from == to {
        return input[range].to_vec();
    }
    let ratio = f64::from(to) / f64::from(from);
    let cutoff = if ratio < 1.0 { ratio } else { 1.0 };
    let half = 16i64;
    let mut out = Vec::with_capacity(range.len());
    for n in range {
        let center = (n as f64 + 0.5) / ratio - 0.5;
        let start = (center - half as f64).ceil() as i64;
        let end = (center + half as f64).floor() as i64;
        let mut acc = 0.0;
        let mut weight = 0.0;
        for k in start..=end {
            if k < 0 || k >= input.len() as i64 {
                continue;
            }
            let x = k as f64 - center;
            let sinc = if x.abs() < 1e-9 {
                cutoff
            } else {
                (PI * cutoff * x).sin() / (PI * x)
            };
            let window = 0.5 + 0.5 * (PI * x / half as f64).cos();
            let tap = sinc * window;
            acc += input[k as usize] * tap;
            weight += tap;
        }
        out.push(if weight.abs() > 1e-9 { acc / weight } else { 0.0 });
    }
    out
}

/// In-place iterative radix-2 fast Fourier transform.
pub fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    if n < 2 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let ang = 2.0 * PI / len as f64;
        let (wr, wi) = (ang.cos(), ang.sin());
        let mut i = 0usize;
        while i < n {
            let (mut cr, mut ci) = (1.0f64, 0.0f64);
            for k in 0..len / 2 {
                let ur = re[i + k];
                let ui = im[i + k];
                let br = re[i + k + len / 2];
                let bi = im[i + k + len / 2];
                let vr = br * cr - bi * ci;
                let vi = br * ci + bi * cr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
                let next_re = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = next_re;
            }
            i += len;
        }
        len <<= 1;
    }
}

/// In-place inverse fast Fourier transform.
pub fn ifft(re: &mut [f64], im: &mut [f64]) {
    for value in im.iter_mut() {
        *value = -*value;
    }
    fft(re, im);
    let n = re.len().max(1) as f64;
    for value in re.iter_mut() {
        *value /= n;
    }
    for value in im.iter_mut() {
        *value = -*value / n;
    }
}

/// Smallest power of two that holds `n` samples.
pub fn next_power_of_two(n: usize) -> usize {
    let mut size = 1usize;
    while size < n {
        size <<= 1;
    }
    size
}

/// Power spectrum of a real frame, zero padded to `size`.
///
/// Returns `size / 2 + 1` bins.
pub fn power_spectrum(frame: &[f64], size: usize) -> Vec<f64> {
    let size = size.max(2);
    let mut re = vec![0.0; size];
    let mut im = vec![0.0; size];
    let n = frame.len().min(size);
    re[..n].copy_from_slice(&frame[..n]);
    fft(&mut re, &mut im);
    (0..=size / 2)
        .map(|k| re[k] * re[k] + im[k] * im[k])
        .collect()
}

/// Normalized autocorrelation through the transform, used for the pitch
/// tracker where a long window would otherwise cost too many multiplies.
pub fn autocorrelation_fft(frame: &[f64], size: usize) -> Vec<f64> {
    let size = size.max(frame.len() * 2).max(2);
    let mut re = vec![0.0; size];
    let mut im = vec![0.0; size];
    let n = frame.len().min(size);
    re[..n].copy_from_slice(&frame[..n]);
    fft(&mut re, &mut im);
    for k in 0..size {
        let power = re[k] * re[k] + im[k] * im[k];
        re[k] = power;
        im[k] = 0.0;
    }
    ifft(&mut re, &mut im);
    let zero = if re[0].abs() > 1e-12 { re[0] } else { 1.0 };
    re.iter().map(|value| value / zero).collect()
}

/// Cepstral lifter length in quefrency bins.
///
/// The lifter keeps the low quefrencies, which carry the shape of the
/// vocal tract, and drops the high ones, which carry the pitch ripple of
/// the glottis.
pub const CEPSTRAL_LIFTER: usize = 40;

/// Lowest frequency the glottal source slope is modelled over.
///
/// The slope of the source runs at twelve decibels per octave, so it
/// cannot be taken to the bottom of the spectrum without the gain there
/// running away. A real voice carries nothing below this floor that the
/// formant tracker needs.
#[cfg(test)]
const TILT_FLOOR_HZ: f64 = 50.0;

/// Twice-differenced copy of a frame.
///
/// The glottal source falls at roughly twelve decibels per octave and the
/// radiation at the lips adds six back, so what reaches the ear still
/// falls. One difference adds six decibels per octave and a second one
/// adds six more, which cancels the fall and leaves the resonances of the
/// vocal tract standing on a level spectrum. That is the spectrum the
/// formant tracker can read.
#[allow(dead_code)]
pub fn double_difference(frame: &[f64]) -> Vec<f64> {
    let mut out = vec![0.0; frame.len()];
    for index in 2..frame.len() {
        out[index] = frame[index] - 2.0 * frame[index - 1] + frame[index - 2];
    }
    out
}

/// Smooth spectral envelope of a frame, read from its real cepstrum.
///
/// The magnitude spectrum is folded into a Hermitian spectrum, the real
/// cepstrum is taken from it, the low quefrencies are kept under a raised
/// cosine lifter and the envelope is read back with the transform of the
/// same sequence. The result is the smooth shape of the spectrum with the
/// pitch ripple of the glottis removed, and its peaks are the resonances
/// of the vocal tract.
///
/// Returns the envelope as frequency and decibels pairs, one per
/// transform bin.
pub fn cepstral_envelope(frame: &[f64], rate: u32, size: usize, lifter: usize) -> Vec<(f64, f64)> {
    let size = size.max(64);
    let half = size / 2;
    let lifter = lifter.clamp(2, half.saturating_sub(1).max(2));

    let power = power_spectrum(frame, size);
    let mut re = vec![0.0; size];
    let mut im = vec![0.0; size];
    for (bin, value) in power.iter().enumerate() {
        re[bin] = (value.max(1e-20).sqrt() + 1e-10).ln();
    }
    for index in 1..half {
        re[size - index] = re[index];
    }
    ifft(&mut re, &mut im);
    let cepstrum = re;

    let mut liftered = vec![0.0; size];
    liftered[0] = cepstrum[0];
    for index in 1..lifter {
        let ramp = 0.5 * (1.0 + (PI * index as f64 / lifter as f64).cos());
        let value = cepstrum[index] * ramp;
        liftered[index] = value;
        liftered[size - index] = value;
    }
    let mut envelope_re = liftered;
    let mut envelope_im = vec![0.0; size];
    fft(&mut envelope_re, &mut envelope_im);

    let scale = 20.0 / 10.0f64.ln();
    (0..=half)
        .map(|bin| (bin as f64 * f64::from(rate) / size as f64, scale * envelope_re[bin]))
        .collect()
}

/// Peaks of a spectral envelope between two frequencies.
///
/// Every local maximum is refined by a parabolic fit on the decibels, which
/// reaches a few hertz of accuracy on a coarse grid.
pub fn envelope_peaks(envelope: &[(f64, f64)], low_hz: f64, high_hz: f64) -> Vec<(f64, f64)> {
    let mut peaks = Vec::new();
    for index in 1..envelope.len().saturating_sub(1) {
        let (frequency, value) = envelope[index];
        if frequency < low_hz || frequency > high_hz {
            continue;
        }
        let left = envelope[index - 1].1;
        let right = envelope[index + 1].1;
        if value <= left || value < right {
            continue;
        }
        let denominator = left - 2.0 * value + right;
        let offset = if denominator.abs() > 1e-12 {
            (0.5 * (left - right) / denominator).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let step = frequency - envelope[index - 1].0;
        peaks.push((frequency + offset * step, value));
    }
    peaks
}

/// Median of a slice. Returns zero for an empty slice.
pub fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let middle = sorted.len() / 2;
    if sorted.len() % 2 == 0 {
        (sorted[middle - 1] + sorted[middle]) / 2.0
    } else {
        sorted[middle]
    }
}

/// Median absolute deviation about `center`, a spread estimate that ignores
/// the outliers a small minority of misclassified frames would add.
#[cfg(test)]
pub fn median_absolute_deviation(values: &[f64], center: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let deviations: Vec<f64> = values.iter().map(|value| (value - center).abs()).collect();
    median(&deviations)
}

/// Weighted median of a slice, the value below which half the weight falls.
pub fn weighted_median(values: &[f64], weights: &[f64]) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut pairs: Vec<(f64, f64)> = values
        .iter()
        .zip(weights.iter())
        .map(|(value, weight)| (*value, (*weight).max(0.0)))
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let total: f64 = pairs.iter().map(|pair| pair.1).sum();
    if total <= 0.0 {
        return median(values);
    }
    let mut running = 0.0;
    for (value, weight) in pairs {
        running += weight;
        if running >= total / 2.0 {
            return value;
        }
    }
    values.last().copied().unwrap_or(0.0)
}

/// Lower percentile of a slice, `fraction` in the open interval (0, 1].
pub fn percentile(values: &[f64], fraction: f64) -> f64 {
    if values.is_empty() {
        return 0.0;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    let position = (fraction.clamp(0.0, 1.0) * sorted.len() as f64).ceil() as usize;
    sorted[position.saturating_sub(1).min(sorted.len() - 1)]
}

/// Mel band edges for the spectral shape features.
pub fn mel_edges(bands: usize, rate: u32, low_hz: f64, high_hz: f64) -> Vec<f64> {
    let nyquist = f64::from(rate) / 2.0;
    let high_hz = high_hz.min(nyquist - 1.0);
    let to_mel = |hz: f64| 2595.0 * (1.0 + hz / 700.0).ln();
    let to_hz = |mel: f64| 700.0 * ((mel / 2595.0).exp() - 1.0);
    let low_mel = to_mel(low_hz);
    let high_mel = to_mel(high_hz);
    (0..=bands)
        .map(|index| {
            let mel = low_mel + (high_mel - low_mel) * index as f64 / bands as f64;
            to_hz(mel)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_round_trips_a_tone() {
        let size = 256;
        let mut re: Vec<f64> = (0..size)
            .map(|i| (2.0 * PI * 8.0 * i as f64 / size as f64).cos())
            .collect();
        let mut im = vec![0.0; size];
        fft(&mut re, &mut im);
        let mut back_re = re.clone();
        let mut back_im = im.clone();
        ifft(&mut back_re, &mut back_im);
        for index in 0..size {
            let expected = (2.0 * PI * 8.0 * index as f64 / size as f64).cos();
            assert!((back_re[index] - expected).abs() < 1e-9);
            assert!(back_im[index].abs() < 1e-9);
        }
    }

    #[test]
    fn resampling_preserves_a_low_tone_and_attenuates_aliasing() {
        let from = 48_000u32;
        let to = 16_000u32;
        let tone = 400.0;
        let samples: Vec<f64> = (0..48_000)
            .map(|i| (2.0 * PI * tone * i as f64 / f64::from(from)).sin())
            .collect();
        let resampled = resample(&samples, from, to);
        assert_eq!(resampled.len(), 16_000);
        let peak = resampled
            .iter()
            .skip(1_000)
            .take(10_000)
            .fold(0.0f64, |acc, value| acc.max(value.abs()));
        assert!((peak - 1.0).abs() < 0.02, "peak {peak}");
    }

    #[test]
    fn resampling_drops_energy_above_the_new_nyquist() {
        let from = 48_000u32;
        let to = 16_000u32;
        // 11 kHz is above the 8 kHz Nyquist of the target rate and must not
        // fold back as a 5 kHz tone.
        let samples: Vec<f64> = (0..48_000)
            .map(|i| (2.0 * PI * 11_000.0 * i as f64 / f64::from(from)).sin())
            .collect();
        let resampled = resample(&samples, from, to);
        let peak = resampled
            .iter()
            .skip(1_000)
            .take(10_000)
            .fold(0.0f64, |acc, value| acc.max(value.abs()));
        assert!(peak < 0.05, "aliased peak {peak}");
    }

    #[test]
    fn the_cepstral_envelope_recovers_known_formants() {
        // A glottal pulse train with the falling tilt of a real source,
        // through three resonators. The formants of the test are known, so
        // the tracker can be held to them.
        let rate = 16_000usize;
        let signal = synthetic_vowel(
            120.0,
            &[(430.0, 80.0), (1500.0, 110.0), (2500.0, 160.0)],
            rate,
        );
        let window = hann(400);
        let windowed: Vec<f64> = signal[2000..2400]
            .iter()
            .zip(window.iter())
            .map(|(value, weight)| value * weight)
            .collect();
        let shaped = double_difference(&windowed);
        let envelope = cepstral_envelope(&shaped, 16_000, 1024, CEPSTRAL_LIFTER);
        let peaks = envelope_peaks(&envelope, 200.0, 3_000.0);
        assert!(peaks.len() >= 2, "peaks {peaks:?}");
        assert!((peaks[0].0 - 430.0).abs() < 90.0, "f1 {}", peaks[0].0);
        assert!((peaks[1].0 - 1500.0).abs() < 200.0, "f2 {}", peaks[1].0);
    }

    #[test]
    fn the_cepstral_envelope_follows_a_second_known_vowel() {
        let rate = 16_000usize;
        let signal = synthetic_vowel(
            95.0,
            &[(600.0, 80.0), (1500.0, 110.0), (2500.0, 160.0)],
            rate,
        );
        let window = hann(400);
        let windowed: Vec<f64> = signal[2000..2400]
            .iter()
            .zip(window.iter())
            .map(|(value, weight)| value * weight)
            .collect();
        let shaped = double_difference(&windowed);
        let envelope = cepstral_envelope(&shaped, 16_000, 1024, CEPSTRAL_LIFTER);
        let peaks = envelope_peaks(&envelope, 200.0, 3_000.0);
        assert!(peaks.len() >= 3, "peaks {peaks:?}");
        assert!((peaks[0].0 - 600.0).abs() < 100.0, "f1 {}", peaks[0].0);
        assert!((peaks[1].0 - 1500.0).abs() < 250.0, "f2 {}", peaks[1].0);
        assert!((peaks[2].0 - 2500.0).abs() < 300.0, "f3 {}", peaks[2].0);
    }

    #[test]
    fn robust_statistics_ignore_outliers() {
        let values = [1.0, 1.0, 1.0, 1.0, 40.0];
        assert_eq!(median(&values), 1.0);
        assert_eq!(median_absolute_deviation(&values, 1.0), 0.0);
        assert_eq!(percentile(&values, 0.2), 1.0);
    }

    /// A voiced sound with known resonances: a glottal pulse train with a
    /// twelve decibel per octave tilt, through a cascade of resonators.
    fn synthetic_vowel(f0: f64, formants: &[(f64, f64)], rate: usize) -> Vec<f64> {
        let count = rate;
        let mut source = vec![0.0f64; count];
        let mut phase = 0.0;
        for index in 0..count {
            phase += f0 / count as f64;
            if phase >= 1.0 {
                phase -= 1.0;
                source[index] = 1.0;
            }
        }
        let size = next_power_of_two(count * 2);
        let mut re = vec![0.0; size];
        let mut im = vec![0.0; size];
        re[..count].copy_from_slice(&source);
        fft(&mut re, &mut im);
        for index in 0..size {
            // The tilt has to be the same on both sides of the spectrum or
            // the signal comes back with an imaginary part.
            let mirror = if index <= size / 2 { index } else { size - index };
            let frequency = mirror as f64 * count as f64 / size as f64;
            let gain = if frequency > 0.0 {
                // The slope runs from the floor upward. Below the floor the
                // source carries no energy worth keeping, and letting the
                // slope reach zero would blow the lowest bins up without
                // bound.
                (frequency.max(TILT_FLOOR_HZ) / 100.0).powf(-12.0 / 6.0206)
            } else {
                1.0
            };
            re[index] *= gain;
            im[index] *= gain;
        }
        ifft(&mut re, &mut im);
        let mut out = re[..count].to_vec();
        for (frequency, bandwidth) in formants {
            let decay = (-PI * bandwidth / count as f64).exp();
            let angle = 2.0 * PI * frequency / count as f64;
            let first = 2.0 * decay * angle.cos();
            let second = -decay * decay;
            let mut filtered = vec![0.0f64; count];
            for index in 0..count {
                filtered[index] = out[index]
                    + first * filtered[index.saturating_sub(1)]
                    + second * filtered[index.saturating_sub(2)];
            }
            out = filtered;
        }
        out
    }
}
