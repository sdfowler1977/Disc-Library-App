//! Voice measurements used only for analysis. Export always uses source samples.
use super::{check, Config, Stop};
use crate::memory_budget::BudgetLease;
use crate::spoken_language::dsp;
use std::f64::consts::PI;

// The short-time transform has a 32 ms aperture with zero padding for
// linear autocorrelation. Speaker window lengths are independent of this grid.
const SIZE: usize = 512;
const FFT: usize = 2 * SIZE;
const BANDS: usize = 32;
pub(super) const COEFFS: usize = 13;
pub(super) const HOP_MS: usize = dsp::HOP_MS as usize;
const HOP: usize = dsp::ANALYSIS_RATE as usize * HOP_MS / 1000;

#[derive(Default, Clone)]
pub(super) struct Frame {
    pub level: f64,
    pub periodicity: f64,
    pub pitch: f64,
    pub secondary_periodicity: f64,
    pub secondary_pitch: f64,
    pub cepstrum: [f64; COEFFS],
    pub concentration: f64,
}

struct FilterBank {
    window: Vec<f64>,
    correction: Vec<f64>,
    filters: Vec<Vec<(usize, f64)>>,
    cosine: [[f64; BANDS]; COEFFS],
}

impl FilterBank {
    fn new() -> Self {
        let window = dsp::hann(SIZE);
        let correction = dsp::autocorrelation_fft(&window, FFT);
        let rate = dsp::ANALYSIS_RATE;
        let edges = dsp::mel_edges(BANDS + 1, rate, 80.0, 7600.0);
        let filters = edges
            .windows(3)
            .map(|edge| {
                (1..SIZE)
                    .filter_map(|bin| {
                        let hz = bin as f64 * f64::from(rate) / FFT as f64;
                        let weight = ((hz - edge[0]) / (edge[1] - edge[0]))
                            .min((edge[2] - hz) / (edge[2] - edge[1]));
                        // High frequency compensation without changing the pitch spectrum.
                        (weight > 0.0).then_some((bin, weight * (1.0 + (hz / 300.0).powi(2))))
                    })
                    .collect()
            })
            .collect();
        // Discard C0, so gain is not a speaker feature.
        let cosine = std::array::from_fn(|k| {
            std::array::from_fn(|i| {
                (PI * (k + 1) as f64 * (i as f64 + 0.5) / BANDS as f64).cos()
                    * (2.0 / BANDS as f64).sqrt()
            })
        });
        Self {
            window,
            correction,
            filters,
            cosine,
        }
    }

    fn measure(&self, signal: &[f64], start: usize, floor: f64, sensitivity: f64) -> Frame {
        let mut real = [0.0; FFT];
        let mut imag = [0.0; FFT];
        let mut energy = 0.0;
        let center = start + HOP / 2;
        let offset = (SIZE / 2).saturating_sub(center);
        let samples = &signal[center.saturating_sub(SIZE / 2)..signal.len().min(center + SIZE / 2)];
        if samples.is_empty() {
            return Frame {
                level: f64::NEG_INFINITY,
                ..Frame::default()
            };
        }
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        for (i, &sample) in samples.iter().enumerate() {
            let x = sample - mean;
            energy += x * x;
            real[offset + i] = x * self.window[offset + i];
        }
        let level = 10.0 * (energy / samples.len() as f64).log10();
        let mut frame = Frame {
            level,
            ..Frame::default()
        };
        if !level.is_finite() || level < floor {
            return frame;
        }
        dsp::fft(&mut real, &mut imag);
        for (r, i) in real.iter_mut().zip(&mut imag) {
            *r = *r * *r + *i * *i;
            *i = 0.0;
        }
        let power = real[..=SIZE].iter().sum::<f64>();
        if power <= 0.0 {
            return frame;
        }
        frame.concentration = real[..=SIZE]
            .windows(7)
            .map(|w| w.iter().sum::<f64>())
            .fold(0., f64::max)
            / power;
        for (i, band) in self.filters.iter().enumerate() {
            let sum = band.iter().map(|&(bin, w)| real[bin] * w).sum::<f64>();
            let log = (sum / power).max(1e-9).ln();
            for (coefficient, row) in frame.cepstrum.iter_mut().zip(&self.cosine) {
                *coefficient += row[i] * log;
            }
        }
        dsp::ifft(&mut real, &mut imag);
        let zero = real[0];
        if zero <= 0.0 {
            return frame;
        }
        let first = (f64::from(dsp::ANALYSIS_RATE) / dsp::MAX_F0_HZ).floor() as usize;
        let last = (f64::from(dsp::ANALYSIS_RATE) / dsp::MIN_F0_HZ).ceil() as usize;
        // Compensate Hann taper and favour the first strong local maximum
        // over its multiples. Interpolation avoids quantising F0 to integer lags.
        let corr = |i: usize| real[i] / (zero * self.correction[i]);
        let mut best = 0.0;
        for lag in first..=last {
            let (a, b, c) = (corr(lag - 1), corr(lag), corr(lag + 1));
            let score = b.min(1.0) - 0.12 * lag as f64 / last as f64;
            if b > a && b >= c && score > best {
                best = score;
                frame.periodicity = b.min(1.0);
                let peak = lag as f64 + 0.5 * (a - c) / (a - 2.0 * b + c);
                frame.pitch = 12.0 * (f64::from(dsp::ANALYSIS_RATE) / peak).log2();
            }
        }
        if best > 0.0 {
            let mut second = 0.0;
            let score_floor = best * (0.50 + 0.30 * sensitivity);
            let separation = 4.0 - 3.0 * sensitivity;
            let voice_floor = 0.65 - 0.45 * sensitivity;
            for lag in first..=last {
                let (a, b, c) = (corr(lag - 1), corr(lag), corr(lag + 1));
                if !(b > a && b >= c) {
                    continue;
                }
                let score = b.min(1.0) - 0.12 * lag as f64 / last as f64;
                if score <= second
                    || score < score_floor
                    || b < voice_floor.max(0.55 + 0.25 * sensitivity)
                {
                    continue;
                }
                let peak = lag as f64 + 0.5 * (a - c) / (a - 2.0 * b + c);
                if !peak.is_finite() || peak <= 0.0 {
                    continue;
                }
                let pitch = 12.0 * (f64::from(dsp::ANALYSIS_RATE) / peak).log2();
                let interval = (pitch - frame.pitch).abs();
                // A second autocorrelation peak at an integer multiple of the
                // primary period is usually a harmonic, not another voice.
                let harmonic = [12.0, 19.02, 24.0, 27.86]
                    .into_iter()
                    .any(|step| (interval - step).abs() < 0.8);
                if interval < separation || harmonic {
                    continue;
                }
                frame.secondary_periodicity = b.min(1.0);
                frame.secondary_pitch = pitch;
                second = score;
            }
        }
        frame
    }
}

/// Assemble independent blocks in sample order. A request for more workers
/// than frames has one useful job per frame. Thread exhaustion is an error.
pub(super) fn frames(
    samples: &[f32],
    channels: usize,
    rate: u32,
    config: &Config,
    stop: Stop<'_>,
) -> Result<(Vec<Frame>, usize, BudgetLease), String> {
    let n = samples.len() / channels;
    let total = (n as u128 * 1000).div_ceil(rate as u128 * HOP_MS as u128);
    let total = usize::try_from(total).map_err(|_| "Speech timeline overflow")?;
    let workers = config.worker_slots().min(total);
    // Keep the frame reservation alive through activity detection. Include
    // simultaneous levels, pitch quantile scratch and possible speech spans.
    let per_frame = size_of::<Frame>() + 4 * size_of::<f64>() + size_of::<std::ops::Range<usize>>();
    let features = BudgetLease::reserve(
        "speaker_features",
        (total as u64).saturating_mul(per_frame as u64),
        false,
    )?;
    let block = n.min((rate as usize).saturating_mul(3));
    let scratch = block.saturating_add(2 * (dsp::ANALYSIS_RATE as usize + SIZE));
    let _buffers = BudgetLease::reserve(
        "speaker_buffers",
        (workers as u64)
            .saturating_mul(scratch as u64)
            .saturating_mul(size_of::<f64>() as u64),
        false,
    )?;
    let bank = FilterBank::new();
    let mut out = Vec::new();
    out.try_reserve_exact(total)
        .map_err(|_| "Insufficient space for voice features")?;
    out.resize_with(total, Frame::default);
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        let mut remaining = out.as_mut_slice();
        let mut from = 0;
        for left in (1..=workers).rev() {
            check(stop)?;
            let len = remaining.len().div_ceil(left);
            let (chunk, rest) = remaining.split_at_mut(len);
            remaining = rest;
            let start = from;
            from += len;
            let bank = &bank;
            handles.push(
                std::thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        // Whole-second origins map exactly to both clocks, independent
                        // of worker partitioning. Include adjacent audio for both filters.
                        let mut mono = Vec::new();
                        mono.try_reserve_exact(block)
                            .map_err(|_| "Insufficient space for speech resampling")?;
                        let mut left_channel = Vec::new();
                        let mut right_channel = Vec::new();
                        if channels > 1 {
                            left_channel
                                .try_reserve_exact(block)
                                .map_err(|_| "Insufficient space for channel analysis")?;
                            right_channel
                                .try_reserve_exact(block)
                                .map_err(|_| "Insufficient space for channel analysis")?;
                        }
                        let mut signal = Vec::new();
                        let mut left_signal = Vec::new();
                        let mut right_signal = Vec::new();
                        let mut signal_start = 0;
                        for (offset, output) in chunk.iter_mut().enumerate() {
                            check(stop)?;
                            let time = (start + offset) * HOP_MS;
                            if offset == 0 || time % 1000 == 0 {
                                let origin = (time / 1000).saturating_sub(1);
                                let begin = origin * rate as usize;
                                let end = n.min((time / 1000 + 2).saturating_mul(rate as usize));
                                mono.clear();
                                left_channel.clear();
                                right_channel.clear();
                                for row in
                                    samples[begin * channels..end * channels].chunks_exact(channels)
                                {
                                    // Avoid cancelling phase-inverted stereo speech.
                                    let sum = row.iter().map(|&x| f64::from(x)).sum::<f64>();
                                    let value = if channels == 1 {
                                        sum
                                    } else {
                                        let peak = row
                                            .iter()
                                            .copied()
                                            .map(f64::from)
                                            .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                                            .unwrap();
                                        if sum.abs() < peak.abs() * 0.1 {
                                            peak
                                        } else {
                                            sum / channels as f64
                                        }
                                    };
                                    mono.push(value);
                                    if channels > 1 {
                                        left_channel.push(f64::from(row[0]));
                                        right_channel.push(f64::from(row[1]));
                                    }
                                }
                                let base = origin * dsp::ANALYSIS_RATE as usize;
                                signal_start = ((start + offset) * HOP).saturating_sub(SIZE / 2);
                                let range_start = signal_start - base;
                                let available = (mono.len() as f64 * f64::from(dsp::ANALYSIS_RATE)
                                    / f64::from(rate))
                                .round() as usize;
                                let last = (start + len).min((time / 1000 + 1) * (1000 / HOP_MS));
                                let range_end = (last * HOP + SIZE / 2 - base).min(available);
                                signal = dsp::resample_range(
                                    &mono,
                                    rate,
                                    dsp::ANALYSIS_RATE,
                                    range_start..range_end,
                                );
                                if channels > 1 {
                                    left_signal = dsp::resample_range(
                                        &left_channel,
                                        rate,
                                        dsp::ANALYSIS_RATE,
                                        range_start..range_end,
                                    );
                                    right_signal = dsp::resample_range(
                                        &right_channel,
                                        rate,
                                        dsp::ANALYSIS_RATE,
                                        range_start..range_end,
                                    );
                                }
                            }
                            let index = (start + offset) * HOP - signal_start;
                            let mut frame = bank.measure(
                                &signal,
                                index,
                                config.threshold_db,
                                config.sensitivity,
                            );
                            if channels > 1 {
                                let left = bank.measure(
                                    &left_signal,
                                    index,
                                    config.threshold_db,
                                    config.sensitivity,
                                );
                                let right = bank.measure(
                                    &right_signal,
                                    index,
                                    config.threshold_db,
                                    config.sensitivity,
                                );
                                let voice_floor = 0.65 - 0.45 * config.sensitivity;
                                let separation = 4.0 - 3.0 * config.sensitivity;
                                if left.periodicity >= voice_floor
                                    && right.periodicity >= voice_floor
                                    && (left.pitch - right.pitch).abs() >= separation
                                {
                                    let (primary, secondary) =
                                        if left.periodicity >= right.periodicity {
                                            (&left, &right)
                                        } else {
                                            (&right, &left)
                                        };
                                    frame.periodicity = primary.periodicity;
                                    frame.pitch = primary.pitch;
                                    frame.secondary_periodicity = secondary.periodicity;
                                    frame.secondary_pitch = secondary.pitch;
                                } else {
                                    let primary = if left.periodicity >= right.periodicity {
                                        &left
                                    } else {
                                        &right
                                    };
                                    if primary.periodicity > frame.periodicity {
                                        frame.periodicity = primary.periodicity;
                                        frame.pitch = primary.pitch;
                                    }
                                }
                            }
                            *output = frame;
                        }
                        Ok::<_, String>(())
                    })
                    .map_err(|e| format!("Cannot start speech analysis worker: {e}"))?,
            );
        }
        for handle in handles {
            handle
                .join()
                .map_err(|_| "Speech analysis worker failed")??;
        }
        Ok::<_, String>(())
    })?;
    Ok((out, workers, features))
}
