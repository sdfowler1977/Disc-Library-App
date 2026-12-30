//! Measured spectral edge, band-limited rate conversion and harmonic synthesis.
//! Only the added band passes through the overlap-add transform. The original
//! signal follows a separate, delay-compensated path at full precision.

use super::{check, Options, R};
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::compute::ConversionSchedule;
use crate::spectral_audio_editor::Twiddles;
use std::f64::consts::{PI, TAU};
use std::sync::atomic::AtomicBool;

fn buffer(length: usize) -> R<Vec<f64>> {
    let mut data = Vec::new();
    data.try_reserve_exact(length)
        .map_err(|e| format!("Audio buffer allocation: {e}"))?;
    data.resize(length, 0.0);
    Ok(data)
}

fn sample(track: &Soundtrack, index: usize) -> f64 {
    match &track.source_f64_samples {
        Some(values) => values[index],
        None => f64::from(track.samples[index]),
    }
}

/// Round once on the rational clock. A block boundary must never move a sample.
pub(super) fn frames(count: usize, from: u32, to: u32) -> R<usize> {
    let length = (count as u128 * to as u128 + from as u128 / 2) / from as u128;
    usize::try_from(length.max(1)).map_err(|_| "Audio duration exceeds address space".into())
}

pub(super) struct Spectrum<'a> {
    fft: Twiddles,
    window: Vec<f64>,
    options: &'a Options,
    schedule: &'a ConversionSchedule,
    stop: &'a AtomicBool,
}

impl<'a> Spectrum<'a> {
    pub(super) fn new(
        options: &'a Options,
        schedule: &'a ConversionSchedule,
        stop: &'a AtomicBool,
    ) -> Self {
        let n = options.fft_size;
        Self {
            fft: Twiddles::new(n),
            window: (0..n)
                .map(|i| 0.5 - 0.5 * (TAU * i as f64 / n as f64).cos())
                .collect(),
            options,
            schedule,
            stop,
        }
    }

    pub(super) fn execution_isa(&self) -> &'static str {
        self.fft.isa().label()
    }

    /// Reduce per-channel powers, never a mono sum. A phase-inverted stereo
    /// pair and a brief high-frequency passage both contribute to the edge.
    pub(super) fn edge(&self, track: &Soundtrack) -> R<f64> {
        let n = self.window.len();
        let width = track.frames().min(n);
        let hop = n / 2;
        let count = (track.frames() - width).div_ceil(hop) + 1;
        let tasks = count * track.channels;
        let mut powers = buffer(n / 2 + 1)?;
        let results = self
            .schedule
            .ordered(tasks.min(self.schedule.workers), |lane| -> R<_> {
                let mut peaks = buffer(n / 2 + 1)?;
                let mut re = buffer(n)?;
                let mut im = buffer(n)?;
                for task in (lane..tasks).step_by(self.schedule.workers) {
                    check(self.stop)?;
                    let begin = (task / track.channels * hop).min(track.frames() - width);
                    let ch = task % track.channels;
                    let read = |i: usize| sample(track, (begin + i) * track.channels + ch);
                    let mean = (0..width).map(read).sum::<f64>() / width as f64;
                    for (i, v) in re[..width].iter_mut().enumerate() {
                        *v = (read(i) - mean) * self.window[i * n / width];
                    }
                    re[width..].fill(0.0);
                    im.fill(0.0);
                    self.fft.fft(&mut re, &mut im, false);
                    for (i, p) in peaks.iter_mut().enumerate().skip(1) {
                        *p = p.max(re[i] * re[i] + im[i] * im[i]);
                    }
                }
                Ok(peaks)
            });
        for result in results {
            for (peak, value) in powers.iter_mut().zip(result?) {
                *peak = peak.max(value);
            }
        }
        let max = powers.iter().copied().fold(0.0, f64::max);
        if max == 0.0 {
            return Ok(0.0);
        }
        let floor = max * 10f64.powf(self.options.threshold_db / 10.0);
        // Inspect actual peaks rather than counting a window's sidelobes as
        // extra bandwidth. The half-bin interpolation also handles off-bin tones.
        let k = (1..=n / 2)
            .rev()
            .find(|&i| {
                powers[i] >= floor
                    && powers[i] > 0.0
                    && powers[i] >= powers[i - 1]
                    && (i == n / 2 || powers[i] >= powers[i + 1])
            })
            .unwrap_or(0);
        let pos = if k > 0 && k < n / 2 {
            partial(
                k,
                powers[k - 1].sqrt(),
                powers[k].sqrt(),
                powers[k + 1].sqrt(),
            )
        } else {
            k as f64
        };
        Ok(pos * f64::from(track.sample_rate) / n as f64)
    }

    pub(super) fn resample(&self, source: &Soundtrack) -> R<Vec<f64>> {
        let ch = source.channels;
        let from = source.sample_rate;
        let to = self.options.sample_rate;
        let len = frames(source.frames(), from, to)?;
        let length = len.checked_mul(ch).ok_or("Sample count overflow")?;
        let mut out = buffer(length)?;
        let cutoff = (f64::from(to) / f64::from(from)).min(1.0);
        // The Blackman support widens on decimation so that transition
        // width remains relative to the lower of the two Nyquist frequencies.
        let radius = self.options.sinc_radius as f64 / cutoff;
        let span = radius.ceil() as usize;
        let weight = |distance: f64| {
            if distance.abs() >= radius {
                return 0.0;
            }
            let x = PI * cutoff * distance;
            let cos = (PI * distance / radius).cos();
            let window = 0.34 + cos * (0.5 + 0.16 * cos);
            window * if x == 0.0 { 1.0 } else { x.sin() / x }
        };
        // Exact polyphase reuse. Prime or very short conversions may need
        // more coefficients than audio, so evaluate those on demand.
        let (mut gcd, mut b) = (from, to);
        while b > 0 {
            (gcd, b) = (b, gcd % b);
        }
        let phases = (to / gcd) as usize;
        let taps = span.saturating_mul(2).saturating_add(1);
        let table = if from != to && taps.saturating_mul(phases) <= len {
            let mut table = buffer(taps * phases)?;
            for (phase, row) in table.chunks_exact_mut(taps).enumerate() {
                check(self.stop)?;
                let fraction = phase as f64 / phases as f64;
                for (i, entry) in row.iter_mut().enumerate() {
                    *entry = weight((i as f64 - span as f64) - fraction);
                }
            }
            Some(table)
        } else {
            None
        };
        let stripes = len.min(self.schedule.workers);
        let rows = self.schedule.ordered(stripes, |lane| -> R<_> {
            let start = (len / stripes) * lane + (len % stripes).min(lane);
            let end = start + len / stripes + usize::from(lane < len % stripes);
            let mut data = buffer((end - start) * ch)?;
            for (frame, target) in data.chunks_exact_mut(ch).enumerate() {
                let t = frame + start;
                if frame % 256 == 0 {
                    check(self.stop)?;
                }
                let clock = t as u128 * from as u128;
                let origin = (clock / to as u128) as usize;
                let remainder = (clock % to as u128) as u32;
                let fraction = remainder as f64 / to as f64;
                if fraction == 0.0 && to >= from {
                    for (c, value) in target.iter_mut().enumerate() {
                        *value = sample(source, origin * ch + c);
                    }
                    continue;
                }
                let mut total = 0.0;
                let phase = (remainder / gcd) as usize;
                let end = origin
                    .saturating_add(span)
                    .saturating_add(1)
                    .min(source.frames());
                for i in origin.saturating_sub(span)..end {
                    let coefficient = match &table {
                        Some(data) => data[phase * taps + (i + span - origin)],
                        None => weight((i as f64 - origin as f64) - fraction),
                    };
                    for (c, value) in target.iter_mut().enumerate() {
                        *value += sample(source, i * ch + c) * coefficient;
                    }
                    total += coefficient;
                }
                for v in target {
                    *v /= total;
                }
            }
            Ok((start, data))
        });
        for row in rows {
            let (start, data) = row?;
            out[start * ch..start * ch + data.len()].copy_from_slice(&data);
        }
        Ok(out)
    }

    fn harmonics(
        &self,
        pcm: &[f64],
        channels: usize,
        task: usize,
        cross: f64,
        edge: f64,
    ) -> R<Vec<f64>> {
        check(self.stop)?;
        let n = self.window.len();
        let half = n / 2;
        let hop = n / 4;
        let offset = task / channels * hop;
        let channel = task % channels;
        let mut re = buffer(n)?;
        let mut im = buffer(n)?;
        let mut high_re = buffer(n)?;
        let mut high_im = buffer(n)?;
        let frames = pcm.len() / channels;
        // Repeat the boundary samples outside the signal. This avoids turning
        // the two artificial edges of a constant signal into transients.
        for (i, v) in re.iter_mut().enumerate() {
            let pos = (offset + i).saturating_sub(n - hop).min(frames - 1);
            *v = pcm[pos * channels + channel] * self.window[i];
        }
        self.fft.fft(&mut re, &mut im, false);
        let magnitude = |i: usize| (re[i] * re[i] + im[i] * im[i]).sqrt();
        let floor = (1..=half).map(magnitude).fold(0.0, f64::max)
            * 10f64.powf(self.options.threshold_db / 20.0);

        // Extend the measured aperiodic texture independently of the
        // sinusoidal path below. With automatic crossover, the source texture
        // comes from the octave below the measured edge; with an explicit
        // crossover, it comes from that protected boundary to the edge.
        // Repeated spectral-envelope bands keep noise-like energy broadband,
        // while spectral flatness suppresses tonal leakage from this path.
        let edge_bin = edge.ceil().min((half - 1) as f64) as usize;
        let texture_low = if cross == edge { edge * 0.5 } else { cross };
        let source_start = (texture_low.ceil() as usize).max(1);
        let target_start = edge_bin.saturating_add(1);
        if edge_bin >= source_start && target_start < half {
            let source_count = edge_bin - source_start + 1;
            let mut source_sum = 0.0;
            let mut source_log_sum = 0.0;
            let mut source_max = 0.0f64;
            for bin in source_start..=edge_bin {
                let value = magnitude(bin);
                source_sum += value;
                source_log_sum += value.max(f64::MIN_POSITIVE).ln();
                source_max = source_max.max(value);
            }
            let source_mean = source_sum / source_count as f64;
            if source_mean > 0.0 {
                let flatness = (source_log_sum / source_count as f64).exp() / source_mean;
                let texture_gain = flatness.clamp(0.0, 1.0).sqrt();
                let texture_floor = source_max * 10f64.powf(self.options.threshold_db / 20.0);
                if texture_gain > 0.0 {
                    for target in target_start..half {
                        let source = source_start + (target - target_start) % source_count;
                        if magnitude(source) >= texture_floor {
                            high_re[target] = re[source] * texture_gain;
                            high_im[target] = im[source] * texture_gain;
                        }
                    }
                }
            }
        }

        for k in 1..half {
            let (left, peak, right) = (magnitude(k - 1), magnitude(k), magnitude(k + 1));
            if peak < floor || peak <= left || peak < right {
                continue;
            }
            let bin = partial(k, left, peak, right);
            if bin > edge + 0.5 {
                continue;
            }
            // Express the phase at the centre of the Hann window. Multiplying
            // both phase and frequency preserves inter-frame phase advance,
            // including when a partial moves through an FFT bin boundary.
            let phase = im[k].atan2(re[k]) + (k % 2) as f64 * PI;
            let amplitude = peak / hann_lobe(bin - k as f64);
            let first = ((cross / bin).floor() as usize + 1).max(2);
            for order in first..=(half as f64 / bin) as usize {
                let target = bin * order as f64;
                if target >= half as f64 {
                    break;
                }
                let (s, c) = (phase * order as f64).sin_cos();
                let gain = amplitude / (order as f64).powf(self.options.harmonic_decay);
                // Place the continuous-frequency Hann main lobe at the new
                // partial. Discard DC, out-of-band bins and occupied energy.
                let start = (target.floor() as usize).saturating_sub(1).max(1);
                for b in start..=(start + 3).min(half - 1) {
                    if b as f64 <= cross {
                        continue;
                    }
                    let blend = gain / (gain + magnitude(b) + f64::MIN_POSITIVE);
                    let sign = if b % 2 == 0 { 1.0 } else { -1.0 };
                    let weight = gain * blend * sign * hann_lobe(target - b as f64);
                    high_re[b] += c * weight;
                    high_im[b] += s * weight;
                }
            }
        }
        for k in 1..half {
            high_re[n - k] = high_re[k];
            high_im[n - k] = -high_im[k];
        }
        self.fft.fft(&mut high_re, &mut high_im, true);
        Ok(high_re)
    }

    /// Quarter-hop Hann windows have a squared overlap sum of 3/2. Assemble
    /// in frame order so results are bit-identical across worker counts.
    pub(super) fn extend(
        &self,
        dry: &[f64],
        channels: usize,
        crossover: f64,
        edge: f64,
    ) -> R<Vec<f64>> {
        let n = self.window.len();
        let hop = n / 4;
        let frames = dry.len() / channels;
        let mut high = buffer(dry.len())?;
        let scale = n as f64 / f64::from(self.options.sample_rate);
        if edge == 0.0 || self.options.strength == 0.0 || crossover * scale >= (n / 2 - 1) as f64 {
            return Ok(high);
        }
        let count = (frames.div_ceil(hop) + 3) * channels;
        for first in (0..count).step_by(self.schedule.workers) {
            let batch = self
                .schedule
                .ordered((count - first).min(self.schedule.workers), |i| {
                    self.harmonics(dry, channels, first + i, crossover * scale, edge * scale)
                });
            for (i, result) in batch.into_iter().enumerate() {
                let offset = (first + i) / channels * hop;
                let ch = (first + i) % channels;
                let block = result?;
                let start = (n - hop).saturating_sub(offset);
                let end = n.min((frames + n - hop).saturating_sub(offset));
                for k in start..end {
                    let frame = offset + k - (n - hop);
                    high[frame * channels + ch] +=
                        block[k] * self.window[k] * (2.0 / 3.0) * self.options.strength;
                }
            }
        }
        Ok(high)
    }
}

// Three-bin estimator for a Hann-windowed sinusoid.
fn partial(k: usize, left: f64, peak: f64, right: f64) -> f64 {
    k as f64 + (2.0 * (right - left) / (left + 2.0 * peak + right)).clamp(-0.5, 0.5)
}

fn hann_lobe(x: f64) -> f64 {
    if x.abs() < 1e-9 {
        1.0
    } else if (x.abs() - 1.0).abs() < 1e-9 {
        0.5
    } else {
        (PI * x).sin() / (PI * x * (1.0 - x * x))
    }
}
