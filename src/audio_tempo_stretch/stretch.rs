//! Channel-linked waveform similarity overlap-add. One placement is chosen
//! for the whole interleaved frame, including channels opposite in polarity.
//! Analysis follows the absolute sample clock so local corrections never
//! accumulate into a timing error.
use super::{check_cancel, R};
use crate::media_pipeline::compute::ConversionSchedule;
use std::f64::consts::PI;
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug)]
pub(super) struct Stretch {
    pub tempo: f64,
    pub preserve_pitch: bool,
    pub preserve_transients: bool,
    pub window_ms: f64,
    pub search_ms: f64,
    pub transient_ms: f64,
    pub transient_threshold: f64,
    pub sinc_lobes: usize,
}

pub(super) fn frames(input: usize, tempo: f64) -> R<usize> {
    let count = (input as f64 / tempo).round();
    if !tempo.is_finite() || tempo <= 0.0 || count < 1.0 || count >= usize::MAX as f64 {
        return Err("Tempo must yield at least one addressable sample frame".into());
    }
    Ok(count as usize)
}

fn buffer<T: Default + Clone>(len: usize) -> R<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| "Insufficient memory for tempo processing")?;
    v.resize(len, T::default());
    Ok(v)
}

struct Signal<'a> {
    data: &'a [f64],
    channels: usize,
    rate: u32,
}

impl Signal<'_> {
    fn frames(&self) -> usize {
        self.data.len() / self.channels
    }

    fn samples(&self, ms: f64) -> usize {
        ((ms * f64::from(self.rate) / 1000.0).round() as usize).min(self.frames())
    }

    fn at(&self, frame: usize) -> &[f64] {
        let start = frame * self.channels;
        &self.data[start..start + self.channels]
    }

    // Correlate the channel vectors directly. Summing down to mono first
    // would make wide stereo or an isolated surround channel disappear.
    fn similarity(&self, a: usize, b: usize, length: usize, stride: usize) -> f64 {
        let mut dot = 0.0;
        let mut aa = 0.0;
        let mut bb = 0.0;
        for i in (0..length).step_by(stride) {
            for (&x, &y) in self.at(a + i).iter().zip(self.at(b + i)) {
                dot += x * y;
                aa += x * x;
                bb += y * y;
            }
        }
        let norm = (aa * bb).sqrt();
        if norm > 0.0 {
            dot / norm
        } else {
            0.0
        }
    }

    fn placements(
        &self,
        opts: Stretch,
        hop: usize,
        output: usize,
        pool: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> R<Vec<usize>> {
        let mut plan = buffer::<usize>(output.div_ceil(hop))?;
        let last = self.frames() - 2 * hop;
        let radius = self.samples(opts.search_ms);
        // Coarse search at a speech-band rate, then refine at sample accuracy.
        let step = (self.rate as usize / 8_000).max(1);
        for i in 1..plan.len() {
            check_cancel(cancel)?;
            let center = ((i * hop + hop) as f64 * opts.tempo).round() as usize;
            let nominal = center.saturating_sub(hop).min(last);
            let reference = plan[i - 1] + hop;
            let lo = nominal.saturating_sub(radius);
            let hi = nominal.saturating_add(radius).min(last);
            let score = |b: usize, stride| {
                let distance = nominal.abs_diff(b) as f64 / radius.max(1) as f64;
                self.similarity(reference, b, hop, stride) - distance * distance * 0.01
            };
            let mut best = nominal;
            let mut merit = score(best, step);
            // Placements depend on their predecessors. The correlations
            // within one placement do not. Reduce contiguous ranges in
            // order so ties always select the same source frame.
            let candidates = (hi - lo) / step + 1;
            let parts = pool.workers.min(candidates);
            let ranges = pool.ordered(parts, |part| -> R<_> {
                let begin = (part as u128 * candidates as u128 / parts as u128) as usize;
                let end = ((part + 1) as u128 * candidates as u128 / parts as u128) as usize;
                let mut local = (lo, f64::NEG_INFINITY);
                for j in begin..end {
                    check_cancel(cancel)?;
                    let candidate = lo + j * step;
                    let s = score(candidate, step);
                    if s > local.1 {
                        local = (candidate, s);
                    }
                }
                Ok(local)
            });
            for range in ranges {
                let (candidate, s) = range?;
                if s > merit {
                    best = candidate;
                    merit = s;
                }
            }
            if step > 1 {
                merit = score(best, 1);
                for candidate in best.saturating_sub(step).max(lo)..=(best + step).min(hi) {
                    let s = score(candidate, 1);
                    if s > merit {
                        best = candidate;
                        merit = s;
                    }
                }
            }
            plan[i] = best;
        }
        Ok(plan)
    }

    // A low-pass kernel is necessary when playback speed raises the pitch.
    // Scale its support with decimation, and normalise at both file edges.
    fn resample(&self, out: &mut [f64], position: f64, opts: Stretch) {
        let width = opts.tempo.max(1.0);
        let radius = width * opts.sinc_lobes as f64;
        let first = (position - radius).ceil().max(0.0) as usize;
        let end = ((position + radius).ceil() as usize).min(self.frames());
        let mut sum = 0.0;
        for i in first..end {
            let x = PI * (i as f64 - position);
            let t = x / width;
            let sinc = if t.abs() < f64::EPSILON {
                1.0
            } else {
                t.sin() / t
            };
            let w = sinc * (0.5 + 0.5 * (x / radius).cos());
            sum += w;
            for (dest, value) in out.iter_mut().zip(self.at(i)) {
                *dest += w * value;
            }
        }
        for sample in out {
            *sample /= sum;
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Energy {
    power: f64,
    flux: f64,
    peak: f64,
    index: usize,
}

impl Stretch {
    // Find energy and high-frequency attacks using non-overlapping short
    // windows. Each measurement includes the difference across its left edge.
    fn attacks(
        &self,
        input: &Signal,
        length: usize,
        pool: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> R<Vec<usize>> {
        let block = (length / 3).max(1);
        let count = input.frames().div_ceil(block);
        let mut found = Vec::new();
        let mut prev = Energy::default();
        let width = pool.workers.min(count);
        let partition = count.div_ceil(width);
        let sections = pool.ordered(width, |part| -> R<Vec<Energy>> {
            let first = (part * partition).min(count);
            let end = (first + partition).min(count);
            let mut levels = buffer::<Energy>(end - first)?;
            for (offset, level) in levels.iter_mut().enumerate() {
                check_cancel(cancel)?;
                let start = (first + offset) * block;
                for i in start..(start + block).min(input.frames()) {
                    for (&x, &y) in input.at(i).iter().zip(input.at(i.saturating_sub(1))) {
                        let diff = (x - y).abs();
                        level.power += x * x;
                        level.flux += diff * diff;
                        if diff > level.peak || (i == 0 && x.abs() > level.peak) {
                            level.peak = diff.max(if i == 0 { x.abs() } else { 0.0 });
                            level.index = i;
                        }
                    }
                }
            }
            Ok(levels)
        });
        for section in sections {
            for e in section? {
                if e.peak > 0.0
                    && (e.power > prev.power * self.transient_threshold
                        || e.flux > prev.flux * self.transient_threshold)
                    && found.last().is_none_or(|&last| e.index >= last + length)
                {
                    found.push(e.index);
                }
                prev.power = e.power.max((prev.power + e.power) * 0.5);
                prev.flux = e.flux.max((prev.flux + e.flux) * 0.5);
            }
        }
        Ok(found)
    }

    pub(super) fn render(
        self,
        samples: &[f64],
        channels: usize,
        rate: u32,
        pool: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> R<(Vec<f64>, usize)> {
        check_cancel(cancel)?;
        if channels == 0
            || rate == 0
            || samples.is_empty()
            || samples.len() % channels != 0
            || samples.iter().any(|v| !v.is_finite())
        {
            return Err("Invalid audio sample frames".into());
        }
        let mut input = Signal {
            data: samples,
            channels,
            rate,
        };
        let output = frames(input.frames(), self.tempo)?;
        let len = output
            .checked_mul(channels)
            .ok_or("Tempo output is too large")?;
        let mut result = buffer::<f64>(len)?;
        let copy = self.tempo == 1.0 || input.frames() == 1;
        let length = input.samples(self.transient_ms).max(1);
        let mut bed;
        let attacks = if self.preserve_transients && !copy {
            let events = self.attacks(&input, length, pool, cancel)?;
            // Remove the short attacks from the stretchable bed. Replace
            // each by a continuation from before it, fading back into the
            // source. The attack is put back exactly once on the new clock.
            bed = buffer::<f64>(samples.len())?;
            bed.copy_from_slice(samples);
            for &event in &events {
                let start = event.saturating_sub(length / 3);
                for i in start..(event + length).min(input.frames()) {
                    let mix = envelope(i, event, length);
                    for ch in 0..channels {
                        let before = if start >= length * 2 {
                            bed[(i - length * 2) * channels + ch]
                        } else {
                            0.0
                        };
                        let p = i * channels + ch;
                        bed[p] += mix * (before - bed[p]);
                    }
                }
            }
            input.data = &bed;
            events
        } else {
            Vec::new()
        };
        let hop = (input.samples(self.window_ms) / 2)
            .min(input.frames() / 4)
            .max(1);
        let plan = if self.preserve_pitch && !copy {
            input.placements(self, hop, output, pool, cancel)?
        } else {
            Vec::new()
        };
        let parts = pool.workers.min(output);
        let stripes = pool.ordered(parts, |part| -> R<Vec<f64>> {
            let start = (part as u128 * output as u128 / parts as u128) as usize;
            let end = ((part + 1) as u128 * output as u128 / parts as u128) as usize;
            let mut stripe = buffer::<f64>((end - start) * channels)?;
            for (offset, dest) in stripe.chunks_exact_mut(channels).enumerate() {
                check_cancel(cancel)?;
                let frame = start + offset;
                if copy {
                    dest.copy_from_slice(input.at(frame.min(input.frames() - 1)));
                } else if !self.preserve_pitch {
                    input.resample(dest, frame as f64 * self.tempo, self);
                } else {
                    let grain = frame / hop;
                    let within = frame % hop;
                    let b = input.at(plan[grain] + within);
                    if grain == 0 {
                        dest.copy_from_slice(b);
                    } else {
                        let a = input.at(plan[grain - 1] + hop + within);
                        let mix = 0.5 - 0.5 * (PI * within as f64 / hop as f64).cos();
                        for c in 0..channels {
                            dest[c] = a[c] + mix * (b[c] - a[c]);
                        }
                    }
                }
            }
            Ok(stripe)
        });
        let mut cursor = 0;
        for stripe in stripes {
            let stripe = stripe?;
            result[cursor..cursor + stripe.len()].copy_from_slice(&stripe);
            cursor += stripe.len();
        }
        for &event in &attacks {
            check_cancel(cancel)?;
            let target = ((event as f64 / self.tempo).round() as usize).min(output - 1);
            let first = event.saturating_sub((length / 3).min(target));
            let end = (event + length.min(output - target)).min(input.frames());
            for i in first..end {
                let mix = envelope(i, event, length);
                let dst = (target + i - event) * channels;
                for ch in 0..channels {
                    result[dst + ch] += mix * (samples[i * channels + ch] - result[dst + ch]);
                }
            }
        }
        if result.iter().any(|x| !x.is_finite()) {
            return Err("Tempo processing produced a non-finite sample".into());
        }
        Ok((result, attacks.len()))
    }
}

// Flat at the attack, with raised-cosine edges before and after.
fn envelope(i: usize, event: usize, length: usize) -> f64 {
    let phase = if i < event {
        (event - i) as f64 / (length / 3).max(1) as f64
    } else {
        (2.0 * (i - event) as f64 / length as f64 - 1.0).max(0.0)
    };
    0.5 + 0.5 * (PI * phase).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(tempo: f64) -> Stretch {
        Stretch {
            tempo,
            preserve_pitch: true,
            preserve_transients: true,
            window_ms: 40.0,
            search_ms: 15.0,
            transient_ms: 6.0,
            transient_threshold: 4.0,
            sinc_lobes: 16,
        }
    }
    fn tone(rate: u32, frequency: f64) -> Vec<f64> {
        (0..rate)
            .map(|i| (2.0 * PI * frequency * f64::from(i) / f64::from(rate)).sin() * 0.5)
            .collect()
    }

    fn amplitude(samples: &[f64], rate: u32, frequency: f64) -> f64 {
        let mut a = 0.0;
        let mut b = 0.0;
        for (index, sample) in samples.iter().enumerate() {
            let phase = 2.0 * PI * frequency * index as f64 / f64::from(rate);
            a += sample * phase.cos();
            b += sample * phase.sin();
        }
        2.0 * a.hypot(b) / samples.len() as f64
    }

    #[test]
    fn pitch_and_duration_are_independent_in_both_directions() {
        let pool = ConversionSchedule::new(3, 1024);
        let rate = 24000;
        let input = tone(rate, 440.0);
        for tempo in [0.625, 1.37, 2.0] {
            let mut config = options(tempo);
            let (out, _) = config.render(&input, 1, rate, &pool, None).unwrap();
            assert_eq!(out.len(), (input.len() as f64 / tempo).round() as usize);
            let pitch = amplitude(&out, rate, 440.0);
            assert!(pitch > 0.35, "tempo {tempo} original amplitude {pitch}");
            assert!(amplitude(&out, rate, 440.0 * tempo) < 0.05);
            config.preserve_pitch = false;
            let (out, _) = config.render(&input, 1, rate, &pool, None).unwrap();
            assert!(amplitude(&out, rate, 440.0 * tempo) > 0.4);
        }
        assert_eq!(pool.observed_workers(), 3);
    }

    #[test]
    fn one_attack_at_the_scaled_time_even_when_a_grain_would_skip_it() {
        let pool = ConversionSchedule::new(2, 1024);
        let mut input = vec![0.0; 44100];
        for i in [0, 7443, 33667, 44099] {
            input[i] = 0.95;
        }
        for tempo in [0.4, 1.93, 4.0] {
            let mut opts = options(tempo);
            let (out, count) = opts.render(&input, 1, 44100, &pool, None).unwrap();
            assert_eq!(count, 4);
            let peaks: Vec<_> = out
                .iter()
                .enumerate()
                .filter(|(_, v)| v.abs() > 0.01)
                .map(|(i, _)| i)
                .collect();
            let expected = [0, 7443, 33667, 44099]
                .map(|i| ((i as f64 / tempo).round() as usize).min(out.len() - 1));
            assert_eq!(peaks, expected);
            opts.preserve_transients = false;
            let (plain, count) = opts.render(&input, 1, 44100, &pool, None).unwrap();
            assert_eq!(count, 0);
            assert_ne!(out, plain);
        }
    }

    #[test]
    fn linked_channels_keep_phase_and_worker_count_cannot_change_samples() {
        let mono = tone(16000, 317.0);
        let samples: Vec<_> = mono
            .into_iter()
            .flat_map(|x| [x, -x, 0.0, x / 2.0, -x / 2.0, 0.0])
            .collect();
        let render = |workers| {
            options(0.81)
                .render(
                    &samples,
                    6,
                    16000,
                    &ConversionSchedule::new(workers, 1024),
                    None,
                )
                .unwrap()
                .0
        };
        let out = render(1);
        assert_eq!(out, render(5));
        for f in out.chunks_exact(6) {
            assert_eq!(f, [f[0], -f[0], 0.0, f[0] / 2.0, -f[0] / 2.0, 0.0]);
        }
    }

    #[test]
    fn pitch_following_downsampling_rejects_aliases() {
        let mut config = options(2.0);
        config.preserve_pitch = false;
        config.preserve_transients = false;
        let (result, _) = config
            .render(
                &tone(24000, 9600.0),
                1,
                24000,
                &ConversionSchedule::new(2, 1024),
                None,
            )
            .unwrap();
        assert!(amplitude(&result, 24000, 4800.0) < 0.001);
    }

    #[test]
    fn identity_short_silence_invalid_and_cancelled_inputs() {
        let pool = ConversionSchedule::new(2, 1024);
        let samples = [0.12345678901111, -1.2, 1.2];
        assert_eq!(
            options(1.0)
                .render(&samples, 1, 8000, &pool, None)
                .unwrap()
                .0,
            samples
        );
        for n in 1..100 {
            let out = options(0.5)
                .render(&vec![0.0; n], 1, 8000, &pool, None)
                .unwrap()
                .0;
            assert_eq!(out, vec![0.0; n * 2]);
        }
        for tempo in [0.0, -1.0, f64::INFINITY, f64::NAN, f64::MIN_POSITIVE] {
            assert!(frames(42, tempo).is_err());
        }
        assert!(options(1.0).render(&samples, 2, 8000, &pool, None).is_err());
        assert!(options(1.0)
            .render(&[f64::NAN], 1, 8000, &pool, None)
            .is_err());
        assert!(options(0.5)
            .render(&samples, 1, 8000, &pool, Some(&AtomicBool::new(true)))
            .is_err());
    }
}
