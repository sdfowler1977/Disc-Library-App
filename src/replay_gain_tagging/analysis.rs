//! BS.1770 integrated loudness. Keep the linear energy of each tenth of a
//! second so the album gets its own overlapping windows and both gates.
use super::{check, AtomicBool, R};
use crate::audio_mastering::Soundtrack;
use crate::loudness_normalizer::{gate_integrated_powers, KWeighting, MeasureSettings};
use disc_library::audio_restoration::{interpolation_phases, measurement_weights, OVERSAMPLE_HALF};
use std::thread;

fn sample(track: &Soundtrack, index: usize) -> f64 {
    match &track.source_f64_samples {
        Some(exact) => exact[index],
        None => track.samples[index] as f64,
    }
}

fn weights(track: &Soundtrack, vorbis: bool) -> Vec<f64> {
    if let Some(mask) = track
        .channel_mask
        .filter(|v| v.count_ones() as usize == track.channels)
    {
        return (0..32)
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| match i {
                3 => 0.0, // LFE
                4 | 5 | 8 | 9 | 10 => 1.41,
                _ => 1.0,
            })
            .collect();
    }
    let mut weights = measurement_weights(track.channels);
    if vorbis && matches!(track.channels, 6..=8) {
        // Vorbis puts LFE after the surrounds.
        weights[3..].rotate_left(1);
    }
    weights
}

#[derive(Default)]
pub(super) struct Program {
    // Mean-square power and duration in tenths of a second. Only the last
    // cell may be partial, including when appending tracks at different rates.
    cells: Vec<(f64, f64)>,
    pub peak: f64,
    pub threads: usize,
}

impl Program {
    pub fn append(&mut self, track: &Self) {
        for &(power, mut span) in &track.cells {
            if let Some((last, fill)) = self.cells.last_mut() {
                let take = (1.0 - *fill).min(span);
                *last = (*last * *fill + power * take) / (*fill + take);
                *fill += take;
                span -= take;
            }
            if span > f64::EPSILON {
                self.cells.push((power, span));
            }
        }
        self.peak = self.peak.max(track.peak);
        self.threads = self.threads.max(track.threads);
    }

    pub fn loudness(&self) -> Option<f64> {
        let mut powers: Vec<f64> = self
            .cells
            .windows(4)
            .filter(|w| w[3].1 >= 1.0 - 1e-10)
            .map(|w| w.iter().map(|v| v.0).sum::<f64>() / 4.0)
            .collect();
        if powers.is_empty() && !self.cells.is_empty() {
            // A short clip has one window at its real duration, without
            // invented silence. Digital silence never passes the absolute gate.
            let sum: f64 = self.cells.iter().map(|(p, t)| p * t).sum();
            let span: f64 = self.cells.iter().map(|v| v.1).sum();
            powers.push(sum / span);
        }
        gate_integrated_powers(&powers, &MeasureSettings::default()).0
    }
}

fn channel(track: &Soundtrack, ch: usize, cancel: &AtomicBool) -> R<Vec<f64>> {
    let mut filter = KWeighting::new(track.sample_rate);
    let mut powers = Vec::new();
    let mut start = 0;
    while start < track.frames() {
        check(cancel)?;
        let end = (((powers.len() + 1) as u64 * u64::from(track.sample_rate) + 5) / 10)
            .min(track.frames() as u64) as usize;
        let mut sum = 0.0;
        for frame in start..end {
            let value = filter.process(sample(track, frame * track.channels + ch));
            sum += value * value;
        }
        if !sum.is_finite() {
            return Err("Non-finite audio energy".into());
        }
        powers.push(sum / (end - start) as f64);
        start = end;
    }
    Ok(powers)
}

/// The IIR filter state is sequential per speaker. Peak searches are
/// independent over time, including for mono. Workers share the decoded PCM
/// and use the full signal as context at interpolation chunk boundaries.
pub(super) fn measure(
    track: &Soundtrack,
    vorbis: bool,
    true_peak: bool,
    workers: usize,
    cancel: &AtomicBool,
) -> R<Program> {
    let weights = weights(track, vorbis);
    let phases = true_peak.then(interpolation_phases);
    let frames = track.frames();
    let threads = workers;
    let mut result = Program {
        threads,
        ..Program::default()
    };
    let mut planes = vec![Vec::new(); track.channels];
    thread::scope(|scope| -> R<()> {
        let mut jobs = Vec::new();
        jobs.try_reserve_exact(threads)
            .map_err(|e| format!("Cannot allocate audio worker handles: {e}"))?;
        for slot in 0..threads {
            check(cancel)?;
            let phases = &phases;
            let job = thread::Builder::new()
                .spawn_scoped(scope, move || -> R<_> {
                    let mut planes = Vec::new();
                    for ch in (slot..track.channels).step_by(threads) {
                        planes.push((ch, channel(track, ch, cancel)?));
                    }
                    let mut peak = 0.0_f64;
                    let portion = frames / threads;
                    let start = slot * portion + slot.min(frames % threads);
                    let end = start + portion + usize::from(slot < frames % threads);
                    for frame in start..end {
                        if (frame - start) % 1024 == 0 {
                            check(cancel)?;
                        }
                        for ch in 0..track.channels {
                            let v = sample(track, frame * track.channels + ch);
                            if !v.is_finite() {
                                return Err("Non-finite PCM sample".into());
                            }
                            peak = peak.max(v.abs());
                            if let Some(phases) = phases {
                                for kernel in &phases[1..] {
                                    let mut sum = 0.0;
                                    for (tap, coeff) in kernel.iter().enumerate() {
                                        let index = (frame + tap).wrapping_sub(OVERSAMPLE_HALF);
                                        if index < frames {
                                            sum +=
                                                sample(track, index * track.channels + ch) * coeff;
                                        }
                                    }
                                    peak = peak.max(sum.abs());
                                }
                            }
                        }
                    }
                    Ok((planes, peak))
                })
                .map_err(|e| format!("Cannot start audio worker: {e}"))?;
            jobs.push(job);
        }
        for job in jobs {
            let (channels, peak) = job.join().map_err(|_| "Audio worker failed")??;
            for (ch, power) in channels {
                planes[ch] = power;
            }
            result.peak = result.peak.max(peak);
        }
        Ok(())
    })?;
    for i in 0..planes[0].len() {
        let power = planes
            .iter()
            .zip(&weights)
            .map(|(p, w)| p[i] * w)
            .sum::<f64>();
        let duration = (frames as f64 * 10.0 / track.sample_rate as f64 - i as f64).clamp(0.0, 1.0);
        if duration > 0.0 {
            result.cells.push((power, duration));
        }
    }
    Ok(result)
}
