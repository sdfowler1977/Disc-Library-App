//! BS.1770 integrated loudness. Keep the linear energy of each tenth of a
//! second so the album gets its own overlapping windows and both gates.
use super::{check, AtomicBool, R};
use crate::audio_mastering::Soundtrack;
use crate::loudness_normalizer::{gate_integrated_powers, KWeighting, MeasureSettings};
use disc_library::audio_restoration::{
    interpolation_phases, measurement_weights_for, undocumented_measurement_weights,
    OVERSAMPLE_HALF,
};
use std::thread;

fn sample(track: &Soundtrack, index: usize) -> f64 {
    match &track.source_f64_samples {
        Some(exact) => exact[index],
        None => track.samples[index] as f64,
    }
}

/// How one track's channels were weighted for a measurement.
pub(super) struct Weighting {
    /// One weight per measured channel, in decoded channel order.
    pub weights: Vec<f64>,
    /// Some when the file declared no usable channel layout and the
    /// measurement therefore weighted every channel equally: the channel
    /// count and the weight each of those channels received.
    pub undocumented: Option<(usize, f64)>,
}

fn weights(track: &Soundtrack, vorbis: bool, undocumented: &str) -> R<Weighting> {
    if let Some(mask) = track
        .channel_mask
        .filter(|v| v.count_ones() as usize == track.channels)
    {
        let weights = (0..32)
            .filter(|i| mask & (1 << i) != 0)
            .map(|i| match i {
                3 => 0.0, // LFE
                4 | 5 | 8 | 9 | 10 => 1.41,
                _ => 1.0,
            })
            .collect();
        return Ok(Weighting {
            weights,
            undocumented: None,
        });
    }
    let published = measurement_weights_for(track.channels, None);
    match published {
        Ok(mut weights) => {
            if vorbis && matches!(track.channels, 6..=8) {
                // Vorbis puts LFE after the surrounds.
                weights[3..].rotate_left(1);
            }
            return Ok(Weighting {
                weights,
                undocumented: None,
            });
        }
        Err(error) if undocumented == super::REQUIRE_LAYOUT => return Err(error),
        Err(_) => {}
    }
    // A layout the header never names has no documented surround and no
    // named LFE, so nothing in it is down-weighted or excluded. Past the
    // published 1–8 order `measurement_weights_for` answers with an error
    // rather than a fabricated weight; refusing the file there lost a
    // measurement that used to succeed, and dropping its unnamed channels
    // would understate its loudness, so every one of them counts once.
    let channels = track.channels;
    Ok(Weighting {
        weights: undocumented_measurement_weights(channels),
        undocumented: Some((channels, 1.0)),
    })
}

#[derive(Default)]
pub(super) struct Program {
    // Energy divided by the nominal cell length. Only the last entry may
    // represent less than 100 ms. Cells stay anchored to the program start.
    cells: Vec<f64>,
    tail: f64,
    pub peak: f64,
    pub threads: usize,
    /// Some when the measured track declared no usable channel layout and
    /// every one of its channels was weighted 1.0: the channel count and
    /// that weight.
    pub undocumented: Option<(usize, f64)>,
    layout: Option<(u32, usize, Option<u32>, bool)>,
    filters: Vec<KWeighting>,
}

impl Program {
    pub fn loudness(&self) -> Option<f64> {
        let full = self.cells.len() - usize::from(self.tail > 0.0);
        let mut powers: Vec<f64> = self.cells[..full]
            .windows(4)
            .map(|w| w.iter().sum::<f64>() / 4.0)
            .collect();
        if powers.is_empty() && !self.cells.is_empty() {
            // A short clip has one window at its real duration, without
            // invented silence. Digital silence never passes the absolute gate.
            powers.push(self.cells.iter().sum::<f64>() / (full as f64 + self.tail));
        }
        gate_integrated_powers(&powers, &MeasureSettings::default()).0
    }

    fn add_channels(&mut self, planes: Vec<Plane>, weights: &[f64]) {
        let start = self.cells.len() - usize::from(self.tail > 0.0);
        self.cells.resize(start + planes[0].cells.len(), 0.0);
        self.tail = planes[0].tail;
        self.filters.clear();
        for (plane, weight) in planes.into_iter().zip(weights) {
            for (sum, power) in self.cells[start..].iter_mut().zip(plane.cells) {
                *sum += weight * power;
            }
            self.filters.push(plane.filter);
        }
    }
}

#[derive(Clone)]
struct Plane {
    cells: Vec<f64>,
    tail: f64,
    filter: KWeighting,
}

fn channel(
    track: &Soundtrack,
    ch: usize,
    mut filter: KWeighting,
    offset: f64,
    cancel: &AtomicBool,
) -> R<Plane> {
    // Use tenths of a sample for durations. One 100 ms cell then has
    // exactly "rate" units even at rates not divisible by ten. Divide the
    // boundary sample proportionally between cells, never a whole block.
    let rate = f64::from(track.sample_rate);
    let mut remaining = (1.0 - offset) * rate;
    let mut cells = Vec::new();
    let mut sum = 0.0;
    for frame in 0..track.frames() {
        if frame % 4096 == 0 {
            check(cancel)?;
        }
        let value = filter.process(sample(track, frame * track.channels + ch));
        let power = value * value;
        if remaining > 10.0 + rate * 1e-12 {
            sum += power * 10.0;
            remaining -= 10.0;
        } else {
            cells.push((sum + power * remaining) / rate);
            let carried = (10.0 - remaining).max(0.0);
            sum = power * carried;
            remaining = rate - carried;
        }
    }
    let mut tail = (rate - remaining) / rate;
    if tail > 1e-12 {
        cells.push(sum / rate);
    } else {
        tail = 0.0;
    }
    if cells.iter().any(|v| !v.is_finite()) {
        return Err("Non-finite audio energy".into());
    }
    Ok(Plane {
        cells,
        tail,
        filter,
    })
}

impl Program {
    /// The IIR filter state is sequential per speaker. Peak searches are
    /// independent over time, including for mono. Workers share the decoded PCM
    /// and use the full signal as context at interpolation chunk boundaries.
    pub fn measure(
        &mut self,
        track: &Soundtrack,
        vorbis: bool,
        true_peak: bool,
        workers: usize,
        undocumented_channels: &str,
        cancel: &AtomicBool,
    ) -> R<Program> {
        let Weighting {
            weights,
            undocumented,
        } = weights(track, vorbis, undocumented_channels)?;
        let phases = true_peak.then(interpolation_phases);
        let frames = track.frames();
        let threads = workers;
        let mut result = Program {
            threads,
            undocumented,
            ..Program::default()
        };
        // An album is measured as one continuous program. Reuse the per-track
        // pass until a prior filter state or a partial album cell makes the
        // timelines diverge. A format change starts new filters at the same time.
        let layout = (
            track.sample_rate,
            track.channels,
            track.channel_mask,
            vorbis,
        );
        let filters = if self.layout == Some(layout) {
            self.filters.as_slice()
        } else {
            &[]
        };
        let offset = self.tail;
        let separate = !filters.is_empty() || offset > 0.0;
        let jobs_count = if separate {
            2 * track.channels
        } else {
            track.channels
        };
        let mut planes = Vec::with_capacity(jobs_count);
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
                        for job in (slot..jobs_count).step_by(threads) {
                            let ch = job % track.channels;
                            let (filter, start) = if job < track.channels {
                                (KWeighting::new(track.sample_rate), 0.0)
                            } else {
                                (
                                    filters
                                        .get(ch)
                                        .cloned()
                                        .unwrap_or_else(|| KWeighting::new(track.sample_rate)),
                                    offset,
                                )
                            };
                            planes.push((job, channel(track, ch, filter, start, cancel)?));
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
                                                sum += sample(track, index * track.channels + ch)
                                                    * coeff;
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
                planes.extend(channels);
                result.peak = result.peak.max(peak);
            }
            Ok(())
        })?;
        planes.sort_unstable_by_key(|(index, _)| *index);
        let mut planes: Vec<_> = planes.into_iter().map(|(_, plane)| plane).collect();
        let continuation = if separate {
            planes.split_off(track.channels)
        } else {
            planes.clone()
        };
        result.add_channels(planes, &weights);
        self.add_channels(continuation, &weights);
        self.layout = Some(layout);
        self.peak = self.peak.max(result.peak);
        self.threads = self.threads.max(threads);
        Ok(result)
    }
}
