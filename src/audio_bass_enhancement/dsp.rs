//! A complementary, zero-phase bass split. Only the change to the bass
//! travels through the transform. The dry path has no delay or phase shift.

use super::{check_cancel, R};
use crate::conversion_resources::Job;
use crate::spectral_audio_editor::Twiddles;
use std::f64::consts::{PI, TAU};
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug)]
pub(super) struct Settings {
    pub gain: f64,
    pub cutoff: f64,
    pub harmonics: f64,
    pub original: f64,
    pub level: f64,
    pub protect: bool,
}

pub(super) struct Measurement {
    pub before: f64,
    pub after: f64,
    pub effect_scale: f64,
    pub level: f64,
}

struct Plan {
    fft: Twiddles,
    window: Vec<f64>,
    bass: Vec<f64>,
}

impl Plan {
    fn new(n: usize, cutoff_bin: f64) -> Self {
        // Taper into the stop band inside the selected range. The periodic
        // Hann window has squared overlap sum 3/2 at quarter-window hops.
        let window = (0..n)
            .map(|i| 0.5 - 0.5 * (TAU * i as f64 / n as f64).cos())
            .collect();
        let bass = (0..=n / 2)
            .map(|k| {
                let edge = ((1.0 - k as f64 / cutoff_bin) * 5.0).clamp(0.0, 1.0);
                0.5 - 0.5 * (PI * edge).cos()
            })
            .collect();
        Self {
            fft: Twiddles::new(n),
            window,
            bass,
        }
    }

    fn difference(
        &self,
        input: &[f64],
        channels: usize,
        task: usize,
        settings: Settings,
    ) -> Vec<f64> {
        let n = self.window.len();
        let frames = input.len() / channels;
        let channel = task % channels;
        let offset = (task / channels) * (n / 4);
        // Reflect the file ends so the first and last real frames get the
        // same overlap weights and filter as the middle of the programme.
        let mut re: Vec<_> = self
            .window
            .iter()
            .enumerate()
            .map(|(i, w)| {
                let t = (offset + i) as isize - (3 * n / 4) as isize;
                let mirrored = t.rem_euclid(2 * frames as isize) as usize;
                let frame = mirrored.min(2 * frames - 1 - mirrored);
                w * input[frame * channels + channel]
            })
            .collect();
        let mut im = vec![0.0; n];
        self.fft.fft(&mut re, &mut im, false);
        // Retain the analytic (positive frequency) half of the bass.
        // Its real part is the filtered signal and its imaginary part is
        // the quadrature component used by the harmonic generator.
        for k in 0..=n / 2 {
            let factor = if k == 0 { 1.0 } else { 2.0 * self.bass[k] };
            re[k] *= factor;
            im[k] *= factor;
        }
        re[n / 2 + 1..].fill(0.0);
        im[n / 2 + 1..].fill(0.0);
        let delta = settings.gain * settings.original - 1.0;
        if settings.harmonics == 0.0 {
            self.fft.fft(&mut re, &mut im, true);
            for x in &mut re {
                *x *= delta;
            }
            return re;
        }

        // Constrain the generator's excitation so even its third harmonic
        // stays below Nyquist for unusually high crossover settings.
        let mut change = if self.bass[n / 6] > 0.0 {
            let (mut base, mut phase) = (re.clone(), im.clone());
            self.fft.fft(&mut base, &mut phase, true);
            re[n / 6..].fill(0.0);
            im[n / 6..].fill(0.0);
            self.fft.fft(&mut re, &mut im, true);
            base
        } else {
            self.fft.fft(&mut re, &mut im, true);
            re.clone()
        };
        // For z = r exp(i phase), form r cos(2 phase) and r cos(3 phase).
        // Dividing out the envelope keeps the mix proportional even on
        // quiet notes, without rectifier DC or hard clipping the full mix.
        for (x, y) in re.iter_mut().zip(&mut im) {
            let amplitude = (*x * *x + *y * *y).sqrt();
            if amplitude > 0.0 {
                let c = *x / amplitude;
                let second = 2.0 * c * c - 1.0;
                let third = c * (2.0 * second - 1.0);
                *x = amplitude * (2.0 * second + third) / 3.0;
            }
            *y = 0.0;
        }
        self.fft.fft(&mut re, &mut im, false);
        for k in 0..n {
            let bin = k.min(n - k);
            let weight = if bin <= 1 { 0.0 } else { self.bass[bin] };
            re[k] *= weight;
            im[k] *= weight;
        }
        self.fft.fft(&mut re, &mut im, true);
        for (bass, harmonic) in change.iter_mut().zip(re) {
            *bass = *bass * delta + harmonic * settings.harmonics;
        }
        change
    }
}

pub(super) fn process(
    samples: &mut [f64],
    channels: usize,
    rate: u32,
    settings: Settings,
    job: &Job,
    resident: u64,
    cancel: Option<&AtomicBool>,
) -> R<Measurement> {
    if samples.is_empty() || channels == 0 || samples.len() % channels != 0 {
        return Err("Expected complete, non-empty audio frames".into());
    }
    if !(settings.cutoff > 0.0 && settings.cutoff < f64::from(rate) / 2.0) {
        return Err(format!(
            "cutoff_hz must be positive and below {} Hz for this track",
            f64::from(rate) / 2.0
        ));
    }
    check_cancel(cancel)?;
    let workers = job.schedule.workers;
    // Resolve the passband with at least 20 bins. Beyond the programme's
    // own duration, reflection adds no additional frequency information.
    let frames = samples.len() / channels;
    let desired = (20.0 * f64::from(rate) / settings.cutoff).ceil() as usize;
    let n = desired
        .min(frames.saturating_mul(2))
        .max(8)
        .checked_next_power_of_two()
        .ok_or("Bass transform size overflow")?;
    let hop = n / 4;
    let tasks = (frames.div_ceil(hop) + 3)
        .checked_mul(channels)
        .ok_or("Audio size overflow")?;
    let footprint = (n as u64)
        .saturating_mul(48 + 32 * workers.min(tasks) as u64)
        .saturating_add((samples.len() as u64).saturating_mul(16));
    job.ensure(resident.saturating_add(footprint))?;
    let mut difference = vec![0.0; samples.len()];
    if settings.gain * settings.original != 1.0 || settings.harmonics != 0.0 {
        let plan = Plan::new(n, settings.cutoff * n as f64 / f64::from(rate));
        for first in (0..tasks).step_by(workers) {
            check_cancel(cancel)?;
            let parts = job.schedule.ordered((tasks - first).min(workers), |index| {
                check_cancel(cancel)?;
                Ok::<_, String>(plan.difference(samples, channels, first + index, settings))
            });
            // Reduce in ascending time order, independent of worker count.
            for (index, part) in parts.into_iter().enumerate() {
                let task = first + index;
                let start = (task / channels) * hop;
                let skip = (3 * hop).saturating_sub(start);
                let dst = start.saturating_sub(3 * hop) * channels + task % channels;
                for (out, (x, w)) in difference[dst..]
                    .iter_mut()
                    .step_by(channels)
                    .zip(part?.into_iter().zip(&plan.window).skip(skip))
                {
                    *out += x * w * (2.0 / 3.0);
                }
            }
        }
    }

    // Find one linked amount of bass headroom for the entire track. Reducing
    // only the added component avoids pumping or attenuating the dry treble.
    let lanes = workers.min(samples.len());
    let range = |i: usize| {
        let at = |j: usize| samples.len() / lanes * j + j.min(samples.len() % lanes);
        at(i)..at(i + 1)
    };
    let peaks = job.schedule.ordered(lanes, |i| {
        let mut peak = 0.0f64;
        for &x in &samples[range(i)] {
            if !x.is_finite() {
                return Err("Non-finite source sample".to_string());
            }
            peak = peak.max(x.abs());
        }
        Ok(peak)
    });
    let before = peaks
        .into_iter()
        .try_fold(0.0f64, |a, p| p.map(|p| a.max(p)))?;
    let level = if settings.protect && before * settings.level > 1.0 {
        before.recip()
    } else {
        settings.level
    };
    let mut effect_scale = 1.0f64;
    if settings.protect {
        let scales = job.schedule.ordered(lanes, |i| {
            let mut scale = 1.0f64;
            for j in range(i) {
                let change = difference[j] * level;
                let dry = samples[j] * level;
                if (dry + change).abs() > 1.0 && change != 0.0 {
                    scale = scale.min((change.signum() - dry) / change);
                }
            }
            scale.max(0.0)
        });
        effect_scale = scales.into_iter().fold(1.0, f64::min);
    }
    check_cancel(cancel)?;
    let mut after = 0.0f64;
    for (x, d) in samples.iter_mut().zip(difference) {
        *x = (*x + effect_scale * d) * level;
        if !x.is_finite() {
            return Err("Bass processing overflow. Reduce gain_db or output_db".into());
        }
        after = after.max(x.abs());
    }
    Ok(Measurement {
        before,
        after,
        effect_scale,
        level,
    })
}
