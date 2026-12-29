// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! A fractional delay bank. Each channel has its own feedback history.
//! Phase is a function of the absolute frame, independent of worker boundaries.

use super::{check_cancel, R};
use crate::audio_mastering::Soundtrack;
use crate::media_pipeline::compute::ConversionSchedule;
use std::f64::consts::{PI, TAU};
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug)]
pub(super) struct Chorus {
    pub voices: usize,
    pub delay_ms: f64,
    pub rate_hz: f64,
    pub depth_ms: f64,
    pub stereo_spread: f64,
    pub feedback: f64,
    pub mix: f64,
}

type Phase = (f64, f64);

fn buffer<T>(len: usize) -> R<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|e| format!("Chorus buffer allocation failed: {e}"))?;
    Ok(v)
}

impl Chorus {
    pub fn validate(&self) -> R<()> {
        if self.voices == 0 {
            return Err("voices must be positive".into());
        }
        if !(self.delay_ms >= 0.0 && self.depth_ms >= 0.0 && self.depth_ms <= self.delay_ms)
            || !(self.delay_ms + self.depth_ms).is_finite()
        {
            return Err(
                "delay_ms and depth_ms must be nonnegative, with depth_ms at most delay_ms".into(),
            );
        }
        if !self.rate_hz.is_finite() || self.rate_hz < 0.0 {
            return Err("rate_hz must be finite and nonnegative".into());
        }
        for (name, value) in [("stereo_spread", self.stereo_spread), ("mix", self.mix)] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{name} must be between 0 and 1"));
            }
        }
        if !self.feedback.is_finite() || self.feedback.abs() >= 1.0 {
            return Err("feedback must be strictly between -1 and 1".into());
        }
        Ok(())
    }

    pub fn apply(
        &self,
        track: &mut Soundtrack,
        schedule: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> R<()> {
        self.validate()?;
        let channels = track.channels;
        let frames = track.frames();
        let rate = f64::from(track.sample_rate);
        if channels == 0 || frames == 0 || frames * channels != track.samples.len() || rate == 0.0 {
            return Err("Chorus requires complete audio frames".into());
        }
        if self.rate_hz >= rate / 2.0 {
            return Err("rate_hz must be below half the sample rate".into());
        }
        let base = self.delay_ms * (rate / 1000.0);
        let excursion = self.depth_ms * (rate / 1000.0);
        if !(base + excursion).is_finite() {
            return Err("Chorus delay exceeds the sample clock range".into());
        }
        if self.feedback != 0.0 && base - excursion < 1.0 {
            return Err(
                "Feedback requires at least one sample of delay at minimum modulation".into(),
            );
        }
        check_cancel(cancel)?;
        if self.mix == 0.0 {
            return Ok(());
        }

        // Distribute the taps over half a cycle. A half-cycle shift between
        // ears then remains audible even with an even number of voices.
        let mut phases = buffer(self.voices)?;
        for voice in 0..self.voices {
            if voice % 1024 == 0 {
                check_cancel(cancel)?;
            }
            phases.push((PI * voice as f64 / self.voices as f64).sin_cos());
        }
        let increment = TAU * self.rate_hz / rate;
        let oscillators = |first: usize, end: usize| -> R<Vec<Phase>> {
            let mut block = buffer(end - first)?;
            for frame in first..end {
                if frame % 1024 == 0 {
                    check_cancel(cancel)?;
                }
                block.push((frame as f64 * increment).sin_cos());
            }
            Ok(block)
        };
        let stripes = schedule.workers.min(frames);
        let range = |i: usize| {
            let boundary = |j| frames / stripes * j + (frames % stripes).min(j);
            boundary(i)..boundary(i + 1)
        };
        let right = (PI * self.stereo_spread).sin_cos();
        let dry = |i: usize| {
            track
                .source_f64_samples
                .as_ref()
                .map_or_else(|| f64::from(track.samples[i]), |exact| exact[i])
        };

        // Linear interpolation is a convex sum, keeping the gain around
        // the entire feedback loop below unity even as the taps move.
        let wet_sample = |channel: usize, frame: usize, phase: Phase, history: &[f64]| -> R<f64> {
            let (sin, cos) = if channel % 2 == 0 {
                phase
            } else {
                (
                    phase.0 * right.1 + phase.1 * right.0,
                    phase.1 * right.1 - phase.0 * right.0,
                )
            };
            let read = |position: usize| {
                let input = dry(position * channels + channel);
                if self.feedback == 0.0 {
                    input
                } else {
                    input + self.feedback * history[position]
                }
            };
            let mut sum = 0.0;
            for (i, &(s, c)) in phases.iter().enumerate() {
                if i % 1024 == 0 && i != 0 {
                    check_cancel(cancel)?;
                }
                let delay = base + excursion * (sin * c + cos * s).clamp(-1.0, 1.0);
                let whole = delay as usize;
                if let Some(recent) = frame.checked_sub(whole) {
                    let a = read(recent);
                    let b = recent.checked_sub(1).map_or(0.0, read);
                    sum += a + (b - a) * (delay - whole as f64);
                }
            }
            Ok(sum / self.voices as f64)
        };

        let mut wet = buffer::<f64>(track.samples.len())?;
        if self.feedback == 0.0 {
            // Without recurrence every time range is independent, even in mono.
            for block in schedule.ordered(stripes, |i| -> R<Vec<f64>> {
                let frames = range(i);
                let mut out = buffer(frames.len() * channels)?;
                for frame in frames {
                    if frame % 1024 == 0 {
                        check_cancel(cancel)?;
                    }
                    let phase = (frame as f64 * increment).sin_cos();
                    for channel in 0..channels {
                        out.push(wet_sample(channel, frame, phase, &[])?);
                    }
                }
                Ok(out)
            }) {
                wet.extend(block?);
            }
        } else {
            // Compute the oscillator in parallel for mono too. Only the
            // feedback recurrence within a single channel is sequential.
            let mut lfo = buffer(frames)?;
            for block in schedule.ordered(stripes, |i| oscillators(range(i).start, range(i).end)) {
                lfo.extend(block?);
            }
            wet.resize(track.samples.len(), 0.0);
            let planes = schedule.ordered(channels, |channel| -> R<Vec<f64>> {
                let mut history = buffer(frames)?;
                for (frame, &phase) in lfo.iter().enumerate() {
                    if frame % 1024 == 0 {
                        check_cancel(cancel)?;
                    }
                    history.push(wet_sample(channel, frame, phase, &history)?);
                }
                Ok(history)
            });
            for (channel, plane) in planes.into_iter().enumerate() {
                for (frame, sample) in plane?.into_iter().enumerate() {
                    wet[frame * channels + channel] = sample;
                }
            }
        }
        for (i, delayed) in wet.into_iter().enumerate() {
            if i % 4096 == 0 {
                check_cancel(cancel)?;
            }
            let input = track
                .source_f64_samples
                .as_ref()
                .map_or_else(|| f64::from(track.samples[i]), |exact| exact[i]);
            let mixed = (1.0 - self.mix) * input + self.mix * delayed;
            if !(mixed as f32).is_finite() {
                return Err("Chorus result exceeds the audio sample range".into());
            }
            track.samples[i] = mixed as f32;
            if let Some(exact) = track.source_f64_samples.as_mut() {
                exact[i] = mixed;
            }
        }
        Ok(())
    }
}
