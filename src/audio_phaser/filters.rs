//! A first-order all-pass in normalized lattice form. For a fixed pole
//! H(z) = (a + z^-1) / (1 + a z^-1). The scattering matrix is orthogonal
//! at *each sample*, including while the coefficient moves.
use super::{check, Config, R};
use crate::audio_mastering::{ChannelLayout, ChannelRole};
use crate::media_pipeline::compute::ConversionSchedule;
use std::f64::consts::{PI, TAU};
use std::sync::{atomic::AtomicBool, Mutex};

#[derive(Clone, Copy)]
struct Rotation {
    a: f64,
    b: f64,
}

impl Rotation {
    fn new(warped_center: f64, sweep: f64) -> Self {
        // Symmetric sweep in log prewarped frequency. No pole crosses DC
        // or Nyquist, even at full depth and an exact oscillator extremum.
        let p = warped_center * (1.0 + sweep).sqrt();
        let q = (1.0 - sweep).sqrt();
        let limit = 1.0 - f64::EPSILON;
        let a = ((p - q) / (p + q)).clamp(-limit, limit);
        Self {
            a,
            b: ((1.0 - a) * (1.0 + a)).sqrt(),
        }
    }

    fn stage(self, input: f64, state: &mut f64) -> f64 {
        let output = self.a * input + self.b * *state;
        *state = self.b * input - self.a * *state;
        output
    }
}

struct Channel {
    stages: Vec<f64>,
    previous: f64,
    side: usize,
}

fn right_channel(channels: usize, mask: Option<u32>, index: usize) -> bool {
    if channels == 1 {
        return false;
    }
    if let Some(mask) = mask.filter(|m| m.count_ones() as usize == channels) {
        let speaker = (0..32).filter(|bit| mask & (1 << bit) != 0).nth(index);
        return matches!(speaker, Some(1 | 5 | 7 | 10 | 14 | 17));
    }
    if let Some(layout) = ChannelLayout::from_channels(channels) {
        return matches!(
            layout.role(index),
            ChannelRole::Right | ChannelRole::RightSurround | ChannelRole::RightSurroundBack
        );
    }
    index % 2 == 1
}

pub(super) struct Phaser {
    config: Config,
    channels: Vec<Mutex<Channel>>,
    center: f64,
    step: f64,
    offset: f64,
    frame: u64,
}

impl Phaser {
    pub fn new(config: Config, rate: u32, channels: usize, mask: Option<u32>) -> R<Self> {
        let nyquist = f64::from(rate) / 2.0;
        if channels == 0 || rate == 0 {
            return Err("Empty audio layout".into());
        }
        if config.center_hz >= nyquist {
            return Err(format!(
                "center_hz must be below {nyquist} Hz for this track"
            ));
        }
        if config.rate_hz >= nyquist {
            return Err(format!("rate_hz must be below {nyquist} Hz for this track"));
        }
        let mut states = Vec::new();
        for index in 0..channels {
            let mut stages = Vec::new();
            if config.mix != 0.0 {
                stages
                    .try_reserve_exact(config.stages)
                    .map_err(|e| format!("Phaser stages: {e}"))?;
                stages.resize(config.stages, 0.0);
            }
            states.push(Mutex::new(Channel {
                stages,
                previous: 0.0,
                side: usize::from(right_channel(channels, mask, index)),
            }));
        }
        Ok(Self {
            config,
            channels: states,
            // Avoid a zero tangent at the smallest positive representable
            // input, where the full-depth sweep can also drive q to zero.
            center: (PI * 0.5 * (config.center_hz / nyquist))
                .tan()
                .max(f64::MIN_POSITIVE),
            step: config.rate_hz / f64::from(rate),
            offset: config.stereo_phase_deg.rem_euclid(360.0).to_radians(),
            frame: 0,
        })
    }

    // Generate independent pieces of the modulation curve in parallel,
    // including for mono. Absolute frame positions keep the result invariant
    // under changes to worker counts and I/O boundaries. Each channel alone
    // owns its recursive state, and processes its frames in strict order.
    pub fn process(
        &mut self,
        samples: &mut [f64],
        schedule: &ConversionSchedule,
        stop: &AtomicBool,
    ) -> R<()> {
        check(stop)?;
        let channels = self.channels.len();
        if !samples.len().is_multiple_of(channels) || samples.iter().any(|x| !x.is_finite()) {
            return Err("Incomplete or nonfinite audio samples".into());
        }
        if self.config.mix == 0.0 || samples.is_empty() {
            return Ok(());
        }
        let frames = samples.len() / channels;
        let tasks = schedule.workers.min(frames);
        let boundary = |i: usize| (frames / tasks) * i + i.min(frames % tasks);
        let curves = schedule
            .ordered(tasks, |i| -> R<_> {
                let mut part = Vec::new();
                part.try_reserve_exact(boundary(i + 1) - boundary(i))
                    .map_err(|e| e.to_string())?;
                for n in boundary(i)..boundary(i + 1) {
                    if n % 1024 == 0 {
                        check(stop)?;
                    }
                    let phase = TAU * (((self.frame + n as u64) as f64 * self.step).fract());
                    let coefficient =
                        |angle: f64| Rotation::new(self.center, self.config.depth * angle.sin());
                    let left = coefficient(phase);
                    let right = if channels == 1 || self.offset == 0.0 {
                        left
                    } else {
                        coefficient(phase + self.offset)
                    };
                    part.push([left, right]);
                }
                Ok(part)
            })
            .into_iter()
            .collect::<R<Vec<_>>>()?;
        if schedule.observed_workers() < tasks {
            return Err(format!(
                "Unable to start the requested {} CPU workers",
                schedule.workers
            ));
        }
        let planes = schedule.ordered(channels, |index| -> R<_> {
            let mut ch = self.channels[index]
                .lock()
                .map_err(|_| "Phaser state interrupted")?;
            let mut plane = Vec::new();
            plane.try_reserve_exact(frames).map_err(|e| e.to_string())?;
            for (n, pair) in curves.iter().flatten().enumerate() {
                if n % 1024 == 0 {
                    check(stop)?;
                }
                let dry = samples[n * channels + index];
                // One-sample delay breaks the algebraic loop. The return
                // gain is strictly below unity in magnitude and the return
                // signal is bounded even during sustained overload.
                let mut wet = dry + self.config.feedback * ch.previous;
                let rotation = pair[ch.side];
                for section in ch.stages.chunks_mut(1024) {
                    check(stop)?;
                    for memory in section {
                        wet = rotation.stage(wet, memory);
                    }
                }
                ch.previous = wet.clamp(-1.0, 1.0);
                let output = (1.0 - self.config.mix) * dry + self.config.mix * wet;
                if !output.is_finite() {
                    return Err("Phaser sample exceeds numeric range".into());
                }
                plane.push(output);
            }
            Ok(plane)
        });
        for (index, plane) in planes.into_iter().enumerate() {
            for (slot, value) in samples[index..].iter_mut().step_by(channels).zip(plane?) {
                *slot = value;
            }
        }
        self.frame += frames as u64;
        Ok(())
    }
}
