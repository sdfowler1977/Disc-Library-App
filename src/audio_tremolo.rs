//! Sample-clock tremolo and equal-power stereo panning.
//!
//! Zero degrees is the rising midpoint. The stereo offset advances the
//! right side relative to the left. In pan mode the two sides are already
//! complementary at zero offset. Full depth moves all the way to either
//! speaker. At zero depth or zero mix even a mono input stays unchanged.

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Tremolo,
    AutoPan,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Waveform {
    Sine,
    Triangle,
    SmoothedSquare,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub mode: Mode,
    pub waveform: Waveform,
    pub rate_hz: f64,
    pub depth: f64,
    pub phase_deg: f64,
    pub stereo_offset_deg: f64,
    pub mix: f64,
    /// Fraction of one period occupied by each transition.
    pub square_smoothing: f64,
}

impl Settings {
    pub fn validate(self) -> Result<(), String> {
        if !self.rate_hz.is_finite() || self.rate_hz <= 0.0 {
            return Err("rate_hz must be positive and finite".into());
        }
        for (key, value) in [("depth", self.depth), ("mix", self.mix)] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{key} must be between 0 and 1"));
            }
        }
        if !self.phase_deg.is_finite() || !self.stereo_offset_deg.is_finite() {
            return Err("phase_deg and stereo_offset_deg must be finite".into());
        }
        if !(self.square_smoothing > 0.0 && self.square_smoothing <= 0.5) {
            return Err("square_smoothing must be above 0 and at most half a cycle".into());
        }
        Ok(())
    }

    pub fn bypass(self) -> bool {
        self.depth == 0.0 || self.mix == 0.0
    }

    fn wave(self, turns: f64) -> f64 {
        let t = turns.fract();
        if self.waveform == Waveform::Sine {
            return (std::f64::consts::TAU * t).sin();
        }
        let triangle = if t < 0.25 {
            4.0 * t
        } else if t < 0.75 {
            2.0 - 4.0 * t
        } else {
            4.0 * t - 4.0
        };
        match self.waveform {
            Waveform::Triangle => triangle,
            _ => {
                // Cubic Hermite edges meet both plateaus at zero slope.
                let x = (triangle / (2.0 * self.square_smoothing)).clamp(-1.0, 1.0);
                x * (1.5 - 0.5 * x * x)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum Side {
    Left,
    Right,
    Center,
}

/// WAVE speaker positions, in ascending mask order. With no speaker
/// description use the product's standard quad, 5.0, 5.1, 6.1 and 7.1 order.
fn layout(channels: usize, mask: u32) -> Result<Vec<Side>, String> {
    use Side::*;
    if mask != 0 {
        return Ok((0..32)
            .filter(|bit| mask & (1 << bit) != 0)
            .map(|bit| match bit {
                0 | 4 | 6 | 9 | 12 | 15 => Left,
                1 | 5 | 7 | 10 | 14 | 17 => Right,
                _ => Center,
            })
            .collect());
    }
    let mut sides = Vec::new();
    sides
        .try_reserve_exact(channels)
        .map_err(|e| e.to_string())?;
    for i in 0..channels {
        sides.push(match (channels, i) {
            (1, _) => Center,
            (_, 0) => Left,
            (_, 1) => Right,
            (4, 2) | (5, 3) | (7, 5) => Left,
            (4, 3) | (5, 4) | (7, 6) => Right,
            (_, 2 | 3) | (7, 4) => Center,
            _ if i % 2 == 0 => Left,
            _ => Right,
        });
    }
    Ok(sides)
}

pub trait Sample: Copy + Send + Sync + Into<f64> {
    fn from_sample(x: f64) -> Self;
}
impl Sample for f32 {
    fn from_sample(x: f64) -> Self {
        x as f32
    }
}
impl Sample for f64 {
    fn from_sample(x: f64) -> Self {
        x
    }
}

pub struct Tremolo {
    settings: Settings,
    channels: usize,
    sides: Vec<Side>,
    phase: f64,
    offset: f64,
    step: f64,
    frame: u64,
}

impl Tremolo {
    pub fn new(settings: Settings, rate: u32, channels: usize, mask: u32) -> Result<Self, String> {
        settings.validate()?;
        if channels == 0 || rate == 0 {
            return Err("Audio needs a sample rate and channels".into());
        }
        if settings.rate_hz >= f64::from(rate) / 2.0 {
            return Err(format!(
                "rate_hz must be below half the sample rate ({rate} Hz)"
            ));
        }
        if mask != 0 && mask.count_ones() as usize != channels {
            return Err("Channel mask disagrees with the audio channel count".into());
        }
        let sides = if settings.mode == Mode::AutoPan && channels == 1 && !settings.bypass() {
            vec![Side::Left, Side::Right]
        } else {
            layout(channels, mask)?
        };
        Ok(Self {
            settings,
            channels,
            sides,
            phase: settings.phase_deg.rem_euclid(360.0) / 360.0,
            offset: settings.stereo_offset_deg.rem_euclid(360.0) / 360.0,
            step: settings.rate_hz / f64::from(rate),
            frame: 0,
        })
    }

    pub fn output_channels(&self) -> usize {
        self.sides.len()
    }

    pub fn frames(&self) -> u64 {
        self.frame
    }

    fn gains(&self, frame: u64) -> [f64; 3] {
        // Derive each point from the absolute sample clock. Rounding and
        // phase are independent of block boundaries and worker partitions.
        let t = (frame as f64 * self.step).fract() + self.phase;
        let s = self.settings;
        let l = s.wave(t);
        let r = if self.offset == 0.0 {
            l
        } else {
            s.wave(t + self.offset)
        };
        let balance = |wet: f64| 1.0 + s.mix * (wet - 1.0);
        match s.mode {
            Mode::Tremolo => {
                let gain = |wave: f64| balance(1.0 - s.depth * (1.0 - wave) * 0.5);
                [gain(l), gain(r), gain(l)]
            }
            Mode::AutoPan => {
                // Interpolate in power, then crossfade wet and dry samples.
                let gain = |wave: f64| balance((1.0 - s.depth * (1.0 - wave) * 0.5).sqrt());
                [gain(-l), gain(r), 1.0]
            }
        }
    }

    fn render<T: Sample>(
        &self,
        first: u64,
        input: &[T],
        output: &mut [T],
        stop: &AtomicBool,
    ) -> Result<(), String> {
        let frames = input
            .chunks_exact(self.channels)
            .zip(output.chunks_exact_mut(self.sides.len()));
        for (index, (src, dst)) in frames.enumerate() {
            if stop.load(Ordering::Relaxed) {
                return Err("Cancelled".into());
            }
            let gains = self.gains(first + index as u64);
            for (ch, sample) in dst.iter_mut().enumerate() {
                let value = src[if self.channels == 1 { 0 } else { ch }].into();
                if !value.is_finite() {
                    return Err("Audio contains a non-finite sample".into());
                }
                *sample = T::from_sample(value * gains[self.sides[ch] as usize]);
            }
        }
        Ok(())
    }

    /// Render complete interleaved frames. The caller discards the output on
    /// error. Only a successful block advances the clock. Returns the number
    /// of workers that received frames, including the calling thread.
    pub fn process<T: Sample>(
        &mut self,
        input: &[T],
        output: &mut [T],
        workers: usize,
        stop: &AtomicBool,
    ) -> Result<usize, String> {
        let frames = input.len() / self.channels;
        if input.len() % self.channels != 0
            || frames.checked_mul(self.sides.len()) != Some(output.len())
        {
            return Err("Incomplete frame or mismatched output buffer".into());
        }
        if frames == 0 {
            return Ok(0);
        }
        let end = self
            .frame
            .checked_add(frames as u64)
            .ok_or("Audio clock overflow")?;
        let requested = if workers == 0 {
            thread::available_parallelism().map_or(1, usize::from)
        } else {
            workers
        };
        // Each non-empty partition gets a worker, even on mono material.
        let count = requested.min(frames);
        let engine = &*self;
        thread::scope(|scope| {
            let mut handles = Vec::new();
            handles
                .try_reserve_exact(count - 1)
                .map_err(|e| e.to_string())?;
            let mut tail = output;
            let mut start = 0;
            for partition in 0..count - 1 {
                let n = frames / count + usize::from(partition < frames % count);
                let (out, rest) = tail.split_at_mut(n * engine.sides.len());
                tail = rest;
                let src = &input[start * engine.channels..(start + n) * engine.channels];
                let first = engine.frame + start as u64;
                handles.push(
                    thread::Builder::new()
                        .spawn_scoped(scope, move || engine.render(first, src, out, stop))
                        .map_err(|e| format!("Cannot start audio worker: {e}"))?,
                );
                start += n;
            }
            let result = engine.render(
                engine.frame + start as u64,
                &input[start * engine.channels..],
                tail,
                stop,
            );
            for handle in handles {
                handle.join().map_err(|_| "Audio worker failed")??;
            }
            result
        })?;
        self.frame = end;
        Ok(count)
    }
}

