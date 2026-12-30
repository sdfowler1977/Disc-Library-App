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

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        Settings {
            mode: Mode::Tremolo,
            waveform: Waveform::Sine,
            rate_hz: 1.0,
            depth: 1.0,
            phase_deg: 0.0,
            stereo_offset_deg: 0.0,
            mix: 1.0,
            square_smoothing: 0.1,
        }
    }

    fn render(s: Settings, channels: usize, mask: u32, frames: usize) -> Vec<f64> {
        let mut effect = Tremolo::new(s, 1000, channels, mask).unwrap();
        let mut output = vec![0.0; frames * effect.output_channels()];
        effect
            .process(
                &vec![1.0; frames * channels],
                &mut output,
                3,
                &AtomicBool::new(false),
            )
            .unwrap();
        output
    }

    #[test]
    fn waveform_extrema_edges_and_phase() {
        let mut s = settings();
        for shape in [Waveform::Sine, Waveform::Triangle, Waveform::SmoothedSquare] {
            s.waveform = shape;
            let out = render(s, 1, 0, 1001);
            for (i, expected) in [(0, 0.5), (250, 1.0), (500, 0.5), (750, 0.0), (1000, 0.5)] {
                assert!((out[i] - expected).abs() < 1e-12);
            }
            match shape {
                Waveform::Sine => assert!((out[125] - (0.5 + 0.5 / 2f64.sqrt())).abs() < 1e-12),
                Waveform::Triangle => assert_eq!(out[125], 0.75),
                Waveform::SmoothedSquare => {
                    assert_eq!(out[25], 0.84375);
                    assert_eq!(out[50], 1.0);
                    assert!(out[49] - out[48] < out[2] - out[1]);
                    assert!(out[499] > 0.5 && out[501] < 0.5);
                }
            }
        }
        s.phase_deg = -450.0;
        s.stereo_offset_deg = 540.0;
        s.depth = 0.6;
        s.mix = 0.25;
        assert_eq!(render(s, 2, 0, 1), [0.85, 1.0]);
    }

    #[test]
    fn clock_is_identical_across_buffers_and_threads() {
        let mut s = settings();
        s.rate_hz = 5.78125;
        s.phase_deg = 46.83;
        s.stereo_offset_deg = -105.25;
        let stop = AtomicBool::new(false);
        for shape in [Waveform::Sine, Waveform::Triangle, Waveform::SmoothedSquare] {
            s.waveform = shape;
            for mode in [Mode::AutoPan, Mode::Tremolo] {
                s.mode = mode;
                let input = vec![0.724f32; 48007 * 6];
                let mut serial = vec![0.0; input.len()];
                let mut split = serial.clone();
                let mut single = Tremolo::new(s, 48000, 6, 0).unwrap();
                let mut parallel = Tremolo::new(s, 48000, 6, 0).unwrap();
                single.process(&input, &mut serial, 1, &stop).unwrap();
                for (src, dst) in input.chunks(4111 * 6).zip(split.chunks_mut(4111 * 6)) {
                    assert_eq!(parallel.process(src, dst, 5, &stop).unwrap(), 5);
                }
                assert_eq!(split, serial);
                assert_eq!(parallel.frames(), 48007);
            }
        }
    }

    #[test]
    fn stereo_pan_power_and_speaker_roles() {
        let mut s = settings();
        s.mode = Mode::AutoPan;
        let mono = render(s, 1, 0, 1000);
        assert_eq!(mono.len(), 2000);
        assert_eq!(&mono[500..502], &[0.0, 1.0]);
        assert_eq!(&mono[1500..1502], &[1.0, 0.0]);
        for pair in mono.chunks_exact(2) {
            assert!((pair[0].powi(2) + pair[1].powi(2) - 1.0).abs() < 1e-12);
        }
        s.phase_deg = 90.0;
        assert_eq!(render(s, 6, 0, 1), [0., 1., 1., 1., 0., 1.]);
        assert_eq!(render(s, 5, 0x607, 1), [0., 1., 1., 0., 1.]);
        assert_eq!(render(s, 8, 0, 1), [0., 1., 1., 1., 0., 1., 0., 1.]);
        s.mix = 0.0;
        assert_eq!(render(s, 1, 0, 1), [1.0]);
        s.depth = 0.0;
        s.mix = 1.0;
        assert_eq!(render(s, 1, 0, 1), [1.0]);
    }

    #[test]
    fn invalid_settings_partial_frames_and_cancel_do_not_advance() {
        let s = settings();
        let pan = Settings {
            mode: Mode::AutoPan,
            ..s
        };
        assert!(Tremolo::new(pan, 48000, 1, 3).is_err());
        for invalid in [
            Settings { rate_hz: 0.0, ..s },
            Settings {
                rate_hz: 500.0,
                ..s
            },
            Settings {
                phase_deg: f64::NAN,
                ..s
            },
            Settings {
                stereo_offset_deg: f64::INFINITY,
                ..s
            },
            Settings { depth: -0.01, ..s },
            Settings { mix: 1.01, ..s },
            Settings {
                square_smoothing: 0.0,
                ..s
            },
        ] {
            assert!(Tremolo::new(invalid, 1000, 2, 0).is_err());
        }
        let mut t = Tremolo::new(s, 1000, 2, 0).unwrap();
        let stop = AtomicBool::new(false);
        assert!(t.process(&[0.0], &mut [], 2, &stop).is_err());
        assert!(t
            .process(&[f32::NAN, 0.0], &mut [0.0; 2], 2, &stop)
            .is_err());
        stop.store(true, Ordering::Relaxed);
        assert!(t.process(&[0.0; 30], &mut [0.0; 30], 3, &stop).is_err());
        assert_eq!(t.frames(), 0);
    }
}
