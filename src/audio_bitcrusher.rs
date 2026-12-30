// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Interleaved sample-and-hold and signed PCM quantization. The clock is in
//! input frames. Neither the frame count nor the playback rate changes.

use crate::media_pipeline::compute::ConversionSchedule;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dither {
    Off,
    Rectangular,
    Triangular,
    Highpass,
}

impl Dither {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "off" => Ok(Self::Off),
            "rectangular" => Ok(Self::Rectangular),
            "triangular" => Ok(Self::Triangular),
            "highpass" => Ok(Self::Highpass),
            _ => Err(format!("Unknown bitcrusher dither {name:?}")),
        }
    }

    fn noise(self, channel_key: u64, event: u64) -> f64 {
        // Index the random draws by capture number, not callback or worker.
        // A high-pass pair shares its older draw with the preceding capture.
        let draw = |i: u64| {
            let bits = scramble(channel_key.wrapping_add(i));
            (bits >> 11) as f64 / (1u64 << 53) as f64
        };
        match self {
            Self::Off => 0.0,
            Self::Rectangular => draw(event) - 0.5,
            Self::Triangular => draw(event) - draw(event ^ (1 << 63)),
            Self::Highpass => draw(event) - draw(event.wrapping_sub(1)),
        }
    }
}

fn scramble(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub bit_depth: u8,
    pub rate_divisor: f64,
    pub dither: Dither,
    pub seed: u64,
    pub mix: f64,
}

impl Settings {
    pub fn validate(self) -> Result<(), String> {
        if !(1..=255).contains(&self.bit_depth) {
            return Err("bit_depth must be an integer from 1 to 255 bits".into());
        }
        if !self.rate_divisor.is_finite() || self.rate_divisor < 1.0 {
            return Err("rate_divisor must be finite and at least 1".into());
        }
        if !(0.0..=1.0).contains(&self.mix) {
            return Err("mix must be between 0 (dry) and 1 (wet)".into());
        }
        Ok(())
    }
}

// Every binary64 divisor >= 1 is an integer multiple of this clock's tick.
// A u64 frame position times this scale fits in u128 without rounding.
const TICKS: u128 = 1 << f64::MANTISSA_DIGITS.saturating_sub(1);

pub struct Bitcrusher {
    settings: Settings,
    period: u128,
    scale: f64,
    keys: Vec<u64>,
    held: Vec<f64>,
    position: u64,
}

impl Bitcrusher {
    pub fn new(settings: Settings, channels: usize) -> Result<Self, String> {
        settings.validate()?;
        if channels == 0 {
            return Err("Bitcrusher needs at least one channel".into());
        }
        let mut keys = Vec::new();
        keys.try_reserve_exact(channels)
            .map_err(|e| e.to_string())?;
        keys.extend((0..channels).map(|ch| scramble(settings.seed.wrapping_add(ch as u64))));
        let mut held = Vec::new();
        held.try_reserve_exact(channels)
            .map_err(|e| e.to_string())?;
        held.resize(channels, 0.0);
        Ok(Self {
            settings,
            period: (settings.rate_divisor * TICKS as f64) as u128,
            // A u64 shift would mask depths above 64 back into the low range;
            // the power of two is computed in f64 so every depth through 255
            // stays exact.
            scale: (2f64).powi(i32::from(settings.bit_depth) - 1),
            keys,
            held,
            position: 0,
        })
    }

    pub fn frames(&self) -> u64 {
        self.position
    }

    fn quantize(&self, dry: f64, channel: usize, event: u64) -> f64 {
        let x = dry * self.scale + self.settings.dither.noise(self.keys[channel], event);
        if self.settings.bit_depth == 1 {
            // Two symmetric reconstruction levels avoid a negative-only signal.
            if x < 0.0 {
                -0.5
            } else {
                0.5
            }
        } else {
            x.round().clamp(-self.scale, self.scale - 1.0) / self.scale
        }
    }

    fn stripe(
        &self,
        input: &[f64],
        first: usize,
        end: usize,
        cancelled: &impl Fn() -> bool,
    ) -> Result<(Vec<f64>, Vec<f64>), String> {
        let channels = self.held.len();
        let mut samples = Vec::new();
        samples
            .try_reserve_exact((end - first) * channels)
            .map_err(|e| e.to_string())?;
        let mut wet = self.held.clone();
        let mut event = (u128::from(self.position + first as u64) * TICKS) / self.period;
        let mut capture = (event * self.period).div_ceil(TICKS);
        let mut frame = first;
        while frame < end {
            if cancelled() {
                return Err("Bitcrusher cancelled".into());
            }
            // If the stripe begins part-way through a hold, its capture may
            // be in an earlier stripe, or in the previous input buffer.
            if capture >= u128::from(self.position) {
                let at = (capture - u128::from(self.position)) as usize * channels;
                for (ch, value) in wet.iter_mut().enumerate() {
                    *value = self.quantize(input[at + ch], ch, event as u64);
                }
            }
            event += 1;
            capture = event.saturating_mul(self.period).div_ceil(TICKS);
            let until = (capture - u128::from(self.position)).min(end as u128) as usize;
            for dry in input[frame * channels..until * channels].chunks_exact(channels) {
                let mix = self.settings.mix;
                for (&x, &y) in dry.iter().zip(&wet) {
                    if !x.is_finite() {
                        return Err("Bitcrusher input contains a non-finite sample".into());
                    }
                    samples.push(if mix == 0.0 {
                        x
                    } else {
                        x * (1.0 - mix) + y * mix
                    });
                }
            }
            frame = until;
        }
        Ok((samples, wet))
    }

    /// Render a whole number of frames, keeping per-channel holds and the
    /// fractional clock across calls. A rejected buffer advances no state.
    pub fn process(
        &mut self,
        input: &[f64],
        schedule: &ConversionSchedule,
        cancelled: &(impl Fn() -> bool + Sync),
    ) -> Result<Vec<f64>, String> {
        let channels = self.held.len();
        if input.len() % channels != 0 {
            return Err("Bitcrusher input ends in a partial frame".into());
        }
        let frames = input.len() / channels;
        let next = self
            .position
            .checked_add(frames as u64)
            .ok_or("Audio clock overflow")?;
        if frames == 0 {
            return Ok(Vec::new());
        }
        let lanes = schedule.workers.min(frames);
        if lanes > 1 {
            schedule.require_workers()?;
        }
        let boundary = |i: usize| i * (frames / lanes) + i.min(frames % lanes);
        let parts = schedule.ordered(lanes, |i| {
            self.stripe(input, boundary(i), boundary(i + 1), cancelled)
        });
        let mut output = Vec::new();
        output
            .try_reserve_exact(input.len())
            .map_err(|e| e.to_string())?;
        let mut last = None;
        for part in parts {
            let (samples, held) = part?;
            output.extend(samples);
            last = Some(held);
        }
        if cancelled() {
            return Err("Bitcrusher cancelled".into());
        }
        self.held = last.unwrap();
        self.position = next;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn settings() -> Settings {
        Settings {
            bit_depth: 3,
            rate_divisor: 2.5,
            dither: Dither::Off,
            seed: 87,
            mix: 1.0,
        }
    }

    fn render(
        config: Settings,
        channels: usize,
        workers: usize,
        block: usize,
        data: &[f64],
    ) -> Vec<f64> {
        let mut chain = Bitcrusher::new(config, channels).unwrap();
        let schedule = ConversionSchedule::new(workers, 1024);
        let output = data
            .chunks(block * channels)
            .flat_map(|x| chain.process(x, &schedule, &|| false).unwrap())
            .collect();
        assert_eq!(chain.frames(), (data.len() / channels) as u64);
        assert_eq!(
            schedule.observed_workers(),
            workers.min(block).min(data.len() / channels)
        );
        output
    }

    #[test]
    fn impossible_worker_storage_does_not_panic_or_consume_audio() {
        let mut effect = Bitcrusher::new(settings(), 1).unwrap();
        let schedule = ConversionSchedule::new(usize::MAX, 1024);
        let err = effect
            .process(&[0.2, 0.8], &schedule, &|| false)
            .unwrap_err();
        assert!(err.contains("workers"));
        assert_eq!(effect.frames(), 0);
    }

    #[test]
    fn signed_levels_fractional_clock_and_mix() {
        let dry = [-1.2, 0.3, 0.5, 0.36, 0.72, 1.0, 0.05, 0.4, -0.65];
        let wet = [-1.0, -1.0, -1.0, 0.25, 0.25, 0.75, 0.75, 0.75, -0.75];
        assert_eq!(render(settings(), 1, 3, 4, &dry), wet);
        let mut config = settings();
        config.mix = 0.25;
        assert_eq!(
            render(config, 1, 1, 2, &dry),
            dry.iter()
                .zip(wet)
                .map(|(x, y)| x * 0.75 + y * 0.25)
                .collect::<Vec<_>>()
        );
        config.mix = 0.0;
        assert_eq!(render(config, 1, 2, 5, &dry), dry);
        config.bit_depth = 1;
        config.mix = 1.0;
        config.rate_divisor = 1.0;
        assert_eq!(render(config, 1, 2, 2, &[-0.2, 0.2]), [-0.5, 0.5]);
    }

    #[test]
    fn high_bit_depths_validate_and_stay_near_the_source_signal() {
        for depth in [33u8, 64, 65, 128, 255] {
            Settings {
                bit_depth: depth,
                ..settings()
            }
            .validate()
            .unwrap_or_else(|e| panic!("bit_depth {depth} rejected: {e}"));
        }
        let err = Settings {
            bit_depth: 0,
            ..settings()
        }
        .validate()
        .unwrap_err();
        assert!(err.contains("1 to 255"), "{err}");

        // Depths above the old 32-bit cap once wrapped the u64 quantizer shift
        // back into the low range and crushed the signal. With the scale
        // computed in f64 they stay effectively lossless at divisor 1.
        let dry = [0.3, -0.7, 0.99, -0.01, 0.5, -1.0, 1.0];
        for depth in [64u8, 65, 255] {
            let config = Settings {
                bit_depth: depth,
                rate_divisor: 1.0,
                dither: Dither::Off,
                mix: 1.0,
                ..settings()
            };
            let wet = render(config, 1, 1, 2, &dry);
            for (&x, &y) in dry.iter().zip(&wet) {
                assert!((x - y).abs() < 1e-9, "bit_depth {depth}: {x} became {y}");
            }
        }
    }

    #[test]
    fn arbitrary_buffers_and_workers_preserve_clock_dither_and_channel_identity() {
        for channels in [1, 2, 6, 12] {
            let dry: Vec<_> = (0..channels * 503)
                .map(|i| (i as f64 * 0.023).sin())
                .collect();
            for dither in [
                Dither::Off,
                Dither::Triangular,
                Dither::Highpass,
                Dither::Rectangular,
            ] {
                let config = Settings {
                    dither,
                    rate_divisor: 7.25,
                    mix: 0.63,
                    ..settings()
                };
                let whole = render(config, channels, 1, 503, &dry);
                assert_eq!(render(config, channels, 5, 13, &dry), whole);
                assert_eq!(render(config, channels, 1, 1, &dry), whole);
            }
        }
    }

    #[test]
    fn triangular_noise_is_independent_and_seeded_at_each_capture() {
        let config = Settings {
            dither: Dither::Triangular,
            rate_divisor: 2.0,
            ..settings()
        };
        let input = vec![0.0; 48000];
        let out = render(config, 2, 3, 501, &input);
        let mut power = 0.0;
        let mut sum = 0.0;
        let mut cross = 0.0;
        for pair in out.chunks_exact(4) {
            assert_eq!(pair[..2], pair[2..]);
            power += pair[0] * pair[0];
            sum += pair[0];
            cross += pair[0] * pair[1];
        }
        assert!(sum.abs() < 60.0);
        assert!((power / 12000.0 - 0.25f64.powi(2) / 4.0).abs() < 0.001);
        assert!(cross.abs() < 0.05 * power);
        assert_ne!(
            render(Settings { seed: 25, ..config }, 2, 1, 501, &input),
            out
        );
    }

    #[test]
    fn failure_and_cancellation_leave_stream_state_reusable() {
        let schedule = ConversionSchedule::new(2, 512);
        let mut chain = Bitcrusher::new(settings(), 2).unwrap();
        chain.process(&[0.4, -0.4], &schedule, &|| false).unwrap();
        assert!(chain.process(&[0.5], &schedule, &|| false).is_err());
        assert!(chain
            .process(&[0.0, f64::NAN], &schedule, &|| false)
            .is_err());
        assert!(chain.process(&[0.0; 12], &schedule, &|| true).is_err());
        assert_eq!(chain.frames(), 1);
        assert_eq!(
            chain.process(&[0.0; 4], &schedule, &|| false).unwrap(),
            [0.5, -0.5, 0.5, -0.5]
        );
    }
}
