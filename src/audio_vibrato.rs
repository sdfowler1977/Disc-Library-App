//! Streaming pitch modulation. All positions and delays are in sample frames.
//! A single monotonically advancing frame clock indexes the oscillator. The
//! delay line retains the interpolation window across pushes, including when
//! a push is shorter than the lookahead.

use crate::media_pipeline::compute::ConversionSchedule;
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};
use std::sync::atomic::{AtomicBool, Ordering};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Waveform {
    Sine,
    Triangle,
    SmoothedSquare,
}

impl Waveform {
    fn value(self, cycle: f64, smoothing: f64) -> f64 {
        match self {
            Self::Sine => (TAU * cycle).sin(),
            Self::Triangle => 1.0 - 4.0 * ((cycle - 0.25 + 0.5).fract() - 0.5).abs(),
            Self::SmoothedSquare => {
                // Sinusoidal transitions with a horizontal tangent at each plateau.
                let distance = 0.25 - (cycle % 0.5 - 0.25).abs();
                let magnitude = (TAU * distance.min(smoothing * 0.25) / smoothing).sin();
                if cycle < 0.5 {
                    magnitude
                } else {
                    -magnitude
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub waveform: Waveform,
    pub rate_hz: f64,
    /// Half the peak-to-peak pitch excursion.
    pub depth_cents: f64,
    pub phase_deg: f64,
    pub fade_in_ms: f64,
    pub stereo_offset_deg: f64,
    pub mix: f64,
    /// Fraction of a square-wave cycle spent in transitions.
    pub square_smoothing: f64,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            waveform: Waveform::Sine,
            rate_hz: 5.0,
            depth_cents: 35.0,
            phase_deg: 0.0,
            fade_in_ms: 0.0,
            stereo_offset_deg: 0.0,
            mix: 1.0,
            square_smoothing: 0.1,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        for (key, value) in [
            ("rate_hz", self.rate_hz),
            ("depth_cents", self.depth_cents),
            ("phase_deg", self.phase_deg),
            ("fade_in_ms", self.fade_in_ms),
            ("stereo_offset_deg", self.stereo_offset_deg),
            ("mix", self.mix),
            ("square_smoothing", self.square_smoothing),
        ] {
            if !value.is_finite() {
                return Err(format!("{key} must be finite"));
            }
        }
        if self.rate_hz <= 0.0 {
            return Err("rate_hz must be positive".into());
        }
        if self.depth_cents < 0.0 || (-self.depth_cents / 600.0).exp2() == 0.0 {
            return Err("depth_cents must represent a finite, non-negative pitch excursion".into());
        }
        if self.fade_in_ms < 0.0 {
            return Err("fade_in_ms cannot be negative".into());
        }
        if !(0.0..=1.0).contains(&self.mix) {
            return Err("mix must be between 0 and 1".into());
        }
        if self.square_smoothing <= 0.0 || self.square_smoothing > 1.0 {
            return Err("square_smoothing must be greater than 0 and at most 1".into());
        }
        Ok(())
    }
}

// Interpolate rate linearly between knots and integrate that interpolant
// exactly. P is the primitive of (read rate - 1), Q the primitive of P.
// Both are periodic, so their differences stay accurate over long streams.
const STEPS: usize = 4096;
const STEP: f64 = 1.0 / STEPS as f64;
const RADIUS: usize = 16;

#[derive(Clone, Copy, Default)]
struct Knot {
    speed: f64,
    p: f64,
    q: f64,
}

impl Knot {
    fn advance(self, next: f64, dx: f64) -> Self {
        let change = (next - self.speed) * dx / STEP;
        Self {
            speed: self.speed + change,
            p: self.p + dx * (self.speed + change / 2.0),
            q: self.q + dx * (self.p + dx * (self.speed / 2.0 + change / 6.0)),
        }
    }
}

struct Cycle {
    knots: Vec<Knot>,
    excursion: f64,
}

impl Cycle {
    fn new(config: Config) -> Self {
        let mut knots: Vec<_> = (0..STEPS)
            .map(|i| {
                let y = config
                    .waveform
                    .value(i as f64 * STEP, config.square_smoothing);
                // Subtract the peak before exponentiating. The common factor
                // cancels below, even for very large excursions.
                Knot {
                    speed: ((y - 1.0) * config.depth_cents / 1200.0).exp2(),
                    ..Knot::default()
                }
            })
            .collect();
        // Unit mean playback rate prevents cumulative drift while preserving
        // the requested pitch interval in cents between any two phases.
        let mean = knots.iter().map(|k| k.speed).sum::<f64>() * STEP;
        for knot in &mut knots {
            knot.speed = knot.speed / mean - 1.0;
        }
        knots.push(knots[0]);
        let mut low: f64 = 0.0;
        let mut high: f64 = 0.0;
        for i in 0..STEPS {
            let a = knots[i];
            let b = knots[i + 1].speed;
            // The extremum may fall inside this interval, where speed is zero.
            if a.speed * b < 0.0 {
                let extremum = a.advance(b, STEP * a.speed / (a.speed - b)).p;
                low = low.min(extremum);
                high = high.max(extremum);
            }
            let end = a.advance(b, STEP);
            low = low.min(end.p);
            high = high.max(end.p);
            knots[i + 1] = end;
        }
        let p_mean = knots[STEPS].q;
        for (i, knot) in knots.iter_mut().enumerate() {
            knot.p -= p_mean;
            knot.q -= p_mean * (i as f64 * STEP);
        }
        Self {
            knots,
            excursion: high - low,
        }
    }

    fn at(&self, phase: f64) -> Knot {
        let index = phase.fract() * STEPS as f64;
        let i = index as usize;
        self.knots[i].advance(self.knots[i + 1].speed, index.fract() * STEP)
    }
}

/// An interleaved, latency-compensated stream. Pushes return only frames
/// whose entire interpolation window has arrived. Finish once at end of input.
pub struct Vibrato {
    config: Config,
    cycle: Option<Cycle>,
    step: f64,
    fade: f64,
    phases: Vec<f64>,
    latency: usize,
    history: VecDeque<f64>,
    received: usize,
    emitted: usize,
}

impl Vibrato {
    pub fn new(
        config: Config,
        rate: u32,
        channels: usize,
        mask: Option<u32>,
    ) -> Result<Self, String> {
        config.validate()?;
        if channels == 0 || rate == 0 {
            return Err("Vibrato needs a sample rate and at least one channel".into());
        }
        let step = config.rate_hz / f64::from(rate);
        if !(0.0 < step && step < 0.5) {
            return Err("rate_hz must be representable and below half the sample rate".into());
        }
        let fade = config.fade_in_ms * (f64::from(rate) / 1000.0);
        if !fade.is_finite() {
            return Err("fade_in_ms exceeds the sample clock range".into());
        }
        let cycle = (config.mix != 0.0 && config.depth_cents != 0.0).then(|| Cycle::new(config));
        let latency = if let Some(cycle) = &cycle {
            // A linear fade subtracts a running average of P, which stays
            // between its extrema. Reserve both the excursion and sinc wing.
            let excursion = (cycle.excursion / step).ceil();
            if excursion >= (usize::MAX / 2 - RADIUS) as f64 {
                return Err("Vibrato delay exceeds the addressable frame range".into());
            }
            excursion as usize + RADIUS
        } else {
            0
        };
        let mut phases = Vec::new();
        phases
            .try_reserve_exact(channels)
            .map_err(|e| format!("Vibrato channels: {e}"))?;
        // WAVE speaker positions for front, back, centre pair, side and height right.
        let mut speakers = mask
            .filter(|m| m.count_ones() as usize == channels)
            .unwrap_or(0);
        for channel in 0..channels {
            let right = if channels == 1 {
                false
            } else if speakers != 0 {
                let bit = speakers.trailing_zeros();
                speakers &= speakers - 1;
                matches!(bit, 1 | 5 | 7 | 10 | 14 | 17)
            } else {
                match channels {
                    3 => channel == 1,
                    5 => matches!(channel, 1 | 4),
                    6 => matches!(channel, 1 | 5),
                    7 => matches!(channel, 1 | 6),
                    _ => channel % 2 == 1 && !(channels >= 8 && channel == 3),
                }
            };
            let base = config.phase_deg.rem_euclid(360.0);
            let offset = if right {
                config.stereo_offset_deg.rem_euclid(360.0)
            } else {
                0.0
            };
            phases.push(((base + offset) / 360.0).fract());
        }
        Ok(Self {
            config,
            cycle,
            step,
            fade,
            phases,
            latency,
            history: VecDeque::new(),
            received: 0,
            emitted: 0,
        })
    }

    pub fn latency_frames(&self) -> usize {
        self.latency
    }

    fn position(&self, cycle: &Cycle, frame: usize, phase: f64) -> (f64, f64) {
        let t = frame as f64;
        let now = cycle.at(phase + t * self.step);
        let start = cycle.at(phase);
        let fade_cycles = self.fade * self.step;
        if self.fade == 0.0 || fade_cycles < f64::EPSILON.sqrt() {
            return ((now.p - start.p) / self.step, now.speed);
        }
        // Integrate the linearly fading pitch deviation by parts. Multiplying
        // delay itself by the fade would introduce an extra pitch transient.
        let weight = (t / self.fade).min(1.0);
        let end = if t < self.fade {
            now
        } else {
            cycle.at(phase + fade_cycles)
        };
        let shift = weight * now.p - (end.q - start.q) / fade_cycles;
        (shift / self.step, weight * now.speed)
    }

    fn sample(&self, frame: usize, channel: usize) -> f64 {
        let channels = self.phases.len();
        let first = self.received - self.history.len() / channels;
        let index = frame - first;
        let dry = self.history[index * channels + channel];
        let Some(cycle) = &self.cycle else { return dry };
        let (shift, speed) = self.position(cycle, frame, self.phases[channel]);
        let fraction = shift - shift.floor();
        let center = index as isize + shift.floor() as isize;
        let cutoff = 1.0 / (1.0 + speed.max(0.0));
        let mut total = 0.0;
        let mut weight = 0.0;
        // Blackman-windowed sinc with a lower cutoff during upward sweeps.
        // The two ends of the stream are extended with silence.
        for i in 1 - RADIUS as isize..=RADIUS as isize {
            let at = center + i;
            let x = fraction - i as f64;
            let angle = PI * x / RADIUS as f64;
            let window = 0.42 + 0.5 * angle.cos() + 0.08 * (2.0 * angle).cos();
            let arg = PI * cutoff * x;
            let coefficient = if arg == 0.0 { 1.0 } else { arg.sin() / arg } * window;
            if at >= 0 && (at as usize) < self.history.len() / channels {
                total += coefficient * self.history[at as usize * channels + channel];
            }
            weight += coefficient;
        }
        dry * (1.0 - self.config.mix) + total / weight * self.config.mix
    }

    pub fn push(
        &mut self,
        samples: &[f64],
        schedule: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<f64>, String> {
        if !samples.len().is_multiple_of(self.phases.len())
            || samples.iter().any(|v| !v.is_finite())
        {
            return Err("Vibrato requires complete, finite sample frames".into());
        }
        let received = self
            .received
            .checked_add(samples.len() / self.phases.len())
            .ok_or("Vibrato frame count overflow")?;
        self.history
            .try_reserve(samples.len())
            .map_err(|e| format!("Vibrato delay: {e}"))?;
        self.history.extend(samples);
        self.received = received;
        self.render(received.saturating_sub(self.latency), schedule, cancel)
    }

    pub fn finish(
        mut self,
        schedule: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<f64>, String> {
        self.render(self.received, schedule, cancel)
    }

    fn render(
        &mut self,
        end: usize,
        schedule: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<f64>, String> {
        let frames = end - self.emitted;
        let channels = self.phases.len();
        let tasks = frames.min(schedule.workers);
        if tasks == 0 {
            return Ok(Vec::new());
        }
        // Every stripe reads the same immutable delay line. Absolute frame
        // positions make the result independent of both partition boundaries.
        let boundary = |i: usize| self.emitted + frames / tasks * i + i.min(frames % tasks);
        let stripes = schedule.ordered(tasks, |i| -> Result<Vec<f64>, String> {
            let range = boundary(i)..boundary(i + 1);
            let mut stripe = Vec::new();
            stripe
                .try_reserve_exact(range.len() * channels)
                .map_err(|e| e.to_string())?;
            for frame in range {
                if cancel.is_some_and(|stop| stop.load(Ordering::Relaxed)) {
                    return Err("Vibrato cancelled".into());
                }
                for channel in 0..channels {
                    let value = self.sample(frame, channel);
                    if !value.is_finite() {
                        return Err("Vibrato output exceeds the sample range".into());
                    }
                    stripe.push(value);
                }
            }
            Ok(stripe)
        });
        let mut out = Vec::new();
        out.try_reserve_exact(frames * channels)
            .map_err(|e| e.to_string())?;
        for stripe in stripes {
            out.extend(stripe?);
        }
        self.emitted = end;
        let first = self.received - self.history.len() / channels;
        let release = end.saturating_sub(self.latency) - first;
        self.history.drain(..release * channels);
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 12_000;

    #[test]
    fn settings_registry_round_trips_pitch_controls_and_refuses_unsafe_presets() {
        use crate::settings_registry::{vibrato_config, SettingValue, SettingsRegistry};
        let mut settings = SettingsRegistry::new();
        let key = "audio_vibrato";
        let saved = r#"{"waveform":"smoothed_square","rate_hz":5.5,"depth_cents":44.25,"phase_deg":-60,"mix":0.25,"square_smoothing":0.2,"stereo_offset_deg":90,"fade_in_ms":150,"workers":257,"resource_mode":"yolo"}"#;
        settings
            .set_user(key, SettingValue::Text(saved.into()))
            .unwrap();
        let mut restored = SettingsRegistry::from_json_value(&settings.to_json()).unwrap();
        let text = restored.get_text(key).unwrap();
        let fields = serde_json::from_str(&text).unwrap();
        let config = vibrato_config(&fields, true).unwrap();
        assert_eq!(config.waveform, Waveform::SmoothedSquare);
        assert_eq!(config.depth_cents, 44.25);
        assert_eq!(config.rate_hz, 5.5);
        assert_eq!(config.phase_deg, -60.0);
        assert_eq!(config.mix, 0.25);
        assert_eq!(config.square_smoothing, 0.2);
        assert_eq!(config.stereo_offset_deg, 90.0);
        assert_eq!(config.fade_in_ms, 150.0);
        assert_eq!(fields["workers"], 257);
        for invalid in [
            r#"{"waveform":"pulse"}"#,
            r#"{"rate_hz":0}"#,
            r#"{"depth_cents":-1}"#,
            r#"{"mix":1.1}"#,
            r#"{"square_smoothing":0}"#,
            r#"{"workers":-1}"#,
            r#"{"buffer_frames":1.25}"#,
            r#"{"overwrite":true}"#,
            r#"{"source":"voice.wav"}"#,
            r#"{"output":"mix.wav"}"#,
            r#"{"unknown":true}"#,
        ] {
            assert!(
                restored
                    .set_user(key, SettingValue::Text(invalid.into()))
                    .is_err(),
                "{invalid}"
            );
            assert_eq!(restored.get_text(key).unwrap(), text);
        }
    }

    fn tone(frames: usize, channels: usize) -> Vec<f64> {
        (0..frames)
            .flat_map(|i| {
                std::iter::repeat_n(
                    (TAU * 600.0 * i as f64 / f64::from(RATE)).sin() * 0.8,
                    channels,
                )
            })
            .collect()
    }

    fn render(
        config: Config,
        audio: &[f64],
        channels: usize,
        block: usize,
        workers: usize,
    ) -> Vec<f64> {
        let schedule = ConversionSchedule::new(workers, 4096);
        let mut stream = Vibrato::new(config, RATE, channels, None).unwrap();
        let mut out = Vec::new();
        for chunk in audio.chunks(block * channels) {
            out.extend(stream.push(chunk, &schedule, None).unwrap());
        }
        out.extend(stream.finish(&schedule, None).unwrap());
        assert_eq!(audio.len(), out.len());
        if workers > 1 && block >= workers {
            assert_eq!(schedule.observed_workers(), workers);
        }
        out
    }

    #[test]
    fn pitch_waveform_depth_rate_and_phase_have_no_cumulative_drift() {
        for waveform in [Waveform::Sine, Waveform::Triangle, Waveform::SmoothedSquare] {
            let config = Config {
                waveform,
                depth_cents: 200.0,
                phase_deg: 90.0,
                ..Config::default()
            };
            let v = Vibrato::new(config, RATE, 1, None).unwrap();
            let pos = |frame| v.position(v.cycle.as_ref().unwrap(), frame, v.phases[0]);
            let speed = |frame| 1.0 + pos(frame).1;
            let interval = |frame| (speed(frame) / speed(600)).log2() * 1200.0;
            assert!((interval(0) - 200.0).abs() < 1e-8);
            assert!((interval(1200) + 200.0).abs() < 1e-8);
            let expected = match waveform {
                Waveform::Sine => 200.0 / 2f64.sqrt(),
                Waveform::Triangle => 100.0,
                Waveform::SmoothedSquare => 200.0,
            };
            assert!((interval(300) - expected).abs() < 1e-7);
            assert!(pos(2400 * 100_000).0.abs() < 1e-8);
            for frame in 0..2400 {
                let slope = pos(frame + 1).0 - pos(frame).0;
                assert!((slope - (pos(frame).1 + pos(frame + 1).1) / 2.0).abs() < 1e-4);
            }
        }
    }

    #[test]
    fn irregular_buffers_and_worker_counts_preserve_every_sample() {
        for waveform in [Waveform::Sine, Waveform::Triangle, Waveform::SmoothedSquare] {
            let c = Config {
                waveform,
                fade_in_ms: 134.2,
                phase_deg: -35.0,
                rate_hz: 6.51,
                depth_cents: 75.0,
                stereo_offset_deg: 180.0,
                ..Config::default()
            };
            let input = tone(4903, 2);
            let whole = render(c, &input, 2, 4903, 1);
            assert_eq!(whole, render(c, &input, 2, 53, 4));
            assert_eq!(whole, render(c, &input, 2, 1, 1));
            assert_ne!(whole, input);
        }
    }

    #[test]
    fn latency_and_drain_match_the_delivery_clock() {
        let mut stream = Vibrato::new(Config::default(), RATE, 1, None).unwrap();
        let latency = stream.latency_frames();
        assert!(latency > RADIUS);
        let pool = ConversionSchedule::new(1, 4096);
        assert!(stream
            .push(&tone(latency, 1), &pool, None)
            .unwrap()
            .is_empty());
        assert_eq!(stream.push(&[0.2], &pool, None).unwrap().len(), 1);
        assert_eq!(stream.finish(&pool, None).unwrap().len(), latency);
        let tiny = tone(9, 1);
        assert_eq!(render(Config::default(), &tiny, 1, 3, 1).len(), tiny.len());
    }

    #[test]
    fn stereo_offset_respects_pairs_and_does_not_bleed_between_speakers() {
        let config = Config {
            stereo_offset_deg: 180.0,
            ..Config::default()
        };
        let mut input = tone(700, 6);
        for frame in input.chunks_exact_mut(6) {
            frame[3] = 0.0;
        }
        let output = render(config, &input, 6, 83, 2);
        let reference = render(config, &tone(700, 1), 1, 137, 1);
        for (frame, mono) in output.chunks_exact(6).zip(reference) {
            assert_eq!(frame[0], mono);
            assert_eq!(frame[2], mono);
            assert_eq!(frame[3], 0.0);
            assert_eq!(frame[4], mono);
            assert_eq!(frame[5], frame[1]);
        }
        assert!((output[600] - output[601]).abs() > 0.01);
        let positions = Vibrato::new(config, RATE, 4, Some(0x605)).unwrap().phases;
        assert_eq!(positions, [0.0, 0.0, 0.0, 0.5]);
    }

    #[test]
    fn zero_depth_or_dry_is_immediate_and_mix_is_time_aligned() {
        let input = tone(2000, 1);
        let c = Config::default();
        for bypass in [
            Config {
                depth_cents: 0.0,
                ..c
            },
            Config { mix: 0.0, ..c },
        ] {
            assert_eq!(
                Vibrato::new(bypass, RATE, 1, None)
                    .unwrap()
                    .latency_frames(),
                0
            );
            assert_eq!(input, render(bypass, &input, 1, 141, 2));
        }
        let wet = render(c, &input, 1, 67, 1);
        let mixed = render(Config { mix: 0.37, ..c }, &input, 1, 67, 3);
        for i in 0..input.len() {
            assert!((mixed[i] - (0.63 * input[i] + 0.37 * wet[i])).abs() < 1e-14);
        }
    }

    #[test]
    fn fade_in_integrates_pitch_without_a_delay_ramp_transient() {
        let c = Config {
            phase_deg: 90.0,
            fade_in_ms: 200.0,
            ..Config::default()
        };
        let v = Vibrato::new(c, RATE, 1, None).unwrap();
        let pos = |i| v.position(v.cycle.as_ref().unwrap(), i, 0.25);
        assert_eq!(pos(0), (0.0, 0.0));
        assert!((pos(1200).1 * 2.0 - pos(3600).1).abs() < 1e-12);
        for i in 0..4800 {
            assert!((pos(i + 1).0 - pos(i).0 - pos(i).1).abs() < 0.0001);
        }
    }

    #[test]
    fn malformed_frames_and_unrepresentable_controls_are_scoped_errors() {
        for config in [
            Config {
                rate_hz: 0.0,
                ..Config::default()
            },
            Config {
                rate_hz: 6000.0,
                ..Config::default()
            },
            Config {
                depth_cents: -1.0,
                ..Config::default()
            },
            Config {
                mix: f64::NAN,
                ..Config::default()
            },
            Config {
                phase_deg: f64::INFINITY,
                ..Config::default()
            },
            Config {
                fade_in_ms: -1.0,
                ..Config::default()
            },
            Config {
                square_smoothing: 0.0,
                ..Config::default()
            },
        ] {
            assert!(Vibrato::new(config, RATE, 2, None).is_err());
        }
        let mut v = Vibrato::new(Config::default(), RATE, 2, None).unwrap();
        let pool = ConversionSchedule::new(1, 4096);
        assert!(v.push(&[0.1], &pool, None).is_err());
        assert!(v.push(&[0.1, f64::NAN], &pool, None).is_err());
        assert_eq!(v.received, 0);
        let stop = AtomicBool::new(true);
        assert!(v
            .push(&tone(200, 2), &pool, Some(&stop))
            .unwrap_err()
            .contains("cancelled"));
    }
}
