//! Causal late-reverberation suppression for one interleaved source.
//!
//! Adjacent low-pass differences telescope to the input, including the
//! residual above the last crossover. Only the predicted late component
//! is subtracted. There is no frame of lookahead, resampling or tail flush.
//! One power estimate per band links the gains across the sound field.

use crate::media_pipeline::compute::ConversionSchedule;
use crate::memory_budget::{self, BudgetConfig, BudgetPolicy, DispatchLease, ResourceMode};
use serde::{Deserialize, Serialize};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Mutex,
};

type R<T> = Result<T, String>;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DecayMode {
    Auto,
    Manual,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    /// Fraction of the estimated diffuse power to subtract.
    pub strength: f64,
    pub mix: f64,
    pub decay_mode: DecayMode,
    /// RT60, also the prior until a measurable decay is available.
    pub decay_s: f64,
    /// Separation between direct/early and late energy.
    pub early_ms: f64,
    /// Power integration time and spacing of the decay observations.
    pub analysis_ms: f64,
    pub smoothing_ms: f64,
    pub bands: usize,
    /// Zero selects the usable logical processor count.
    pub workers: usize,
    pub resource_mode: Mode,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    Auto,
    Standard,
    Performance,
    Yolo,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            // 0.9 subtraction leaves a 1 - 0.9 = 0.1 (-10 dB) residual power floor
            // (amplitude floor sqrt(0.1) ~= 0.316) to curb musical noise during
            // spectral subtraction (Berouti, Schwartz & Makhoul, ICASSP 1979,
            // pp. 208-211; Lebart, Boucher & Denbigh, Acta Acustica 87(3), 2001;
            // Habets, TU Eindhoven Ph.D. thesis, 2007).
            strength: 0.9,
            mix: 1.0,
            decay_mode: DecayMode::Auto,
            // 0.6 s RT60 prior matches ANSI/ASA S12.60-2010/Part 1 (maximum 0.6 s
            // unoccupied RT60 for core speech spaces <= 283 m^3) and the REVERB
            // Challenge medium-room benchmark (0.5-0.7 s; Kinoshita et al.,
            // EURASIP J. Adv. Signal Process. 2016:7).
            decay_s: 0.6,
            // Speech early reflections generally arrive within 50 ms of direct
            // sound and reinforce clarity (Venkatesh et al., arXiv:2505.01338v1,
            // section 1, 2025; ISO 3382-1:2009 speech clarity C50 boundary;
            // Lebart, Boucher & Denbigh, Acta Acustica 87(3), 2001).
            early_ms: 50.0,
            // 10 ms short-time analysis interval / power integration window
            // (Schroter et al., ICASSP 2022, arXiv:2110.05588; Valin et al.,
            // Interspeech 2020, arXiv:2008.04259).
            analysis_ms: 10.0,
            // 5 ms one-pole gain smoothing time constant (Giannoulis, Massberg &
            // Reiss, J. Audio Eng. Soc. 60(6), pp. 399-408, 2012; ITU-T G.722.2
            // 5 ms subframe gain smoothing).
            smoothing_ms: 5.0,
            // 32 ERB-spaced auditory bands (Glasberg & Moore, Hearing Research
            // 47(1-2), pp. 103-138, 1990; Schroter et al., ICASSP 2022,
            // arXiv:2110.05588).
            bands: 32,
            workers: 0,
            resource_mode: Mode::Auto,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> R<()> {
        for (key, x) in [("strength", self.strength), ("mix", self.mix)] {
            if !(0.0..=1.0).contains(&x) {
                return Err(format!("{key} must be between 0 and 1"));
            }
        }
        for (key, x) in [
            ("decay_s", self.decay_s),
            ("early_ms", self.early_ms),
            ("analysis_ms", self.analysis_ms),
        ] {
            if !x.is_finite() || x <= 0.0 {
                return Err(format!("{key} must be positive"));
            }
        }
        if !self.smoothing_ms.is_finite() || self.smoothing_ms < 0.0 {
            return Err("smoothing_ms must be nonnegative".into());
        }
        if self.bands == 0 {
            return Err("bands must be positive".into());
        }
        // Reject unrepresentable settings before they can be saved to a
        // studio source. Device-specific memory is checked when it opens.
        for ms in [self.early_ms, self.analysis_ms] {
            frame_count(ms, 1)?;
        }
        if std::alloc::Layout::array::<Mutex<Band>>(self.bands).is_err()
            || std::alloc::Layout::array::<std::thread::JoinHandle<()>>(self.workers).is_err()
        {
            return Err("Dereverberation working set exceeds address space".into());
        }
        Ok(())
    }

    pub fn budget(&self) -> BudgetConfig {
        let mut config = memory_budget::effective_config();
        config.mode = match self.resource_mode {
            Mode::Auto => config.mode,
            Mode::Standard => ResourceMode::Standard,
            Mode::Performance => ResourceMode::Performance,
            Mode::Yolo => ResourceMode::Yolo,
        };
        config
    }

    pub fn worker_count(&self) -> usize {
        if self.workers == 0 {
            memory_budget::host_cpu_cores()
        } else {
            self.workers
        }
    }

    pub fn bypass(&self) -> bool {
        self.mix == 0.0 || self.strength == 0.0
    }
}

/// Least-squares slope of a falling log-power envelope, expressed in dB
/// per analysis interval. A rising onset starts a separate observation.
/// A poor fit (music, competing talker, noise floor) leaves the prior intact.
#[derive(Default)]
struct Fall {
    rapid: bool,
    first: f64,
    last: f64,
    count: usize,
    mean: f64,
    variance: f64,
    covariance: f64,
}

impl Fall {
    fn observe(&mut self, db: f64, seconds: f64, early: f64) -> Option<f64> {
        // A direct release often drops more than half its power (10*log10(2)
        // ~= 3.01 dB) within one 10 ms analysis step, followed by a gentler
        // diffuse tail; an upward step > 3.0 dB marks a new vocal onset.
        // Segmenting free-decay regimes follows blind RT60 pause-decay
        // estimation (Lebart, Boucher & Denbigh, Acta Acustica 87(3), 2001;
        // Ratnam et al., J. Acoust. Soc. Am. 114(5), pp. 2877-2892, 2003;
        // Wen, Habets & Naylor, ICASSP 2008, pp. 329-332).
        let rapid = self.count > 0 && self.last - db > 3.0;
        if self.count == 0 || db > self.last + 3.0 || db >= self.first || rapid != self.rapid {
            *self = Self {
                first: db,
                rapid,
                ..Self::default()
            };
        }
        self.last = db;
        let t = self.count as f64;
        self.count += 1;
        let n = self.count as f64;
        let delta = db - self.mean;
        self.mean += delta / n;
        self.variance += delta * (db - self.mean);
        // The mean index of the previous observations was (t - 1)/2.
        self.covariance += (db - self.mean) * (t + 1.0) * 0.5;
        // Require several independent points and at least a 6 dB fall.
        if n < 5.0 || t * seconds < early || self.first - db < 6.0 {
            return None;
        }
        let xx = n * (n * n - 1.0) / 12.0;
        // Coefficient of determination R^2 of the log-energy linear regression.
        // ISO 3382-2:2008 Annex B evaluates decay linearity via r^2
        // (xi = 1000 * (1 - r^2)); blind speech-pause estimation relaxes the
        // controlled-impulse threshold to R^2 >= 0.9 to accept noisy diffuse
        // tails while rejecting non-exponential segments.
        let quality = self.covariance.powi(2) / (xx * self.variance);
        if quality >= 0.9 && self.covariance < 0.0 {
            Some(-60.0 * xx * seconds / self.covariance)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
struct Decay {
    step: f64,
    delayed: f64,
}

impl Decay {
    fn new(rt60: f64, rate: u32, delay: usize) -> Self {
        // 60 dB is a factor of 10^-6 in power.
        let log_step = -6.0 * std::f64::consts::LN_10 / (rt60 * f64::from(rate));
        Self {
            step: log_step.exp(),
            delayed: (log_step * delay as f64).exp(),
        }
    }
}

struct Meter {
    fall: Fall,
    frames: usize,
    sum: f64,
    interval: usize,
    delay: usize,
    estimate: Option<f64>,
    decay: Decay,
}

impl Meter {
    fn tick(&mut self, frame: &[f64], rate: u32, settings: Settings) -> Decay {
        if settings.decay_mode == DecayMode::Auto {
            self.frames += 1;
            self.sum += frame.iter().map(|x| x * x).sum::<f64>();
            if self.frames == self.interval {
                let seconds = self.interval as f64 / f64::from(rate);
                if self.sum > 0.0 {
                    let db = 10.0 * self.sum.log10();
                    if let Some(rt60) = self.fall.observe(db, seconds, settings.early_ms / 1000.0) {
                        self.estimate = Some(rt60);
                        self.decay = Decay::new(rt60, rate, self.delay);
                    }
                } else {
                    self.fall = Fall::default();
                }
                self.frames = 0;
                self.sum = 0.0;
            }
        }
        self.decay
    }
}

struct Band {
    low: f64,
    high: f64,
    poles: Vec<[f64; 2]>,
    history: Vec<f64>,
    cursor: usize,
    power: f64,
    reference: f64,
    reduction: f64,
    removed: Vec<f64>,
}

fn zeros<T: Clone + Default>(n: usize) -> R<Vec<T>> {
    let mut values = Vec::new();
    values
        .try_reserve_exact(n)
        .map_err(|e| format!("Audio buffer allocation failed: {e}"))?;
    values.resize(n, T::default());
    Ok(values)
}

impl Band {
    fn process(&mut self, input: &[f64], decay: &[Decay], timing: Timing) {
        let channels = self.poles.len();
        for ((frame, removed), d) in input
            .chunks_exact(channels)
            .zip(self.removed.chunks_exact_mut(channels))
            .zip(decay)
        {
            let mut instant = 0.0;
            for ((&x, y), pair) in frame.iter().zip(&mut *removed).zip(&mut self.poles) {
                pair[0] += self.low * (x - pair[0]);
                pair[1] += self.high * (x - pair[1]);
                *y = pair[1] - pair[0];
                instant += *y * *y;
            }
            let previous = self.power;
            self.power += timing.integration * (instant - self.power);
            let past = std::mem::replace(&mut self.history[self.cursor], self.power);
            self.cursor += 1;
            if self.cursor == self.history.len() {
                self.cursor = 0;
            }
            // The delayed envelope launches a diffuse tail. Keep propagating
            // it through gaps in the excitation (even an isolated impulse).
            self.reference = past.max(self.reference * d.step);
            let late = self.reference * d.delayed;
            let target = if self.power > 0.0 && self.reference > self.power {
                // Stationary voiced sound does not decay like a free tail.
                // Fade in the subtraction over the first 3 dB of a fall.
                let falling = (2.0 * (1.0 - self.power / self.reference)).min(1.0);
                let fraction = falling * (late / self.power).min(1.0);
                1.0 - (1.0 - timing.strength * fraction).sqrt()
            } else {
                0.0
            };
            // Reopen immediately for a new attack. A slow gain recovery
            // would otherwise shave the first consonant after a pause.
            if self.power > previous * 2.0 {
                self.reduction = 0.0;
            } else {
                self.reduction += timing.smoothing * (target - self.reduction);
            }
            for y in removed {
                *y *= self.reduction;
            }
        }
    }
}

#[derive(Clone, Copy)]
struct Timing {
    integration: f64,
    smoothing: f64,
    strength: f64,
}

pub struct Processor {
    settings: Settings,
    rate: u32,
    channels: usize,
    meter: Meter,
    timing: Timing,
    bands: Vec<Mutex<Band>>,
    schedule: ConversionSchedule,
    _lease: DispatchLease,
    block: usize,
}

fn frame_count(ms: f64, rate: u32) -> R<usize> {
    let frames = (ms * f64::from(rate) / 1000.0).round();
    if frames >= usize::MAX as f64 {
        return Err("Audio interval exceeds address space".into());
    }
    Ok((frames as usize).max(1))
}

pub fn reservation(policy: &BudgetPolicy, bytes: u64) -> R<DispatchLease> {
    if bytes == u64::MAX
        || (policy.capacity.system_available != 0 && bytes > policy.capacity.system_available)
    {
        return Err("Dereverberation requires more memory than available".into());
    }
    memory_budget::reserve_dispatch(policy, bytes, None)
}

impl Processor {
    pub fn new(rate: u32, channels: usize, settings: Settings) -> R<Self> {
        settings.validate()?;
        if rate == 0 || channels == 0 {
            return Err("Missing audio rate or channels".into());
        }
        let _local = memory_budget::enter_local_config(settings.budget());
        let policy = memory_budget::shared_system_policy();
        let delay = frame_count(settings.early_ms, rate)?;
        let interval = frame_count(settings.analysis_ms, rate)?;
        let workers = settings.worker_count();
        let io = memory_budget::shared_io_chunk_bytes()
            .unwrap_or_else(|| memory_budget::delivery_chunk_bytes(&policy, 1 << 20));
        // Size a dispatch from the cache working set. Splitting here never
        // resets the filter, power history, gain, or regression.
        let frames = (io / 8 / channels / settings.bands).max(1);
        let overflow = "Dereverberation working set exceeds address space";
        let block = frames.checked_mul(channels).ok_or(overflow)?;
        let words = channels
            .checked_mul(2)
            .and_then(|n| n.checked_add(delay))
            .and_then(|n| n.checked_add(block))
            .and_then(|n| n.checked_add(std::mem::size_of::<Mutex<Band>>().div_ceil(8)))
            .and_then(|n| n.checked_mul(settings.bands))
            .and_then(|n| n.checked_add(2 * frames))
            .and_then(|n| n.checked_add(block))
            .and_then(|n| n.checked_add(workers.checked_mul(256)?))
            .ok_or(overflow)?;
        let lease = reservation(&policy, words.checked_mul(8).ok_or(overflow)? as u64)?;
        let mut bands = Vec::new();
        bands
            .try_reserve_exact(settings.bands)
            .map_err(|e| e.to_string())?;
        // Equal steps on the equivalent rectangular bandwidth scale
        // (Glasberg & Moore, Hearing Research 47(1-2), pp. 103-138, 1990;
        // scaling corner 1000 / 4.37 ~= 228.7 Hz).
        let nyquist = f64::from(rate) / 2.0;
        let edge = |i: usize| {
            if i == settings.bands {
                return 1.0;
            }
            let hz = 228.7 * ((1.0 + nyquist / 228.7).powf(i as f64 / settings.bands as f64) - 1.0);
            -(-std::f64::consts::TAU * hz / f64::from(rate)).exp_m1()
        };
        for i in 0..settings.bands {
            bands.push(Mutex::new(Band {
                low: edge(i),
                high: edge(i + 1),
                poles: zeros(channels)?,
                history: zeros(delay)?,
                cursor: 0,
                power: 0.0,
                reference: 0.0,
                reduction: 0.0,
                removed: zeros(block)?,
            }));
        }
        let coefficient = |ms: f64| -(-1000.0 / (ms * f64::from(rate))).exp_m1();
        Ok(Self {
            settings,
            rate,
            channels,
            bands,
            block,
            meter: Meter {
                fall: Fall::default(),
                frames: 0,
                sum: 0.0,
                interval,
                delay,
                estimate: None,
                decay: Decay::new(settings.decay_s, rate, delay),
            },
            timing: Timing {
                integration: coefficient(settings.analysis_ms),
                smoothing: if settings.smoothing_ms == 0.0 {
                    1.0
                } else {
                    coefficient(settings.smoothing_ms)
                },
                strength: settings.strength,
            },
            schedule: ConversionSchedule::current()
                .filter(|schedule| schedule.workers == workers)
                .unwrap_or_else(|| ConversionSchedule::new(workers, io)),
            _lease: lease,
        })
    }

    pub fn matches(&self, rate: u32, channels: usize, settings: Settings) -> bool {
        (self.rate, self.channels, self.settings) == (rate, channels, settings)
    }

    pub fn estimate(&self) -> Option<f64> {
        self.meter.estimate
    }

    pub fn workers_used(&self) -> usize {
        self.schedule.observed_workers()
    }

    pub fn process(&mut self, samples: &mut [f64], cancel: Option<&AtomicBool>) -> R<()> {
        if samples.len() % self.channels != 0 || samples.iter().any(|s| !s.is_finite()) {
            return Err("Invalid interleaved audio".into());
        }
        if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
            return Err("Dereverberation cancelled".into());
        }
        if self.settings.bypass() {
            return Ok(());
        }
        for chunk in samples.chunks_mut(self.block) {
            if cancel.is_some_and(|c| c.load(Ordering::Acquire)) {
                return Err("Dereverberation cancelled".into());
            }
            let decay: Vec<_> = chunk
                .chunks_exact(self.channels)
                .map(|frame| self.meter.tick(frame, self.rate, self.settings))
                .collect();
            self.schedule.ordered(self.bands.len(), |i| {
                self.bands[i]
                    .lock()
                    .unwrap()
                    .process(chunk, &decay, self.timing);
            });
            let bands: Vec<_> = self
                .bands
                .iter_mut()
                .map(|b| b.get_mut().unwrap().removed.as_slice())
                .collect();
            // Fixed summation order, even when the number of workers exceeds
            // the band count. Independent sample stripes use the same pool.
            let width = self.schedule.workers.min(chunk.len());
            let stripes = self.schedule.ordered(width, |i| {
                let start = i * chunk.len() / width;
                let end = (i + 1) * chunk.len() / width;
                let mut values = chunk[start..end].to_vec();
                for band in &bands {
                    for (x, &removed) in values.iter_mut().zip(&band[start..end]) {
                        *x -= self.settings.mix * removed;
                    }
                }
                values
            });
            if self.settings.workers != 0 && self.workers_used() < width {
                return Err(format!(
                    "Unable to start the requested pool of {} workers",
                    self.settings.workers
                ));
            }
            let mut at = 0;
            for stripe in stripes {
                chunk[at..at + stripe.len()].copy_from_slice(&stripe);
                at += stripe.len();
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn burst(rt: f64) -> Vec<f64> {
        (0..8000)
            .flat_map(|i| {
                let t = i as f64 / 16000.0;
                let x = 0.7
                    * (std::f64::consts::TAU * 500.0 * t).sin()
                    * 10.0f64.powf(-3.0 * (t - 0.1).max(0.0) / rt);
                [x, -0.25 * x]
            })
            .collect()
    }
    fn energy(x: &[f64]) -> f64 {
        x.iter().map(|v| v * v).sum()
    }

    #[test]
    fn a_direct_level_step_does_not_bias_the_late_decay_fit() {
        assert!(Settings::default().early_ms >= 50.0);
        let mut fall = Fall::default();
        for level in [15.7, 15.4, 9.9, 5.8] {
            assert!(fall.observe(level, 0.01, 0.050).is_none());
        }
        let mut estimates = Vec::new();
        for i in 1..40 {
            let level = 5.8 - 60.0 * i as f64 * 0.01 / 0.7;
            if let Some(rt) = fall.observe(level, 0.01, 0.050) {
                estimates.push(rt);
            }
        }
        assert!(!estimates.is_empty());
        assert!(estimates.iter().all(|rt| (rt - 0.7).abs() < 1e-10));
        let mut fast = Fall::default();
        let mut rt = None;
        for i in 0..12 {
            rt = fast.observe(-5.0 * i as f64, 0.01, 0.050);
        }
        assert!((rt.unwrap() - 0.12).abs() < 1e-10);
    }

    #[test]
    fn measured_decay_tracks_the_room_and_preserves_direct_sound() {
        for rt in [0.35, 1.05] {
            let mut filter = Processor::new(16000, 2, Settings::default()).unwrap();
            let dry = burst(rt);
            let mut wet = dry.clone();
            filter.process(&mut wet, None).unwrap();
            assert!(
                (filter.estimate().unwrap() - rt).abs() < 0.035,
                "{:?}",
                filter.estimate()
            );
            assert_eq!(dry[..1400], wet[..1400]);
            assert!(energy(&wet[4000..]) < energy(&dry[4000..]) * 0.5);
            assert!(energy(&wet[..3200]) > energy(&dry[..3200]) * 0.98);
            assert!(wet.chunks_exact(2).all(|f| f[1] == -0.25 * f[0]));
            if memory_budget::host_cpu_cores() > 1 {
                assert!(filter.workers_used() > 1);
            }
        }
    }

    #[test]
    fn block_boundaries_and_worker_count_leave_the_waveform_unchanged() {
        let mut whole = burst(0.65);
        let mut chunks = whole.clone();
        let mut settings = Settings {
            workers: 1,
            bands: 5,
            ..Settings::default()
        };
        Processor::new(16000, 2, settings)
            .unwrap()
            .process(&mut whole, None)
            .unwrap();
        settings.workers = 7;
        settings.resource_mode = Mode::Yolo;
        let mut live = Processor::new(16000, 2, settings).unwrap();
        for block in chunks.chunks_mut(354) {
            live.process(block, None).unwrap();
        }
        assert_eq!(live.workers_used(), 7);
        assert!(whole == chunks);
        settings.workers = 0;
        assert_eq!(settings.worker_count(), memory_budget::host_cpu_cores());
    }

    #[test]
    fn manual_decay_strength_and_parallel_mix_change_the_tail() {
        let dry = burst(0.6);
        let render = |strength, mix, decay_s| {
            let mut filter = Processor::new(
                16000,
                2,
                Settings {
                    decay_mode: DecayMode::Manual,
                    decay_s,
                    strength,
                    mix,
                    workers: 2,
                    ..Settings::default()
                },
            )
            .unwrap();
            let mut samples = dry.clone();
            filter.process(&mut samples, None).unwrap();
            assert!(filter.estimate().is_none());
            samples
        };
        assert!(render(0.0, 1.0, 0.6) == dry);
        assert!(render(1.0, 0.0, 0.6) == dry);
        let wet = render(1.0, 1.0, 0.6);
        let half = render(1.0, 0.5, 0.6);
        assert!(energy(&wet[4800..]) < energy(&render(0.3, 1.0, 0.6)[4800..]));
        assert!(energy(&wet[4800..]) < energy(&render(1.0, 1.0, 0.12)[4800..]));
        assert!(half
            .iter()
            .enumerate()
            .all(|(i, &v)| (v - (wet[i] + dry[i]) * 0.5).abs() < 1e-14));
    }

    #[test]
    fn invalid_controls_frames_and_cancellation_are_local_errors() {
        for settings in [
            Settings {
                early_ms: f64::MAX,
                ..Settings::default()
            },
            Settings {
                strength: -1.0,
                ..Settings::default()
            },
            Settings {
                workers: usize::MAX,
                ..Settings::default()
            },
            Settings {
                bands: usize::MAX,
                ..Settings::default()
            },
        ] {
            assert!(settings.validate().is_err());
            assert!(Processor::new(8000, 2, settings).is_err());
        }
        let mut filter = Processor::new(
            8000,
            2,
            Settings {
                workers: 2,
                ..Settings::default()
            },
        )
        .unwrap();
        assert!(filter.process(&mut [1.0], None).is_err());
        assert!(filter.process(&mut [0.0, f64::NAN], None).is_err());
        assert!(filter
            .process(&mut [1.0, 1.0], Some(&AtomicBool::new(true)))
            .is_err());
        let mut quiet = [0.0; 2000];
        filter.process(&mut quiet, None).unwrap();
        assert!(quiet.iter().all(|&s| s == 0.0));
        assert_eq!(filter.estimate(), None);
    }
}
