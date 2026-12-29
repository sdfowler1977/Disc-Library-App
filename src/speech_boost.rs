//! Owned derivation of a speech-boost audio track.
//!
//! A soundtrack is read, the part of it that carries speech is lifted and the
//! noise and music around speech are pulled down, and the result is written as
//! one more audio track beside the tracks that were already there. The source
//! tracks are only read, never written: the derivation adds a track and leaves
//! everything else in the output alone.
//!
//! Every number is deterministic arithmetic over samples already held in
//! memory. A two-pole band split decides which part of a channel carries speech
//! and which part does not, a peaking section lifts the dialogue band, a gate
//! keyed on the measured speech evidence pulls the rest down, and a linked
//! eight-times oversampled true-peak look-ahead limiter holds the finished
//! track under its runtime-configurable peak ceiling so speech lift never clips
//! the output container. No outside program, no hosted service and no random
//! state takes part.
//!
//! The same chain runs over a finished soundtrack and over a live block of
//! samples, so an exported track and a recorded track are produced by one
//! implementation and validated against the exact same rules.

use crate::audio_mastering::{
    hum_harmonics_below_nyquist, interpolation_phases, Section, Soundtrack, SpeechCleanup,
    SpeechFrontEnd, LIMITER_GUARD, OVERSAMPLE_HALF,
};
use crate::disc::R;
use crate::media_pipeline::compute::{parallel_map, ComputeTopology};
use crate::media_pipeline::types::MemoryPolicy;
use std::collections::VecDeque;

fn active_topology() -> ComputeTopology {
    let policy = match crate::memory_budget::shared_config().mode {
        crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    ComputeTopology::discover(policy, crate::overrides::accelerators_enabled())
}

/// How much of the measured speech evidence a channel needs before the gate
/// holds it open. Below this the channel is treated as carrying no speech.
const SPEECH_EVIDENCE: f64 = 0.5;

/// The part of the speech evidence that comes from band concentration alone.
/// The rest comes from the envelope moving like speech rather than holding
/// like music, so steady content is never mistaken for a voice.
const BAND_EVIDENCE_SHARE: f64 = 0.35;

/// What one speech-boost derivation does.
///
/// Every field is a runtime setting. The defaults lift a dialogue band, pull
/// the noise and music around speech down by nine decibels, and hold peaks
/// under a -1.0 dBTP true-peak ceiling so lifted dialogue never clips; setting
/// `reduction_db` to zero leaves a pure lift, and setting `limit` to false
/// bypasses peak limiting.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechBoostSettings {
    /// Whether the extra track is written at all.
    pub enabled: bool,
    /// How far the dialogue band is lifted, in decibels.
    pub boost_db: f64,
    /// The centre of the dialogue band, in hertz.
    pub band_center_hz: f64,
    /// The width of the dialogue band, in hertz.
    pub band_width_hz: f64,
    /// How far the noise and music around speech are pulled down, in decibels.
    pub reduction_db: f64,
    /// The low edge of the band speech is judged in. Zero leaves it open.
    pub band_low_hz: f64,
    /// The high edge of the band speech is judged in. Zero leaves it open.
    pub band_high_hz: f64,
    /// The band ratio at or below which nothing counts as speech, in decibels.
    pub gate_floor_db: f64,
    /// The band ratio at or above which everything counts as speech, in decibels.
    pub gate_ceiling_db: f64,
    /// How long one measurement frame is, in milliseconds.
    pub analysis_ms: f64,
    /// How many milliseconds of envelope movement are judged together.
    pub modulation_window_ms: f64,
    /// The envelope movement at or below which content counts as music.
    pub modulation_floor: f64,
    /// The envelope movement at or above which content counts as speech.
    pub modulation_ceiling: f64,
    /// How fast the gate opens, in milliseconds.
    pub attack_ms: f64,
    /// How fast the gate closes, in milliseconds.
    pub release_ms: f64,
    /// A high-pass that removes subsonic content. Zero leaves it off.
    pub rumble_cutoff_hz: f64,
    /// The frequency of the mains hum. Zero leaves it off.
    pub hum_frequency_hz: f64,
    /// How many harmonics of the hum are removed along with it.
    pub hum_harmonics: usize,
    /// How narrow the hum cut is.
    pub hum_resonance: f64,
    /// The band the presence lift is centred on. Zero leaves it off.
    pub presence_frequency_hz: f64,
    /// How much the presence band is lifted, in decibels.
    pub presence_gain_db: f64,
    /// A fixed gain applied to the finished track, in decibels.
    pub trim_db: f64,
    /// Whether the true-peak look-ahead limiter holds the finished track under
    /// `ceiling_db` so speech lift never clips.
    pub limit: bool,
    /// The peak ceiling the limiter holds the finished track under, in dBTP.
    pub ceiling_db: f64,
    /// How quickly the limiter closes on an approaching peak, in milliseconds.
    pub limiter_attack_ms: f64,
    /// How quickly the limiter releases after a peak passes, in milliseconds.
    pub limiter_release_ms: f64,
    /// How far ahead the limiter inspects incoming peaks, in milliseconds.
    pub limiter_lookahead_ms: f64,
    /// The name the extra track carries in the output.
    pub name: String,
    /// The language the extra track is labelled with.
    pub language: [u8; 3],
}

impl Default for SpeechBoostSettings {
    fn default() -> Self {
        Self {
            enabled: true,
            boost_db: 6.0,
            band_center_hz: 1_800.0,
            band_width_hz: 2_400.0,
            reduction_db: 9.0,
            band_low_hz: 120.0,
            band_high_hz: 8_000.0,
            gate_floor_db: -6.0,
            gate_ceiling_db: 6.0,
            analysis_ms: 10.0,
            modulation_window_ms: 120.0,
            modulation_floor: 0.08,
            modulation_ceiling: 0.25,
            attack_ms: 20.0,
            release_ms: 200.0,
            rumble_cutoff_hz: 0.0,
            hum_frequency_hz: 0.0,
            hum_harmonics: 2,
            hum_resonance: 20.0,
            presence_frequency_hz: 0.0,
            presence_gain_db: 0.0,
            trim_db: 0.0,
            limit: true,
            ceiling_db: -1.0,
            limiter_attack_ms: 0.5,
            limiter_release_ms: 120.0,
            limiter_lookahead_ms: 5.0,
            name: "Speech Boost".into(),
            language: *b"eng",
        }
    }
}

impl SpeechBoostSettings {
    /// The clean-up the derivation applies before it lifts anything.
    ///
    /// The rumble removal, the hum notches and the presence lift are the ones
    /// file speech clean-up already owns, so they are reused rather than built
    /// a second time.
    fn cleanup(&self) -> SpeechCleanup {
        SpeechCleanup {
            rumble_cutoff: self.rumble_cutoff_hz,
            hum_frequency: self.hum_frequency_hz,
            hum_harmonics: self.hum_harmonics,
            hum_resonance: self.hum_resonance,
            presence_frequency: self.presence_frequency_hz,
            presence_gain: self.presence_gain_db,
            ..SpeechCleanup::default()
        }
    }
}

/// What one derivation measured while it ran.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechBoostReport {
    /// How many measurement frames the derivation ran over.
    pub frames: usize,
    /// How many of those frames carried speech.
    pub speech_frames: usize,
    /// The mean speech evidence across every frame and channel.
    pub mean_activity: f64,
    /// The loudest sample the source carried, in decibels relative to full scale.
    pub peak_before_db: f64,
    /// The loudest sample the finished track carries, in decibels.
    pub peak_after_db: f64,
    /// The loudest eight-times oversampled true peak the finished track carries, in dBTP.
    pub true_peak_after_dbtp: f64,
    /// Whether the limiter reduced at least one peak to hold the ceiling.
    pub limited: bool,
    /// Maximum gain reduction applied by the limiter, in decibels (0 when untouched).
    pub max_gain_reduction_db: f64,
    /// The fixed gain the derivation applied, in decibels.
    pub trim_db: f64,
}

/// Numerically exact Chan/Welford aggregate for one contiguous range of
/// envelope values.
#[derive(Debug, Clone, Copy)]
struct Welford {
    count: usize,
    mean: f64,
    m2: f64,
}

impl Welford {
    const EMPTY: Self = Self {
        count: 0,
        mean: 0.0,
        m2: 0.0,
    };

    #[inline]
    fn single(value: f64) -> Self {
        Self {
            count: 1,
            mean: value,
            m2: 0.0,
        }
    }

    #[inline]
    fn merge(a: Self, b: Self) -> Self {
        if a.count == 0 {
            return b;
        }
        if b.count == 0 {
            return a;
        }
        let count = a.count + b.count;
        let delta = b.mean - a.mean;
        let mean = a.mean + delta * (b.count as f64 / count as f64);
        let m2 = a.m2 + b.m2 + delta * delta * (a.count as f64 * b.count as f64 / count as f64);
        Self { count, mean, m2 }
    }
}

/// Exact O(1)-amortized sliding-window mean and variance implemented with two
/// aggregate stacks. No subtraction is ever performed, so floating-point
/// cancellation cannot drift across arbitrarily long live recordings, and each
/// pushed frame does O(1) amortized work regardless of window length.
struct SlidingVariance {
    capacity: usize,
    front: Vec<(f64, Welford)>,
    back: Vec<(f64, Welford)>,
    back_agg: Welford,
}

impl SlidingVariance {
    fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(2),
            front: Vec::new(),
            back: Vec::new(),
            back_agg: Welford::EMPTY,
        }
    }

    #[inline]
    fn len(&self) -> usize {
        self.front.len() + self.back.len()
    }

    fn push(&mut self, value: f64) -> R<()> {
        if self.len() >= self.capacity {
            if self.front.is_empty() {
                self.front.try_reserve(self.back.len()).map_err(|e| {
                    format!("Speech boost modulation window allocation failed: {e}")
                })?;
                let mut acc = Welford::EMPTY;
                while let Some((item, _)) = self.back.pop() {
                    acc = Welford::merge(Welford::single(item), acc);
                    self.front.push((item, acc));
                }
                self.back_agg = Welford::EMPTY;
            }
            let _ = self.front.pop();
        }
        self.back
            .try_reserve(1)
            .map_err(|e| format!("Speech boost modulation window allocation failed: {e}"))?;
        let next = Welford::merge(self.back_agg, Welford::single(value));
        self.back.push((value, next));
        self.back_agg = next;
        Ok(())
    }

    #[inline]
    fn stats(&self) -> Welford {
        let front_agg = self
            .front
            .last()
            .map(|&(_, agg)| agg)
            .unwrap_or(Welford::EMPTY);
        Welford::merge(front_agg, self.back_agg)
    }
}

/// Monotonic sliding-window maximum in O(1) amortized time per frame.
struct PeakWindow {
    length: usize,
    entries: VecDeque<(u64, f64)>,
    position: u64,
}

impl PeakWindow {
    fn try_new(length: usize) -> R<Self> {
        let cap = length.max(1).min(4096);
        let mut entries = VecDeque::new();
        entries
            .try_reserve(cap)
            .map_err(|e| format!("Speech boost limiter window allocation failed: {e}"))?;
        Ok(Self {
            length: length.max(1),
            entries,
            position: 0,
        })
    }

    fn push(&mut self, value: f64) -> R<f64> {
        let pos = self.position;
        self.position = self.position.wrapping_add(1);
        while let Some(&(_, back)) = self.entries.back() {
            if back <= value {
                self.entries.pop_back();
            } else {
                break;
            }
        }
        self.entries
            .try_reserve(1)
            .map_err(|e| format!("Speech boost limiter window allocation failed: {e}"))?;
        self.entries.push_back((pos, value));
        let keep = self.length as u64;
        while let Some(&(front_pos, _)) = self.entries.front() {
            if pos.wrapping_sub(front_pos) >= keep {
                self.entries.pop_front();
            } else {
                break;
            }
        }
        Ok(self.entries.front().map(|&(_, v)| v).unwrap_or(0.0))
    }
}

/// Streaming eight-times oversampled true-peak detector sharing the exact
/// 33-tap Kaiser-windowed sinc FIR kernel of `audio_mastering`.
struct TruePeakDetector {
    phases: Vec<Vec<f64>>,
    history: Vec<f64>,
    cursor: usize,
    width: usize,
    seen: usize,
}

impl TruePeakDetector {
    fn new(phases: Vec<Vec<f64>>) -> Self {
        let width = phases[0].len();
        Self {
            phases,
            history: vec![0.0; width],
            cursor: 0,
            width,
            seen: 0,
        }
    }

    /// Push the latest sample `x[t]` and return the reconstructed 8x true peak
    /// centred on `x[t - OVERSAMPLE_HALF]` once the centre sample has arrived.
    fn push(&mut self, value: f64) -> f64 {
        self.history[self.cursor] = value;
        self.cursor += 1;
        if self.cursor == self.width {
            self.cursor = 0;
        }
        self.seen += 1;
        if self.seen <= OVERSAMPLE_HALF {
            return 0.0;
        }
        let center_idx = (self.cursor + OVERSAMPLE_HALF) % self.width;
        let mut peak = self.history[center_idx].abs();
        let oldest = self.cursor;
        for phase in &self.phases {
            let mut sum = 0.0f64;
            let first_len = self.width - oldest;
            for (tap, &sample) in phase[..first_len].iter().zip(&self.history[oldest..]) {
                sum += tap * sample;
            }
            for (tap, &sample) in phase[first_len..].iter().zip(&self.history[..oldest]) {
                sum += tap * sample;
            }
            let mag = sum.abs();
            if mag > peak {
                peak = mag;
            }
        }
        peak
    }
}

/// Channel-linked look-ahead true-peak limiter shared by both live streaming
/// (`SpeechBoostStream`) and offline export (`boost`).
struct SpeechBoostLimiter {
    enabled: bool,
    channels: usize,
    delay: usize,
    lookahead: usize,
    guard: f64,
    attack: f64,
    release: f64,
    gain: f64,
    min_gain: f64,
    limited: bool,
    detectors: Vec<TruePeakDetector>,
    delay_lines: Vec<VecDeque<f64>>,
    peak_window: PeakWindow,
    tp_delay: VecDeque<f64>,
}

impl SpeechBoostLimiter {
    fn try_new(settings: &SpeechBoostSettings, sample_rate: u32, channels: usize) -> R<Self> {
        Self::try_new_configured(settings, sample_rate, channels, false)
    }

    /// Residual second-pass streaming limiter matching offline export's second
    /// linked limiter pass: enforces at least `OVERSAMPLE_HALF` look-ahead and
    /// holds the detected peak across the full 33-tap FIR footprint so rapid
    /// gain transitions cannot recreate inter-sample overshoots.
    fn try_new_residual(
        settings: &SpeechBoostSettings,
        sample_rate: u32,
        channels: usize,
    ) -> R<Self> {
        Self::try_new_configured(settings, sample_rate, channels, true)
    }

    fn try_new_configured(
        settings: &SpeechBoostSettings,
        sample_rate: u32,
        channels: usize,
        residual: bool,
    ) -> R<Self> {
        let channels = channels.max(1);
        if !settings.limit {
            return Ok(Self {
                enabled: false,
                channels,
                delay: 0,
                lookahead: 0,
                guard: 1.0,
                attack: 1.0,
                release: 1.0,
                gain: 1.0,
                min_gain: 1.0,
                limited: false,
                detectors: Vec::new(),
                delay_lines: Vec::new(),
                peak_window: PeakWindow::try_new(1)?,
                tp_delay: VecDeque::new(),
            });
        }
        let rate = f64::from(sample_rate);
        let requested_lookahead =
            limiter_lookahead_samples(settings.limiter_lookahead_ms, sample_rate)?;
        let lookahead = if residual {
            requested_lookahead.max(OVERSAMPLE_HALF)
        } else {
            requested_lookahead
        };
        let delay = lookahead
            .checked_add(OVERSAMPLE_HALF)
            .ok_or("Speech boost limiter delay overflow")?;
        let window_len = if residual {
            lookahead
                .checked_add(OVERSAMPLE_HALF)
                .and_then(|v| v.checked_add(1))
                .ok_or("Speech boost limiter peak window overflow")?
        } else {
            lookahead
                .checked_add(1)
                .ok_or("Speech boost limiter peak window overflow")?
        };
        let ceiling = 10f64.powf(settings.ceiling_db / 20.0);
        let guard = ceiling * LIMITER_GUARD;
        let attack =
            1.0 - (-1.0 / (settings.limiter_attack_ms * rate / 1_000.0).max(f64::EPSILON)).exp();
        let release =
            1.0 - (-1.0 / (settings.limiter_release_ms * rate / 1_000.0).max(f64::EPSILON)).exp();
        let phases = interpolation_phases();
        let detectors = (0..channels)
            .map(|_| TruePeakDetector::new(phases.clone()))
            .collect();
        let mut delay_lines = Vec::with_capacity(channels);
        for _ in 0..channels {
            let mut line = VecDeque::new();
            line.try_reserve_exact(delay + 1)
                .map_err(|e| format!("Speech boost limiter delay allocation failed: {e}"))?;
            delay_lines.push(line);
        }
        let peak_window = PeakWindow::try_new(window_len)?;
        let mut tp_delay = VecDeque::new();
        tp_delay
            .try_reserve_exact(lookahead + 1)
            .map_err(|e| format!("Speech boost limiter look-ahead allocation failed: {e}"))?;
        Ok(Self {
            enabled: true,
            channels,
            delay,
            lookahead,
            guard,
            attack: attack.clamp(f64::EPSILON, 1.0),
            release: release.clamp(f64::EPSILON, 1.0),
            gain: 1.0,
            min_gain: 1.0,
            limited: false,
            detectors,
            delay_lines,
            peak_window,
            tp_delay,
        })
    }

    #[inline]
    fn latency(&self) -> usize {
        self.delay
    }

    fn process_frame(&mut self, frame: &mut [f64]) -> R<()> {
        if frame.len() < self.channels {
            return Err("Speech boost limiter frame is shorter than channel count".into());
        }
        for &sample in frame.iter().take(self.channels) {
            if !sample.is_finite() {
                return Err("Speech boost limiter input contains a non-finite sample".into());
            }
        }
        if !self.enabled {
            return Ok(());
        }
        let mut linked_tp = 0.0f64;
        for (ch, &sample) in frame.iter().enumerate().take(self.channels) {
            let tp = self.detectors[ch].push(sample);
            if tp > linked_tp {
                linked_tp = tp;
            }
        }
        let future_peak = self.peak_window.push(linked_tp)?;
        self.tp_delay.push_back(linked_tp);
        let local_tp = if self.tp_delay.len() > self.lookahead {
            self.tp_delay.pop_front().unwrap_or(0.0)
        } else {
            0.0
        };

        let mut max_delayed_abs = 0.0f64;
        for (ch, slot) in frame.iter_mut().enumerate().take(self.channels) {
            let line = &mut self.delay_lines[ch];
            line.push_back(*slot);
            let delayed = if line.len() > self.delay {
                line.pop_front().unwrap_or(0.0)
            } else {
                0.0
            };
            max_delayed_abs = max_delayed_abs.max(delayed.abs());
            *slot = delayed;
        }

        let target = if future_peak > self.guard {
            self.guard / future_peak
        } else {
            1.0
        };
        if target < self.gain {
            self.gain += (target - self.gain) * self.attack;
        } else {
            self.gain += (target - self.gain) * self.release;
        }
        let instant_peak = local_tp.max(max_delayed_abs);
        if instant_peak > self.guard {
            self.gain = self.gain.min(self.guard / instant_peak);
        }
        let gain = self.gain;
        if gain < 1.0 {
            self.limited = true;
            if gain < self.min_gain {
                self.min_gain = gain;
            }
            for slot in frame.iter_mut().take(self.channels) {
                *slot *= gain;
            }
        }
        Ok(())
    }

    fn process_interleaved(&mut self, interleaved: &mut [f64]) -> R<()> {
        if interleaved.len() % self.channels != 0 {
            return Err("Speech boost limiter input is not channel-aligned".into());
        }
        for frame in interleaved.chunks_exact_mut(self.channels) {
            self.process_frame(frame)?;
        }
        Ok(())
    }

    fn flush(&mut self) -> R<Vec<f64>> {
        if !self.enabled || self.delay == 0 {
            return Ok(Vec::new());
        }
        let total = self
            .delay
            .checked_mul(self.channels)
            .ok_or("Speech boost limiter flush length overflow")?;
        let mut tail = Vec::new();
        tail.try_reserve_exact(total)
            .map_err(|e| format!("Speech boost limiter flush allocation failed: {e}"))?;
        tail.resize(total, 0.0);
        self.process_interleaved(&mut tail)?;
        Ok(tail)
    }

    fn max_gain_reduction_db(&self) -> f64 {
        if !self.limited {
            0.0
        } else {
            (-20.0 * self.min_gain.max(f64::EPSILON).log10()).max(0.0)
        }
    }
}

/// Streaming post-quantization true-peak safety trim matching offline export's
/// residual `ceiling * 0.999 / true_peak_after` trim.
///
/// Buffers one full 33-tap FIR footprint (`2 * OVERSAMPLE_HALF` frames) so any
/// residual inter-sample overshoot after `f32` quantization attenuates every
/// contributing sample uniformly before emission, leaving below-ceiling frames
/// bit-for-bit untouched.
struct ResidualTruePeakGuard {
    enabled: bool,
    channels: usize,
    delay: usize,
    ceiling: f64,
    guard_target: f64,
    detectors: Vec<TruePeakDetector>,
    samples: VecDeque<f32>,
    gains: VecDeque<f64>,
}

impl ResidualTruePeakGuard {
    fn try_new(settings: &SpeechBoostSettings, channels: usize) -> R<Self> {
        let channels = channels.max(1);
        if !settings.limit {
            return Ok(Self {
                enabled: false,
                channels,
                delay: 0,
                ceiling: 1.0,
                guard_target: 1.0,
                detectors: Vec::new(),
                samples: VecDeque::new(),
                gains: VecDeque::new(),
            });
        }
        let delay = 2 * OVERSAMPLE_HALF;
        let ceiling = 10f64.powf(settings.ceiling_db / 20.0);
        let guard_target = ceiling * 0.999;
        let phases = interpolation_phases();
        let detectors = (0..channels)
            .map(|_| TruePeakDetector::new(phases.clone()))
            .collect();
        let sample_cap = (delay + 1)
            .checked_mul(channels)
            .ok_or("Speech boost residual guard buffer overflow")?;
        let mut samples = VecDeque::new();
        samples
            .try_reserve_exact(sample_cap)
            .map_err(|e| format!("Speech boost residual guard allocation failed: {e}"))?;
        let mut gains = VecDeque::new();
        gains
            .try_reserve_exact(delay + 1)
            .map_err(|e| format!("Speech boost residual guard gain allocation failed: {e}"))?;
        Ok(Self {
            enabled: true,
            channels,
            delay,
            ceiling,
            guard_target,
            detectors,
            samples,
            gains,
        })
    }

    #[inline]
    fn latency(&self) -> usize {
        self.delay
    }

    fn process_frame(&mut self, frame: &mut [f32]) -> R<()> {
        if frame.len() < self.channels {
            return Err("Speech boost residual guard frame is shorter than channel count".into());
        }
        let mut linked_tp = 0.0f64;
        let mut frame_abs = 0.0f64;
        for (ch, &sample) in frame.iter().enumerate().take(self.channels) {
            if !sample.is_finite() {
                return Err(
                    "Speech boost residual guard input contains a non-finite sample".into(),
                );
            }
            let value = f64::from(sample);
            frame_abs = frame_abs.max(value.abs());
            if self.enabled {
                let tp = self.detectors[ch].push(value);
                if tp > linked_tp {
                    linked_tp = tp;
                }
            }
        }
        if !self.enabled {
            return Ok(());
        }
        for &sample in frame.iter().take(self.channels) {
            self.samples.push_back(sample);
        }
        let initial_gain = if frame_abs > self.ceiling {
            (self.guard_target / frame_abs).min(1.0)
        } else {
            1.0
        };
        self.gains.push_back(initial_gain);
        if linked_tp > self.ceiling {
            let need = (self.guard_target / linked_tp).min(1.0);
            for slot in self.gains.iter_mut() {
                *slot = slot.min(need);
            }
        }
        if self.gains.len() > self.delay {
            let gain = self.gains.pop_front().unwrap_or(1.0);
            for slot in frame.iter_mut().take(self.channels) {
                let raw = self.samples.pop_front().unwrap_or(0.0);
                *slot = if gain < 1.0 {
                    (f64::from(raw) * gain) as f32
                } else {
                    raw
                };
            }
        } else {
            for slot in frame.iter_mut().take(self.channels) {
                *slot = 0.0;
            }
        }
        Ok(())
    }

    fn process_interleaved(&mut self, interleaved: &mut [f32]) -> R<()> {
        if interleaved.len() % self.channels != 0 {
            return Err("Speech boost residual guard input is not channel-aligned".into());
        }
        for frame in interleaved.chunks_exact_mut(self.channels) {
            self.process_frame(frame)?;
        }
        Ok(())
    }

    fn flush(&mut self) -> R<Vec<f32>> {
        if !self.enabled || self.delay == 0 {
            return Ok(Vec::new());
        }
        let total = self
            .delay
            .checked_mul(self.channels)
            .ok_or("Speech boost residual guard flush length overflow")?;
        let mut tail = Vec::new();
        tail.try_reserve_exact(total)
            .map_err(|e| format!("Speech boost residual guard flush allocation failed: {e}"))?;
        tail.resize(total, 0.0);
        self.process_interleaved(&mut tail)?;
        Ok(tail)
    }
}

/// Measure sample peak and eight-times oversampled true peak of interleaved
/// `f32` PCM using the exact FIR kernel used by `audio_mastering::measure`.
fn measure_pcm_peaks(samples: &[f32], channels: usize) -> (f64, f64) {
    let width = channels.max(1);
    let frames = samples.len() / width;
    if frames == 0 {
        return (0.0, 0.0);
    }
    let phases = interpolation_phases();
    let mut sample_peak = 0.0f64;
    let mut true_peak = 0.0f64;
    for ch in 0..width {
        let mut detector = TruePeakDetector::new(phases.clone());
        for frame in 0..frames {
            let v = f64::from(samples[frame * width + ch]);
            sample_peak = sample_peak.max(v.abs());
            let tp = detector.push(v);
            true_peak = true_peak.max(tp);
        }
        for _ in 0..OVERSAMPLE_HALF {
            let tp = detector.push(0.0);
            true_peak = true_peak.max(tp);
        }
    }
    (sample_peak, true_peak.max(sample_peak))
}

/// One channel of a speech-boost derivation.
///
/// The chain is held in one place so that a finished soundtrack and a live
/// block of samples take exactly the same path through it: the clean-up the
/// file workflow already owns, a band split that separates speech from the
/// noise and music around it, a lift on the dialogue band, and a gate that
/// pulls the rest down wherever no speech was measured.
struct SpeechBoostChannel {
    front: SpeechFrontEnd,
    band_low: Option<Section>,
    band_high: Option<Section>,
    lift: Option<Section>,
    analysis_samples: usize,
    frame_samples: usize,
    band_energy: f64,
    total_energy: f64,
    activity: f64,
    band_gain: f64,
    rest_gain: f64,
    envelope: SlidingVariance,
    attack: f64,
    release: f64,
    reduction_db: f64,
    gate_floor_db: f64,
    gate_ceiling_db: f64,
    modulation_floor: f64,
    modulation_ceiling: f64,
    trim: f64,
    frames: usize,
    speech_frames: usize,
    activity_sum: f64,
    peak_before: f64,
}

/// What one channel measured.
struct ChannelMeasurement {
    frames: usize,
    speech_frames: usize,
    activity_sum: f64,
    peak_before: f64,
}

fn clamp01(value: f64) -> f64 {
    value.clamp(0.0, 1.0)
}

fn decibels(amplitude: f64) -> f64 {
    20.0 * (amplitude.max(f64::EPSILON)).log10()
}

fn frame_samples(millis: f64, sample_rate: u32) -> R<usize> {
    let raw = (millis * f64::from(sample_rate)) / 1_000.0;
    if !raw.is_finite() || raw < 0.0 || raw > usize::MAX as f64 {
        return Err("Speech boost window duration overflows sample indexing".into());
    }
    Ok(raw.round().max(1.0) as usize)
}

fn limiter_lookahead_samples(millis: f64, sample_rate: u32) -> R<usize> {
    if millis == 0.0 {
        return Ok(0);
    }
    let raw = (millis * f64::from(sample_rate)) / 1_000.0;
    if !raw.is_finite() || raw < 0.0 || raw > usize::MAX as f64 {
        return Err("Speech boost limiter_lookahead_ms overflows sample indexing".into());
    }
    Ok(raw.round() as usize)
}

fn modulation_window_frames(settings: &SpeechBoostSettings, sample_rate: u32) -> R<(usize, usize)> {
    let analysis_samples = frame_samples(settings.analysis_ms, sample_rate)?;
    let modulation_samples = frame_samples(settings.modulation_window_ms, sample_rate)?;
    // Use discrete sample counts so sub-sample `analysis_ms` values cannot
    // divide `modulation_window_ms` by a vanishing denominator and explode.
    let window =
        (modulation_samples.saturating_add(analysis_samples / 2) / analysis_samples).max(2);
    Ok((analysis_samples, window))
}

fn check_memory_budget(
    settings: &SpeechBoostSettings,
    sample_rate: u32,
    channels: usize,
    max_signal_frames: Option<usize>,
) -> R<()> {
    let width = channels.max(1) as u64;
    let (analysis_samples, requested_window) = modulation_window_frames(settings, sample_rate)?;
    let effective_window = match max_signal_frames {
        Some(total_frames) => requested_window.min((total_frames / analysis_samples).max(2)),
        None => requested_window,
    };
    let hum_count = hum_harmonics_below_nyquist(
        settings.hum_frequency_hz,
        settings.hum_harmonics,
        sample_rate,
    );
    let limiter_delay = if settings.limit {
        let primary = limiter_lookahead_samples(settings.limiter_lookahead_ms, sample_rate)?
            .checked_add(OVERSAMPLE_HALF)
            .ok_or("Speech boost limiter delay overflow")?;
        let residual = limiter_lookahead_samples(settings.limiter_lookahead_ms, sample_rate)?
            .max(OVERSAMPLE_HALF)
            .checked_add(OVERSAMPLE_HALF)
            .ok_or("Speech boost residual limiter delay overflow")?;
        primary
            .checked_add(residual)
            .and_then(|v| v.checked_add(2 * OVERSAMPLE_HALF))
            .ok_or("Speech boost limiter delay overflow")?
    } else {
        0
    };
    let entry_bytes = std::mem::size_of::<(f64, Welford)>() as u64;
    let section_bytes = std::mem::size_of::<Section>() as u64;
    let window_bytes = (effective_window as u64)
        .saturating_mul(entry_bytes)
        .saturating_mul(width);
    let hum_bytes = (hum_count as u64)
        .saturating_mul(section_bytes)
        .saturating_mul(width);
    let limiter_bytes = (limiter_delay as u64)
        .saturating_mul(std::mem::size_of::<f64>() as u64)
        .saturating_mul(width.saturating_add(3));
    let total_bytes = window_bytes
        .saturating_add(hum_bytes)
        .saturating_add(limiter_bytes);

    let policy = crate::memory_budget::shared_system_policy();
    let ceiling_bytes = policy.system_ceiling();
    if policy.mode != crate::memory_budget::ResourceMode::Yolo
        && ceiling_bytes != crate::memory_budget::UNBOUNDED_CEILING
        && total_bytes > ceiling_bytes
    {
        return Err(format!(
            "Speech boost state requires {total_bytes} bytes, exceeding the active {} memory budget ({ceiling_bytes} bytes)",
            policy.mode.label()
        ));
    }
    Ok(())
}

/// The one-pole coefficient that moves a smoothed value a given share of the
/// way towards a new target over one frame.
fn smoothing_coefficient(frame_ms: f64, time_ms: f64) -> f64 {
    (frame_ms / (frame_ms + time_ms.max(f64::EPSILON))).clamp(f64::EPSILON, 1.0)
}

impl SpeechBoostChannel {
    fn try_new(
        settings: &SpeechBoostSettings,
        sample_rate: u32,
        max_signal_frames: Option<usize>,
    ) -> R<Self> {
        let rate = f64::from(sample_rate);
        let front = SpeechFrontEnd::try_new(&settings.cleanup(), sample_rate)?;
        let band_low = (settings.band_low_hz > 0.0 && settings.band_low_hz < rate / 2.0)
            .then(|| Section::high_pass(settings.band_low_hz, rate));
        let band_high = (settings.band_high_hz > 0.0 && settings.band_high_hz < rate / 2.0)
            .then(|| Section::low_pass(settings.band_high_hz, rate));
        let lift = (settings.band_center_hz > 0.0
            && settings.band_center_hz < rate / 2.0
            && settings.boost_db != 0.0)
            .then(|| {
                Section::peaking(
                    settings.band_center_hz,
                    (settings.band_center_hz / settings.band_width_hz).max(0.1),
                    settings.boost_db,
                    rate,
                )
            });
        let (analysis_samples, requested_window) = modulation_window_frames(settings, sample_rate)?;
        let effective_window = match max_signal_frames {
            Some(total_frames) => requested_window.min((total_frames / analysis_samples).max(2)),
            None => requested_window,
        };
        let effective_analysis_ms = (analysis_samples as f64 / rate) * 1_000.0;
        Ok(Self {
            front,
            band_low,
            band_high,
            lift,
            analysis_samples,
            frame_samples: 0,
            band_energy: 0.0,
            total_energy: 0.0,
            activity: 0.0,
            band_gain: 10f64.powf(-settings.reduction_db / 20.0),
            rest_gain: 10f64.powf(-settings.reduction_db / 20.0),
            envelope: SlidingVariance::new(effective_window),
            attack: smoothing_coefficient(effective_analysis_ms, settings.attack_ms),
            release: smoothing_coefficient(effective_analysis_ms, settings.release_ms),
            reduction_db: settings.reduction_db,
            gate_floor_db: settings.gate_floor_db,
            gate_ceiling_db: settings.gate_ceiling_db,
            modulation_floor: settings.modulation_floor,
            modulation_ceiling: settings.modulation_ceiling,
            trim: 10f64.powf(settings.trim_db / 20.0),
            frames: 0,
            speech_frames: 0,
            activity_sum: 0.0,
            peak_before: 0.0,
        })
    }

    /// Push one block of one channel through the chain and get the boosted
    /// `f64` block back. The block may be any length; the chain carries its state.
    fn process_f64(&mut self, samples: &[f32]) -> R<Vec<f64>> {
        let mut out = Vec::new();
        out.try_reserve_exact(samples.len())
            .map_err(|e| format!("Speech boost channel buffer allocation failed: {e}"))?;
        for sample in samples {
            if !sample.is_finite() {
                return Err("Speech boost input contains a non-finite sample".into());
            }
            let value = f64::from(*sample);
            self.peak_before = self.peak_before.max(value.abs());
            let shaped = self.front.process(value);
            let mut band = shaped;
            if let Some(section) = self.band_low.as_mut() {
                band = section.process(band);
            }
            if let Some(section) = self.band_high.as_mut() {
                band = section.process(band);
            }
            let rest = shaped - band;
            let mut lifted = band;
            if let Some(section) = self.lift.as_mut() {
                lifted = section.process(band);
            }
            self.band_energy += band * band;
            self.total_energy += shaped * shaped;
            let value = (lifted * self.band_gain + rest * self.rest_gain) * self.trim;
            if !value.is_finite() {
                return Err("Speech boost channel produced a non-finite sample".into());
            }
            out.push(value);
            self.frame_samples += 1;
            if self.frame_samples >= self.analysis_samples {
                self.close_frame()?;
            }
        }
        Ok(out)
    }

    /// Turn one finished measurement frame into the speech evidence it
    /// supports and move the gate towards it in O(1) amortized time.
    fn close_frame(&mut self) -> R<()> {
        self.frame_samples = 0;
        let band = self.band_energy;
        let total = self.total_energy;
        self.band_energy = 0.0;
        self.total_energy = 0.0;
        let rest = (total - band).max(0.0);
        let ratio = 10.0 * ((band + f64::EPSILON).log10() - (rest + f64::EPSILON).log10());
        let band_evidence =
            clamp01((ratio - self.gate_floor_db) / (self.gate_ceiling_db - self.gate_floor_db));
        let envelope = ((band + rest) / self.analysis_samples as f64).sqrt();
        self.envelope.push(envelope)?;
        let stats = self.envelope.stats();
        let syllabic = if stats.count >= 2 {
            let variance = (stats.m2 / stats.count as f64).max(0.0);
            let depth = variance.sqrt() / stats.mean.max(f64::EPSILON);
            clamp01(
                (depth - self.modulation_floor) / (self.modulation_ceiling - self.modulation_floor),
            )
        } else {
            0.0
        };
        let evidence =
            band_evidence * (BAND_EVIDENCE_SHARE + (1.0 - BAND_EVIDENCE_SHARE) * syllabic);
        let coefficient = if evidence > self.activity {
            self.attack
        } else {
            self.release
        };
        self.activity += (evidence - self.activity) * coefficient;
        self.band_gain = 10f64.powf(-self.reduction_db * (1.0 - self.activity) / 20.0);
        self.frames += 1;
        self.activity_sum += self.activity;
        if self.activity >= SPEECH_EVIDENCE {
            self.speech_frames += 1;
        }
        Ok(())
    }

    fn measurement(&self) -> ChannelMeasurement {
        ChannelMeasurement {
            frames: self.frames,
            speech_frames: self.speech_frames,
            activity_sum: self.activity_sum,
            peak_before: self.peak_before,
        }
    }
}

/// A speech-boost derivation held over the channels of one soundtrack.
///
/// This is the live form of the chain: a block of interleaved samples goes in
/// and the boosted, peak-limited block of the same geometry comes out. A
/// recording pushes each block of captured audio through it as it arrives and
/// flushes the look-ahead tail when the recording finishes.
pub struct SpeechBoostStream {
    channels: Vec<SpeechBoostChannel>,
    limiter: SpeechBoostLimiter,
    residual_limiter: SpeechBoostLimiter,
    residual_guard: ResidualTruePeakGuard,
    width: usize,
}

impl SpeechBoostStream {
    /// A derivation over `channels` channels of audio at `sample_rate`.
    ///
    /// Runs the exact same structural, Nyquist, and memory-budget validation
    /// as offline export so live recording never silently ignores invalid
    /// settings.
    pub fn new(settings: &SpeechBoostSettings, sample_rate: u32, channels: usize) -> R<Self> {
        let width = channels.max(1);
        validate_for_channels(settings, sample_rate, width, None)?;
        let mut built = Vec::with_capacity(width);
        for _ in 0..width {
            built.push(SpeechBoostChannel::try_new(settings, sample_rate, None)?);
        }
        let limiter = SpeechBoostLimiter::try_new(settings, sample_rate, width)?;
        let residual_limiter = SpeechBoostLimiter::try_new_residual(settings, sample_rate, width)?;
        let residual_guard = ResidualTruePeakGuard::try_new(settings, width)?;
        Ok(Self {
            channels: built,
            limiter,
            residual_limiter,
            residual_guard,
            width,
        })
    }

    /// The total look-ahead latency of the peak limiter and residual true-peak
    /// correction stages, in frames (zero when `limit` is false).
    pub fn latency(&self) -> usize {
        self.limiter.latency() + self.residual_limiter.latency() + self.residual_guard.latency()
    }

    /// Push one block of interleaved samples through the derivation.
    ///
    /// Propagates channel processing, limiter, allocation, alignment, and
    /// non-finite sample errors instead of emitting zeroed or corrupted audio.
    pub fn process(&mut self, interleaved: &[f32]) -> R<Vec<f32>> {
        let width = self.width;
        if interleaved.len() % width != 0 {
            return Err("Speech boost input samples are not channel-aligned".into());
        }
        let frames = interleaved.len() / width;
        if frames == 0 {
            return Ok(Vec::new());
        }
        if interleaved.iter().any(|s| !s.is_finite()) {
            return Err("Speech boost input contains a non-finite sample".into());
        }
        let mut per_channel = Vec::with_capacity(width);
        for _ in 0..width {
            let mut ch_buf = Vec::new();
            ch_buf
                .try_reserve_exact(frames)
                .map_err(|e| format!("Speech boost channel buffer allocation failed: {e}"))?;
            per_channel.push(ch_buf);
        }
        for frame in 0..frames {
            for channel in 0..width {
                per_channel[channel].push(interleaved[frame * width + channel]);
            }
        }
        let total = frames
            .checked_mul(width)
            .ok_or("Speech boost output length overflow")?;
        let mut work = Vec::new();
        work.try_reserve_exact(total)
            .map_err(|e| format!("Speech boost output buffer allocation failed: {e}"))?;
        work.resize(total, 0.0);
        for (index, channel) in self.channels.iter_mut().enumerate() {
            let boosted = channel.process_f64(&per_channel[index])?;
            for (frame, value) in boosted.iter().enumerate() {
                work[frame * width + index] = *value;
            }
        }
        self.limiter.process_interleaved(&mut work)?;
        if self.residual_limiter.enabled {
            for value in &mut work {
                *value = f64::from(*value as f32);
            }
            self.residual_limiter.process_interleaved(&mut work)?;
        }
        let mut out = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|e| format!("Speech boost output conversion allocation failed: {e}"))?;
        for value in work {
            let sample = value as f32;
            if !sample.is_finite() {
                return Err("Speech boost produced a non-finite sample".into());
            }
            out.push(sample);
        }
        self.residual_guard.process_interleaved(&mut out)?;
        if out.iter().any(|s| !s.is_finite()) {
            return Err("Speech boost residual guard produced a non-finite sample".into());
        }
        Ok(out)
    }

    /// Drain any frames held in the peak limiter and residual true-peak
    /// corrector delay lines at end-of-stream.
    pub fn flush(&mut self) -> R<Vec<f32>> {
        let mut stage1 = self.limiter.flush()?;
        if self.residual_limiter.enabled {
            for value in &mut stage1 {
                *value = f64::from(*value as f32);
            }
            if !stage1.is_empty() {
                self.residual_limiter.process_interleaved(&mut stage1)?;
            }
            let stage2_tail = self.residual_limiter.flush()?;
            stage1
                .try_reserve(stage2_tail.len())
                .map_err(|e| format!("Speech boost residual flush allocation failed: {e}"))?;
            stage1.extend_from_slice(&stage2_tail);
        }
        let mut out = Vec::new();
        out.try_reserve_exact(stage1.len())
            .map_err(|e| format!("Speech boost flush output allocation failed: {e}"))?;
        for value in stage1 {
            let sample = value as f32;
            if !sample.is_finite() {
                return Err("Speech boost flush produced a non-finite sample".into());
            }
            out.push(sample);
        }
        if self.residual_guard.enabled {
            if !out.is_empty() {
                self.residual_guard.process_interleaved(&mut out)?;
            }
            let guard_tail = self.residual_guard.flush()?;
            out.try_reserve(guard_tail.len())
                .map_err(|e| format!("Speech boost residual guard flush allocation failed: {e}"))?;
            out.extend_from_slice(&guard_tail);
        }
        if out.iter().any(|s| !s.is_finite()) {
            return Err("Speech boost flush produced a non-finite sample".into());
        }
        Ok(out)
    }
}

/// Derive the extra speech-boost track from one soundtrack.
///
/// Every channel is judged and shaped on its own, so the channels run
/// independently across the cores the machine exposes and the result is
/// assembled in a fixed order before linked true-peak limiting holds every
/// peak below `settings.ceiling_db` with zero net latency shift. The finished
/// track carries the geometry of the source and the name and language the
/// settings ask for.
pub fn boost(
    track: &Soundtrack,
    settings: &SpeechBoostSettings,
) -> R<(Soundtrack, SpeechBoostReport)> {
    let width = track.channels.max(1);
    let frames = track.frames();
    if frames == 0 {
        return Err("The soundtrack holds no samples".into());
    }
    validate_for_channels(settings, track.sample_rate, width, Some(frames))?;
    let channels: Vec<usize> = (0..width).collect();
    let extracted: Vec<Vec<f32>> = channels.iter().map(|&index| track.channel(index)).collect();
    let topology = active_topology();
    let (results, _) = parallel_map(
        &topology,
        "speech-boost",
        &channels,
        |&index| -> R<(Vec<f64>, ChannelMeasurement)> {
            let mut channel =
                SpeechBoostChannel::try_new(settings, track.sample_rate, Some(frames))?;
            let samples = channel.process_f64(&extracted[index])?;
            Ok((samples, channel.measurement()))
        },
    );

    let total_samples = frames
        .checked_mul(width)
        .ok_or("Speech boost output length overflow")?;
    let mut work = Vec::new();
    work.try_reserve_exact(total_samples)
        .map_err(|e| format!("Speech boost output buffer allocation failed: {e}"))?;
    work.resize(total_samples, 0.0);

    let mut measured = ChannelMeasurement {
        frames: 0,
        speech_frames: 0,
        activity_sum: 0.0,
        peak_before: 0.0,
    };
    for (index, result) in results.into_iter().enumerate() {
        let (samples, measurement) = result?;
        for (frame, value) in samples.iter().enumerate() {
            work[frame * width + index] = *value;
        }
        measured.frames = measured.frames.max(measurement.frames);
        measured.speech_frames += measurement.speech_frames;
        measured.activity_sum += measurement.activity_sum;
        measured.peak_before = measured.peak_before.max(measurement.peak_before);
    }

    let mut limited = false;
    let mut max_gain_reduction_db = 0.0f64;
    if settings.limit {
        let mut limiter = SpeechBoostLimiter::try_new(settings, track.sample_rate, width)?;
        let delay_samples = limiter
            .latency()
            .checked_mul(width)
            .ok_or("Speech boost limiter delay overflow")?;
        limiter.process_interleaved(&mut work)?;
        if delay_samples > 0 {
            let tail = limiter.flush()?;
            let n = work.len();
            let retained = n.saturating_sub(delay_samples);
            if retained > 0 {
                work.copy_within(delay_samples.., 0);
            }
            work[retained..].copy_from_slice(&tail[delay_samples.saturating_sub(n)..]);
        }
        limited = limiter.limited;
        max_gain_reduction_db = limiter.max_gain_reduction_db();
    }

    let mut interleaved: Vec<f32> = work.iter().map(|&v| v as f32).collect();
    let (mut peak_after, mut true_peak_after) = measure_pcm_peaks(&interleaved, width);

    // If `f32` quantization or rapid gain transitions left a residual
    // inter-sample true peak above the configured ceiling, run a second linked
    // pass (and a minimal safety trim if needed) so the encoded track is
    // strictly at or below `ceiling_db`.
    if settings.limit {
        let ceiling = 10f64.powf(settings.ceiling_db / 20.0);
        if true_peak_after > ceiling {
            let mut work2: Vec<f64> = interleaved.iter().map(|&v| f64::from(v)).collect();
            let mut limiter2 = SpeechBoostLimiter::try_new(settings, track.sample_rate, width)?;
            let delay_samples = limiter2
                .latency()
                .checked_mul(width)
                .ok_or("Speech boost limiter delay overflow")?;
            limiter2.process_interleaved(&mut work2)?;
            if delay_samples > 0 {
                let tail = limiter2.flush()?;
                let n = work2.len();
                let retained = n.saturating_sub(delay_samples);
                if retained > 0 {
                    work2.copy_within(delay_samples.., 0);
                }
                work2[retained..].copy_from_slice(&tail[delay_samples.saturating_sub(n)..]);
            }
            limited |= limiter2.limited;
            max_gain_reduction_db += limiter2.max_gain_reduction_db();
            interleaved = work2.iter().map(|&v| v as f32).collect();
            let (p2, tp2) = measure_pcm_peaks(&interleaved, width);
            peak_after = p2;
            true_peak_after = tp2;
            if true_peak_after > ceiling {
                let scale = (ceiling * 0.999 / true_peak_after).min(1.0);
                for s in interleaved.iter_mut() {
                    *s = (f64::from(*s) * scale) as f32;
                }
                limited = true;
                max_gain_reduction_db += (-20.0 * scale.max(f64::EPSILON).log10()).max(0.0);
                let (p3, tp3) = measure_pcm_peaks(&interleaved, width);
                peak_after = p3;
                true_peak_after = tp3;
            }
        }
    }

    let mut finished = Soundtrack::new(track.sample_rate, width, interleaved);
    finished.name = settings.name.clone();
    finished.language = settings.language;
    let channels_f = width.max(1) as f64;
    let report = SpeechBoostReport {
        frames: measured.frames,
        speech_frames: (measured.speech_frames as f64 / channels_f).round() as usize,
        mean_activity: measured.activity_sum / (measured.frames.max(1) as f64 * channels_f),
        peak_before_db: decibels(measured.peak_before),
        peak_after_db: decibels(peak_after),
        true_peak_after_dbtp: decibels(true_peak_after),
        limited,
        max_gain_reduction_db,
        trim_db: settings.trim_db,
    };
    Ok((finished, report))
}

fn number(name: &str, value: f64) -> R<()> {
    if value.is_finite() {
        Ok(())
    } else {
        Err(format!("Invalid {name}: expected a number"))
    }
}

fn positive(name: &str, value: f64) -> R<()> {
    number(name, value)?;
    if value > 0.0 {
        Ok(())
    } else {
        Err(format!("The {name} must be positive"))
    }
}

fn at_least(name: &str, value: f64, floor: f64) -> R<()> {
    number(name, value)?;
    if value >= floor {
        Ok(())
    } else {
        Err(format!("The {name} must be {floor} or more"))
    }
}

/// Refuse settings the chain cannot run with, before any track is read.
///
/// The refusals are structural: a band with no width, a gate whose ceiling
/// sits below its floor, a frame shorter than the movement it is meant to
/// measure, or a peak ceiling above full scale. Nothing here imposes an
/// artificial cap on how far a setting may go.
pub fn validate_structure(settings: &SpeechBoostSettings) -> R<()> {
    number("boost_db", settings.boost_db)?;
    at_least("band_width_hz", settings.band_width_hz, f64::EPSILON)?;
    at_least("band_center_hz", settings.band_center_hz, f64::EPSILON)?;
    at_least("reduction_db", settings.reduction_db, 0.0)?;
    at_least("band_low_hz", settings.band_low_hz, 0.0)?;
    at_least("band_high_hz", settings.band_high_hz, 0.0)?;
    if settings.band_high_hz > 0.0 && settings.band_high_hz <= settings.band_low_hz {
        return Err("The band_high_hz must sit above the band_low_hz".into());
    }
    number("gate_floor_db", settings.gate_floor_db)?;
    number("gate_ceiling_db", settings.gate_ceiling_db)?;
    if settings.gate_ceiling_db <= settings.gate_floor_db {
        return Err("The gate_ceiling_db must sit above the gate_floor_db".into());
    }
    positive("analysis_ms", settings.analysis_ms)?;
    at_least(
        "modulation_window_ms",
        settings.modulation_window_ms,
        settings.analysis_ms,
    )?;
    at_least("modulation_floor", settings.modulation_floor, 0.0)?;
    positive("modulation_ceiling", settings.modulation_ceiling)?;
    if settings.modulation_ceiling <= settings.modulation_floor {
        return Err("The modulation_ceiling must sit above the modulation_floor".into());
    }
    positive("attack_ms", settings.attack_ms)?;
    positive("release_ms", settings.release_ms)?;
    at_least("rumble_cutoff_hz", settings.rumble_cutoff_hz, 0.0)?;
    at_least("hum_frequency_hz", settings.hum_frequency_hz, 0.0)?;
    if settings.hum_harmonics < 1 {
        return Err("The hum_harmonics must be one or more".into());
    }
    positive("hum_resonance", settings.hum_resonance)?;
    at_least("presence_frequency_hz", settings.presence_frequency_hz, 0.0)?;
    number("presence_gain_db", settings.presence_gain_db)?;
    number("trim_db", settings.trim_db)?;
    number("ceiling_db", settings.ceiling_db)?;
    if settings.ceiling_db > 0.0 || settings.ceiling_db < -70.0 {
        return Err("The ceiling_db must sit between -70.0 and 0.0 dB".into());
    }
    positive("limiter_attack_ms", settings.limiter_attack_ms)?;
    positive("limiter_release_ms", settings.limiter_release_ms)?;
    at_least("limiter_lookahead_ms", settings.limiter_lookahead_ms, 0.0)?;
    if settings.name.trim().is_empty() {
        return Err("The name must be non-empty text".into());
    }
    Ok(())
}

/// Refuse settings the chain cannot run with for a track at `sample_rate`.
///
/// On top of the structural refusals this refuses any frequency that sits at
/// or above the Nyquist limit of the track, because a filter built there has
/// nothing left to filter, and checks that the required filter/window state
/// fits the active memory budget.
pub fn validate(settings: &SpeechBoostSettings, sample_rate: u32) -> R<()> {
    validate_for_channels(settings, sample_rate, 1, None)
}

fn validate_for_channels(
    settings: &SpeechBoostSettings,
    sample_rate: u32,
    channels: usize,
    max_signal_frames: Option<usize>,
) -> R<()> {
    validate_structure(settings)?;
    if sample_rate == 0 {
        return Err("The sample rate must be positive".into());
    }
    let nyquist = f64::from(sample_rate) / 2.0;
    let below_nyquist = |name: &str, value: f64| -> R<()> {
        if value < nyquist {
            Ok(())
        } else {
            Err(format!(
                "The {name} must sit below the {nyquist} hertz Nyquist limit of this sample rate"
            ))
        }
    };
    for (name, value) in [
        ("band_center_hz", settings.band_center_hz),
        ("band_low_hz", settings.band_low_hz),
        ("band_high_hz", settings.band_high_hz),
        ("rumble_cutoff_hz", settings.rumble_cutoff_hz),
        ("hum_frequency_hz", settings.hum_frequency_hz),
        ("presence_frequency_hz", settings.presence_frequency_hz),
    ] {
        if value > 0.0 {
            below_nyquist(name, value)?;
        }
    }
    check_memory_budget(settings, sample_rate, channels, max_signal_frames)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(rate: u32, frames: usize, frequency: f64, amplitude: f32) -> Vec<f32> {
        (0..frames)
            .map(|index| {
                let value =
                    (2.0 * std::f64::consts::PI * frequency * index as f64 / f64::from(rate)).sin()
                        * f64::from(amplitude);
                value as f32
            })
            .collect()
    }

    #[test]
    fn a_lifted_band_comes_out_louder_than_the_source() {
        let settings = SpeechBoostSettings {
            boost_db: 12.0,
            reduction_db: 0.0,
            ..SpeechBoostSettings::default()
        };
        let source = Soundtrack::new(48_000, 1, tone(48_000, 48_000, 1_000.0, 0.1));
        let (boosted, report) = boost(&source, &settings).unwrap();
        let before = source.samples.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        let after = boosted.samples.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(after > before, "the lift must raise the peak: {report:?}");
        assert_eq!(boosted.frames(), source.frames());
    }

    /// The root-mean-square level of a block of samples.
    fn rms(samples: &[f32]) -> f64 {
        (samples
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            / samples.len().max(1) as f64)
            .sqrt()
    }

    /// A passage that holds steady carries no syllabic movement and is pulled
    /// down by the reduction; a passage that moves like speech is left alone.
    #[test]
    fn the_reduction_pulls_down_what_is_not_speech() {
        let rate: u32 = 48_000;
        let carrier = |index: usize| {
            (2.0 * std::f64::consts::PI * 1_000.0 * index as f64 / f64::from(rate)).sin()
        };
        let steady: Vec<f32> = (0..rate as usize)
            .map(|i| carrier(i) as f32 * 0.2)
            .collect();
        let speech: Vec<f32> = (0..rate as usize)
            .map(|i| {
                let movement = 0.5
                    + 0.5 * (2.0 * std::f64::consts::PI * 6.0 * i as f64 / f64::from(rate)).sin();
                carrier(i) as f32 * 0.2 * movement as f32
            })
            .collect();
        let plain = SpeechBoostSettings {
            reduction_db: 0.0,
            ..SpeechBoostSettings::default()
        };
        let reduced = SpeechBoostSettings::default();
        for (name, samples, expected_quieter) in
            [("steady", &steady, true), ("speech", &speech, false)]
        {
            let source = Soundtrack::new(rate, 1, samples.clone());
            let (left, _) = boost(&source, &plain).unwrap();
            let (right, report) = boost(&source, &reduced).unwrap();
            let half = left.samples.len() / 2;
            let left_rms = rms(&left.samples[half..]);
            let right_rms = rms(&right.samples[half..]);
            assert!(left_rms > 0.0, "{name} produced nothing");
            let quieter = right_rms < left_rms * 0.6;
            assert_eq!(
                quieter, expected_quieter,
                "{name}: plain={left_rms} reduced={right_rms} speech_frames={}",
                report.speech_frames
            );
        }
    }

    #[test]
    fn the_stream_and_the_soundtrack_path_agree() {
        let settings = SpeechBoostSettings::default();
        let left = tone(48_000, 4_800, 900.0, 0.2);
        let right = tone(48_000, 4_800, 1_400.0, 0.15);
        let interleaved: Vec<f32> = left
            .iter()
            .zip(right.iter())
            .flat_map(|(l, r)| [*l, *r])
            .collect();
        let mut stream = SpeechBoostStream::new(&settings, 48_000, 2).unwrap();
        let delay = stream.latency() * 2;
        let mut live = stream.process(&interleaved).unwrap();
        live.extend(stream.flush().unwrap());
        let aligned = &live[delay..delay + interleaved.len()];
        let source = Soundtrack::new(48_000, 2, interleaved);
        let (offline, _) = boost(&source, &settings).unwrap();
        assert_eq!(aligned.len(), offline.samples.len());
        for (live, offline) in aligned.iter().zip(offline.samples.iter()) {
            assert!(
                (live - offline).abs() < 1e-4,
                "the live and offline chains must agree: {live} vs {offline}"
            );
        }
    }

    #[test]
    fn default_boost_holds_loud_speech_below_ceiling_without_clipping() {
        let rate: u32 = 44_100;
        let frames = (rate * 2) as usize;
        // Loud speech-like formant signal peaking near -2.5 dBFS (~0.75),
        // matching real public-domain speech where +6 dB lift previously drove
        // peaks past +0.4 dBFS and clipped during FLAC encoding.
        let samples: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                let syllabic = 0.25 + 0.75 * (2.0 * std::f64::consts::PI * 4.5 * t).sin().abs();
                let carrier = 0.55 * (2.0 * std::f64::consts::PI * 1_100.0 * t).sin()
                    + 0.45 * (2.0 * std::f64::consts::PI * 1_850.0 * t).sin();
                (carrier * syllabic * 0.78) as f32
            })
            .collect();
        let source = Soundtrack::new(rate, 1, samples);
        let settings = SpeechBoostSettings::default();
        let (boosted, report) = boost(&source, &settings).unwrap();
        assert!(
            report.peak_after_db <= settings.ceiling_db + 1e-3,
            "default boost clipped sample peak: {report:?}"
        );
        assert!(
            report.true_peak_after_dbtp <= settings.ceiling_db + 1e-3,
            "default boost clipped true peak: {report:?}"
        );
        assert!(
            report.limited,
            "expected limiter engagement on loud lifted speech: {report:?}"
        );
        assert!(report.max_gain_reduction_db > 0.5, "{report:?}");
        assert!(
            boosted.samples.iter().all(|s| s.abs() <= 1.0),
            "derived PCM exceeded [-1.0, 1.0]"
        );

        // Disabling the limiter remains runtime-configurable and restores raw unclamped lift.
        let raw_settings = SpeechBoostSettings {
            limit: false,
            ..SpeechBoostSettings::default()
        };
        let (_, raw_report) = boost(&source, &raw_settings).unwrap();
        assert!(!raw_report.limited);
        assert!(
            raw_report.peak_after_db > 0.0,
            "raw un-limited boost should exceed 0 dBFS on loud source: {raw_report:?}"
        );

        // Custom ceiling is honored.
        let custom_settings = SpeechBoostSettings {
            ceiling_db: -3.0,
            ..SpeechBoostSettings::default()
        };
        let (_, custom_report) = boost(&source, &custom_settings).unwrap();
        assert!(
            custom_report.true_peak_after_dbtp <= -3.0 + 1e-3,
            "custom ceiling was exceeded: {custom_report:?}"
        );
    }

    #[test]
    fn large_hum_harmonics_stops_at_nyquist_without_hardcoded_cap() {
        let settings = SpeechBoostSettings {
            hum_frequency_hz: 60.0,
            hum_harmonics: 50_000_000,
            ..SpeechBoostSettings::default()
        };
        let source = Soundtrack::new(48_000, 2, tone(48_000, 4_800, 1_000.0, 0.2));
        let start = std::time::Instant::now();
        let (boosted, _) = boost(&source, &settings).unwrap();
        assert_eq!(boosted.frames(), source.frames());
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "hum harmonic construction must break at Nyquist instead of looping 50M times"
        );
        // Ultra-tiny hum frequency where nyquist / hum_frequency > 2^53 must
        // also return in O(1) time without spinning in floating-point precision.
        assert_eq!(hum_harmonics_below_nyquist(1e-13, 10, 48_000), 10);
        assert_eq!(hum_harmonics_below_nyquist(60.0, 50_000_000, 48_000), 399);
    }

    #[test]
    fn tiny_analysis_window_runs_in_linear_time_with_bounded_memory() {
        let settings = SpeechBoostSettings {
            analysis_ms: 1e-9,
            modulation_window_ms: 120.0,
            ..SpeechBoostSettings::default()
        };
        let source = Soundtrack::new(48_000, 1, tone(48_000, 24_000, 1_200.0, 0.2));
        let start = std::time::Instant::now();
        let (boosted, report) = boost(&source, &settings).unwrap();
        assert_eq!(boosted.frames(), source.frames());
        assert_eq!(report.frames, 24_000);
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "tiny analysis_ms must run in O(N) time via SlidingVariance"
        );
    }

    #[test]
    fn live_stream_rejects_nyquist_violations_like_offline_export() {
        let settings = SpeechBoostSettings::default(); // band_high_hz = 8000 Hz
        let err = match SpeechBoostStream::new(&settings, 16_000, 2) {
            Ok(_) => panic!("16 kHz stream must reject 8 kHz band_high_hz at Nyquist"),
            Err(err) => err,
        };
        assert!(err.contains("Nyquist"), "unexpected error: {err}");
        let offline_err = validate(&settings, 16_000).unwrap_err();
        assert_eq!(err, offline_err);
    }

    #[test]
    fn speech_classification_discriminates_speech_from_music_and_noise() {
        let rate: u32 = 48_000;
        let frames = (rate * 3) as usize;
        // 1. Steady music-like chord (bass + pad + shimmer, no syllabic envelope).
        let music: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                let s = 0.25 * (2.0 * std::f64::consts::PI * 95.0 * t).sin()
                    + 0.18 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()
                    + 0.14 * (2.0 * std::f64::consts::PI * 330.0 * t).sin()
                    + 0.12 * (2.0 * std::f64::consts::PI * 6_500.0 * t).sin();
                (s * 0.5) as f32
            })
            .collect();
        // 2. Deterministic broadband noise (xorshift64).
        let mut seed: u64 = 0x9E37_79B9_7F4A_7C15;
        let noise: Vec<f32> = (0..frames)
            .map(|_| {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let u = ((seed >> 11) as f64 / ((1u64 << 53) as f64)) * 2.0 - 1.0;
                (u * 0.15) as f32
            })
            .collect();
        // 3. Syllabic formant speech-like signal (4 Hz syllable rate, 700/1500/2600 Hz formants).
        let speech: Vec<f32> = (0..frames)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                let env = (2.0 * std::f64::consts::PI * 4.0 * t)
                    .sin()
                    .max(0.0)
                    .powf(1.5);
                let formants = 0.45 * (2.0 * std::f64::consts::PI * 750.0 * t).sin()
                    + 0.35 * (2.0 * std::f64::consts::PI * 1_550.0 * t).sin()
                    + 0.20 * (2.0 * std::f64::consts::PI * 2_550.0 * t).sin();
                (formants * env * 0.35) as f32
            })
            .collect();

        let settings = SpeechBoostSettings::default();
        let (_, music_report) = boost(&Soundtrack::new(rate, 1, music.clone()), &settings).unwrap();
        let (_, noise_report) = boost(&Soundtrack::new(rate, 1, noise.clone()), &settings).unwrap();
        let (_, speech_report) =
            boost(&Soundtrack::new(rate, 1, speech.clone()), &settings).unwrap();

        let music_fp_rate = music_report.speech_frames as f64 / music_report.frames.max(1) as f64;
        let noise_fp_rate = noise_report.speech_frames as f64 / noise_report.frames.max(1) as f64;
        let speech_tp_rate =
            speech_report.speech_frames as f64 / speech_report.frames.max(1) as f64;

        assert!(
            music_fp_rate < 0.05,
            "music false-positive rate too high: {music_fp_rate:.3} ({music_report:?})"
        );
        assert!(
            noise_fp_rate < 0.05,
            "noise false-positive rate too high: {noise_fp_rate:.3} ({noise_report:?})"
        );
        assert!(
            speech_tp_rate > 0.70,
            "speech detection rate too low: {speech_tp_rate:.3} ({speech_report:?})"
        );

        // 4. Mixture: speech + music + noise -> speech-active segments gain SNR
        // relative to music/noise-only segments without clipping.
        let mut mixture = Vec::with_capacity(frames);
        let split = frames / 2;
        for i in 0..frames {
            let bg = music[i] * 0.4 + noise[i] * 0.25;
            let sp = if i >= split { speech[i] } else { 0.0 };
            mixture.push(bg + sp);
        }
        let mix_source = Soundtrack::new(rate, 1, mixture.clone());
        let (mix_boosted, mix_report) = boost(&mix_source, &settings).unwrap();
        let bg_rms_before = rms(&mixture[rate as usize / 4..split]);
        let sp_rms_before = rms(&mixture[split + rate as usize / 4..]);
        let bg_rms_after = rms(&mix_boosted.samples[rate as usize / 4..split]);
        let sp_rms_after = rms(&mix_boosted.samples[split + rate as usize / 4..]);
        let sbr_before_db = 20.0 * (sp_rms_before / bg_rms_before.max(f64::EPSILON)).log10();
        let sbr_after_db = 20.0 * (sp_rms_after / bg_rms_after.max(f64::EPSILON)).log10();
        assert!(
            sbr_after_db > sbr_before_db + 3.0,
            "expected >= 3 dB speech-to-background improvement: before={sbr_before_db:.2} dB after={sbr_after_db:.2} dB"
        );
        assert!(
            mix_report.true_peak_after_dbtp <= settings.ceiling_db + 1e-3,
            "mixture output clipped: {mix_report:?}"
        );
    }

    #[test]
    fn a_band_with_no_width_is_refused() {
        let settings = SpeechBoostSettings {
            band_width_hz: 0.0,
            ..SpeechBoostSettings::default()
        };
        let error = validate(&settings, 48_000).unwrap_err();
        assert!(error.contains("band_width_hz"), "{error}");
    }

    #[test]
    fn a_gate_with_its_ceiling_below_its_floor_is_refused() {
        let settings = SpeechBoostSettings {
            gate_floor_db: 6.0,
            gate_ceiling_db: -6.0,
            ..SpeechBoostSettings::default()
        };
        let error = validate(&settings, 48_000).unwrap_err();
        assert!(error.contains("gate_ceiling_db"), "{error}");
    }

    #[test]
    fn a_band_above_the_nyquist_limit_is_refused() {
        let settings = SpeechBoostSettings {
            band_center_hz: 30_000.0,
            ..SpeechBoostSettings::default()
        };
        let error = validate(&settings, 48_000).unwrap_err();
        assert!(error.contains("Nyquist"), "{error}");
    }

    #[test]
    fn live_stream_applies_residual_true_peak_correction_matching_offline_ceiling() {
        let rate: u32 = 48_000;
        let frames = (rate * 2) as usize;
        // Real loud stereo speech + abrupt full-scale step/quarter-Nyquist
        // transitions that cause a rapid gain step in a single limiter pass,
        // provoking residual 8x inter-sample true-peak overshoot above ceiling.
        let mut interleaved = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / f64::from(rate);
            let syllabic = 0.25 + 0.75 * (2.0 * std::f64::consts::PI * 5.0 * t).sin().abs();
            let speech = 0.55 * (2.0 * std::f64::consts::PI * 1_150.0 * t).sin()
                + 0.45 * (2.0 * std::f64::consts::PI * 2_050.0 * t).sin();
            let phase = i % 2_400;
            let transient = if (100..124).contains(&phase) {
                // Alternating half-cycle square burst right at fs/4..fs/2
                match phase % 4 {
                    0 | 1 => 0.98,
                    _ => -0.98,
                }
            } else if phase == 124 || phase == 126 {
                0.99
            } else if phase == 125 || phase == 127 {
                -0.99
            } else {
                0.0
            };
            let l = (speech * syllabic * 0.85 + transient).clamp(-1.0, 1.0) as f32;
            let r = (speech * syllabic * 0.82 - transient * 0.95).clamp(-1.0, 1.0) as f32;
            interleaved.push(l);
            interleaved.push(r);
        }

        // First verify the single-pass limiter alone DOES retain residual true-peak
        // overshoot when lookahead is 0 and release is fast (open-band trim so the
        // full-bandwidth transient reaches the limiter unattenuated).
        let harsh_settings = SpeechBoostSettings {
            boost_db: 0.0,
            reduction_db: 0.0,
            band_low_hz: 0.0,
            band_high_hz: 0.0,
            trim_db: 18.0,
            ceiling_db: -1.0,
            limiter_lookahead_ms: 0.0,
            limiter_attack_ms: 20.0,
            limiter_release_ms: 0.2,
            ..SpeechBoostSettings::default()
        };
        let ceiling_amp = 10f64.powf(harsh_settings.ceiling_db / 20.0);
        {
            let mut single_pass_ch0 =
                SpeechBoostChannel::try_new(&harsh_settings, rate, None).unwrap();
            let mut single_pass_ch1 =
                SpeechBoostChannel::try_new(&harsh_settings, rate, None).unwrap();
            let left: Vec<f32> = interleaved.iter().step_by(2).copied().collect();
            let right: Vec<f32> = interleaved.iter().skip(1).step_by(2).copied().collect();
            let b0 = single_pass_ch0.process_f64(&left).unwrap();
            let b1 = single_pass_ch1.process_f64(&right).unwrap();
            let mut work = Vec::with_capacity(frames * 2);
            for i in 0..frames {
                work.push(b0[i]);
                work.push(b1[i]);
            }
            let mut single_limiter = SpeechBoostLimiter::try_new(&harsh_settings, rate, 2).unwrap();
            single_limiter.process_interleaved(&mut work).unwrap();
            let tail = single_limiter.flush().unwrap();
            work.extend_from_slice(&tail);
            let single_pcm: Vec<f32> = work.into_iter().map(|v| v as f32).collect();
            let (_, single_tp) = measure_pcm_peaks(&single_pcm, 2);
            assert!(
                single_tp > ceiling_amp,
                "expected single-pass limiter to retain residual true-peak overshoot on harsh transient ({:.3} dBTP <= {:.3} dBTP)",
                decibels(single_tp),
                harsh_settings.ceiling_db
            );
        }

        // Now verify SpeechBoostStream holds true peak strictly under ceiling_db
        // across both harsh settings and default settings and arbitrary chunk sizes.
        for settings in [
            harsh_settings,
            SpeechBoostSettings::default(),
            SpeechBoostSettings {
                boost_db: 12.0,
                ceiling_db: -3.0,
                ..SpeechBoostSettings::default()
            },
        ] {
            let mut stream_chunked = SpeechBoostStream::new(&settings, rate, 2).unwrap();
            let mut chunked_out = Vec::new();
            let chunk_sizes = [128usize, 333, 512, 1024, 257];
            let mut offset = 0usize;
            let mut idx = 0usize;
            while offset < interleaved.len() {
                let take =
                    (chunk_sizes[idx % chunk_sizes.len()] * 2).min(interleaved.len() - offset);
                chunked_out.extend(
                    stream_chunked
                        .process(&interleaved[offset..offset + take])
                        .unwrap(),
                );
                offset += take;
                idx += 1;
            }
            chunked_out.extend(stream_chunked.flush().unwrap());

            let expected_len = interleaved.len() + stream_chunked.latency() * 2;
            assert_eq!(chunked_out.len(), expected_len);

            let (peak, true_peak) = measure_pcm_peaks(&chunked_out, 2);
            assert!(
                decibels(peak) <= settings.ceiling_db + 1e-3,
                "live sample peak {:.4} dBFS exceeded ceiling {:.2} dB",
                decibels(peak),
                settings.ceiling_db
            );
            assert!(
                decibels(true_peak) <= settings.ceiling_db + 1e-3,
                "live true peak {:.4} dBTP exceeded ceiling {:.2} dB",
                decibels(true_peak),
                settings.ceiling_db
            );

            // Chunk-boundary invariance: single-block streaming must match chunked streaming.
            let mut stream_whole = SpeechBoostStream::new(&settings, rate, 2).unwrap();
            let mut whole_out = stream_whole.process(&interleaved).unwrap();
            whole_out.extend(stream_whole.flush().unwrap());
            assert_eq!(
                chunked_out, whole_out,
                "streaming output must not depend on block boundaries"
            );
        }
    }

    #[test]
    fn live_stream_propagates_channel_limiter_and_flush_errors() {
        let settings = SpeechBoostSettings::default();
        let mut stream = SpeechBoostStream::new(&settings, 48_000, 2).unwrap();

        // 1. Unaligned input must error instead of truncating silently.
        let unaligned_err = stream.process(&[0.1f32, 0.2, 0.3]).unwrap_err();
        assert!(unaligned_err.contains("aligned"), "{unaligned_err}");

        // 2. Non-finite samples on any channel must propagate an error instead of
        //    leaving that channel zeroed or emitting corrupted audio.
        let nan_err = stream.process(&[0.1f32, f32::NAN, 0.2, 0.2]).unwrap_err();
        assert!(nan_err.contains("non-finite"), "{nan_err}");
        let inf_err = stream.process(&[f32::INFINITY, 0.1, 0.2, 0.2]).unwrap_err();
        assert!(inf_err.contains("non-finite"), "{inf_err}");

        // 3. Direct channel and limiter error checks.
        let mut ch = SpeechBoostChannel::try_new(&settings, 48_000, None).unwrap();
        assert!(ch.process_f64(&[0.1, f32::NAN]).is_err());

        let mut lim = SpeechBoostLimiter::try_new(&settings, 48_000, 2).unwrap();
        assert!(lim.process_interleaved(&mut [0.1, 0.2, 0.3]).is_err());
        assert!(lim.process_interleaved(&mut [0.1, f64::NAN]).is_err());

        // 4. Flush must propagate limiter/guard errors instead of returning an empty tail.
        let mut corrupted_flush = SpeechBoostStream::new(&settings, 48_000, 2).unwrap();
        corrupted_flush.process(&[0.2f32; 64]).unwrap();
        corrupted_flush.limiter.delay_lines[0].push_back(f64::NAN);
        let flush_err = corrupted_flush.flush().unwrap_err();
        assert!(flush_err.contains("non-finite"), "{flush_err}");

        let mut corrupted_guard = SpeechBoostStream::new(&settings, 48_000, 2).unwrap();
        corrupted_guard.process(&[0.2f32; 64]).unwrap();
        corrupted_guard.residual_guard.samples.push_back(f32::NAN);
        let guard_flush_err = corrupted_guard.flush().unwrap_err();
        assert!(guard_flush_err.contains("non-finite"), "{guard_flush_err}");

        // 5. Scoped failure isolation: a fresh stream still processes cleanly after errors.
        let mut healthy = SpeechBoostStream::new(&settings, 48_000, 2).unwrap();
        let good = healthy.process(&[0.1f32; 256]).unwrap();
        let tail = healthy.flush().unwrap();
        assert_eq!(good.len(), 256);
        assert_eq!(tail.len(), healthy.latency() * 2);
    }
}
