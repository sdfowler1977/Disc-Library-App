//! Studio audio mixer and DSP rack.
//!
//! A studio mixer is a signal path, not a list of settings. Sources arrive as
//! tracks, every track carries its own chain of processing, and the processed
//! tracks are routed into buses. The buses leave the rack as two mixes: the
//! monitor mix the engineer hears and the program mix the recorder takes. The
//! two are kept apart on purpose, so a cue can be heard without touching the
//! program.
//!
//! The chain on every track is fixed and ordered:
//!
//! 1. the sync offset, which places the source on the timeline;
//! 2. the parametric equalizer, with a configurable number of bands;
//! 3. the noise gate;
//! 4. the downward compressor;
//! 5. the sidechain duck, when the compressor carries a key.
//!
//! The routing matrix sends each track to any number of buses at any level,
//! either before the fader (a cue) or after it (the program). Every bus
//! belongs to the monitor mix or to the program mix, and the number of tracks
//! and buses is whatever the desk is given: nothing here counts them or
//! refuses them.
//!
//! Each of the two mixes carries its own limiter: a look-ahead limiter that
//! watches the true peak of the signal - the peak that falls between the
//! samples, which is where a lossy codec puts its overshoot - and holds the
//! signal under a ceiling. The same two mixes carry the loudness meters: the
//! integrated loudness over the whole programme, the momentary loudness over
//! the last four hundred milliseconds, and the short-term loudness over the
//! last three seconds, all three measured the way the recommendation
//! describes, with the K-weighting filters and the two-stage gate.
//!
//! Nothing here reaches outside the process. The maths is plain floating
//! point over the samples that are already in memory, the tracks are spread
//! across the cores the machine has, and the results are put back together in
//! a fixed order, so the same input always produces the same output.

use std::collections::{BTreeMap, VecDeque};
use std::fmt;
use std::path::Path;
use std::sync::OnceLock;
use std::thread;
use std::time::Instant;

/// The loudness offset the recommendation applies to every measurement, in
/// loudness units.
const LOUDNESS_OFFSET: f64 = -0.691;

/// The absolute gate of the measurement, in loudness units.
const ABSOLUTE_GATE: f64 = -70.0;

/// The relative gate sits this far below the ungated average, in loudness
/// units.
const RELATIVE_GATE_STEP: f64 = 10.0;

/// The length of one loudness gating block, in milliseconds. The block is four
/// hops long, so the blocks overlap by three quarters.
const BLOCK_MS: f64 = 400.0;

/// The hop between loudness blocks, in milliseconds.
const HOP_MS: f64 = 100.0;

/// The length of the short-term loudness window, in milliseconds.
const SHORT_TERM_MS: f64 = 3000.0;

/// The centre frequency of the shelving pre-filter of the loudness weighting.
const SHELF_FREQUENCY_HZ: f64 = 1681.9744509555319;

/// The gain of the shelving pre-filter of the loudness weighting, in decibels.
const SHELF_GAIN_DB: f64 = 3.999843853973364;

/// The resonance of the shelving pre-filter of the loudness weighting.
const SHELF_RESONANCE: f64 = 0.7071752369554193;

/// The centre frequency of the high-pass filter of the loudness weighting.
const RLB_FREQUENCY_HZ: f64 = 38.13547087613982;

/// The resonance of the high-pass filter of the loudness weighting.
const RLB_RESONANCE: f64 = 0.5003270373253953;

/// The half width of the true-peak kernel, in samples.
const TRUE_PEAK_HALF: usize = 12;

/// The number of taps in the true-peak kernel.
const TRUE_PEAK_TAPS: usize = 2 * TRUE_PEAK_HALF + 1;

/// The number of sub-sample positions the true-peak kernel evaluates at every
/// sample.
const TRUE_PEAK_PHASES: usize = 4;

/// The strength of the window that shapes the true-peak kernel.
const TRUE_PEAK_WINDOW: f64 = 10.0;

/// The radius the true-peak window reaches over, in taps.
const TRUE_PEAK_RADIUS: f64 = 15.4;

/// The number of hops one loudness gating block holds.
const BLOCK_HOPS: usize = (BLOCK_MS / HOP_MS) as usize;

/// A block of interleaved audio samples.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Block {
    channels: usize,
    samples: Vec<f32>,
}

impl Block {
    /// A block of interleaved samples. The sample count must be a whole
    /// number of frames.
    pub fn new(channels: usize, samples: Vec<f32>) -> Result<Self, MixerError> {
        if channels == 0 {
            return Err(MixerError::InvalidSetting {
                field: "block channels",
                reason: "a block carries at least one channel",
            });
        }
        if samples.len() % channels != 0 {
            return Err(MixerError::InvalidSetting {
                field: "block samples",
                reason: "the sample count is not a whole number of frames",
            });
        }
        Ok(Block { channels, samples })
    }

    /// A silent block of the given shape.
    pub fn silent(channels: usize, frames: usize) -> Self {
        Block {
            channels,
            samples: vec![0.0; channels.saturating_mul(frames)],
        }
    }

    /// The channel count of the block.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The frame count of the block.
    pub fn frames(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels
        }
    }

    /// The interleaved samples of the block.
    pub fn samples(&self) -> &[f32] {
        &self.samples
    }

    /// The largest magnitude the block holds.
    pub fn peak(&self) -> f64 {
        self.samples
            .iter()
            .fold(0.0f64, |worst, s| worst.max(f64::from(*s).abs()))
    }
}

/// The shape of one equalizer band.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EqKind {
    /// A shelf that lifts or lowers everything below the band frequency.
    LowShelf,
    /// A peak centred on the band frequency.
    Peaking,
    /// A shelf that lifts or lowers everything above the band frequency.
    HighShelf,
    /// A second-order high-pass band with configurable Q.
    HighPass,
    /// A second-order low-pass band with configurable Q.
    LowPass,
    /// A constant-peak-gain band-pass filter.
    BandPass,
    /// A surgical notch filter that removes a narrow band around the centre.
    Notch,
    /// A spectral tilt shelf pivoted at the band frequency (positive gain
    /// lifts highs and lowers lows symmetrically around unity at the pivot).
    TiltShelf,
}

impl EqKind {
    /// Canonical lowercase key used in JSON and CLI requests.
    pub fn key(self) -> &'static str {
        match self {
            EqKind::LowShelf => "low_shelf",
            EqKind::Peaking => "peaking",
            EqKind::HighShelf => "high_shelf",
            EqKind::HighPass => "high_pass",
            EqKind::LowPass => "low_pass",
            EqKind::BandPass => "band_pass",
            EqKind::Notch => "notch",
            EqKind::TiltShelf => "tilt_shelf",
        }
    }

    /// Parse a canonical band kind name.
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "low_shelf" => Some(EqKind::LowShelf),
            "peaking" => Some(EqKind::Peaking),
            "high_shelf" => Some(EqKind::HighShelf),
            "high_pass" => Some(EqKind::HighPass),
            "low_pass" => Some(EqKind::LowPass),
            "band_pass" => Some(EqKind::BandPass),
            "notch" => Some(EqKind::Notch),
            "tilt_shelf" => Some(EqKind::TiltShelf),
            _ => None,
        }
    }
}

/// The phase processing mode of the parametric equalizer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EqPhaseMode {
    /// Minimum-phase cascaded IIR biquads with zero lookahead latency.
    #[default]
    ZeroLatency,
    /// 2x oversampled minimum-phase IIR with polyphase half-band filtering to
    /// preserve analog high-frequency magnitude and phase accuracy near Nyquist.
    NaturalPhase,
    /// Zero-phase-distortion symmetric FIR convolution synthesized from the
    /// exact combined equalizer magnitude response, compensated automatically
    /// via Plugin Delay Compensation (PDC).
    LinearPhase,
}

impl EqPhaseMode {
    /// Canonical lowercase key name.
    pub fn key(self) -> &'static str {
        match self {
            EqPhaseMode::ZeroLatency => "zero_latency",
            EqPhaseMode::NaturalPhase => "natural_phase",
            EqPhaseMode::LinearPhase => "linear_phase",
        }
    }

    /// Parse an EQ phase mode name.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "zero_latency" | "zero" | "minimum_phase" | "min_phase" => Some(EqPhaseMode::ZeroLatency),
            "natural_phase" | "natural" => Some(EqPhaseMode::NaturalPhase),
            "linear_phase" | "linear" => Some(EqPhaseMode::LinearPhase),
            _ => None,
        }
    }
}

/// The roll-off slope of a high-pass or low-pass filter, supporting first-order
/// 6 dB/oct through 96 dB/oct, Brickwall, and arbitrary fractional slopes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EqSlope {
    /// First-order filter: 6 dB per octave.
    Db6,
    /// Second-order Butterworth: 12 dB per octave (1 biquad section).
    #[default]
    Db12,
    /// Third-order Butterworth: 18 dB per octave (1st-order + 1 biquad section).
    Db18,
    /// Fourth-order Butterworth: 24 dB per octave (2 cascaded sections).
    Db24,
    /// Fifth-order Butterworth: 30 dB per octave.
    Db30,
    /// Sixth-order Butterworth: 36 dB per octave (3 cascaded sections).
    Db36,
    /// Eighth-order Butterworth: 48 dB per octave (4 cascaded sections).
    Db48,
    /// Twelfth-order Butterworth: 72 dB per octave (6 cascaded sections).
    Db72,
    /// Sixteenth-order Butterworth: 96 dB per octave (8 cascaded sections).
    Db96,
    /// Ultra-steep brickwall cut (24th-order / 144 dB/oct cascade or sharp FIR wall).
    Brickwall,
    /// Fractional slope in tenths of a dB per octave (e.g., `155` = `15.5 dB/oct`).
    Fractional(u16),
}

impl EqSlope {
    /// Slope steepness in decibels per octave (rounded to nearest u8 for compact reports).
    pub fn db_per_octave(self) -> u8 {
        match self {
            EqSlope::Db6 => 6,
            EqSlope::Db12 => 12,
            EqSlope::Db18 => 18,
            EqSlope::Db24 => 24,
            EqSlope::Db30 => 30,
            EqSlope::Db36 => 36,
            EqSlope::Db48 => 48,
            EqSlope::Db72 => 72,
            EqSlope::Db96 => 96,
            EqSlope::Brickwall => 144,
            EqSlope::Fractional(tenths) => ((u32::from(tenths) + 5) / 10).min(255) as u8,
        }
    }

    /// Exact slope steepness in decibels per octave as `f64`.
    pub fn db_per_octave_f64(self) -> f64 {
        match self {
            EqSlope::Fractional(tenths) => f64::from(tenths) * 0.1,
            other => f64::from(other.db_per_octave()),
        }
    }

    /// Parse a slope specified in integer decibels per octave.
    pub fn from_db_per_octave(db: u64) -> Option<Self> {
        match db {
            6 => Some(EqSlope::Db6),
            12 => Some(EqSlope::Db12),
            18 => Some(EqSlope::Db18),
            24 => Some(EqSlope::Db24),
            30 => Some(EqSlope::Db30),
            36 => Some(EqSlope::Db36),
            48 => Some(EqSlope::Db48),
            72 => Some(EqSlope::Db72),
            96 => Some(EqSlope::Db96),
            144 => Some(EqSlope::Brickwall),
            v if (3..=144).contains(&v) => Some(EqSlope::Fractional((v * 10) as u16)),
            _ => None,
        }
    }

    /// Parse a floating-point or fractional slope (`3.0..=144.0` dB/oct).
    pub fn from_db_per_octave_f64(db: f64) -> Option<Self> {
        if !db.is_finite() || !(3.0..=144.0).contains(&db) {
            return None;
        }
        let tenths = (db * 10.0).round() as u16;
        match tenths {
            60 => Some(EqSlope::Db6),
            120 => Some(EqSlope::Db12),
            180 => Some(EqSlope::Db18),
            240 => Some(EqSlope::Db24),
            300 => Some(EqSlope::Db30),
            360 => Some(EqSlope::Db36),
            480 => Some(EqSlope::Db48),
            720 => Some(EqSlope::Db72),
            960 => Some(EqSlope::Db96),
            1440 => Some(EqSlope::Brickwall),
            other => Some(EqSlope::Fractional(other)),
        }
    }

    /// Parse a string slope token (`"6"`, `"12"`, `"18"`, `"24"`, `"30"`, `"36"`,
    /// `"48"`, `"72"`, `"96"`, `"brickwall"`, or a fractional decimal like `"15.5"`).
    pub fn parse_str(text: &str) -> Option<Self> {
        let trimmed = text.trim().to_ascii_lowercase();
        if trimmed == "brickwall" {
            return Some(EqSlope::Brickwall);
        }
        let cleaned = trimmed
            .trim_end_matches("db/oct")
            .trim_end_matches("db")
            .trim();
        if let Ok(int_db) = cleaned.parse::<u64>() {
            return Self::from_db_per_octave(int_db);
        }
        cleaned
            .parse::<f64>()
            .ok()
            .and_then(Self::from_db_per_octave_f64)
    }

    /// Butterworth order `N` (number of poles; `1` = 6 dB/oct, `2` = 12 dB/oct, etc.)
    /// for integer or rounded filter cascade design.
    fn butterworth_order(self) -> usize {
        match self {
            EqSlope::Db6 => 1,
            EqSlope::Db12 => 2,
            EqSlope::Db18 => 3,
            EqSlope::Db24 => 4,
            EqSlope::Db30 => 5,
            EqSlope::Db36 => 6,
            EqSlope::Db48 => 8,
            EqSlope::Db72 => 12,
            EqSlope::Db96 => 16,
            EqSlope::Brickwall => 24,
            EqSlope::Fractional(tenths) => {
                ((f64::from(tenths) * 0.1) / 6.0).round().clamp(1.0, 24.0) as usize
            }
        }
    }

    /// Whether this slope needs a first-order real pole section in addition to
    /// second-order Butterworth biquad sections.
    fn has_first_order_stage(self) -> bool {
        self.butterworth_order() % 2 == 1
    }

    /// Exact Butterworth pole Q values for each cascaded second-order stage.
    fn butterworth_qs(self) -> Vec<f64> {
        let order = self.butterworth_order();
        let pairs = order / 2;
        let mut qs = Vec::with_capacity(pairs);
        for k in 0..pairs {
            let angle = std::f64::consts::PI * (2.0 * k as f64 + 1.0) / (2.0 * order as f64);
            let q = 1.0 / (2.0 * angle.cos()).max(1e-9);
            qs.push(q);
        }
        qs
    }
}

/// Target channel routing for a parametric, dynamic, or spectral EQ band.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EqChannelTarget {
    /// Process all channels identically (standard linked stereo / multichannel).
    #[default]
    Stereo,
    /// Process only the Mid (`(L+R)/sqrt(2)`) component of a stereo signal.
    Mid,
    /// Process only the Side (`(L-R)/sqrt(2)`) component of a stereo signal.
    Side,
    /// Process only the Left channel (`ch 0`).
    Left,
    /// Process only the Right channel (`ch 1`).
    Right,
    /// Process only the Center channel (`ch 2` in LCR / 5.1 / 7.1 / immersive beds).
    Center,
    /// Process only the LFE channel (`ch 3` in 5.1 / 7.1 / immersive beds).
    Lfe,
    /// Process only surround ear-level channels (`ch 4..8` in 5.1 / 7.1 / immersive beds).
    Surround,
    /// Process only overhead height channels (`ch >= 8` in 7.1.2 / 7.1.4 / 9.1.6 beds).
    Height,
    /// Process a single explicit zero-based channel index.
    Channel(usize),
}

impl EqChannelTarget {
    /// Canonical lowercase key name.
    pub fn key(self) -> String {
        match self {
            EqChannelTarget::Stereo => "stereo".to_owned(),
            EqChannelTarget::Mid => "mid".to_owned(),
            EqChannelTarget::Side => "side".to_owned(),
            EqChannelTarget::Left => "left".to_owned(),
            EqChannelTarget::Right => "right".to_owned(),
            EqChannelTarget::Center => "center".to_owned(),
            EqChannelTarget::Lfe => "lfe".to_owned(),
            EqChannelTarget::Surround => "surround".to_owned(),
            EqChannelTarget::Height => "height".to_owned(),
            EqChannelTarget::Channel(idx) => format!("ch{idx}"),
        }
    }

    /// Parse a channel target name.
    pub fn parse(name: &str) -> Option<Self> {
        let low = name.trim().to_ascii_lowercase();
        match low.as_str() {
            "stereo" | "linked" | "all" => Some(EqChannelTarget::Stereo),
            "mid" | "m" => Some(EqChannelTarget::Mid),
            "side" | "s" => Some(EqChannelTarget::Side),
            "left" | "l" => Some(EqChannelTarget::Left),
            "right" | "r" => Some(EqChannelTarget::Right),
            "center" | "centre" | "c" => Some(EqChannelTarget::Center),
            "lfe" | "sub" => Some(EqChannelTarget::Lfe),
            "surround" | "surrounds" => Some(EqChannelTarget::Surround),
            "height" | "heights" | "overhead" | "top" => Some(EqChannelTarget::Height),
            other => {
                let digits = other
                    .strip_prefix("channel:")
                    .or_else(|| other.strip_prefix("ch:"))
                    .or_else(|| other.strip_prefix("ch"))?;
                digits.parse::<usize>().ok().map(EqChannelTarget::Channel)
            }
        }
    }

    /// Return the multichannel indices targeted by non-stereo/non-M/S targets.
    fn matching_channels(self, total_channels: usize) -> Vec<usize> {
        match self {
            EqChannelTarget::Stereo => (0..total_channels).collect(),
            EqChannelTarget::Left => (0..total_channels.min(1)).collect(),
            EqChannelTarget::Right => if total_channels >= 2 { vec![1] } else { Vec::new() },
            EqChannelTarget::Center => if total_channels >= 3 { vec![2] } else { Vec::new() },
            EqChannelTarget::Lfe => if total_channels >= 4 { vec![3] } else { Vec::new() },
            EqChannelTarget::Surround => (4..total_channels.min(8)).collect(),
            EqChannelTarget::Height => (8..total_channels).collect(),
            EqChannelTarget::Channel(idx) => if idx < total_channels { vec![idx] } else { Vec::new() },
            EqChannelTarget::Mid | EqChannelTarget::Side => (0..total_channels.min(2)).collect(),
        }
    }
}

/// One band of the parametric equalizer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EqBand {
    /// The shape of the band.
    pub kind: EqKind,
    /// The centre frequency of the band, in hertz.
    pub frequency_hz: f64,
    /// The gain of the band, in decibels.
    pub gain_db: f64,
    /// The resonance of the band.
    pub q: f64,
    /// Which stereo / Mid-Side component this band targets.
    pub channel: EqChannelTarget,
}

impl EqBand {
    /// A shelf that lifts or lowers everything below the band frequency.
    pub fn low_shelf(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::LowShelf,
            frequency_hz,
            gain_db,
            q,
            channel: EqChannelTarget::Stereo,
        }
    }

    /// A peak centred on the band frequency.
    pub fn peaking(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::Peaking,
            frequency_hz,
            gain_db,
            q,
            channel: EqChannelTarget::Stereo,
        }
    }

    /// A shelf that lifts or lowers everything above the band frequency.
    pub fn high_shelf(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::HighShelf,
            frequency_hz,
            gain_db,
            q,
            channel: EqChannelTarget::Stereo,
        }
    }

    /// A high-pass band with configurable resonance.
    pub fn high_pass(frequency_hz: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::HighPass,
            frequency_hz,
            gain_db: 0.0,
            q,
            channel: EqChannelTarget::Stereo,
        }
    }

    /// A low-pass band with configurable resonance.
    pub fn low_pass(frequency_hz: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::LowPass,
            frequency_hz,
            gain_db: 0.0,
            q,
            channel: EqChannelTarget::Stereo,
        }
    }

    /// A constant-peak-gain band-pass filter.
    pub fn band_pass(frequency_hz: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::BandPass,
            frequency_hz,
            gain_db: 0.0,
            q,
            channel: EqChannelTarget::Stereo,
        }
    }

    /// A surgical notch filter centred on `frequency_hz`.
    pub fn notch(frequency_hz: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::Notch,
            frequency_hz,
            gain_db: 0.0,
            q,
            channel: EqChannelTarget::Stereo,
        }
    }

    /// A spectral tilt shelf pivoted at `frequency_hz`.
    pub fn tilt_shelf(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::TiltShelf,
            frequency_hz,
            gain_db,
            q,
            channel: EqChannelTarget::Stereo,
        }
    }

    /// Assign a Stereo / Mid / Side / Left / Right channel target to this band.
    pub fn with_channel(mut self, channel: EqChannelTarget) -> Self {
        self.channel = channel;
        self
    }
}

/// The parametric equalizer of a track or bus.
#[derive(Clone, Debug, PartialEq)]
pub struct EqSettings {
    /// Bands applied in order. The rack accepts any number of bands.
    pub bands: Vec<EqBand>,
    /// The high-pass filter corner, in hertz, when active.
    pub high_pass_hz: Option<f64>,
    /// The high-pass slope (6..96 dB/oct, Brickwall, or fractional).
    pub high_pass_slope: EqSlope,
    /// The low-pass filter corner, in hertz, when active.
    pub low_pass_hz: Option<f64>,
    /// The low-pass slope (6..96 dB/oct, Brickwall, or fractional).
    pub low_pass_slope: EqSlope,
    /// Phase processing mode (`ZeroLatency`, `NaturalPhase`, or `LinearPhase`).
    pub phase_mode: EqPhaseMode,
    /// Odd FIR tap count used when `phase_mode == EqPhaseMode::LinearPhase`
    /// (`65..=4097`, defaults to `513`).
    pub linear_phase_taps: usize,
}

impl Default for EqSettings {
    fn default() -> Self {
        EqSettings {
            bands: vec![
                EqBand::low_shelf(120.0, 0.0, 0.7071752369554193),
                EqBand::peaking(1000.0, 0.0, 1.0),
                EqBand::high_shelf(8000.0, 0.0, 0.7071752369554193),
            ],
            high_pass_hz: None,
            high_pass_slope: EqSlope::Db12,
            low_pass_hz: None,
            low_pass_slope: EqSlope::Db12,
            phase_mode: EqPhaseMode::ZeroLatency,
            linear_phase_taps: 513,
        }
    }
}

impl EqSettings {
    /// Exact steady-state magnitude response of this equalizer at
    /// `frequency_hz` and `sample_rate`, in decibels.
    pub fn magnitude_db(&self, frequency_hz: f64, sample_rate: u32) -> f64 {
        let mag = self.magnitude_linear(frequency_hz, sample_rate);
        20.0 * mag.max(1e-15).log10()
    }

    /// Exact steady-state linear magnitude response `|H(f)|` of this equalizer,
    /// supporting arbitrary fractional slopes and brickwall transitions.
    pub fn magnitude_linear(&self, frequency_hz: f64, sample_rate: u32) -> f64 {
        let rate = sample_rate.max(1) as f64;
        let eval_rate = match self.phase_mode {
            EqPhaseMode::NaturalPhase => rate * 2.0,
            _ => rate,
        };
        let clamped_f = frequency_hz.clamp(0.0, rate * 0.5);
        let omega = 2.0 * std::f64::consts::PI * clamped_f / eval_rate;
        let mut mag_sq = 1.0f64;
        if let Some(hp) = self.high_pass_hz.filter(|f| f.is_finite() && *f > 0.0) {
            mag_sq *= slope_high_pass_mag_sq(hp, self.high_pass_slope, clamped_f, omega, eval_rate);
        }
        for band in &self.bands {
            mag_sq *= band_coefficients(*band, eval_rate).magnitude_squared(omega);
        }
        if let Some(lp) = self.low_pass_hz.filter(|f| f.is_finite() && *f > 0.0) {
            mag_sq *= slope_low_pass_mag_sq(lp, self.low_pass_slope, clamped_f, omega, eval_rate);
        }
        mag_sq.max(1e-30).sqrt()
    }
}

/// One STFT per-bin spectral dynamic EQ band.
///
/// Tracks per-bin energy inside the band's frequency region and attenuates or
/// expands only the individual resonant/exceeding spectral bins while leaving
/// adjacent frequencies untouched.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpectralDynamicEqBand {
    /// Center frequency of the spectral region, in hertz.
    pub frequency_hz: f64,
    /// Bandwidth Q controlling the Gaussian frequency selectivity around `frequency_hz`.
    pub q: f64,
    /// Per-bin threshold in dBFS above which spectral dynamics engage.
    pub threshold_db: f64,
    /// Dynamic slope ratio (`>= 1.0`).
    pub ratio: f64,
    /// Maximum per-bin gain excursion in dB (negative = attenuation, positive = expansion).
    pub range_db: f64,
    /// Per-bin attack smoothing time constant, in milliseconds.
    pub attack_ms: f64,
    /// Per-bin release smoothing time constant, in milliseconds.
    pub release_ms: f64,
    /// Optional spectral tilt weighting (dB/octave around 1 kHz; default `3.0` dB/oct pink tilt).
    pub tilt_db_per_oct: f64,
    /// Target channel / Mid-Side / immersive speaker subset.
    pub channel: EqChannelTarget,
}

impl Default for SpectralDynamicEqBand {
    fn default() -> Self {
        SpectralDynamicEqBand {
            frequency_hz: 3500.0,
            q: 1.4,
            threshold_db: -32.0,
            ratio: 3.5,
            range_db: -9.0,
            attack_ms: 8.0,
            release_ms: 90.0,
            tilt_db_per_oct: 3.0,
            channel: EqChannelTarget::Stereo,
        }
    }
}

/// The noise gate of a track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GateSettings {
    /// The level at which the gate opens, in decibels below full scale.
    pub threshold_db: f64,
    /// How far below the opening level the gate closes again, in decibels.
    pub hysteresis_db: f64,
    /// How long the gate holds the open state after the level falls below the
    /// closing level, in milliseconds.
    pub hold_ms: f64,
    /// How fast the gate opens, in milliseconds.
    pub attack_ms: f64,
    /// How fast the gate closes, in milliseconds.
    pub release_ms: f64,
    /// Maximum attenuation when closed, in decibels (`-inf` for full silence,
    /// or a finite floor such as `-24.0` for natural ambience preservation).
    pub range_db: f64,
    /// Lookahead delay in milliseconds so the gate opens ahead of transients.
    pub lookahead_ms: f64,
}

impl Default for GateSettings {
    fn default() -> Self {
        GateSettings {
            threshold_db: -40.0,
            hysteresis_db: 6.0,
            hold_ms: 50.0,
            attack_ms: 1.0,
            release_ms: 120.0,
            range_db: f64::NEG_INFINITY,
            lookahead_ms: 0.0,
        }
    }
}

/// The downward compressor of a track or bus.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CompressorSettings {
    /// The level at which the compressor starts to work, in decibels below
    /// full scale.
    pub threshold_db: f64,
    /// The ratio of the gain reduction, so four means four times as much
    /// signal above the threshold is needed for the same output.
    pub ratio: f64,
    /// The width of the soft knee around the threshold, in decibels.
    pub knee_db: f64,
    /// How fast the compressor closes, in milliseconds.
    pub attack_ms: f64,
    /// How fast the compressor opens again, in milliseconds.
    pub release_ms: f64,
    /// The gain the compressor adds back after the reduction, in decibels.
    pub makeup_db: f64,
    /// The duck that a sidechain key drives, when one is set.
    pub sidechain: Option<SidechainSettings>,
    /// True RMS detector window in milliseconds (`0.0` uses peak detection).
    pub rms_ms: f64,
    /// Parallel wet/dry blend (`1.0` = 100% compressed, `0.0` = 100% dry).
    pub mix: f64,
    /// Automatic makeup gain estimate derived from threshold and ratio.
    pub auto_makeup: bool,
    /// Internal detector high-pass filter corner in hertz (keeps sub-bass from
    /// pumping the detector without filtering the audio path).
    pub sidechain_hpf_hz: Option<f64>,
}

impl Default for CompressorSettings {
    fn default() -> Self {
        CompressorSettings {
            threshold_db: -20.0,
            ratio: 4.0,
            knee_db: 0.0,
            attack_ms: 5.0,
            release_ms: 120.0,
            makeup_db: 0.0,
            sidechain: None,
            rms_ms: 0.0,
            mix: 1.0,
            auto_makeup: false,
            sidechain_hpf_hz: None,
        }
    }
}

/// The sidechain key that ducks a track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SidechainSettings {
    /// The track whose source drives the duck. The key is taken from that
    /// track's own source, before that track's chain touches it, so a key is
    /// available whether or not the key track is routed anywhere.
    pub source_track: usize,
    /// The key level at which the duck starts, in decibels below full scale.
    pub threshold_db: f64,
    /// The ratio the duck follows.
    pub ratio: f64,
    /// The deepest duck the key can drive, in decibels.
    pub depth_db: f64,
    /// How fast the duck closes, in milliseconds.
    pub attack_ms: f64,
    /// How fast the duck opens again, in milliseconds.
    pub release_ms: f64,
    /// Optional high-pass filter on the key detector so rumble does not
    /// trigger ducking.
    pub key_hpf_hz: Option<f64>,
}

impl Default for SidechainSettings {
    fn default() -> Self {
        SidechainSettings {
            source_track: 0,
            threshold_db: -20.0,
            ratio: 4.0,
            depth_db: 12.0,
            attack_ms: 1.0,
            release_ms: 150.0,
            key_hpf_hz: None,
        }
    }
}

/// The de-esser of a track.
///
/// In split-band mode (the default), the de-esser splits the signal at a
/// crossover, listens to the sibilance band inside the upper half, and pulls
/// the upper half down when the sibilance band crosses the threshold. In
/// wideband mode, the reduction attenuates the full spectrum transparently.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DeEsserSettings {
    /// The centre frequency of the sibilance band, in hertz.
    pub frequency_hz: f64,
    /// The width of the sibilance band.
    pub q: f64,
    /// The level of the sibilance band at which the de-esser begins to work,
    /// in decibels below full scale.
    pub threshold_db: f64,
    /// The ratio of the gain reduction.
    pub ratio: f64,
    /// How fast the de-esser closes, in milliseconds.
    pub attack_ms: f64,
    /// How fast the de-esser opens again, in milliseconds.
    pub release_ms: f64,
    /// The deepest reduction the de-esser applies, in decibels.
    pub max_reduction_db: f64,
    /// The frequency the signal is split at, in hertz.
    pub split_hz: f64,
    /// When set, the de-esser passes the sibilance band it listens to on
    /// instead of the processed signal.
    pub listen: bool,
    /// When set, attenuates the full signal band instead of split high band.
    pub wideband: bool,
}

impl Default for DeEsserSettings {
    fn default() -> Self {
        DeEsserSettings {
            frequency_hz: 6500.0,
            q: 2.0,
            threshold_db: -30.0,
            ratio: 4.0,
            attack_ms: 1.0,
            release_ms: 60.0,
            max_reduction_db: 12.0,
            split_hz: 3000.0,
            listen: false,
            wideband: false,
        }
    }
}

/// The limiter of a mix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LimiterSettings {
    /// The true-peak ceiling the limiter holds, in decibels below full
    /// scale.
    pub ceiling_db: f64,
    /// How far the limiter looks ahead, in milliseconds. The look ahead is
    /// the time the gain has to fall before the peak reaches the output.
    pub lookahead_ms: f64,
    /// How fast the limiter closes, in milliseconds.
    pub attack_ms: f64,
    /// How fast the limiter opens again, in milliseconds.
    pub release_ms: f64,
}

impl Default for LimiterSettings {
    fn default() -> Self {
        LimiterSettings {
            ceiling_db: -1.0,
            lookahead_ms: 5.0,
            attack_ms: 0.5,
            release_ms: 80.0,
        }
    }
}

/// One dynamic EQ band using a band-pass detector and trapezoidal SVF bell.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DynamicEqBand {
    /// Band centre frequency, in hertz.
    pub frequency_hz: f64,
    /// Filter resonance / bandwidth Q.
    pub q: f64,
    /// Detector threshold above which dynamic gain moves, in dBFS.
    pub threshold_db: f64,
    /// Dynamic slope ratio (`>= 1.0`).
    pub ratio: f64,
    /// Maximum dynamic excursion in decibels (negative cuts, positive boosts).
    pub range_db: f64,
    /// Attack time constant, in milliseconds.
    pub attack_ms: f64,
    /// Release time constant, in milliseconds.
    pub release_ms: f64,
    /// Channel / Mid-Side component targeted by this dynamic band.
    pub channel: EqChannelTarget,
}

impl Default for DynamicEqBand {
    fn default() -> Self {
        DynamicEqBand {
            frequency_hz: 3000.0,
            q: 1.5,
            threshold_db: -24.0,
            ratio: 3.0,
            range_db: -6.0,
            attack_ms: 5.0,
            release_ms: 80.0,
            channel: EqChannelTarget::Stereo,
        }
    }
}

/// 3-band Linkwitz-Riley LR4 (24 dB/oct) phase-coherent multiband compressor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MultibandSettings {
    /// Crossover between Low and Mid bands, in hertz.
    pub low_crossover_hz: f64,
    /// Crossover between Mid and High bands, in hertz.
    pub high_crossover_hz: f64,
    /// Low-band compressor settings.
    pub low: CompressorSettings,
    /// Mid-band compressor settings.
    pub mid: CompressorSettings,
    /// High-band compressor settings.
    pub high: CompressorSettings,
}

impl Default for MultibandSettings {
    fn default() -> Self {
        MultibandSettings {
            low_crossover_hz: 250.0,
            high_crossover_hz: 3500.0,
            low: CompressorSettings {
                threshold_db: -18.0,
                ratio: 2.5,
                attack_ms: 15.0,
                release_ms: 150.0,
                ..CompressorSettings::default()
            },
            mid: CompressorSettings {
                threshold_db: -18.0,
                ratio: 2.5,
                attack_ms: 8.0,
                release_ms: 100.0,
                ..CompressorSettings::default()
            },
            high: CompressorSettings {
                threshold_db: -20.0,
                ratio: 3.0,
                attack_ms: 3.0,
                release_ms: 60.0,
                ..CompressorSettings::default()
            },
        }
    }
}

/// Dual-envelope transient shaper controlling attack punch and sustain tail.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransientShaperSettings {
    /// Attack transient boost or cut, in decibels (`-24.0..=24.0`).
    pub attack_db: f64,
    /// Sustain tail boost or cut, in decibels (`-24.0..=24.0`).
    pub sustain_db: f64,
    /// Fast transient window time constant, in milliseconds.
    pub attack_ms: f64,
    /// Sustain follower release time constant, in milliseconds.
    pub release_ms: f64,
}

impl Default for TransientShaperSettings {
    fn default() -> Self {
        TransientShaperSettings {
            attack_db: 0.0,
            sustain_db: 0.0,
            attack_ms: 5.0,
            release_ms: 120.0,
        }
    }
}

/// Type of Aux FX return processor on an auxiliary bus.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AuxFxKind {
    /// Algorithmic stereo damped comb + all-pass room/hall reverb.
    #[default]
    Reverb,
    /// Stereo damped feedback delay line.
    Delay,
}

impl AuxFxKind {
    /// Parse an Aux FX kind name.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "reverb" | "room" | "hall" => Some(AuxFxKind::Reverb),
            "delay" | "echo" => Some(AuxFxKind::Delay),
            _ => None,
        }
    }
}

/// Settings for an Aux FX send/return bus processor.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AuxFxSettings {
    /// Processor type (`Reverb` or `Delay`).
    pub kind: AuxFxKind,
    /// Reverb RT60 decay time, in seconds.
    pub decay_seconds: f64,
    /// High-frequency damping factor in `[0.0, 0.95]`.
    pub damping: f64,
    /// Reverb pre-delay before reflections start, in milliseconds.
    pub pre_delay_ms: f64,
    /// Left / mono delay time, in milliseconds.
    pub delay_ms: f64,
    /// Right channel delay time, in milliseconds.
    pub right_delay_ms: f64,
    /// Delay feedback factor in `[0.0, 0.95]`.
    pub feedback: f64,
    /// Wet mix proportion in `[0.0, 1.0]` (`1.0` for pure Aux return buses).
    pub wet: f64,
}

impl Default for AuxFxSettings {
    fn default() -> Self {
        AuxFxSettings {
            kind: AuxFxKind::Reverb,
            decay_seconds: 1.5,
            damping: 0.35,
            pre_delay_ms: 15.0,
            delay_ms: 250.0,
            right_delay_ms: 375.0,
            feedback: 0.35,
            wet: 1.0,
        }
    }
}

/// VCA control group scaling member track faders and post-fader sends.
#[derive(Clone, Debug, PartialEq)]
pub struct VcaGroupSettings {
    /// Display name of the VCA group.
    pub name: String,
    /// Fader offset applied to member tracks and their post-fader sends, in dB.
    pub gain_db: f64,
    /// When set, mutes all member tracks' post-fader signal.
    pub mute: bool,
}

impl Default for VcaGroupSettings {
    fn default() -> Self {
        VcaGroupSettings {
            name: "VCA".to_string(),
            gain_db: 0.0,
            mute: false,
        }
    }
}

/// Interpolation curve between consecutive timeline automation keyframes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AutomationCurve {
    /// Linear ramp between adjacent keyframes.
    #[default]
    Linear,
    /// Step-hold previous keyframe until the next keyframe timestamp.
    Hold,
    /// Smooth cubic Hermite S-curve between keyframes.
    SmoothStep,
}

impl AutomationCurve {
    /// Parse an automation curve name.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "linear" => Some(AutomationCurve::Linear),
            "hold" | "step" => Some(AutomationCurve::Hold),
            "smooth" | "smooth_step" | "smoothstep" | "ease" => Some(AutomationCurve::SmoothStep),
            _ => None,
        }
    }
}

/// Parameter driven by a timeline automation lane.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AutomationTarget {
    /// Track or bus fader gain, in decibels.
    GainDb,
    /// Track stereo pan in `[-1.0, 1.0]`.
    Pan,
    /// Track or bus stereo width in `[0.0, 2.0]`.
    StereoWidth,
    /// Send level to a specific bus index, in decibels.
    SendLevelDb {
        /// Destination bus index of the automated send.
        bus: usize,
    },
    /// 3D spatial object azimuth in degrees (`-180.0..=180.0`, 0 = front).
    SpatialAzimuthDeg,
    /// 3D spatial object elevation in degrees (`-90.0..=90.0`, +90 = zenith).
    SpatialElevationDeg,
    /// 3D spatial object distance factor (`0.1..=10.0`).
    SpatialDistance,
}

/// Speaker bed, Ambisonics soundfield, or binaural spatial layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpeakerLayout {
    /// 1.0 Mono (`C`).
    Mono,
    /// 2.0 Stereo (`L, R`).
    Stereo,
    /// 3.0 Front LCR (`L, R, C`).
    Lcr,
    /// 4.0 Quadraphonic (`L, R, Ls, Rs`).
    Quad,
    /// 5.1 Surround (`L, R, C, LFE, Ls, Rs`).
    Surround51,
    /// 7.1 Surround (`L, R, C, LFE, Ls, Rs, Lrs, Rrs`).
    Surround71,
    /// 7.1.2 Immersive bed (`7.1 + Ltf, Rtf`).
    Immersive712,
    /// 7.1.4 Immersive bed (`7.1 + Ltf, Rtf, Ltr, Rtr`).
    Immersive714,
    /// 9.1.6 Immersive bed (`7.1 + Lw, Rw + Ltf, Rtf, Ltm, Rtm, Ltr, Rtr`).
    Immersive916,
    /// First-Order Ambisonics (ACN/SN3D, 4 channels: `W, Y, Z, X`).
    AmbisonicsFoa,
    /// Third-Order Ambisonics (ACN/SN3D, 16 channels).
    AmbisonicsHoa3,
    /// 2-channel Binaural HRTF headphone mix (`L_ear, R_ear`).
    Binaural,
}

impl SpeakerLayout {
    /// Exact channel count carried by this spatial layout.
    pub const fn channels(self) -> usize {
        match self {
            SpeakerLayout::Mono => 1,
            SpeakerLayout::Stereo | SpeakerLayout::Binaural => 2,
            SpeakerLayout::Lcr => 3,
            SpeakerLayout::Quad | SpeakerLayout::AmbisonicsFoa => 4,
            SpeakerLayout::Surround51 => 6,
            SpeakerLayout::Surround71 => 8,
            SpeakerLayout::Immersive712 => 10,
            SpeakerLayout::Immersive714 => 12,
            SpeakerLayout::Immersive916 | SpeakerLayout::AmbisonicsHoa3 => 16,
        }
    }

    /// Canonical lowercase key name used in JSON and reports.
    pub const fn key(self) -> &'static str {
        match self {
            SpeakerLayout::Mono => "mono",
            SpeakerLayout::Stereo => "stereo",
            SpeakerLayout::Lcr => "lcr",
            SpeakerLayout::Quad => "quad",
            SpeakerLayout::Surround51 => "5.1",
            SpeakerLayout::Surround71 => "7.1",
            SpeakerLayout::Immersive712 => "7.1.2",
            SpeakerLayout::Immersive714 => "7.1.4",
            SpeakerLayout::Immersive916 => "9.1.6",
            SpeakerLayout::AmbisonicsFoa => "foa",
            SpeakerLayout::AmbisonicsHoa3 => "hoa3",
            SpeakerLayout::Binaural => "binaural",
        }
    }

    /// Parse a canonical or alias speaker layout name.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "mono" | "1.0" => Some(SpeakerLayout::Mono),
            "stereo" | "2.0" => Some(SpeakerLayout::Stereo),
            "lcr" | "3.0" => Some(SpeakerLayout::Lcr),
            "quad" | "4.0" => Some(SpeakerLayout::Quad),
            "5.1" | "surround_51" | "surround51" => Some(SpeakerLayout::Surround51),
            "7.1" | "surround_71" | "surround71" => Some(SpeakerLayout::Surround71),
            "7.1.2" | "bed_712" | "immersive_712" => Some(SpeakerLayout::Immersive712),
            "7.1.4" | "bed_714" | "immersive_714" => Some(SpeakerLayout::Immersive714),
            "9.1.6" | "bed_916" | "immersive_916" => Some(SpeakerLayout::Immersive916),
            "foa" | "ambisonics_foa" | "ambisonics_1" | "bformat" => {
                Some(SpeakerLayout::AmbisonicsFoa)
            }
            "hoa3" | "ambisonics_hoa3" | "ambisonics_3" | "hoa" => {
                Some(SpeakerLayout::AmbisonicsHoa3)
            }
            "binaural" | "hrtf" | "headphones" => Some(SpeakerLayout::Binaural),
            _ => None,
        }
    }

    /// Infer a default speaker layout from a raw channel count when no explicit
    /// layout was specified.
    pub const fn from_channels(channels: usize) -> Option<Self> {
        match channels {
            1 => Some(SpeakerLayout::Mono),
            2 => Some(SpeakerLayout::Stereo),
            3 => Some(SpeakerLayout::Lcr),
            4 => Some(SpeakerLayout::Quad),
            6 => Some(SpeakerLayout::Surround51),
            8 => Some(SpeakerLayout::Surround71),
            10 => Some(SpeakerLayout::Immersive712),
            12 => Some(SpeakerLayout::Immersive714),
            16 => Some(SpeakerLayout::Immersive916),
            _ => None,
        }
    }

    /// True for Ambisonics B-format (ACN/SN3D) layouts.
    pub const fn is_ambisonics(self) -> bool {
        matches!(self, SpeakerLayout::AmbisonicsFoa | SpeakerLayout::AmbisonicsHoa3)
    }

    /// Ambisonics order (`1` for FOA, `3` for HOA3).
    pub const fn ambisonics_order(self) -> usize {
        match self {
            SpeakerLayout::AmbisonicsFoa => 1,
            SpeakerLayout::AmbisonicsHoa3 => 3,
            _ => 0,
        }
    }

    /// ITU-R BS.2051 speaker angular coordinates `(azimuth_deg, elevation_deg, is_lfe)`
    /// for every channel in a speaker bed layout (`azimuth < 0` is left, `> 0` is right).
    pub fn speaker_positions(self) -> &'static [(f64, f64, bool)] {
        match self {
            SpeakerLayout::Mono => &[(0.0, 0.0, false)],
            SpeakerLayout::Stereo | SpeakerLayout::Binaural => {
                &[(-30.0, 0.0, false), (30.0, 0.0, false)]
            }
            SpeakerLayout::Lcr => &[(-30.0, 0.0, false), (30.0, 0.0, false), (0.0, 0.0, false)],
            SpeakerLayout::Quad => &[
                (-45.0, 0.0, false),
                (45.0, 0.0, false),
                (-135.0, 0.0, false),
                (135.0, 0.0, false),
            ],
            SpeakerLayout::Surround51 => &[
                (-30.0, 0.0, false),  // L
                (30.0, 0.0, false),   // R
                (0.0, 0.0, false),    // C
                (0.0, -15.0, true),   // LFE
                (-110.0, 0.0, false), // Ls
                (110.0, 0.0, false),  // Rs
            ],
            SpeakerLayout::Surround71 => &[
                (-30.0, 0.0, false),  // L
                (30.0, 0.0, false),   // R
                (0.0, 0.0, false),    // C
                (0.0, -15.0, true),   // LFE
                (-90.0, 0.0, false),  // Ls
                (90.0, 0.0, false),   // Rs
                (-150.0, 0.0, false), // Lrs
                (150.0, 0.0, false),  // Rrs
            ],
            SpeakerLayout::Immersive712 => &[
                (-30.0, 0.0, false),
                (30.0, 0.0, false),
                (0.0, 0.0, false),
                (0.0, -15.0, true),
                (-90.0, 0.0, false),
                (90.0, 0.0, false),
                (-150.0, 0.0, false),
                (150.0, 0.0, false),
                (-45.0, 45.0, false), // Ltf
                (45.0, 45.0, false),  // Rtf
            ],
            SpeakerLayout::Immersive714 => &[
                (-30.0, 0.0, false),
                (30.0, 0.0, false),
                (0.0, 0.0, false),
                (0.0, -15.0, true),
                (-90.0, 0.0, false),
                (90.0, 0.0, false),
                (-150.0, 0.0, false),
                (150.0, 0.0, false),
                (-45.0, 45.0, false),  // Ltf
                (45.0, 45.0, false),   // Rtf
                (-135.0, 45.0, false), // Ltr
                (135.0, 45.0, false),  // Rtr
            ],
            SpeakerLayout::Immersive916 => &[
                (-30.0, 0.0, false),
                (30.0, 0.0, false),
                (0.0, 0.0, false),
                (0.0, -15.0, true),
                (-90.0, 0.0, false),
                (90.0, 0.0, false),
                (-150.0, 0.0, false),
                (150.0, 0.0, false),
                (-60.0, 0.0, false),   // Lw
                (60.0, 0.0, false),    // Rw
                (-45.0, 45.0, false),  // Ltf
                (45.0, 45.0, false),   // Rtf
                (-90.0, 45.0, false),  // Ltm
                (90.0, 45.0, false),   // Rtm
                (-135.0, 45.0, false), // Ltr
                (135.0, 45.0, false),  // Rtr
            ],
            SpeakerLayout::AmbisonicsFoa | SpeakerLayout::AmbisonicsHoa3 => &[],
        }
    }
}

/// 3D spatial audio object positioning attached to a track.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SpatialObjectSettings {
    /// Horizontal azimuth angle in degrees (`-180..=180`, `0` = front, `-90` = left, `+90` = right).
    pub azimuth_deg: f64,
    /// Vertical elevation angle in degrees (`-90..=90`, `0` = ear level, `+90` = overhead).
    pub elevation_deg: f64,
    /// Source distance relative to listening sweet spot (`0.1..=10.0`, default `1.0`).
    pub distance: f64,
    /// Angular spread / diffusivity (`0.0` = point source, `1.0` = diffuse across bed).
    pub spread: f64,
    /// Dedicated LFE send level in dB (`-inf` disables LFE send).
    pub lfe_send_db: f64,
    /// When true, renders through binaural HRTF even onto a generic 2-channel bus.
    pub binaural: bool,
}

impl Default for SpatialObjectSettings {
    fn default() -> Self {
        SpatialObjectSettings {
            azimuth_deg: 0.0,
            elevation_deg: 0.0,
            distance: 1.0,
            spread: 0.0,
            lfe_send_db: f64::NEG_INFINITY,
            binaural: false,
        }
    }
}

/// Stereo fold-down matrix style for layout-aware downmixing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum DownmixMode {
    /// Standard ITU-R BS.775 Lo/Ro stereo downmix.
    #[default]
    LoRo,
    /// Matrix-compatible Lt/Rt stereo downmix with surround phase shift.
    LtRt,
    /// Binaural HRTF virtual-speaker headphone rendering.
    Binaural,
}

impl DownmixMode {
    pub fn key(self) -> &'static str {
        match self {
            DownmixMode::LoRo => "lo_ro",
            DownmixMode::LtRt => "lt_rt",
            DownmixMode::Binaural => "binaural",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "lo_ro" | "loro" | "standard" | "itu" => Some(DownmixMode::LoRo),
            "lt_rt" | "ltrt" | "matrix" => Some(DownmixMode::LtRt),
            "binaural" | "hrtf" => Some(DownmixMode::Binaural),
            _ => None,
        }
    }
}

/// How the LFE channel is handled during layout-aware downmix.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LfeDownmixPolicy {
    /// Drop LFE when folding into layouts without an LFE channel (ITU-R BS.775 default).
    #[default]
    Drop,
    /// Fold LFE into front L/R attenuated by -10 dB.
    FoldMinus10Db,
    /// Preserve LFE at -3 dB into front L/R.
    FoldMinus3Db,
}

impl LfeDownmixPolicy {
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "drop" | "off" | "exclude" => Some(LfeDownmixPolicy::Drop),
            "fold_minus_10db" | "fold_10" | "minus_10db" => Some(LfeDownmixPolicy::FoldMinus10Db),
            "fold_minus_3db" | "fold_3" | "minus_3db" => Some(LfeDownmixPolicy::FoldMinus3Db),
            _ => None,
        }
    }
}

/// Configurable layout-aware downmix parameters attached to a bus.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DownmixSettings {
    /// Downmix fold-down style (`LoRo`, `LtRt`, or `Binaural`).
    pub mode: DownmixMode,
    /// Center-to-L/R fold-down gain in dB (default `-3.0` dB).
    pub center_mix_db: f64,
    /// Surround-to-front fold-down gain in dB (default `-3.0` dB).
    pub surround_mix_db: f64,
    /// Height-to-bed fold-down gain in dB (default `-3.0` dB).
    pub height_mix_db: f64,
    /// LFE handling policy when folding down to a layout without an LFE channel.
    pub lfe_policy: LfeDownmixPolicy,
}

impl Default for DownmixSettings {
    fn default() -> Self {
        DownmixSettings {
            mode: DownmixMode::LoRo,
            center_mix_db: -3.0,
            surround_mix_db: -3.0,
            height_mix_db: -3.0,
            lfe_policy: LfeDownmixPolicy::Drop,
        }
    }
}

/// One insert module slot on a track or bus (built-in pure-Rust DSP module
/// or a user-supplied local declarative JSON DSP rack recipe).
#[derive(Clone, Debug, PartialEq)]
pub struct PluginSlotSettings {
    /// Built-in module identifier (e.g. `"builtin:tape_saturator"`) or recipe id.
    pub id: String,
    /// Optional explicit local file path for a declarative JSON DSP module recipe.
    pub path: Option<String>,
    /// Bypass this plugin slot cleanly without removing it from the rack.
    pub bypass: bool,
    /// Parallel wet/dry blend (`1.0` = 100% wet, `0.0` = 100% dry).
    pub mix: f64,
    /// Named floating-point parameters passed to the plugin slot.
    pub params: BTreeMap<String, f64>,
}

impl Default for PluginSlotSettings {
    fn default() -> Self {
        PluginSlotSettings {
            id: "builtin:tape_saturator".to_owned(),
            path: None,
            bypass: false,
            mix: 1.0,
            params: BTreeMap::new(),
        }
    }
}

/// Execution telemetry recorded for one active plugin slot during a mix.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PluginExecutionReport {
    pub owner: String,
    pub id: String,
    pub name: String,
    pub abi: String,
    pub bypassed: bool,
    pub latency_frames: usize,
}

/// Catalog of built-in pure-Rust DSP rack plugins (zero external runtime dependency).
pub fn builtin_plugins_json() -> Vec<serde_json::Value> {
    vec![
        serde_json::json!({
            "id": "builtin:tape_saturator",
            "name": "Tape Saturator",
            "abi": "builtin",
            "latency_frames": 0,
            "parameters": ["drive", "bias", "tone_hz"]
        }),
        serde_json::json!({
            "id": "builtin:stereo_imager",
            "name": "Multiband Stereo Imager",
            "abi": "builtin",
            "latency_frames": 0,
            "parameters": ["width", "mono_below_hz"]
        }),
        serde_json::json!({
            "id": "builtin:chorus_ensemble",
            "name": "Chorus Ensemble",
            "abi": "builtin",
            "latency_frames": 0,
            "parameters": ["rate_hz", "depth_ms", "voices"]
        }),
        serde_json::json!({
            "id": "builtin:harmonic_exciter",
            "name": "Harmonic Exciter",
            "abi": "builtin",
            "latency_frames": 0,
            "parameters": ["cutoff_hz", "drive", "harmonics"]
        }),
        serde_json::json!({
            "id": "builtin:convolution_reverb",
            "name": "Convolution Room Reverb",
            "abi": "builtin",
            "latency_frames": 0,
            "parameters": ["decay_seconds", "damping", "pre_delay_ms"]
        }),
        serde_json::json!({
            "id": "builtin:dc_blocker",
            "name": "DC Blocker & Sub Phase Align",
            "abi": "builtin",
            "latency_frames": 0,
            "parameters": ["cutoff_hz"]
        }),
        serde_json::json!({
            "id": "builtin:waveshaper",
            "name": "Asymmetric Harmonic Waveshaper",
            "abi": "builtin",
            "latency_frames": 0,
            "parameters": ["drive", "asymmetry", "output_gain"]
        }),
        serde_json::json!({
            "id": "builtin:de_hum",
            "name": "Mains Hum Harmonic Notch Bank",
            "abi": "builtin",
            "latency_frames": 0,
            "parameters": ["fundamental_hz", "harmonics", "q"]
        }),
    ]
}

/// User compute backend selection preference for mixer DSP execution.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ComputeBackendPreference {
    /// Discover and negotiate all supported host compute devices automatically.
    #[default]
    Auto,
    /// Execute exclusively on the multicore CPU SIMD baseline.
    Cpu,
    /// Prefer a discovered GPU accelerator when compatible, with truthful CPU fallback.
    Gpu,
    /// Prefer a discovered dedicated NPU accelerator when compatible, with truthful CPU fallback.
    Npu,
    /// Prefer a discovered CDSP/signal processor when compatible, with truthful CPU fallback.
    Dsp,
}

impl ComputeBackendPreference {
    pub fn key(self) -> &'static str {
        match self {
            ComputeBackendPreference::Auto => "auto",
            ComputeBackendPreference::Cpu => "cpu",
            ComputeBackendPreference::Gpu => "gpu",
            ComputeBackendPreference::Npu => "npu",
            ComputeBackendPreference::Dsp => "dsp",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "auto" => Some(ComputeBackendPreference::Auto),
            "cpu" => Some(ComputeBackendPreference::Cpu),
            "gpu" => Some(ComputeBackendPreference::Gpu),
            "npu" => Some(ComputeBackendPreference::Npu),
            "dsp" | "cdsp" => Some(ComputeBackendPreference::Dsp),
            _ => None,
        }
    }
}

/// Per-mixer compute policy allowing explicit accelerator opt-out without
/// disabling unrelated devices or the multicore CPU baseline.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ComputePolicy {
    pub preferred_backend: ComputeBackendPreference,
    pub disabled_accelerators: Vec<String>,
}

/// One OS-discovered heterogeneous compute accelerator (GPU, NPU, or DSP).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredAccelerator {
    pub kind: String,
    pub name: String,
    pub path: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub dedicated_bytes: u64,
    pub shared_bytes: u64,
    pub unified_memory: bool,
    pub compute_capable: bool,
    pub ml_engine_count: usize,
    pub enabled: bool,
}

/// Per-operation measured compute execution receipt reporting the exact device,
/// kernel/engine, precision, bytes processed, transfer bytes, and wall time.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct OperationComputeReceipt {
    pub operation: &'static str,
    pub executed_device: String,
    pub executed_engine: String,
    pub precision: &'static str,
    pub bytes_processed: u64,
    pub transfer_bytes: u64,
    pub execution_time_us: u64,
}

/// Measured execution receipt reporting the actual compute device, memory
/// residency, zero-copy/transfer bytes, timing, precision, per-operation kernel
/// receipts, and any fallback.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ComputeExecutionReceipt {
    pub executed_device: String,
    pub executed_engine: String,
    pub requested_backend: String,
    pub memory_residency: String,
    pub unified_memory: bool,
    pub system_memory_bytes: u64,
    pub accelerator_dedicated_bytes: u64,
    pub accelerator_shared_bytes: u64,
    pub effective_memory_bytes: u64,
    pub bytes_processed: u64,
    pub transfer_bytes: u64,
    pub execution_time_us: u64,
    pub precision: &'static str,
    pub cpu_arch: &'static str,
    pub simd_backend: &'static str,
    pub vector_width_bits: u32,
    pub vector_extensions: Vec<&'static str>,
    pub matrix_extensions: Vec<&'static str>,
    pub discovered_accelerators: Vec<DiscoveredAccelerator>,
    pub operation_receipts: Vec<OperationComputeReceipt>,
    pub fallback_reason: Option<String>,
}

/// One timestamped automation keyframe.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AutomationPoint {
    /// Timeline position, in seconds.
    pub time_seconds: f64,
    /// Parameter value at `time_seconds`.
    pub value: f64,
}

/// Ordered timeline automation envelope for one parameter.
#[derive(Clone, Debug, PartialEq)]
pub struct AutomationLane {
    /// Parameter driven by this lane.
    pub target: AutomationTarget,
    /// Curve interpolation between points.
    pub curve: AutomationCurve,
    /// Keyframes ordered by ascending `time_seconds`.
    pub points: Vec<AutomationPoint>,
}

impl AutomationLane {
    /// Evaluate the automation curve at `time_seconds`.
    pub fn evaluate(&self, time_seconds: f64) -> Option<f64> {
        if self.points.is_empty() {
            return None;
        }
        if self.points.len() == 1 || time_seconds <= self.points[0].time_seconds {
            return Some(self.points[0].value);
        }
        let last = self.points.len() - 1;
        if time_seconds >= self.points[last].time_seconds {
            return Some(self.points[last].value);
        }
        let hi = self
            .points
            .partition_point(|p| p.time_seconds <= time_seconds)
            .clamp(1, last);
        let p0 = self.points[hi - 1];
        let p1 = self.points[hi];
        let span = p1.time_seconds - p0.time_seconds;
        if span <= 1e-12 {
            return Some(p1.value);
        }
        let t = ((time_seconds - p0.time_seconds) / span).clamp(0.0, 1.0);
        match self.curve {
            AutomationCurve::Hold => Some(p0.value),
            AutomationCurve::Linear => Some(p0.value + (p1.value - p0.value) * t),
            AutomationCurve::SmoothStep => {
                let s = t * t * (3.0 - 2.0 * t);
                Some(p0.value + (p1.value - p0.value) * s)
            }
        }
    }
}

/// One named chain of processing the rack can apply.
///
/// A preset chain holds the whole chain a track runs through: the
/// equalizer, the gate, the compressor, the de-esser, and the limiter the
/// program bus runs through. A track that names a preset starts from the
/// preset's settings and then takes the overrides the request carries, so a
/// preset is a starting point and not a lock.
#[derive(Clone, Debug, PartialEq)]
pub struct PresetChain {
    /// The name of the preset.
    pub name: &'static str,
    /// What the preset is for.
    pub description: &'static str,
    /// The equalizer the preset sets.
    pub eq: EqSettings,
    /// The gate the preset sets, when the preset has one.
    pub gate: Option<GateSettings>,
    /// The compressor the preset sets, when the preset has one.
    pub compressor: Option<CompressorSettings>,
    /// The de-esser the preset sets, when the preset has one.
    pub de_esser: Option<DeEsserSettings>,
    /// The limiter the preset sets for the program bus, when the preset has
    /// one.
    pub output_limiter: Option<LimiterSettings>,
}

/// The preset chains the rack ships.
///
/// The chains cover the six core studio jobs: dialogue/voice, music mastering,
/// broadcast programme loudness, theatrical film stereo, podcast broadcast,
/// and live stream mastering. Every chain is built from the same parts the
/// request surface exposes, so a chain can be overridden field by field.
pub fn preset_chains() -> Vec<PresetChain> {
    vec![
        PresetChain {
            name: "voice_dialogue",
            description: "Voice chain: 24 dB/oct high-pass, presence lift, gate, compressor and de-esser.",
            eq: EqSettings {
                bands: vec![
                    EqBand::low_shelf(150.0, 1.5, 0.7071752369554193),
                    EqBand::peaking(3000.0, 2.5, 1.0),
                    EqBand::high_shelf(9000.0, -1.0, 0.7071752369554193),
                ],
                high_pass_hz: Some(80.0),
                high_pass_slope: EqSlope::Db24,
                low_pass_hz: None,
                low_pass_slope: EqSlope::Db12,
                phase_mode: EqPhaseMode::ZeroLatency,
                linear_phase_taps: 513,
            },
            gate: Some(GateSettings {
                threshold_db: -45.0,
                hysteresis_db: 6.0,
                hold_ms: 60.0,
                attack_ms: 1.0,
                release_ms: 120.0,
                range_db: f64::NEG_INFINITY,
                lookahead_ms: 2.0,
            }),
            compressor: Some(CompressorSettings {
                threshold_db: -22.0,
                ratio: 3.0,
                knee_db: 6.0,
                attack_ms: 5.0,
                release_ms: 120.0,
                makeup_db: 2.0,
                sidechain: None,
                rms_ms: 10.0,
                mix: 1.0,
                auto_makeup: false,
                sidechain_hpf_hz: Some(100.0),
            }),
            de_esser: Some(DeEsserSettings {
                frequency_hz: 6500.0,
                q: 2.0,
                threshold_db: -30.0,
                ratio: 4.0,
                attack_ms: 1.0,
                release_ms: 60.0,
                max_reduction_db: 10.0,
                split_hz: 3000.0,
                listen: false,
                wideband: false,
            }),
            output_limiter: Some(LimiterSettings {
                ceiling_db: -1.0,
                lookahead_ms: 5.0,
                attack_ms: 0.5,
                release_ms: 80.0,
            }),
        },
        PresetChain {
            name: "music_master",
            description: "Music master chain: sub-bass trim, gentle shelving, RMS bus glue and true-peak limiter.",
            eq: EqSettings {
                bands: vec![
                    EqBand::low_shelf(80.0, 1.0, 0.7071752369554193),
                    EqBand::peaking(1200.0, -0.5, 1.0),
                    EqBand::high_shelf(10000.0, 1.5, 0.7071752369554193),
                ],
                high_pass_hz: Some(25.0),
                high_pass_slope: EqSlope::Db12,
                low_pass_hz: None,
                low_pass_slope: EqSlope::Db12,
                phase_mode: EqPhaseMode::ZeroLatency,
                linear_phase_taps: 513,
            },
            gate: None,
            compressor: Some(CompressorSettings {
                threshold_db: -16.0,
                ratio: 2.0,
                knee_db: 8.0,
                attack_ms: 12.0,
                release_ms: 150.0,
                makeup_db: 0.0,
                sidechain: None,
                rms_ms: 15.0,
                mix: 1.0,
                auto_makeup: false,
                sidechain_hpf_hz: Some(90.0),
            }),
            de_esser: None,
            output_limiter: Some(LimiterSettings {
                ceiling_db: -1.0,
                lookahead_ms: 5.0,
                attack_ms: 0.5,
                release_ms: 80.0,
            }),
        },
        PresetChain {
            name: "program_loudness",
            description: "Programme chain: high-pass, presence lift, broadcast dynamics and -1.5 dBTP ceiling.",
            eq: EqSettings {
                bands: vec![
                    EqBand::low_shelf(100.0, 0.0, 0.7071752369554193),
                    EqBand::peaking(2500.0, 1.5, 1.0),
                    EqBand::high_shelf(8000.0, 1.0, 0.7071752369554193),
                ],
                high_pass_hz: Some(45.0),
                high_pass_slope: EqSlope::Db12,
                low_pass_hz: None,
                low_pass_slope: EqSlope::Db12,
                phase_mode: EqPhaseMode::ZeroLatency,
                linear_phase_taps: 513,
            },
            gate: None,
            compressor: Some(CompressorSettings {
                threshold_db: -20.0,
                ratio: 2.5,
                knee_db: 8.0,
                attack_ms: 10.0,
                release_ms: 150.0,
                makeup_db: 0.0,
                sidechain: None,
                rms_ms: 12.0,
                mix: 1.0,
                auto_makeup: false,
                sidechain_hpf_hz: Some(80.0),
            }),
            de_esser: None,
            output_limiter: Some(LimiterSettings {
                ceiling_db: -1.5,
                lookahead_ms: 5.0,
                attack_ms: 0.5,
                release_ms: 80.0,
            }),
        },
        PresetChain {
            name: "film_stereo",
            description: "Film chain: wide stereo contour, gentle glue compression and -3.0 dBTP theatrical ceiling.",
            eq: EqSettings {
                bands: vec![
                    EqBand::low_shelf(70.0, -1.0, 0.7071752369554193),
                    EqBand::peaking(2000.0, 0.0, 1.0),
                    EqBand::high_shelf(12000.0, 1.0, 0.7071752369554193),
                ],
                high_pass_hz: None,
                high_pass_slope: EqSlope::Db12,
                low_pass_hz: None,
                low_pass_slope: EqSlope::Db12,
                phase_mode: EqPhaseMode::ZeroLatency,
                linear_phase_taps: 513,
            },
            gate: None,
            compressor: Some(CompressorSettings {
                threshold_db: -18.0,
                ratio: 1.5,
                knee_db: 10.0,
                attack_ms: 20.0,
                release_ms: 250.0,
                makeup_db: 0.0,
                sidechain: None,
                rms_ms: 20.0,
                mix: 1.0,
                auto_makeup: false,
                sidechain_hpf_hz: Some(60.0),
            }),
            de_esser: None,
            output_limiter: Some(LimiterSettings {
                ceiling_db: -3.0,
                lookahead_ms: 8.0,
                attack_ms: 0.5,
                release_ms: 120.0,
            }),
        },
        PresetChain {
            name: "podcast_broadcast",
            description: "Podcast chain: 24 dB/oct rumble cut, warmth and clarity, natural-floor gate, vocal leveling, de-esser and -1.0 dBTP limiter.",
            eq: EqSettings {
                bands: vec![
                    EqBand::low_shelf(140.0, 1.5, 0.7071752369554193),
                    EqBand::peaking(350.0, -1.5, 1.4),
                    EqBand::peaking(3200.0, 2.0, 1.1),
                    EqBand::high_shelf(10000.0, 0.5, 0.7071752369554193),
                ],
                high_pass_hz: Some(75.0),
                high_pass_slope: EqSlope::Db24,
                low_pass_hz: None,
                low_pass_slope: EqSlope::Db12,
                phase_mode: EqPhaseMode::ZeroLatency,
                linear_phase_taps: 513,
            },
            gate: Some(GateSettings {
                threshold_db: -42.0,
                hysteresis_db: 6.0,
                hold_ms: 80.0,
                attack_ms: 1.5,
                release_ms: 140.0,
                range_db: -28.0,
                lookahead_ms: 3.0,
            }),
            compressor: Some(CompressorSettings {
                threshold_db: -20.0,
                ratio: 3.5,
                knee_db: 6.0,
                attack_ms: 4.0,
                release_ms: 110.0,
                makeup_db: 3.0,
                sidechain: None,
                rms_ms: 10.0,
                mix: 1.0,
                auto_makeup: false,
                sidechain_hpf_hz: Some(110.0),
            }),
            de_esser: Some(DeEsserSettings {
                frequency_hz: 6800.0,
                q: 2.2,
                threshold_db: -28.0,
                ratio: 4.5,
                attack_ms: 1.0,
                release_ms: 55.0,
                max_reduction_db: 10.0,
                split_hz: 3200.0,
                listen: false,
                wideband: false,
            }),
            output_limiter: Some(LimiterSettings {
                ceiling_db: -1.0,
                lookahead_ms: 5.0,
                attack_ms: 0.4,
                release_ms: 75.0,
            }),
        },
        PresetChain {
            name: "live_stream_master",
            description: "Live stream chain: tight 24 dB/oct high-pass, crisp broadcast presence, fast gate, 4:1 compressor, de-esser and low-latency -1.0 dBTP limiter.",
            eq: EqSettings {
                bands: vec![
                    EqBand::low_shelf(120.0, 0.5, 0.7071752369554193),
                    EqBand::peaking(2800.0, 2.0, 1.0),
                    EqBand::high_shelf(9500.0, 1.0, 0.7071752369554193),
                ],
                high_pass_hz: Some(65.0),
                high_pass_slope: EqSlope::Db24,
                low_pass_hz: None,
                low_pass_slope: EqSlope::Db12,
                phase_mode: EqPhaseMode::ZeroLatency,
                linear_phase_taps: 513,
            },
            gate: Some(GateSettings {
                threshold_db: -44.0,
                hysteresis_db: 6.0,
                hold_ms: 50.0,
                attack_ms: 1.0,
                release_ms: 100.0,
                range_db: -36.0,
                lookahead_ms: 2.0,
            }),
            compressor: Some(CompressorSettings {
                threshold_db: -19.0,
                ratio: 4.0,
                knee_db: 5.0,
                attack_ms: 3.0,
                release_ms: 90.0,
                makeup_db: 2.5,
                sidechain: None,
                rms_ms: 8.0,
                mix: 1.0,
                auto_makeup: false,
                sidechain_hpf_hz: Some(100.0),
            }),
            de_esser: Some(DeEsserSettings {
                frequency_hz: 6500.0,
                q: 2.0,
                threshold_db: -29.0,
                ratio: 4.0,
                attack_ms: 0.8,
                release_ms: 50.0,
                max_reduction_db: 9.0,
                split_hz: 3000.0,
                listen: false,
                wideband: false,
            }),
            output_limiter: Some(LimiterSettings {
                ceiling_db: -1.0,
                lookahead_ms: 3.0,
                attack_ms: 0.3,
                release_ms: 60.0,
            }),
        },
    ]
}

/// The preset chain with the given name, when the rack holds one.
pub fn preset_chain(name: &str) -> Option<PresetChain> {
    preset_chains()
        .into_iter()
        .find(|preset| preset.name == name)
}

/// The preset chains in the same JSON shape the request surface accepts.
pub fn preset_chains_json() -> Vec<serde_json::Value> {
    let band = |band: &EqBand| {
        serde_json::json!({
            "kind": band.kind.key(),
            "frequency_hz": band.frequency_hz,
            "gain_db": band.gain_db,
            "q": band.q,
        })
    };
    preset_chains()
        .into_iter()
        .map(|chain| {
            let gate = chain.gate.map(|gate| serde_json::json!({
                "threshold_db": gate.threshold_db,
                "hysteresis_db": gate.hysteresis_db,
                "hold_ms": gate.hold_ms,
                "attack_ms": gate.attack_ms,
                "release_ms": gate.release_ms,
                "range_db": if gate.range_db.is_finite() { serde_json::json!(gate.range_db) } else { serde_json::Value::Null },
                "lookahead_ms": gate.lookahead_ms,
            }));
            let compressor = chain.compressor.map(|compressor| serde_json::json!({
                "threshold_db": compressor.threshold_db,
                "ratio": compressor.ratio,
                "knee_db": compressor.knee_db,
                "attack_ms": compressor.attack_ms,
                "release_ms": compressor.release_ms,
                "makeup_db": compressor.makeup_db,
                "rms_ms": compressor.rms_ms,
                "mix": compressor.mix,
                "auto_makeup": compressor.auto_makeup,
                "sidechain_hpf_hz": compressor.sidechain_hpf_hz,
                "sidechain": compressor.sidechain.map(|sidechain| serde_json::json!({
                    "source_track": sidechain.source_track,
                    "threshold_db": sidechain.threshold_db,
                    "ratio": sidechain.ratio,
                    "depth_db": sidechain.depth_db,
                    "attack_ms": sidechain.attack_ms,
                    "release_ms": sidechain.release_ms,
                    "key_hpf_hz": sidechain.key_hpf_hz,
                })),
            }));
            let de_esser = chain.de_esser.map(|de_esser| serde_json::json!({
                "frequency_hz": de_esser.frequency_hz,
                "q": de_esser.q,
                "threshold_db": de_esser.threshold_db,
                "ratio": de_esser.ratio,
                "attack_ms": de_esser.attack_ms,
                "release_ms": de_esser.release_ms,
                "max_reduction_db": de_esser.max_reduction_db,
                "split_hz": de_esser.split_hz,
                "listen": de_esser.listen,
                "wideband": de_esser.wideband,
            }));
            let output_limiter = chain.output_limiter.map(|limiter| serde_json::json!({
                "ceiling_db": limiter.ceiling_db,
                "lookahead_ms": limiter.lookahead_ms,
                "attack_ms": limiter.attack_ms,
                "release_ms": limiter.release_ms,
            }));
            serde_json::json!({
                "name": chain.name,
                "description": chain.description,
                "preset": {
                    "eq": {
                        "bands": chain.eq.bands.iter().map(band).collect::<Vec<_>>(),
                        "high_pass_hz": chain.eq.high_pass_hz,
                        "high_pass_slope": chain.eq.high_pass_slope.db_per_octave(),
                        "low_pass_hz": chain.eq.low_pass_hz,
                        "low_pass_slope": chain.eq.low_pass_slope.db_per_octave(),
                    },
                    "gate": gate,
                    "compressor": compressor,
                    "de_esser": de_esser,
                    "output_limiter": output_limiter,
                },
            })
        })
        .collect()
}

/// The point in the track a route leaves from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Tap {
    /// Before the fader, so the cue follows the source and not the mix.
    PreFader,
    /// After the fader, the way the program is taken.
    PostFader,
}

/// One entry of the routing matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Route {
    /// The bus the track is sent to.
    pub bus: usize,
    /// The level of the send, in decibels.
    pub level_db: f64,
    /// The point in the track the send leaves from.
    pub tap: Tap,
}

impl Route {
    /// A send that leaves the track after the fader.
    pub fn post_fader(bus: usize, level_db: f64) -> Self {
        Route {
            bus,
            level_db,
            tap: Tap::PostFader,
        }
    }

    /// A send that leaves the track before the fader.
    pub fn pre_fader(bus: usize, level_db: f64) -> Self {
        Route {
            bus,
            level_db,
            tap: Tap::PreFader,
        }
    }
}

/// Where a bus ends up.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Destination {
    /// The mix the engineer hears.
    Monitor,
    /// The mix the recorder takes.
    Output,
    /// Intermediate submix bus feeding downstream buses via `routes`.
    Submix,
    /// Auxiliary FX send/return bus feeding downstream buses via `routes`.
    Aux,
}

/// The settings of one track.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackSettings {
    /// The name the desk shows for the track.
    pub name: String,
    /// The channel count of the source.
    pub channels: usize,
    /// Pre-chain input trim gain applied before EQ and dynamics, in decibels.
    pub input_trim_db: f64,
    /// Invert signal polarity (`Ø`, `-1.0x`) right after input trim.
    pub polarity_invert: bool,
    /// Stereo width factor (`0.0` = mono, `1.0` = unaltered stereo, `2.0` = max side).
    pub stereo_width: f64,
    /// Process stereo EQ and dynamics in Mid-Side domain (`M=(L+R)/√2`, `S=(L-R)/√2`).
    pub mid_side: bool,
    /// The fader, in decibels.
    pub gain_db: f64,
    /// The placement in the stereo field, from minus one (hard left) to plus
    /// one (hard right).
    pub pan: f64,
    /// Whether the track is silent.
    pub mute: bool,
    /// Whether the track is soloed. A solo anywhere silences every track that
    /// is not soloed.
    pub solo: bool,
    /// Optional VCA fader group index controlling this track's post-fader gain and mute.
    pub vca_group: Option<usize>,
    /// Where the source sits on the timeline, in milliseconds. A positive
    /// value delays the source; a negative value advances it, so the part of
    /// the source that would have played before the start of the mix is cut.
    pub sync_offset_ms: f64,
    /// The equalizer of the track.
    pub eq: EqSettings,
    /// Optional dynamic EQ bands applied after static EQ.
    pub dynamic_eq: Vec<DynamicEqBand>,
    /// Optional STFT per-bin spectral dynamic EQ bands.
    pub spectral_dynamic_eq: Vec<SpectralDynamicEqBand>,
    /// The gate of the track, when it has one.
    pub gate: Option<GateSettings>,
    /// Optional dual-envelope transient shaper.
    pub transient_shaper: Option<TransientShaperSettings>,
    /// Optional 3-band LR4 multiband dynamics processor.
    pub multiband: Option<MultibandSettings>,
    /// The compressor of the track, when it has one.
    pub compressor: Option<CompressorSettings>,
    /// Independent sidechain ducker settings (does not force self-compression).
    pub sidechain: Option<SidechainSettings>,
    /// The de-esser of the track, when it has one.
    pub de_esser: Option<DeEsserSettings>,
    /// Optional insert plugin slots (built-in DSP modules or user-supplied CLAP/C-ABI).
    pub plugins: Vec<PluginSlotSettings>,
    /// Optional 3D spatial audio object positioning for immersive beds, Ambisonics, and binaural mixes.
    pub spatial_object: Option<SpatialObjectSettings>,
    /// Explicit source speaker layout for bed-to-bed or bed-to-binaural routing.
    pub source_layout: Option<SpeakerLayout>,
    /// The sends of the track.
    pub routes: Vec<Route>,
    /// Timeline parameter automation envelopes for this track.
    pub automation: Vec<AutomationLane>,
}

impl TrackSettings {
    /// Resolve the active sidechain settings from either standalone `sidechain`
    /// or the legacy `compressor.sidechain` slot.
    pub fn effective_sidechain(&self) -> Option<SidechainSettings> {
        self.sidechain
            .or_else(|| self.compressor.and_then(|c| c.sidechain))
    }
}

impl Default for TrackSettings {
    fn default() -> Self {
        TrackSettings {
            name: "Track".to_string(),
            channels: 2,
            input_trim_db: 0.0,
            polarity_invert: false,
            stereo_width: 1.0,
            mid_side: false,
            gain_db: 0.0,
            pan: 0.0,
            mute: false,
            solo: false,
            vca_group: None,
            sync_offset_ms: 0.0,
            eq: EqSettings::default(),
            dynamic_eq: Vec::new(),
            spectral_dynamic_eq: Vec::new(),
            gate: None,
            transient_shaper: None,
            multiband: None,
            compressor: None,
            sidechain: None,
            de_esser: None,
            plugins: Vec::new(),
            spatial_object: None,
            source_layout: None,
            routes: Vec::new(),
            automation: Vec::new(),
        }
    }
}

/// The settings of one bus, including optional per-bus DSP effects rack,
/// Aux FX return processor, immersive spatial layout, and submix routing.
#[derive(Clone, Debug, PartialEq)]
pub struct BusSettings {
    /// The name the desk shows for the bus.
    pub name: String,
    /// Where the bus ends up.
    pub destination: Destination,
    /// The channel count of the bus.
    pub channels: usize,
    /// Optional explicit speaker bed, Ambisonics, or binaural layout.
    pub layout: Option<SpeakerLayout>,
    /// Optional layout-aware downmix configuration when receiving wider beds.
    pub downmix: Option<DownmixSettings>,
    /// Optional Ambisonics 3D soundfield rotation `[yaw_deg, pitch_deg, roll_deg]`.
    pub ambisonics_rotation_deg: Option<[f64; 3]>,
    /// Pre-chain input trim gain, in decibels.
    pub input_trim_db: f64,
    /// Invert bus polarity (`Ø`).
    pub polarity_invert: bool,
    /// Stereo width factor (`0.0` = mono, `1.0` = unchanged, `2.0` = max side).
    pub stereo_width: f64,
    /// Process stereo bus EQ and dynamics in Mid-Side domain.
    pub mid_side: bool,
    /// The gain of the bus, in decibels.
    pub gain_db: f64,
    /// Whether the bus is silent.
    pub mute: bool,
    /// Optional per-bus parametric equalizer.
    pub eq: Option<EqSettings>,
    /// Optional per-bus dynamic EQ bands.
    pub dynamic_eq: Vec<DynamicEqBand>,
    /// Optional per-bus STFT spectral dynamic EQ bands.
    pub spectral_dynamic_eq: Vec<SpectralDynamicEqBand>,
    /// Optional per-bus transient shaper.
    pub transient_shaper: Option<TransientShaperSettings>,
    /// Optional per-bus 3-band LR4 multiband dynamics processor.
    pub multiband: Option<MultibandSettings>,
    /// Optional per-bus glue compressor.
    pub compressor: Option<CompressorSettings>,
    /// Optional per-bus true-peak lookahead limiter.
    pub limiter: Option<LimiterSettings>,
    /// Optional Aux FX return processor (reverb or stereo delay).
    pub aux_fx: Option<AuxFxSettings>,
    /// Optional per-bus insert plugin slots.
    pub plugins: Vec<PluginSlotSettings>,
    /// Optional bus-to-bus submix / Aux return sends to downstream buses.
    pub routes: Vec<Route>,
    /// Timeline parameter automation envelopes for this bus.
    pub automation: Vec<AutomationLane>,
}

impl Default for BusSettings {
    fn default() -> Self {
        BusSettings {
            name: "Bus".to_string(),
            destination: Destination::Output,
            channels: 2,
            layout: None,
            downmix: None,
            ambisonics_rotation_deg: None,
            input_trim_db: 0.0,
            polarity_invert: false,
            stereo_width: 1.0,
            mid_side: false,
            gain_db: 0.0,
            mute: false,
            eq: None,
            dynamic_eq: Vec::new(),
            spectral_dynamic_eq: Vec::new(),
            transient_shaper: None,
            multiband: None,
            compressor: None,
            limiter: None,
            aux_fx: None,
            plugins: Vec::new(),
            routes: Vec::new(),
            automation: Vec::new(),
        }
    }
}

/// A loudness reading.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct LoudnessReading {
    /// The gated loudness over the whole programme, in loudness units.
    pub integrated_lufs: Option<f64>,
    /// The loudness over the last four hundred milliseconds, in loudness
    /// units.
    pub momentary_lufs: Option<f64>,
    /// The loudness over the last three seconds, in loudness units.
    pub short_term_lufs: Option<f64>,
}

/// The level and metering of one bus, after its DSP rack and bus fader.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BusLevel {
    /// The name the desk shows for the bus.
    pub name: String,
    /// The largest sample magnitude the bus holds, in decibels below full
    /// scale.
    pub peak_db: f64,
    /// The largest true peak the bus holds, in decibels below full scale.
    pub true_peak_db: f64,
    /// Root-mean-square level of the bus, in decibels below full scale.
    pub rms_db: f64,
    /// The loudness of the bus.
    pub loudness: LoudnessReading,
    /// EBU R128 loudness range (LRA), in loudness units, when enough 3-second
    /// blocks are present.
    pub loudness_range_lu: Option<f64>,
    /// Stereo phase correlation in `[-1.0, +1.0]` for multi-channel buses.
    pub stereo_correlation: Option<f64>,
    /// Deepest gain reduction applied by the bus compressor, in decibels.
    pub compressor_reduction_db: f64,
    /// Deepest gain reduction applied by the bus limiter, in decibels.
    pub limiter_reduction_db: f64,
}

/// The level and gain reduction metering of one track's chain.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct TrackReduction {
    /// The name the desk shows for the track.
    pub name: String,
    /// Post-chain sample peak, in decibels below full scale.
    pub peak_db: f64,
    /// Post-chain RMS level, in decibels below full scale.
    pub rms_db: f64,
    /// Deepest attenuation applied by the noise gate, in decibels.
    pub gate_reduction_db: f64,
    /// The deepest reduction the compressor applied, in decibels.
    pub compressor_reduction_db: f64,
    /// Deepest attenuation applied by sidechain ducking, in decibels.
    pub sidechain_reduction_db: f64,
    /// The deepest reduction the de-esser applied, in decibels.
    pub de_esser_reduction_db: f64,
}

/// What one mix produced.
#[derive(Clone, Debug, Default)]
pub struct MixReport {
    /// The mix the engineer hears.
    pub monitor: Block,
    /// The mix the recorder takes.
    pub output: Block,
    /// The loudness of the monitor mix.
    pub monitor_loudness: LoudnessReading,
    /// The loudness of the program mix.
    pub output_loudness: LoudnessReading,
    /// RMS level of the monitor mix, in decibels below full scale.
    pub monitor_rms_db: f64,
    /// RMS level of the program mix, in decibels below full scale.
    pub output_rms_db: f64,
    /// EBU R128 loudness range (LRA) of the monitor mix, in loudness units.
    pub monitor_loudness_range_lu: Option<f64>,
    /// EBU R128 loudness range (LRA) of the program mix, in loudness units.
    pub output_loudness_range_lu: Option<f64>,
    /// Stereo phase correlation of the monitor mix in `[-1.0, +1.0]`.
    pub monitor_stereo_correlation: Option<f64>,
    /// Stereo phase correlation of the program mix in `[-1.0, +1.0]`.
    pub output_stereo_correlation: Option<f64>,
    /// The reduction the monitor limiter applied, in decibels.
    pub monitor_gain_reduction_db: f64,
    /// The reduction the program limiter applied, in decibels.
    pub output_gain_reduction_db: f64,
    /// The signal of every bus, after the bus fader.
    pub bus_signals: Vec<Block>,
    /// The level of every bus, after the bus fader.
    pub bus_levels: Vec<BusLevel>,
    /// The gain reduction every track's chain applied.
    pub track_reductions: Vec<TrackReduction>,
    /// Total automatic Plugin Delay Compensation (PDC) latency applied across
    /// output buses, in sample frames.
    pub pdc_latency_frames: usize,
    /// Active runtime-dispatched SIMD kernel backend used for this mix.
    pub simd_backend: &'static str,
    /// Actual peak worker count admitted and executed across parallel stages of this mix.
    pub active_workers: usize,
    /// Workers actually admitted for the parallel track processing stage.
    pub track_workers_admitted: usize,
    /// Maximum workers actually admitted across topological bus processing layers.
    pub bus_workers_admitted: usize,
    /// Workers actually admitted for output/monitor lookahead limiting.
    pub limiter_workers_admitted: usize,
    /// Policy CPU core capacity available on this host.
    pub worker_capacity: usize,
    /// Measured compute device, residency, accelerator topology, and fallback receipt.
    pub compute_receipt: ComputeExecutionReceipt,
    /// Execution reports for every active insert plugin slot across tracks and buses.
    pub plugin_reports: Vec<PluginExecutionReport>,
    /// Resolved spatial speaker layout of the program output mix, when defined.
    pub spatial_output_layout: Option<SpeakerLayout>,
    /// Resolved spatial speaker layout of the monitor mix, when defined.
    pub spatial_monitor_layout: Option<SpeakerLayout>,
}

/// What the rack refuses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MixerError {
    /// A track was named that the desk does not hold.
    UnknownTrack {
        /// The track that was named.
        index: usize,
    },
    /// A bus was named that the desk does not hold.
    UnknownBus {
        /// The bus that was named.
        index: usize,
    },
    /// More sources were handed in than the desk has tracks.
    TooManyInputs {
        /// The number of sources that were handed in.
        found: usize,
        /// The number of tracks the desk holds.
        tracks: usize,
    },
    /// A source does not carry the channel count its track expects.
    ChannelMismatch {
        /// The track the source belongs to.
        track: usize,
        /// The channel count the track expects.
        expected: usize,
        /// The channel count the source carries.
        found: usize,
    },
    /// The sources do not share a length.
    LengthMismatch {
        /// The track whose source has a different length.
        track: usize,
        /// The length the other sources carry.
        expected: usize,
        /// The length this source carries.
        found: usize,
    },
    /// A setting does not describe a usable desk.
    InvalidSetting {
        /// The setting that was refused.
        field: &'static str,
        /// Why it was refused.
        reason: &'static str,
    },
}

impl fmt::Display for MixerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            MixerError::UnknownTrack { index } => write!(f, "there is no track {index}"),
            MixerError::UnknownBus { index } => write!(f, "there is no bus {index}"),
            MixerError::TooManyInputs { found, tracks } => {
                write!(f, "{found} sources were handed in for {tracks} tracks")
            }
            MixerError::ChannelMismatch {
                track,
                expected,
                found,
            } => write!(
                f,
                "the source of track {track} carries {found} channels, the track expects {expected}"
            ),
            MixerError::LengthMismatch {
                track,
                expected,
                found,
            } => write!(
                f,
                "the source of track {track} carries {found} frames, the other sources carry {expected}"
            ),
            MixerError::InvalidSetting { field, reason } => write!(f, "{field}: {reason}"),
        }
    }
}

impl std::error::Error for MixerError {}

/// The coefficients of the K-weighting filters at a sample rate: the
/// shelving pre-filter and the high-pass filter that follows it, each as five
/// coefficients.
///
/// The coefficients are derived from the published corner, gain and resonance
/// of the recommendation, so at forty-eight kilohertz they reproduce the
/// published pair exactly.
pub fn k_weighting_coefficients(sample_rate: u32) -> ([f64; 5], [f64; 5]) {
    let rate = sample_rate.max(1) as f64;
    (
        shelf_coefficients(SHELF_FREQUENCY_HZ, SHELF_GAIN_DB, SHELF_RESONANCE, rate),
        high_pass_coefficients(RLB_FREQUENCY_HZ, RLB_RESONANCE, rate),
    )
}

/// The true peak of a block: the largest magnitude the band-limited
/// reconstruction of the block reaches, counting the peaks that fall between
/// the samples. Uses runtime-dispatched SIMD (AVX2+FMA / SSE2 / NEON) kernels.
pub fn true_peak(block: &Block) -> f64 {
    let channels = block.channels();
    let frames = block.frames();
    if channels == 0 || frames == 0 {
        return 0.0;
    }
    let kernels = true_peak_kernels();
    let samples = block.samples();
    let mut peak = 0.0f64;
    let mut window = [0.0f64; TRUE_PEAK_TAPS];
    for frame in 0..frames {
        for channel in 0..channels {
            peak = peak.max(f64::from(samples[frame * channels + channel]).abs());
            for (tap, slot) in window.iter_mut().enumerate() {
                let index = frame as isize + tap as isize - TRUE_PEAK_HALF as isize;
                *slot = if index < 0 || index as usize >= frames {
                    0.0
                } else {
                    f64::from(samples[index as usize * channels + channel])
                };
            }
            for kernel in &kernels[1..] {
                peak = peak.max(dot25(&window, kernel).abs());
            }
        }
    }
    peak
}

/// Encode stereo `(L, R)` planar signal in place to energy-preserving Mid-Side
/// (`M = (L + R) / sqrt(2)`, `S = (L - R) / sqrt(2)`).
#[inline]
fn encode_mid_side(signal: &mut [Vec<f64>]) {
    if signal.len() != 2 {
        return;
    }
    let (left, right) = signal.split_at_mut(1);
    let l = &mut left[0];
    let r = &mut right[0];
    let n = l.len().min(r.len());
    let scale = std::f64::consts::FRAC_1_SQRT_2;
    for i in 0..n {
        let a = l[i];
        let b = r[i];
        l[i] = (a + b) * scale;
        r[i] = (a - b) * scale;
    }
}

/// Decode Mid-Side `(M, S)` planar signal back to stereo `(L, R)`.
#[inline]
fn decode_mid_side(signal: &mut [Vec<f64>]) {
    if signal.len() != 2 {
        return;
    }
    let (left, right) = signal.split_at_mut(1);
    let m = &mut left[0];
    let s = &mut right[0];
    let n = m.len().min(s.len());
    let scale = std::f64::consts::FRAC_1_SQRT_2;
    for i in 0..n {
        let mid = m[i];
        let side = s[i];
        m[i] = (mid + side) * scale;
        s[i] = (mid - side) * scale;
    }
}

/// Apply stereo width scaling (`0.0` = mono, `1.0` = unaltered, `2.0` = max side),
/// optionally modulated per frame by a `StereoWidth` automation lane.
fn apply_stereo_width(
    signal: &mut [Vec<f64>],
    width: f64,
    automation: Option<&AutomationLane>,
    sample_rate: u32,
) {
    if signal.len() != 2 {
        return;
    }
    let has_auto = automation.is_some_and(|lane| !lane.points.is_empty());
    let base_w = if width.is_finite() {
        width.clamp(0.0, 2.0)
    } else {
        1.0
    };
    if !has_auto && (base_w - 1.0).abs() <= 1e-12 {
        return;
    }
    let (left, right) = signal.split_at_mut(1);
    let l = &mut left[0];
    let r = &mut right[0];
    let n = l.len().min(r.len());
    let inv_rate = 1.0 / sample_rate.max(1) as f64;
    for i in 0..n {
        let w = if let Some(lane) = automation {
            lane.evaluate(i as f64 * inv_rate)
                .unwrap_or(base_w)
                .clamp(0.0, 2.0)
        } else {
            base_w
        };
        let mid = 0.5 * (l[i] + r[i]);
        let side = 0.5 * (l[i] - r[i]) * w;
        l[i] = mid + side;
        r[i] = mid - side;
    }
}

/// Apply pre-chain input trim and polarity invert (`Ø`) in place.
#[inline]
fn apply_input_stage(signal: &mut [Vec<f64>], input_trim_db: f64, polarity_invert: bool) {
    let mut factor = if input_trim_db.is_finite() && input_trim_db != 0.0 {
        db_to_gain(input_trim_db)
    } else {
        1.0
    };
    if polarity_invert {
        factor = -factor;
    }
    if (factor - 1.0).abs() <= 1e-15 {
        return;
    }
    for channel in signal.iter_mut() {
        for sample in channel.iter_mut() {
            *sample *= factor;
        }
    }
}

/// Half-length of the 31-tap Kaiser-windowed half-band FIR filter used for
/// 2x oversampled Natural Phase EQ (15 frames of causal latency at base rate).
const NATURAL_PHASE_LATENCY_FRAMES: usize = 15;

/// Cascaded equalizer state shared by tracks, buses, and real-time strips,
/// supporting Zero-Latency IIR, 2x-oversampled Natural Phase IIR, and
/// symmetric-FIR Linear Phase modes with full multichannel channel targeting.
struct EqState {
    channels: usize,
    sample_rate: u32,
    phase_mode: EqPhaseMode,
    high_pass: Vec<Biquad>,
    bands: Vec<Biquad>,
    band_targets: Vec<EqChannelTarget>,
    low_pass: Vec<Biquad>,
    /// Linear-phase symmetric FIR kernel(s) per target group: `(target, taps, history_per_channel)`.
    linear_kernels: Vec<(EqChannelTarget, Vec<f64>, Vec<Vec<f64>>)>,
    /// 2x oversampling half-band history for Natural Phase mode.
    nat_up_hist: Vec<Vec<f64>>,
    nat_down_hist: Vec<Vec<f64>>,
}

impl EqState {
    fn new(channels: usize) -> Self {
        EqState {
            channels,
            sample_rate: 48_000,
            phase_mode: EqPhaseMode::ZeroLatency,
            high_pass: Vec::new(),
            bands: Vec::new(),
            band_targets: Vec::new(),
            low_pass: Vec::new(),
            linear_kernels: Vec::new(),
            nat_up_hist: Vec::new(),
            nat_down_hist: Vec::new(),
        }
    }

    /// Causal latency introduced by this equalizer stage, in sample frames.
    fn latency_frames(&self) -> usize {
        match self.phase_mode {
            EqPhaseMode::ZeroLatency => 0,
            EqPhaseMode::NaturalPhase => {
                if self.has_active_filters() {
                    NATURAL_PHASE_LATENCY_FRAMES
                } else {
                    0
                }
            }
            EqPhaseMode::LinearPhase => self
                .linear_kernels
                .iter()
                .map(|(_, k, _)| k.len() / 2)
                .sum(),
        }
    }

    fn has_active_filters(&self) -> bool {
        !self.high_pass.is_empty()
            || !self.low_pass.is_empty()
            || self.bands.iter().any(|b| !b.is_unity_bypass())
    }

    fn apply(&mut self, settings: &EqSettings, channels: usize, sample_rate: u32) {
        let base_rate = sample_rate.max(1);
        self.sample_rate = base_rate;
        let phase_changed = self.phase_mode != settings.phase_mode;
        self.phase_mode = settings.phase_mode;
        if self.channels != channels || phase_changed {
            self.channels = channels;
            self.high_pass.clear();
            self.bands.clear();
            self.band_targets.clear();
            self.low_pass.clear();
            self.linear_kernels.clear();
            self.nat_up_hist = vec![vec![0.0; 31]; channels];
            self.nat_down_hist = vec![vec![0.0; 31]; channels];
        }

        let iir_rate = match settings.phase_mode {
            EqPhaseMode::NaturalPhase => base_rate as f64 * 2.0,
            _ => base_rate as f64,
        };

        // High-pass cascaded stages (supports 6..96 dB/oct, Brickwall, Fractional)
        let hp_coeffs: Vec<BiquadCoefficients> = settings
            .high_pass_hz
            .filter(|f| f.is_finite() && *f > 0.0)
            .map(|f| slope_high_pass_biquads(f, settings.high_pass_slope, iir_rate))
            .unwrap_or_default();
        self.high_pass
            .resize_with(hp_coeffs.len(), || Biquad::new(channels));
        for (stage, coeff) in self.high_pass.iter_mut().zip(hp_coeffs) {
            stage.set(coeff);
        }

        // Parametric bands — preserve filter memory when count matches
        self.bands
            .resize_with(settings.bands.len(), || Biquad::new(channels));
        self.band_targets.clear();
        for (stage, &band) in self.bands.iter_mut().zip(&settings.bands) {
            stage.set(band_coefficients(band, iir_rate));
            self.band_targets.push(band.channel);
        }

        // Low-pass cascaded stages
        let lp_coeffs: Vec<BiquadCoefficients> = settings
            .low_pass_hz
            .filter(|f| f.is_finite() && *f > 0.0)
            .map(|f| slope_low_pass_biquads(f, settings.low_pass_slope, iir_rate))
            .unwrap_or_default();
        self.low_pass
            .resize_with(lp_coeffs.len(), || Biquad::new(channels));
        for (stage, coeff) in self.low_pass.iter_mut().zip(lp_coeffs) {
            stage.set(coeff);
        }

        // Linear-phase FIR kernel synthesis (one symmetric kernel per distinct channel target)
        self.linear_kernels.clear();
        if settings.phase_mode == EqPhaseMode::LinearPhase {
            let taps = sanitize_linear_taps(settings.linear_phase_taps);
            let mut targets: Vec<EqChannelTarget> = Vec::new();
            let has_global = settings.high_pass_hz.is_some()
                || settings.low_pass_hz.is_some()
                || settings
                    .bands
                    .iter()
                    .any(|b| b.channel == EqChannelTarget::Stereo);
            if has_global {
                targets.push(EqChannelTarget::Stereo);
            }
            for band in &settings.bands {
                if band.channel != EqChannelTarget::Stereo && !targets.contains(&band.channel) {
                    targets.push(band.channel);
                }
            }
            for target in targets {
                let kernel = design_linear_phase_fir(settings, target, base_rate, taps);
                let is_impulse = kernel.len() == taps
                    && (kernel[taps / 2] - 1.0).abs() < 1e-6
                    && kernel
                        .iter()
                        .enumerate()
                        .all(|(i, &v)| i == taps / 2 || v.abs() < 1e-6);
                if !is_impulse {
                    let hist = vec![vec![0.0; taps.saturating_sub(1)]; channels];
                    self.linear_kernels.push((target, kernel, hist));
                }
            }
        }
    }

    fn process(
        &mut self,
        signal: &mut [Vec<f64>],
        already_ms: bool,
        tracker: Option<&ComputeDispatchTracker>,
    ) {
        if signal.is_empty() || signal[0].is_empty() {
            return;
        }
        let channels = signal.len();
        let frames = signal[0].len();
        match self.phase_mode {
            EqPhaseMode::ZeroLatency => {
                let started = Instant::now();
                let active = self.has_active_filters();
                self.process_iir(signal, already_ms);
                if active {
                    if let Some(t) = tracker {
                        t.record(OperationComputeReceipt {
                            operation: "biquad_eq",
                            executed_device: "cpu_simd".into(),
                            executed_engine: format!(
                                "multicore_cpu_{}",
                                disc_os_ffi::audio_simd::biquad_kernel(channels)
                            ),
                            precision: "f64",
                            bytes_processed: (channels * frames * std::mem::size_of::<f64>()) as u64,
                            transfer_bytes: 0,
                            execution_time_us: started.elapsed().as_micros().min(u128::from(u64::MAX))
                                as u64,
                        });
                    }
                }
            }
            EqPhaseMode::NaturalPhase => {
                if !self.has_active_filters() {
                    return;
                }
                let started = Instant::now();
                if self.nat_up_hist.len() != channels {
                    self.nat_up_hist = vec![vec![0.0; 31]; channels];
                    self.nat_down_hist = vec![vec![0.0; 31]; channels];
                }
                let hb = halfband_31_kernel();
                let mut over = vec![vec![0.0; frames * 2]; channels];
                for ch in 0..channels {
                    upsample_2x_halfband(&signal[ch], &mut self.nat_up_hist[ch], hb, &mut over[ch]);
                }
                self.process_iir(&mut over, already_ms);
                for ch in 0..channels {
                    downsample_2x_halfband(&over[ch], &mut self.nat_down_hist[ch], hb, &mut signal[ch]);
                }
                if let Some(t) = tracker {
                    t.record(OperationComputeReceipt {
                        operation: "natural_phase_eq",
                        executed_device: "cpu_simd".into(),
                        executed_engine: format!(
                            "multicore_cpu_{}",
                            disc_os_ffi::audio_simd::biquad_kernel(channels)
                        ),
                        precision: "f64",
                        bytes_processed: (channels * frames * 2 * std::mem::size_of::<f64>()) as u64,
                        transfer_bytes: 0,
                        execution_time_us: started.elapsed().as_micros().min(u128::from(u64::MAX))
                            as u64,
                    });
                }
            }
            EqPhaseMode::LinearPhase => {
                for (target, kernel, history) in &mut self.linear_kernels {
                    apply_fir_with_target(signal, *target, kernel, history, already_ms, tracker);
                }
            }
        }
    }

    fn process_iir(&mut self, signal: &mut [Vec<f64>], already_ms: bool) {
        for stage in &mut self.high_pass {
            stage.process(signal);
        }
        for (band, &target) in self.bands.iter_mut().zip(&self.band_targets) {
            if band.is_unity_bypass() {
                continue;
            }
            if target == EqChannelTarget::Stereo {
                band.process(signal);
            } else if signal.len() == 2
                && matches!(
                    target,
                    EqChannelTarget::Left
                        | EqChannelTarget::Right
                        | EqChannelTarget::Mid
                        | EqChannelTarget::Side
                )
            {
                let target_ch = match target {
                    EqChannelTarget::Left | EqChannelTarget::Mid => 0,
                    EqChannelTarget::Right | EqChannelTarget::Side => 1,
                    _ => unreachable!(),
                };
                let needs_transform =
                    matches!(target, EqChannelTarget::Mid | EqChannelTarget::Side) ^ already_ms;
                if !needs_transform {
                    for sample in signal[target_ch].iter_mut() {
                        *sample = band.process_sample(target_ch, *sample);
                    }
                } else {
                    let (left, right) = signal.split_at_mut(1);
                    let c0 = &mut left[0];
                    let c1 = &mut right[0];
                    let n = c0.len().min(c1.len());
                    let s = std::f64::consts::FRAC_1_SQRT_2;
                    for i in 0..n {
                        let a = (c0[i] + c1[i]) * s;
                        let b = (c0[i] - c1[i]) * s;
                        let (fa, fb) = if target_ch == 0 {
                            (band.process_sample(0, a), b)
                        } else {
                            (a, band.process_sample(1, b))
                        };
                        c0[i] = (fa + fb) * s;
                        c1[i] = (fa - fb) * s;
                    }
                }
            } else {
                for ch_idx in target.matching_channels(signal.len()) {
                    for sample in signal[ch_idx].iter_mut() {
                        *sample = band.process_sample(ch_idx, *sample);
                    }
                }
            }
        }
        for stage in &mut self.low_pass {
            stage.process(signal);
        }
    }
}

/// One track: its settings and the state its chain carries between calls.
struct Track {
    settings: TrackSettings,
    eq_state: EqState,
    dynamic_eq: Vec<DynamicEqBandState>,
    spectral_dynamic_eq: Option<SpectralDynamicEqState>,
    gate: Option<GateState>,
    transient_shaper: Option<TransientShaperState>,
    multiband: Option<MultibandState>,
    compressor: Option<CompressorState>,
    sidechain: Option<SidechainState>,
    de_esser: Option<DeEsserState>,
    plugins: Vec<PluginSlotState>,
    peak_db: f64,
    rms_db: f64,
    gate_reduction_db: f64,
    compressor_reduction_db: f64,
    sidechain_reduction_db: f64,
    de_esser_reduction_db: f64,
}

impl Track {
    fn new(settings: &TrackSettings, sample_rate: u32) -> Result<Self, MixerError> {
        let mut track = Track {
            settings: settings.clone(),
            eq_state: EqState::new(settings.channels),
            dynamic_eq: Vec::new(),
            spectral_dynamic_eq: None,
            gate: None,
            transient_shaper: None,
            multiband: None,
            compressor: None,
            sidechain: None,
            de_esser: None,
            plugins: Vec::new(),
            peak_db: -240.0,
            rms_db: -240.0,
            gate_reduction_db: 0.0,
            compressor_reduction_db: 0.0,
            sidechain_reduction_db: 0.0,
            de_esser_reduction_db: 0.0,
        };
        track.apply(settings, sample_rate)?;
        Ok(track)
    }

    /// Total causal latency introduced by this track's DSP chain (EQ phase mode,
    /// gate lookahead, and active insert plugins), in frames.
    fn latency_frames(&self) -> usize {
        self.eq_state.latency_frames()
            + self.gate.as_ref().map(|g| g.lookahead_frames).unwrap_or(0)
            + self
                .plugins
                .iter()
                .filter(|p| !p.settings.bypass)
                .map(PluginSlotState::latency_frames)
                .sum::<usize>()
    }

    /// Takes the settings and updates the chain around them, preserving filter
    /// state on unchanged bands.
    fn apply(&mut self, settings: &TrackSettings, sample_rate: u32) -> Result<(), MixerError> {
        let mut built_plugins = Vec::with_capacity(settings.plugins.len());
        for slot in &settings.plugins {
            built_plugins.push(PluginSlotState::new(slot, settings.channels, sample_rate)?);
        }
        self.eq_state
            .apply(&settings.eq, settings.channels, sample_rate);
        self.dynamic_eq = settings
            .dynamic_eq
            .iter()
            .map(|band| DynamicEqBandState::new(band, settings.channels, sample_rate))
            .collect();
        self.spectral_dynamic_eq = if settings.spectral_dynamic_eq.is_empty() {
            None
        } else {
            Some(SpectralDynamicEqState::new(
                &settings.spectral_dynamic_eq,
                settings.channels,
                sample_rate,
            ))
        };
        self.gate = settings
            .gate
            .map(|gate| GateState::new(&gate, settings.channels, sample_rate));
        self.transient_shaper = settings
            .transient_shaper
            .map(|ts| TransientShaperState::new(&ts, settings.channels, sample_rate));
        self.multiband = settings
            .multiband
            .map(|mb| MultibandState::new(&mb, settings.channels, sample_rate));
        self.compressor = settings
            .compressor
            .map(|compressor| CompressorState::new(&compressor, settings.channels, sample_rate));
        self.sidechain = settings
            .effective_sidechain()
            .map(|sidechain| SidechainState::new(&sidechain, settings.channels, sample_rate));
        self.de_esser = settings
            .de_esser
            .map(|de_esser| DeEsserState::new(&de_esser, settings.channels, sample_rate));
        self.plugins = built_plugins;
        Ok(())
    }
}

/// One bus: its settings and optional per-bus DSP rack, plugins, and Aux FX state.
struct Bus {
    settings: BusSettings,
    eq_state: Option<EqState>,
    dynamic_eq: Vec<DynamicEqBandState>,
    spectral_dynamic_eq: Option<SpectralDynamicEqState>,
    transient_shaper: Option<TransientShaperState>,
    multiband: Option<MultibandState>,
    compressor: Option<CompressorState>,
    limiter: Option<LimiterState>,
    aux_fx: Option<AuxFxState>,
    plugins: Vec<PluginSlotState>,
}

impl Bus {
    fn new(settings: BusSettings, sample_rate: u32) -> Result<Self, MixerError> {
        let mut bus = Bus {
            settings,
            eq_state: None,
            dynamic_eq: Vec::new(),
            spectral_dynamic_eq: None,
            transient_shaper: None,
            multiband: None,
            compressor: None,
            limiter: None,
            aux_fx: None,
            plugins: Vec::new(),
        };
        bus.rebuild(sample_rate)?;
        Ok(bus)
    }

    fn latency_frames(&self) -> usize {
        self.eq_state
            .as_ref()
            .map(EqState::latency_frames)
            .unwrap_or(0)
            + self
                .plugins
                .iter()
                .filter(|p| !p.settings.bypass)
                .map(PluginSlotState::latency_frames)
                .sum::<usize>()
    }

    fn rebuild(&mut self, sample_rate: u32) -> Result<(), MixerError> {
        let channels = self.settings.channels.max(1);
        let mut built_plugins = Vec::with_capacity(self.settings.plugins.len());
        for slot in &self.settings.plugins {
            built_plugins.push(PluginSlotState::new(slot, channels, sample_rate)?);
        }
        self.eq_state = self.settings.eq.as_ref().map(|eq| {
            let mut state = EqState::new(channels);
            state.apply(eq, channels, sample_rate);
            state
        });
        self.dynamic_eq = self
            .settings
            .dynamic_eq
            .iter()
            .map(|band| DynamicEqBandState::new(band, channels, sample_rate))
            .collect();
        self.spectral_dynamic_eq = if self.settings.spectral_dynamic_eq.is_empty() {
            None
        } else {
            Some(SpectralDynamicEqState::new(
                &self.settings.spectral_dynamic_eq,
                channels,
                sample_rate,
            ))
        };
        self.transient_shaper = self
            .settings
            .transient_shaper
            .map(|ts| TransientShaperState::new(&ts, channels, sample_rate));
        self.multiband = self
            .settings
            .multiband
            .map(|mb| MultibandState::new(&mb, channels, sample_rate));
        self.compressor = self
            .settings
            .compressor
            .map(|comp| CompressorState::new(&comp, channels, sample_rate));
        self.limiter = self
            .settings
            .limiter
            .map(|lim| LimiterState::new(lim, channels, sample_rate));
        self.aux_fx = self
            .settings
            .aux_fx
            .map(|fx| AuxFxState::new(&fx, channels, sample_rate));
        self.plugins = built_plugins;
        Ok(())
    }
}

/// Real-time streaming audio DSP strip sharing the exact rack primitives used
/// by [`Mixer`]. All scratch buffers, sidechain key detectors, and causal
/// lookahead true-peak limiter ring buffers are pre-allocated on construction
/// for zero-subprocess, zero-allocation steady-state per-chunk processing.
pub struct RealTimeStrip {
    sample_rate: u32,
    channels: usize,
    input_trim_db: f64,
    polarity_invert: bool,
    stereo_width: f64,
    mid_side: bool,
    eq_state: EqState,
    dynamic_eq: Vec<DynamicEqBandState>,
    spectral_dynamic_eq: Option<SpectralDynamicEqState>,
    gate: Option<GateState>,
    transient_shaper: Option<TransientShaperState>,
    multiband: Option<MultibandState>,
    compressor: Option<CompressorState>,
    sidechain: Option<SidechainState>,
    de_esser: Option<DeEsserState>,
    plugins: Vec<PluginSlotState>,
    limiter: Option<StreamingLimiterState>,
    scratch_signal: Vec<Vec<f64>>,
}

impl RealTimeStrip {
    /// Build a live streaming DSP strip from track settings and an optional
    /// causal streaming true-peak lookahead limiter.
    pub fn new(
        settings: &TrackSettings,
        limiter: Option<LimiterSettings>,
        sample_rate: u32,
    ) -> Self {
        let rate = sample_rate.max(1);
        let channels = settings.channels.max(1);
        let mut eq_state = EqState::new(channels);
        eq_state.apply(&settings.eq, channels, rate);
        let scratch_signal = (0..channels).map(|_| Vec::with_capacity(4096)).collect();
        let plugins: Vec<PluginSlotState> = settings
            .plugins
            .iter()
            .filter_map(|slot| PluginSlotState::new(slot, channels, rate).ok())
            .collect();
        RealTimeStrip {
            sample_rate: rate,
            channels,
            input_trim_db: settings.input_trim_db,
            polarity_invert: settings.polarity_invert,
            stereo_width: settings.stereo_width,
            mid_side: settings.mid_side,
            eq_state,
            dynamic_eq: settings
                .dynamic_eq
                .iter()
                .map(|b| DynamicEqBandState::new(b, channels, rate))
                .collect(),
            spectral_dynamic_eq: if settings.spectral_dynamic_eq.is_empty() {
                None
            } else {
                Some(SpectralDynamicEqState::new(
                    &settings.spectral_dynamic_eq,
                    channels,
                    rate,
                ))
            },
            gate: settings
                .gate
                .map(|g| GateState::new(&g, channels, rate)),
            transient_shaper: settings
                .transient_shaper
                .map(|ts| TransientShaperState::new(&ts, channels, rate)),
            multiband: settings
                .multiband
                .map(|mb| MultibandState::new(&mb, channels, rate)),
            compressor: settings
                .compressor
                .map(|c| CompressorState::new(&c, channels, rate)),
            sidechain: settings
                .effective_sidechain()
                .map(|s| SidechainState::new(&s, channels, rate)),
            de_esser: settings
                .de_esser
                .map(|d| DeEsserState::new(&d, channels, rate)),
            plugins,
            limiter: limiter.map(|l| StreamingLimiterState::new(l, channels, rate)),
            scratch_signal,
        }
    }

    /// Total causal lookahead latency of this streaming strip, in frames.
    pub fn latency_frames(&self) -> usize {
        self.eq_state.latency_frames()
            + self.gate.as_ref().map(|g| g.lookahead_frames).unwrap_or(0)
            + self
                .plugins
                .iter()
                .filter(|p| !p.settings.bypass)
                .map(PluginSlotState::latency_frames)
                .sum::<usize>()
            + self.limiter.as_ref().map(|l| l.latency_frames()).unwrap_or(0)
    }

    /// Process one interleaved buffer in place (samples in `[-1.0, 1.0]`),
    /// optionally ducked by a continuous streaming sidechain key buffer of the
    /// same frame count. Performs zero heap allocations when `frames <= 4096`
    /// (or after any larger chunk has expanded the internal scratch capacity).
    pub fn process_interleaved(
        &mut self,
        interleaved: &mut [f64],
        key_interleaved: Option<&[f64]>,
    ) {
        let channels = self.channels;
        let frames = interleaved.len() / channels;
        if frames == 0 {
            return;
        }
        for ch_buf in &mut self.scratch_signal {
            ch_buf.resize(frames, 0.0);
        }
        for frame in 0..frames {
            for ch in 0..channels {
                self.scratch_signal[ch][frame] = interleaved[frame * channels + ch];
            }
        }
        apply_input_stage(&mut self.scratch_signal, self.input_trim_db, self.polarity_invert);
        let already_ms = self.mid_side && channels == 2;
        if already_ms {
            encode_mid_side(&mut self.scratch_signal);
        }
        self.eq_state.process(&mut self.scratch_signal, already_ms, None);
        for dyn_band in &mut self.dynamic_eq {
            dyn_band.process(&mut self.scratch_signal, already_ms);
        }
        if let Some(spectral) = &mut self.spectral_dynamic_eq {
            spectral.process(&mut self.scratch_signal, already_ms);
        }
        if let Some(gate) = &mut self.gate {
            let _ = gate.process(&mut self.scratch_signal);
        }
        if let Some(ts) = &mut self.transient_shaper {
            ts.process(&mut self.scratch_signal);
        }
        if let Some(mb) = &mut self.multiband {
            let _ = mb.process(&mut self.scratch_signal);
        }
        if let Some(compressor) = &mut self.compressor {
            let _ = compressor.process(&mut self.scratch_signal);
        }
        if let (Some(sidechain), Some(key_buf)) = (&mut self.sidechain, key_interleaved) {
            let _ = sidechain.process_streaming(&mut self.scratch_signal, key_buf);
        }
        if let Some(de_esser) = &mut self.de_esser {
            let _ = de_esser.process(&mut self.scratch_signal);
        }
        for plugin in &mut self.plugins {
            plugin.process(&mut self.scratch_signal, self.sample_rate);
        }
        if self.mid_side && channels == 2 {
            decode_mid_side(&mut self.scratch_signal);
        }
        apply_stereo_width(&mut self.scratch_signal, self.stereo_width, None, self.sample_rate);
        if let Some(limiter) = &mut self.limiter {
            let _ = limiter.process(&mut self.scratch_signal);
        }
        for frame in 0..frames {
            for ch in 0..channels {
                interleaved[frame * channels + ch] = self.scratch_signal[ch][frame];
            }
        }
    }
}

/// The studio mixer.
pub struct Mixer {
    sample_rate: u32,
    tracks: Vec<Track>,
    buses: Vec<Bus>,
    vca_groups: Vec<VcaGroupSettings>,
    pdc_tails: std::collections::BTreeMap<(u8, usize, usize), Vec<Vec<f64>>>,
    monitor_limiter: Option<LimiterSettings>,
    output_limiter: Option<LimiterSettings>,
    monitor_limiter_state: LimiterState,
    output_limiter_state: LimiterState,
    monitor_meter: LoudnessMeter,
    output_meter: LoudnessMeter,
    resource_mode: Option<crate::memory_budget::ResourceMode>,
    compute_policy: ComputePolicy,
}

impl Mixer {
    /// A desk at a sample rate.
    pub fn new(sample_rate: u32) -> Self {
        let settings = LimiterSettings::default();
        Mixer {
            sample_rate: sample_rate.max(1),
            tracks: Vec::new(),
            buses: Vec::new(),
            vca_groups: Vec::new(),
            pdc_tails: std::collections::BTreeMap::new(),
            monitor_limiter: None,
            output_limiter: None,
            monitor_limiter_state: LimiterState::new(settings, 1, sample_rate),
            output_limiter_state: LimiterState::new(settings, 1, sample_rate),
            monitor_meter: LoudnessMeter::new(1, sample_rate),
            output_meter: LoudnessMeter::new(1, sample_rate),
            resource_mode: None,
            compute_policy: ComputePolicy::default(),
        }
    }

    /// Overrides the R16 resource mode for this desk. Without an override the
    /// desk follows the active shared budget policy.
    pub fn set_resource_mode(&mut self, mode: crate::memory_budget::ResourceMode) {
        self.resource_mode = Some(mode);
    }

    /// Configure heterogeneous accelerator selection and opt-out rules for this desk.
    pub fn set_compute_policy(&mut self, policy: ComputePolicy) {
        self.compute_policy = policy;
    }

    /// Active heterogeneous compute policy for this desk.
    pub fn compute_policy(&self) -> &ComputePolicy {
        &self.compute_policy
    }

    /// The compute topology and memory ceiling this desk works under.
    pub fn topology(&self) -> MixerTopology {
        match self.resource_mode {
            Some(mode) => MixerTopology::for_policy(&crate::memory_budget::policy_for(mode)),
            None => MixerTopology::discover(),
        }
    }

    /// The sample rate the desk runs at.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The number of tracks the desk holds.
    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }

    /// The number of buses the desk holds.
    pub fn bus_count(&self) -> usize {
        self.buses.len()
    }

    /// The number of VCA groups the desk holds.
    pub fn vca_group_count(&self) -> usize {
        self.vca_groups.len()
    }

    /// Adds a VCA fader group and returns its index.
    pub fn add_vca_group(&mut self, settings: VcaGroupSettings) -> usize {
        self.vca_groups.push(settings);
        self.vca_groups.len() - 1
    }

    /// Replaces the settings of a VCA fader group.
    pub fn set_vca_group(
        &mut self,
        index: usize,
        settings: VcaGroupSettings,
    ) -> Result<(), MixerError> {
        let group = self
            .vca_groups
            .get_mut(index)
            .ok_or(MixerError::InvalidSetting {
                field: "vca_group",
                reason: "unknown VCA group index",
            })?;
        *group = settings;
        Ok(())
    }

    /// The settings of a track.
    pub fn track_settings(&self, index: usize) -> Result<&TrackSettings, MixerError> {
        self.tracks
            .get(index)
            .map(|track| &track.settings)
            .ok_or(MixerError::UnknownTrack { index })
    }

    /// Replaces the settings of a track.
    pub fn set_track_settings(
        &mut self,
        index: usize,
        settings: TrackSettings,
    ) -> Result<(), MixerError> {
        if settings.channels == 0 {
            return Err(MixerError::InvalidSetting {
                field: "track channels",
                reason: "a track carries at least one channel",
            });
        }
        let track = self
            .tracks
            .get_mut(index)
            .ok_or(MixerError::UnknownTrack { index })?;
        track.apply(&settings, self.sample_rate)?;
        track.settings = settings;
        Ok(())
    }

    /// The settings of a bus.
    pub fn bus_settings(&self, index: usize) -> Result<&BusSettings, MixerError> {
        self.buses
            .get(index)
            .map(|bus| &bus.settings)
            .ok_or(MixerError::UnknownBus { index })
    }

    /// Replaces the settings of a bus.
    pub fn set_bus_settings(
        &mut self,
        index: usize,
        mut settings: BusSettings,
    ) -> Result<(), MixerError> {
        if let Some(layout) = settings.layout {
            settings.channels = layout.channels();
        }
        if settings.channels == 0 {
            return Err(MixerError::InvalidSetting {
                field: "bus channels",
                reason: "a bus carries at least one channel",
            });
        }
        let bus = self
            .buses
            .get_mut(index)
            .ok_or(MixerError::UnknownBus { index })?;
        bus.settings = settings;
        bus.rebuild(self.sample_rate)?;
        Ok(())
    }

    /// Adds a track and returns its index.
    pub fn add_track(&mut self, settings: TrackSettings) -> Result<usize, MixerError> {
        if settings.channels == 0 {
            return Err(MixerError::InvalidSetting {
                field: "track channels",
                reason: "a track carries at least one channel",
            });
        }
        self.tracks.push(Track::new(&settings, self.sample_rate)?);
        Ok(self.tracks.len() - 1)
    }

    /// Adds a bus and returns its index.
    pub fn add_bus(&mut self, mut settings: BusSettings) -> Result<usize, MixerError> {
        if let Some(layout) = settings.layout {
            settings.channels = layout.channels();
        }
        if settings.channels == 0 {
            return Err(MixerError::InvalidSetting {
                field: "bus channels",
                reason: "a bus carries at least one channel",
            });
        }
        self.buses.push(Bus::new(settings, self.sample_rate)?);
        Ok(self.buses.len() - 1)
    }

    /// Puts a limiter on the monitor mix.
    pub fn set_monitor_limiter(&mut self, settings: Option<LimiterSettings>) {
        self.monitor_limiter = settings;
    }

    /// Puts a limiter on the program mix.
    pub fn set_output_limiter(&mut self, settings: Option<LimiterSettings>) {
        self.output_limiter = settings;
    }

    /// Mixes one block of every source and returns the two mixes.
    ///
    /// The sources are the tracks in order. A track without a source plays
    /// silence. Every source must carry the channel count its track expects
    /// and the same number of frames as the other sources.
    pub fn mix(&mut self, sources: &[Block]) -> Result<MixReport, MixerError> {
        if sources.len() > self.tracks.len() {
            return Err(MixerError::TooManyInputs {
                found: sources.len(),
                tracks: self.tracks.len(),
            });
        }
        let frames = sources.first().map(|block| block.frames()).unwrap_or(0);
        for (index, source) in sources.iter().enumerate() {
            let expected = self.tracks[index].settings.channels;
            if source.channels() != expected {
                return Err(MixerError::ChannelMismatch {
                    track: index,
                    expected,
                    found: source.channels(),
                });
            }
            if source.frames() != frames {
                return Err(MixerError::LengthMismatch {
                    track: index,
                    expected: frames,
                    found: source.frames(),
                });
            }
        }
        for track in &self.tracks {
            for route in &track.settings.routes {
                if route.bus >= self.buses.len() {
                    return Err(MixerError::UnknownBus { index: route.bus });
                }
            }
            if let Some(vca_idx) = track.settings.vca_group {
                if vca_idx >= self.vca_groups.len() {
                    return Err(MixerError::InvalidSetting {
                        field: "vca_group",
                        reason: "unknown VCA group index",
                    });
                }
            }
            if let Some(sidechain) = track.settings.effective_sidechain() {
                if sidechain.source_track >= self.tracks.len() {
                    return Err(MixerError::UnknownTrack {
                        index: sidechain.source_track,
                    });
                }
            }
        }
        for (bus_idx, bus) in self.buses.iter().enumerate() {
            for route in &bus.settings.routes {
                if route.bus >= self.buses.len() {
                    return Err(MixerError::UnknownBus { index: route.bus });
                }
                if route.bus == bus_idx {
                    return Err(MixerError::InvalidSetting {
                        field: "buses",
                        reason: "bus routing contains a cycle",
                    });
                }
            }
        }

        let mix_started = Instant::now();
        let compute_tracker = ComputeDispatchTracker::new(is_gpu_dispatch_allowed(&self.compute_policy));

        // Compute topological layers for bus-to-bus submix and Aux FX routing,
        // rejecting any directed cycle cleanly.
        let bus_count = self.buses.len();
        let topo_levels = topological_bus_levels(&self.buses)?;

        // Compute automatic Plugin Delay Compensation (PDC) latencies across
        // tracks and cascaded buses (including Linear/Natural Phase EQ, gate
        // lookahead, and active plugins) so parallel paths sum phase-aligned.
        let track_latencies: Vec<usize> = self
            .tracks
            .iter()
            .map(Track::latency_frames)
            .collect();
        let mut bus_arrival_latencies = vec![0usize; bus_count];
        let mut bus_exit_latencies = vec![0usize; bus_count];
        for level in &topo_levels {
            for &b in level {
                let mut arrival = 0usize;
                for (t_idx, track) in self.tracks.iter().enumerate() {
                    if track.settings.routes.iter().any(|r| r.bus == b) {
                        arrival = arrival.max(track_latencies[t_idx]);
                    }
                }
                for (u_idx, upstream) in self.buses.iter().enumerate() {
                    if upstream.settings.routes.iter().any(|r| r.bus == b) {
                        arrival = arrival.max(bus_exit_latencies[u_idx]);
                    }
                }
                bus_arrival_latencies[b] = arrival;
                bus_exit_latencies[b] = arrival + self.buses[b].latency_frames();
            }
        }

        // The keys are measured first: a key is the source of another track,
        // taken before that track's own chain touches it, aligned with any
        // pre-sidechain lookahead latency on the ducked track.
        let keys = self.measure_keys(sources, frames, &track_latencies);

        // Every track is processed on its own. The tracks are independent, so
        // they are spread over the admitted workers.
        let (signals, track_workers_admitted) =
            self.process_tracks(sources, &keys, frames, &compute_tracker);

        // Evaluate buses in topological layers so upstream submix and Aux FX
        // buses finish before downstream buses they feed, while parallelizing
        // independent buses within each layer across admitted CPU workers.
        let mut bus_signals: Vec<Vec<Vec<f64>>> = (0..bus_count)
            .map(|b| vec![vec![0.0; frames]; self.buses[b].settings.channels])
            .collect();
        let mut bus_pre_fader_signals: Vec<Option<Vec<Vec<f64>>>> = vec![None; bus_count];
        let mut bus_levels: Vec<Option<BusLevel>> = vec![None; bus_count];
        let topology = self.topology();
        let sample_rate = self.sample_rate;
        let inv_rate = 1.0 / sample_rate.max(1) as f64;
        let mut bus_workers_admitted = 0usize;

        for level in &topo_levels {
            for &b in level {
                let arrival = bus_arrival_latencies[b];
                accumulate_bus_with_pdc(
                    b,
                    &mut bus_signals[b],
                    &self.buses[b].settings,
                    &self.tracks,
                    &self.vca_groups,
                    &signals,
                    &track_latencies,
                    arrival,
                    &mut self.pdc_tails,
                    frames,
                    sample_rate,
                );
                // Also accumulate any upstream buses (submix / Aux returns / bed-to-monitor
                // spatial fold-down) routed into bus `b`.
                for u in 0..bus_count {
                    if u == b {
                        continue;
                    }
                    let u_settings = &self.buses[u].settings;
                    let pad = arrival.saturating_sub(bus_exit_latencies[u]);
                    let has_pre = u_settings
                        .routes
                        .iter()
                        .any(|r| r.bus == b && r.tap == Tap::PreFader);
                    let has_post = u_settings
                        .routes
                        .iter()
                        .any(|r| r.bus == b && r.tap == Tap::PostFader)
                        && (!u_settings.mute || pad > 0);
                    if !has_pre && !has_post {
                        continue;
                    }
                    let post_upstream_sig = if has_post {
                        Some(if pad > 0 {
                            let tail = self
                                .pdc_tails
                                .entry((1, u, b))
                                .or_insert_with(|| vec![vec![0.0; pad]; u_settings.channels]);
                            apply_pdc_delay(&bus_signals[u], tail, pad, frames)
                        } else {
                            bus_signals[u].clone()
                        })
                    } else {
                        None
                    };
                    let pre_upstream_sig = if has_pre {
                        let raw_pre = bus_pre_fader_signals[u]
                            .as_ref()
                            .unwrap_or(&bus_signals[u]);
                        Some(if pad > 0 {
                            let tail = self
                                .pdc_tails
                                .entry((4, u, b))
                                .or_insert_with(|| vec![vec![0.0; pad]; u_settings.channels]);
                            apply_pdc_delay(raw_pre, tail, pad, frames)
                        } else {
                            raw_pre.clone()
                        })
                    } else {
                        None
                    };
                    let send_auto = u_settings.automation.iter().find(|l| {
                        l.target == AutomationTarget::SendLevelDb { bus: b } && !l.points.is_empty()
                    });
                    let dst_settings = &self.buses[b].settings;
                    let dst_ch = dst_settings.channels;
                    let src_layout = u_settings
                        .layout
                        .or_else(|| SpeakerLayout::from_channels(u_settings.channels));
                    let dst_layout = dst_settings
                        .layout
                        .or_else(|| SpeakerLayout::from_channels(dst_ch));
                    let needs_layout_convert = match (src_layout, dst_layout) {
                        (Some(sl), Some(dl)) => {
                            sl != dl || dst_settings.downmix.is_some()
                        }
                        _ => false,
                    };
                    for route in &u_settings.routes {
                        if route.bus != b {
                            continue;
                        }
                        let upstream_sig = match route.tap {
                            Tap::PreFader => match pre_upstream_sig.as_ref() {
                                Some(sig) => sig,
                                None => continue,
                            },
                            Tap::PostFader => match post_upstream_sig.as_ref() {
                                Some(sig) => sig,
                                None => continue,
                            },
                        };
                        let converted_storage;
                        let feed_sig: &[Vec<f64>] = if needs_layout_convert {
                            if let (Some(sl), Some(dl)) = (src_layout, dst_layout) {
                                converted_storage = convert_layout(
                                    upstream_sig,
                                    sl,
                                    dl,
                                    dst_settings.downmix.unwrap_or_default(),
                                    sample_rate,
                                );
                                &converted_storage
                            } else {
                                upstream_sig
                            }
                        } else {
                            upstream_sig
                        };
                        let src_ch = feed_sig.len();
                        if let Some(lane) = send_auto {
                            for frame in 0..frames {
                                let send_db = lane
                                    .evaluate(frame as f64 * inv_rate)
                                    .unwrap_or(route.level_db);
                                let gain = db_to_gain(send_db);
                                if gain == 0.0 {
                                    continue;
                                }
                                place_into(
                                    &mut bus_signals[b],
                                    frame,
                                    feed_sig,
                                    src_ch,
                                    dst_ch,
                                    0.0,
                                    gain,
                                );
                            }
                        } else {
                            let gain = db_to_gain(route.level_db);
                            if gain == 0.0 {
                                continue;
                            }
                            if src_ch == dst_ch {
                                for c in 0..dst_ch {
                                    disc_os_ffi::audio_simd::scale_accumulate(
                                        &mut bus_signals[b][c],
                                        &feed_sig[c],
                                        gain,
                                    );
                                }
                            } else {
                                for frame in 0..frames {
                                    place_into(
                                        &mut bus_signals[b],
                                        frame,
                                        feed_sig,
                                        src_ch,
                                        dst_ch,
                                        0.0,
                                        gain,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            // Run per-bus DSP racks & metering for all buses in this layer in parallel.
            let layer_bytes = frames
                .saturating_mul(
                    level
                        .iter()
                        .map(|&b| self.buses[b].settings.channels)
                        .sum::<usize>(),
                )
                .saturating_mul(std::mem::size_of::<f64>() * 2);
            let workers = if frames == 0 || level.is_empty() {
                0
            } else {
                topology.workers(level.len(), layer_bytes).max(1)
            };
            let chunk_size = if workers == 0 {
                1
            } else {
                level.len().div_ceil(workers).max(1)
            };

            // Temporarily extract the buses and signals belonging to this layer
            // so `thread::scope` can process each bus mutably with zero unsafe code.
            let mut layer_items: Vec<(usize, Option<Bus>, Vec<Vec<f64>>)> = level
                .iter()
                .map(|&b| {
                    let placeholder =
                        Bus::new(BusSettings::default(), sample_rate).expect("default bus");
                    let bus = std::mem::replace(&mut self.buses[b], placeholder);
                    let sig = std::mem::take(&mut bus_signals[b]);
                    (b, Some(bus), sig)
                })
                .collect();

            let mut completed_levels: Vec<(usize, BusLevel, Option<Vec<Vec<f64>>>)> =
                Vec::with_capacity(level.len());
            if workers > 0 {
                let actual_spawned = layer_items.chunks_mut(chunk_size).len();
                bus_workers_admitted = bus_workers_admitted.max(actual_spawned);
                let tracker_ref = &compute_tracker;
                thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(actual_spawned);
                    for chunk in layer_items.chunks_mut(chunk_size) {
                        handles.push(scope.spawn(move || {
                            let mut out = Vec::with_capacity(chunk.len());
                            for (b_idx, bus_slot, signal) in chunk.iter_mut() {
                                let bus = bus_slot.as_mut().expect("bus present");
                                let (level_report, pre_fader_sig) =
                                    process_bus_dsp(bus, signal, frames, sample_rate, Some(tracker_ref));
                                out.push((*b_idx, level_report, pre_fader_sig));
                            }
                            out
                        }));
                    }
                    for handle in handles {
                        completed_levels.extend(handle.join().expect("a bus worker finished"));
                    }
                });
            }

            for (b_idx, bus_slot, sig) in layer_items {
                self.buses[b_idx] = bus_slot.expect("bus present");
                bus_signals[b_idx] = sig;
            }
            for (b_idx, lvl, pre_sig) in completed_levels {
                bus_levels[b_idx] = Some(lvl);
                bus_pre_fader_signals[b_idx] = pre_sig;
            }
        }

        let bus_levels: Vec<BusLevel> = bus_levels
            .into_iter()
            .map(|entry| entry.unwrap_or_default())
            .collect();

        let track_reductions: Vec<TrackReduction> = self
            .tracks
            .iter()
            .map(|track| TrackReduction {
                name: track.settings.name.clone(),
                peak_db: track.peak_db,
                rms_db: track.rms_db,
                gate_reduction_db: track.gate_reduction_db,
                compressor_reduction_db: track.compressor_reduction_db,
                sidechain_reduction_db: track.sidechain_reduction_db,
                de_esser_reduction_db: track.de_esser_reduction_db,
            })
            .collect();

        let mut plugin_reports = Vec::new();
        for track in &self.tracks {
            for plugin in &track.plugins {
                plugin_reports.push(plugin.report(&format!("track:{}", track.settings.name)));
            }
        }
        for bus in &self.buses {
            for plugin in &bus.plugins {
                plugin_reports.push(plugin.report(&format!("bus:{}", bus.settings.name)));
            }
        }

        // The two final mixes collect their destination buses with cross-bus PDC alignment.
        let monitor_channels = self
            .buses
            .iter()
            .filter(|bus| bus.settings.destination == Destination::Monitor)
            .map(|bus| bus.settings.channels)
            .max()
            .unwrap_or(0);
        let output_channels = self
            .buses
            .iter()
            .filter(|bus| bus.settings.destination == Destination::Output)
            .map(|bus| bus.settings.channels)
            .max()
            .unwrap_or(0);
        let spatial_output_layout = self
            .buses
            .iter()
            .filter(|bus| bus.settings.destination == Destination::Output)
            .find_map(|bus| bus.settings.layout)
            .or_else(|| SpeakerLayout::from_channels(output_channels));
        let spatial_monitor_layout = self
            .buses
            .iter()
            .filter(|bus| bus.settings.destination == Destination::Monitor)
            .find_map(|bus| bus.settings.layout)
            .or_else(|| SpeakerLayout::from_channels(monitor_channels));
        let max_monitor_latency = self
            .buses
            .iter()
            .enumerate()
            .filter(|(_, bus)| bus.settings.destination == Destination::Monitor)
            .map(|(idx, _)| bus_exit_latencies[idx])
            .max()
            .unwrap_or(0);
        let max_output_latency = self
            .buses
            .iter()
            .enumerate()
            .filter(|(_, bus)| bus.settings.destination == Destination::Output)
            .map(|(idx, _)| bus_exit_latencies[idx])
            .max()
            .unwrap_or(0);
        let mut monitor_inputs: Vec<Vec<Vec<f64>>> = Vec::new();
        let mut output_inputs: Vec<Vec<Vec<f64>>> = Vec::new();
        for (index, bus) in self.buses.iter().enumerate() {
            match bus.settings.destination {
                Destination::Monitor => {
                    let pad = max_monitor_latency.saturating_sub(bus_exit_latencies[index]);
                    if pad > 0 {
                        let tail = self
                            .pdc_tails
                            .entry((2, index, 0))
                            .or_insert_with(|| vec![vec![0.0; pad]; bus.settings.channels]);
                        monitor_inputs.push(apply_pdc_delay(&bus_signals[index], tail, pad, frames));
                    } else {
                        monitor_inputs.push(bus_signals[index].clone());
                    }
                }
                Destination::Output => {
                    let pad = max_output_latency.saturating_sub(bus_exit_latencies[index]);
                    if pad > 0 {
                        let tail = self
                            .pdc_tails
                            .entry((3, index, 0))
                            .or_insert_with(|| vec![vec![0.0; pad]; bus.settings.channels]);
                        output_inputs.push(apply_pdc_delay(&bus_signals[index], tail, pad, frames));
                    } else {
                        output_inputs.push(bus_signals[index].clone());
                    }
                }
                Destination::Submix | Destination::Aux => {}
            }
        }
        let mut monitor =
            sum_destination_buses(&monitor_inputs, monitor_channels, frames, &compute_tracker);
        let mut output =
            sum_destination_buses(&output_inputs, output_channels, frames, &compute_tracker);

        // Each mix carries its own limiter and its own meters.
        let lim_started = Instant::now();
        let (monitor_gain_reduction_db, mon_lim_workers) =
            self.apply_limiter(Destination::Monitor, &mut monitor);
        let (output_gain_reduction_db, out_lim_workers) =
            self.apply_limiter(Destination::Output, &mut output);
        let limiter_workers_admitted = mon_lim_workers.max(out_lim_workers);
        self.monitor_meter
            .ensure(monitor_channels, self.sample_rate);
        self.output_meter.ensure(output_channels, self.sample_rate);
        self.monitor_meter.feed(&monitor);
        self.output_meter.feed(&output);
        if frames > 0 && (monitor_channels > 0 || output_channels > 0) {
            compute_tracker.record(OperationComputeReceipt {
                operation: "true_peak_and_loudness",
                executed_device: "cpu_simd".into(),
                executed_engine: format!(
                    "multicore_cpu_{}",
                    disc_os_ffi::audio_simd::dot25_kernel()
                ),
                precision: "f64",
                bytes_processed: ((monitor_channels + output_channels)
                    * frames
                    * std::mem::size_of::<f64>()) as u64,
                transfer_bytes: 0,
                execution_time_us: lim_started.elapsed().as_micros().min(u128::from(u64::MAX))
                    as u64,
            });
        }

        let active_workers = track_workers_admitted
            .max(bus_workers_admitted)
            .max(limiter_workers_admitted);
        let total_samples_processed: u64 = self
            .tracks
            .iter()
            .map(|t| (frames * t.settings.channels) as u64)
            .sum::<u64>()
            + self
                .buses
                .iter()
                .map(|b| (frames * b.settings.channels) as u64)
                .sum::<u64>();
        let bytes_processed = total_samples_processed.saturating_mul(std::mem::size_of::<f64>() as u64);
        let elapsed_us = mix_started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64;
        let operation_receipts = compute_tracker.into_receipts();
        let compute_receipt = build_compute_receipt(
            &topology,
            &self.compute_policy,
            bytes_processed,
            elapsed_us,
            operation_receipts,
        );

        Ok(MixReport {
            monitor_rms_db: signal_rms_db(&monitor),
            output_rms_db: signal_rms_db(&output),
            monitor_loudness_range_lu: self.monitor_meter.loudness_range_lu(),
            output_loudness_range_lu: self.output_meter.loudness_range_lu(),
            monitor_stereo_correlation: stereo_correlation(&monitor),
            output_stereo_correlation: stereo_correlation(&output),
            monitor: block_from(&monitor),
            output: block_from(&output),
            monitor_loudness: self.monitor_meter.reading(),
            output_loudness: self.output_meter.reading(),
            monitor_gain_reduction_db,
            output_gain_reduction_db,
            bus_signals: self
                .buses
                .iter()
                .enumerate()
                .map(|(index, _)| block_from(&bus_signals[index]))
                .collect(),
            bus_levels,
            track_reductions,
            pdc_latency_frames: max_output_latency,
            simd_backend: simd_backend_name(),
            active_workers,
            track_workers_admitted,
            bus_workers_admitted,
            limiter_workers_admitted,
            worker_capacity: topology.cores,
            compute_receipt,
            plugin_reports,
            spatial_output_layout,
            spatial_monitor_layout,
        })
    }

    /// Runs every track's chain over its source and returns `(signals, workers_admitted)`.
    fn process_tracks(
        &mut self,
        sources: &[Block],
        keys: &[Option<Vec<f64>>],
        frames: usize,
        tracker: &ComputeDispatchTracker,
    ) -> (Vec<Vec<Vec<f64>>>, usize) {
        let sample_rate = self.sample_rate;
        let track_count = self.tracks.len();
        if track_count == 0 || frames == 0 {
            let empty = self
                .tracks
                .iter()
                .map(|t| vec![vec![0.0; frames]; t.settings.channels])
                .collect();
            return (empty, 0);
        }
        let bytes_per_worker = self
            .tracks
            .iter()
            .map(|track| {
                frames
                    .saturating_mul(track.settings.channels)
                    .saturating_mul(std::mem::size_of::<f64>() * 4)
            })
            .max()
            .unwrap_or(0);
        let topology = self.topology();
        let tracks = &mut self.tracks;
        let workers = topology.workers(track_count, bytes_per_worker).max(1);
        let chunk_size = track_count.div_ceil(workers).max(1);
        let mut chunks: Vec<(usize, &mut [Track])> = Vec::new();
        let mut base = 0usize;
        for chunk in tracks.chunks_mut(chunk_size) {
            chunks.push((base, chunk));
            base += chunk_size;
        }
        let actual_workers = chunks.len();
        let mut signals: Vec<Vec<Vec<f64>>> = Vec::with_capacity(track_count);
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(actual_workers);
            for (base, chunk) in chunks {
                handles.push(scope.spawn(move || {
                    let mut produced = Vec::with_capacity(chunk.len());
                    for (offset, track) in chunk.iter_mut().enumerate() {
                        let index = base + offset;
                        produced.push(process_track(
                            track,
                            sources.get(index),
                            keys.get(index).and_then(|entry| entry.as_ref()),
                            frames,
                            sample_rate,
                            Some(tracker),
                        ));
                    }
                    produced
                }));
            }
            for handle in handles {
                let produced = handle.join().expect("a track worker finished");
                signals.extend(produced);
            }
        });
        (signals, actual_workers)
    }

    /// Runs the limiter of a mix when present, returning `(reduction_db, workers_admitted)`.
    fn apply_limiter(&mut self, destination: Destination, signal: &mut [Vec<f64>]) -> (f64, usize) {
        let settings = match destination {
            Destination::Monitor => self.monitor_limiter,
            Destination::Output => self.output_limiter,
            Destination::Submix | Destination::Aux => return (0.0, 0),
        };
        let Some(settings) = settings else {
            return (0.0, 0);
        };
        let channels = signal.len().max(1);
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        if frames == 0 {
            return (0.0, 0);
        }
        let bytes_per_worker = frames
            .saturating_mul(channels)
            .saturating_mul(std::mem::size_of::<f64>());
        let workers = self
            .topology()
            .workers(4.min(frames / 8192 + 1), bytes_per_worker)
            .max(1);
        let state = match destination {
            Destination::Monitor => &mut self.monitor_limiter_state,
            Destination::Output => &mut self.output_limiter_state,
            Destination::Submix | Destination::Aux => return (0.0, 0),
        };
        state.ensure(settings, channels, self.sample_rate);
        (state.process(signal, workers), workers)
    }

    /// Measures the sidechain keys of the tracks that have one, aligning the
    /// key envelope to any pre-sidechain lookahead latency on the target track.
    fn measure_keys(
        &self,
        sources: &[Block],
        frames: usize,
        track_latencies: &[usize],
    ) -> Vec<Option<Vec<f64>>> {
        let mut keys: Vec<Option<Vec<f64>>> = vec![None; self.tracks.len()];
        for (index, track) in self.tracks.iter().enumerate() {
            let Some(sidechain) = track.settings.effective_sidechain() else {
                continue;
            };
            let Some(source) = sources.get(sidechain.source_track) else {
                continue;
            };
            let key_offset_ms = self
                .tracks
                .get(sidechain.source_track)
                .map(|t| t.settings.sync_offset_ms)
                .unwrap_or(0.0);
            let mut levels = sidechain_levels(
                source,
                &sidechain,
                key_offset_ms,
                self.sample_rate,
                frames,
            );
            let pre_delay = track_latencies.get(index).copied().unwrap_or(0);
            if pre_delay > 0 && frames > 0 {
                let mut shifted = vec![-180.0; frames];
                if pre_delay < frames {
                    shifted[pre_delay..].copy_from_slice(&levels[..frames - pre_delay]);
                }
                levels = shifted;
            }
            keys[index] = Some(levels);
        }
        keys
    }
}

/// Partition buses into topological evaluation levels via Kahn's algorithm,
/// rejecting directed cycles cleanly.
fn topological_bus_levels(buses: &[Bus]) -> Result<Vec<Vec<usize>>, MixerError> {
    let n = buses.len();
    let mut in_degree = vec![0usize; n];
    let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (u, bus) in buses.iter().enumerate() {
        let mut seen = Vec::new();
        for route in &bus.settings.routes {
            if !seen.contains(&route.bus) {
                seen.push(route.bus);
                in_degree[route.bus] += 1;
                dependents[u].push(route.bus);
            }
        }
    }
    let mut levels = Vec::new();
    let mut ready: Vec<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
    let mut visited = 0usize;
    while !ready.is_empty() {
        visited += ready.len();
        let mut next = Vec::new();
        for &u in &ready {
            for &v in &dependents[u] {
                in_degree[v] -= 1;
                if in_degree[v] == 0 {
                    next.push(v);
                }
            }
        }
        next.sort_unstable();
        levels.push(ready);
        ready = next;
    }
    if visited != n {
        return Err(MixerError::InvalidSetting {
            field: "buses",
            reason: "bus routing contains a cycle",
        });
    }
    Ok(levels)
}

/// Delay a planar signal by `pad` frames using persistent `tail` history for
/// seamless multi-block Plugin Delay Compensation.
fn apply_pdc_delay(
    signal: &[Vec<f64>],
    tail: &mut Vec<Vec<f64>>,
    pad: usize,
    frames: usize,
) -> Vec<Vec<f64>> {
    let channels = signal.len();
    if tail.len() != channels || tail.first().map(Vec::len).unwrap_or(0) != pad {
        *tail = vec![vec![0.0; pad]; channels];
    }
    let mut out = vec![vec![0.0; frames]; channels];
    for ch in 0..channels {
        let src = &signal[ch];
        let t = &mut tail[ch];
        if frames >= pad {
            out[ch][..pad].copy_from_slice(t);
            out[ch][pad..].copy_from_slice(&src[..frames - pad]);
            t.copy_from_slice(&src[frames - pad..frames]);
        } else {
            out[ch].copy_from_slice(&t[..frames]);
            t.copy_within(frames..pad, 0);
            t[pad - frames..pad].copy_from_slice(&src[..frames]);
        }
    }
    out
}

/// Execute one bus's complete DSP rack (input stage -> M/S encode -> EQ ->
/// Dynamic EQ -> Transient Shaper -> Multiband -> Compressor -> Aux FX ->
/// M/S decode -> Stereo Width -> Limiter -> Fader/Mute/Automation) and meter.
fn process_bus_dsp(
    bus: &mut Bus,
    signal: &mut [Vec<f64>],
    frames: usize,
    sample_rate: u32,
    tracker: Option<&ComputeDispatchTracker>,
) -> (BusLevel, Option<Vec<Vec<f64>>>) {
    let channels = bus.settings.channels;
    apply_input_stage(signal, bus.settings.input_trim_db, bus.settings.polarity_invert);
    let already_ms = bus.settings.mid_side && channels == 2;
    if already_ms {
        encode_mid_side(signal);
    }
    if let Some(eq_state) = &mut bus.eq_state {
        eq_state.process(signal, already_ms, tracker);
    }
    for dyn_band in &mut bus.dynamic_eq {
        dyn_band.process(signal, already_ms);
    }
    if let Some(spectral) = &mut bus.spectral_dynamic_eq {
        spectral.process(signal, already_ms);
    }
    if let Some(ts) = &mut bus.transient_shaper {
        ts.process(signal);
    }
    if let Some(mb) = &mut bus.multiband {
        let _ = mb.process(signal);
    }
    let compressor_reduction_db = if let Some(compressor) = &mut bus.compressor {
        compressor.process(signal)
    } else {
        0.0
    };
    if let Some(fx) = &mut bus.aux_fx {
        fx.process(signal);
    }
    for plugin in &mut bus.plugins {
        plugin.process(signal, sample_rate);
    }
    if let Some([yaw, pitch, roll]) = bus.settings.ambisonics_rotation_deg {
        if bus
            .settings
            .layout
            .is_some_and(SpeakerLayout::is_ambisonics)
        {
            rotate_ambisonics(signal, yaw, pitch, roll);
        }
    }
    if already_ms {
        decode_mid_side(signal);
    }
    let width_auto = bus
        .settings
        .automation
        .iter()
        .find(|lane| lane.target == AutomationTarget::StereoWidth);
    apply_stereo_width(signal, bus.settings.stereo_width, width_auto, sample_rate);
    let limiter_reduction_db = if let Some(limiter) = &mut bus.limiter {
        limiter.process(signal, 1)
    } else {
        0.0
    };
    let pre_fader_signal = bus
        .settings
        .routes
        .iter()
        .any(|r| r.tap == Tap::PreFader)
        .then(|| signal.to_vec());
    let gain_auto = bus
        .settings
        .automation
        .iter()
        .find(|lane| lane.target == AutomationTarget::GainDb && !lane.points.is_empty());
    if bus.settings.mute {
        for channel in signal.iter_mut() {
            channel.fill(0.0);
        }
    } else if let Some(lane) = gain_auto {
        let inv_rate = 1.0 / sample_rate.max(1) as f64;
        for frame in 0..frames {
            let g = db_to_gain(lane.evaluate(frame as f64 * inv_rate).unwrap_or(bus.settings.gain_db));
            for channel in signal.iter_mut() {
                channel[frame] *= g;
            }
        }
    } else {
        let gain = db_to_gain(bus.settings.gain_db);
        if gain != 1.0 {
            for channel in signal.iter_mut() {
                for sample in channel.iter_mut() {
                    *sample *= gain;
                }
            }
        }
    }
    let block = block_from(signal);
    let mut meter = LoudnessMeter::new(channels, sample_rate);
    meter.feed(signal);
    (
        BusLevel {
            name: bus.settings.name.clone(),
            peak_db: 20.0 * block.peak().max(1e-12).log10(),
            true_peak_db: 20.0 * true_peak(&block).max(1e-12).log10(),
            rms_db: signal_rms_db(signal),
            loudness: meter.reading(),
            loudness_range_lu: meter.loudness_range_lu(),
            stereo_correlation: stereo_correlation(signal),
            compressor_reduction_db,
            limiter_reduction_db,
        },
        pre_fader_signal,
    )
}

/// Runs one track's chain over its source.
fn process_track(
    track: &mut Track,
    source: Option<&Block>,
    key: Option<&Vec<f64>>,
    frames: usize,
    sample_rate: u32,
    tracker: Option<&ComputeDispatchTracker>,
) -> Vec<Vec<f64>> {
    let channels = track.settings.channels;
    let mut signal = vec![vec![0.0; frames]; channels];
    if let Some(source) = source {
        for channel in 0..channels {
            for frame in 0..frames {
                signal[channel][frame] = f64::from(source.samples()[frame * channels + channel]);
            }
        }
    }
    apply_sync_offset(&mut signal, track.settings.sync_offset_ms, sample_rate);
    apply_input_stage(&mut signal, track.settings.input_trim_db, track.settings.polarity_invert);
    let already_ms = track.settings.mid_side && channels == 2;
    if already_ms {
        encode_mid_side(&mut signal);
    }
    track.eq_state.process(&mut signal, already_ms, tracker);
    for dyn_band in &mut track.dynamic_eq {
        dyn_band.process(&mut signal, already_ms);
    }
    if let Some(spectral) = &mut track.spectral_dynamic_eq {
        spectral.process(&mut signal, already_ms);
    }
    track.gate_reduction_db = 0.0;
    if let Some(gate) = &mut track.gate {
        track.gate_reduction_db = gate.process(&mut signal);
    }
    if let Some(ts) = &mut track.transient_shaper {
        ts.process(&mut signal);
    }
    if let Some(mb) = &mut track.multiband {
        let _ = mb.process(&mut signal);
    }
    track.compressor_reduction_db = 0.0;
    if let Some(compressor) = &mut track.compressor {
        track.compressor_reduction_db = compressor.process(&mut signal);
    }
    track.sidechain_reduction_db = 0.0;
    if let Some(sidechain) = &mut track.sidechain {
        track.sidechain_reduction_db = sidechain.process(&mut signal, key);
    }
    track.de_esser_reduction_db = 0.0;
    if let Some(de_esser) = &mut track.de_esser {
        track.de_esser_reduction_db = de_esser.process(&mut signal);
    }
    for plugin in &mut track.plugins {
        plugin.process(&mut signal, sample_rate);
    }
    if track.settings.mid_side && channels == 2 {
        decode_mid_side(&mut signal);
    }
    let width_auto = track
        .settings
        .automation
        .iter()
        .find(|lane| lane.target == AutomationTarget::StereoWidth);
    apply_stereo_width(&mut signal, track.settings.stereo_width, width_auto, sample_rate);
    track.peak_db = signal_peak_db(&signal);
    track.rms_db = signal_rms_db(&signal);
    signal
}

/// Places a source on the timeline.
///
/// A positive offset delays the source, so the front of the block is filled
/// with silence. A negative offset advances it, so the part of the source that
/// would have played before the start of the mix is cut and the rest of the
/// source moves forward. The shift is read between the samples, so an offset
/// that does not land on a whole number of samples is interpolated.
pub fn apply_sync_offset(signal: &mut [Vec<f64>], offset_ms: f64, sample_rate: u32) {
    if offset_ms == 0.0 {
        return;
    }
    let rate = sample_rate.max(1) as f64;
    let frames = signal.first().map(|channel| channel.len()).unwrap_or(0);
    if frames == 0 {
        return;
    }
    let shift = offset_ms * 0.001 * rate;
    let mut moved = vec![vec![0.0; frames]; signal.len()];
    for channel in 0..signal.len() {
        for frame in 0..frames {
            let position = frame as f64 - shift;
            moved[channel][frame] = interpolate(&signal[channel], position);
        }
    }
    for channel in 0..signal.len() {
        signal[channel].copy_from_slice(&moved[channel]);
    }
}

/// The signal at a continuous position, interpolated between the samples
/// around it. A position outside the signal reads as silence.
fn interpolate(samples: &[f64], position: f64) -> f64 {
    let last = samples.len() as isize - 1;
    if position < 0.0 || position > last as f64 {
        return 0.0;
    }
    let base = position.floor() as isize;
    let fraction = position - base as f64;
    let at = |index: isize| -> f64 {
        if index < 0 || index > last {
            0.0
        } else {
            samples[index as usize]
        }
    };
    let p0 = at(base - 1);
    let p1 = at(base);
    let p2 = at(base + 1);
    let p3 = at(base + 2);
    0.5 * ((2.0 * p1)
        + (-p0 + p2) * fraction
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * fraction * fraction
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * fraction * fraction * fraction)
}

/// Adds the routed tracks into one bus, applying VCA fader group offsets,
/// per-frame timeline parameter automation, and automatic Plugin Delay
/// Compensation (PDC).
#[allow(clippy::too_many_arguments)]
fn accumulate_bus_with_pdc(
    index: usize,
    bus: &mut [Vec<f64>],
    settings: &BusSettings,
    tracks: &[Track],
    vca_groups: &[VcaGroupSettings],
    signals: &[Vec<Vec<f64>>],
    track_latencies: &[usize],
    bus_arrival_latency: usize,
    pdc_tails: &mut std::collections::BTreeMap<(u8, usize, usize), Vec<Vec<f64>>>,
    frames: usize,
    sample_rate: u32,
) {
    let bus_channels = settings.channels;
    let soloed = tracks.iter().any(|track| track.settings.solo);
    let inv_rate = 1.0 / sample_rate.max(1) as f64;
    for (track_index, track) in tracks.iter().enumerate() {
        if track.settings.mute || (soloed && !track.settings.solo) {
            continue;
        }
        if !track.settings.routes.iter().any(|r| r.bus == index) {
            continue;
        }
        let raw_signal = &signals[track_index];
        if raw_signal.is_empty() {
            continue;
        }
        let pad = bus_arrival_latency.saturating_sub(track_latencies[track_index]);
        let delayed_storage;
        let signal: &[Vec<f64>] = if pad > 0 {
            let tail = pdc_tails
                .entry((0, track_index, index))
                .or_insert_with(|| vec![vec![0.0; pad]; raw_signal.len()]);
            delayed_storage = apply_pdc_delay(raw_signal, tail, pad, frames);
            &delayed_storage
        } else {
            raw_signal
        };
        let source_channels = signal.len();
        let vca = track
            .settings
            .vca_group
            .and_then(|g| vca_groups.get(g));
        let vca_gain_db = vca.map(|g| g.gain_db).unwrap_or(0.0);
        let vca_muted = vca.is_some_and(|g| g.mute);

        let gain_auto = track
            .settings
            .automation
            .iter()
            .find(|l| l.target == AutomationTarget::GainDb && !l.points.is_empty());
        let pan_auto = track
            .settings
            .automation
            .iter()
            .find(|l| l.target == AutomationTarget::Pan && !l.points.is_empty());
        let send_auto = track.settings.automation.iter().find(|l| {
            l.target == AutomationTarget::SendLevelDb { bus: index } && !l.points.is_empty()
        });
        let az_auto = track
            .settings
            .automation
            .iter()
            .find(|l| l.target == AutomationTarget::SpatialAzimuthDeg && !l.points.is_empty());
        let el_auto = track
            .settings
            .automation
            .iter()
            .find(|l| l.target == AutomationTarget::SpatialElevationDeg && !l.points.is_empty());
        let dist_auto = track
            .settings
            .automation
            .iter()
            .find(|l| l.target == AutomationTarget::SpatialDistance && !l.points.is_empty());
        let has_auto = gain_auto.is_some()
            || pan_auto.is_some()
            || send_auto.is_some()
            || az_auto.is_some()
            || el_auto.is_some()
            || dist_auto.is_some();

        let base_fader = if vca_muted {
            0.0
        } else {
            db_to_gain(track.settings.gain_db + vca_gain_db)
        };
        let target_layout = settings
            .layout
            .or_else(|| SpeakerLayout::from_channels(bus_channels));

        for route in &track.settings.routes {
            if route.bus != index {
                continue;
            }
            // Path A: 3D spatial audio object rendering into speaker bed, Ambisonics, or Binaural HRTF
            if let Some(obj) = track.settings.spatial_object {
                let effective_layout = if obj.binaural && bus_channels == 2 {
                    SpeakerLayout::Binaural
                } else {
                    target_layout.unwrap_or(SpeakerLayout::Stereo)
                };
                render_spatial_object_into_bus(
                    bus,
                    signal,
                    obj,
                    effective_layout,
                    route.tap,
                    route.level_db,
                    track.settings.gain_db,
                    vca_gain_db,
                    vca_muted,
                    gain_auto,
                    send_auto,
                    az_auto,
                    el_auto,
                    dist_auto,
                    frames,
                    sample_rate,
                );
                continue;
            }

            // Path B: Layout-aware bed-to-bed / bed-to-binaural / Ambisonics conversion
            let src_layout = track
                .settings
                .source_layout
                .or_else(|| SpeakerLayout::from_channels(source_channels));
            let use_layout_convert = match (src_layout, target_layout) {
                (Some(sl), Some(dl)) => {
                    (sl != dl && (sl.channels() > 2 || dl.channels() > 2 || dl == SpeakerLayout::Binaural || sl.is_ambisonics() || dl.is_ambisonics()))
                        || (settings.downmix.is_some() && sl != dl)
                }
                _ => false,
            };
            if use_layout_convert {
                if let (Some(sl), Some(dl)) = (src_layout, target_layout) {
                    let converted = convert_layout(
                        signal,
                        sl,
                        dl,
                        settings.downmix.unwrap_or_default(),
                        sample_rate,
                    );
                    if !has_auto {
                        let send = db_to_gain(route.level_db);
                        let gain = match route.tap {
                            Tap::PreFader => send,
                            Tap::PostFader => send * base_fader,
                        };
                        if gain != 0.0 {
                            for c in 0..bus_channels.min(converted.len()) {
                                disc_os_ffi::audio_simd::scale_accumulate(
                                    &mut bus[c],
                                    &converted[c],
                                    gain,
                                );
                            }
                        }
                    } else {
                        for frame in 0..frames {
                            let t = frame as f64 * inv_rate;
                            let send = db_to_gain(
                                send_auto.and_then(|l| l.evaluate(t)).unwrap_or(route.level_db),
                            );
                            let fader = if vca_muted {
                                0.0
                            } else if let Some(lane) = gain_auto {
                                db_to_gain(
                                    lane.evaluate(t).unwrap_or(track.settings.gain_db)
                                        + vca_gain_db,
                                )
                            } else {
                                base_fader
                            };
                            let gain = match route.tap {
                                Tap::PreFader => send,
                                Tap::PostFader => send * fader,
                            };
                            if gain != 0.0 {
                                for c in 0..bus_channels.min(converted.len()) {
                                    bus[c][frame] += converted[c][frame] * gain;
                                }
                            }
                        }
                    }
                    continue;
                }
            }

            // Path C: Direct mono/stereo/matched-channel panning & summing
            if !has_auto {
                let send = db_to_gain(route.level_db);
                let gain = match route.tap {
                    Tap::PreFader => send,
                    Tap::PostFader => send * base_fader,
                };
                if gain == 0.0 {
                    continue;
                }
                for frame in 0..frames {
                    place_into(
                        bus,
                        frame,
                        signal,
                        source_channels,
                        bus_channels,
                        track.settings.pan,
                        gain,
                    );
                }
            } else {
                for frame in 0..frames {
                    let t = frame as f64 * inv_rate;
                    let send_db = send_auto
                        .and_then(|l| l.evaluate(t))
                        .unwrap_or(route.level_db);
                    let send = db_to_gain(send_db);
                    let fader = if vca_muted {
                        0.0
                    } else if let Some(lane) = gain_auto {
                        db_to_gain(lane.evaluate(t).unwrap_or(track.settings.gain_db) + vca_gain_db)
                    } else {
                        base_fader
                    };
                    let gain = match route.tap {
                        Tap::PreFader => send,
                        Tap::PostFader => send * fader,
                    };
                    if gain == 0.0 {
                        continue;
                    }
                    let pan = pan_auto
                        .and_then(|l| l.evaluate(t))
                        .unwrap_or(track.settings.pan);
                    place_into(
                        bus,
                        frame,
                        signal,
                        source_channels,
                        bus_channels,
                        pan,
                        gain,
                    );
                }
            }
        }
    }
}

/// Places one source into a bus at one frame.
///
/// A mono source is placed in the stereo field by its pan, with equal power
/// across the two sides. A source with two channels or more is balanced by
/// its pan. A bus with one channel folds the source down normalized by the
/// source channel count so surround fold-down never overshoots.
fn place_into(
    bus: &mut [Vec<f64>],
    frame: usize,
    source: &[Vec<f64>],
    source_channels: usize,
    bus_channels: usize,
    pan: f64,
    gain: f64,
) {
    if source_channels == 1 {
        if bus_channels == 1 {
            bus[0][frame] += source[0][frame] * gain;
        } else {
            let angle = (pan.clamp(-1.0, 1.0) + 1.0) * 0.25 * std::f64::consts::PI;
            bus[0][frame] += source[0][frame] * gain * angle.cos();
            bus[1][frame] += source[0][frame] * gain * angle.sin();
        }
        return;
    }
    if bus_channels == 1 {
        let mut sum = 0.0;
        for channel in 0..source_channels {
            sum += source[channel][frame];
        }
        bus[0][frame] += (sum / source_channels as f64) * gain;
        return;
    }
    let (left, right) = balance_gains(pan);
    bus[0][frame] += source[0][frame] * gain * left;
    bus[1][frame] += source[1][frame] * gain * right;
    for channel in 2..source_channels.min(bus_channels) {
        bus[channel][frame] += source[channel][frame] * gain;
    }
}

/// The placement of a source with two channels or more: the far side falls
/// away as the source moves across the field.
fn balance_gains(pan: f64) -> (f64, f64) {
    let pan = pan.clamp(-1.0, 1.0);
    if pan >= 0.0 {
        (1.0 - pan, 1.0)
    } else {
        (1.0, 1.0 + pan)
    }
}

/// Adds one signal into a mix at a gain, padding the channel counts as
/// needed.
fn add_into(mix: &mut [Vec<f64>], signal: &[Vec<f64>], gain: f64) {
    for (channel, values) in signal.iter().enumerate() {
        if channel >= mix.len() {
            break;
        }
        for (index, value) in values.iter().enumerate() {
            mix[channel][index] += value * gain;
        }
    }
}

/// Turns a planar signal into a block.
fn block_from(signal: &[Vec<f64>]) -> Block {
    let channels = signal.len();
    let frames = signal.first().map(|channel| channel.len()).unwrap_or(0);
    let mut samples = Vec::with_capacity(channels * frames);
    for frame in 0..frames {
        for channel in 0..channels {
            samples.push(signal[channel][frame] as f32);
        }
    }
    Block { channels, samples }
}

/// The one-pole smoothing coefficient (`1 - exp(-1/(tau*fs))`) for any
/// recursive smoother of the form `state += (target - state) * coeff`.
/// Used for both attack and release time constants on gain/reduction curves.
fn smoothing_coefficient(ms: f64, sample_rate: u32) -> f64 {
    if !ms.is_finite() || ms <= 0.0 {
        return 1.0;
    }
    1.0 - (-1.0 / (ms * 0.001 * sample_rate.max(1) as f64)).exp()
}

/// Multiplicative decay factor (`exp(-1/(tau*fs))`) for peak envelope release
/// of the form `state *= decay`.
fn decay_factor(ms: f64, sample_rate: u32) -> f64 {
    if !ms.is_finite() || ms <= 0.0 {
        return 0.0;
    }
    (-1.0 / (ms * 0.001 * sample_rate.max(1) as f64)).exp()
}

/// Peak magnitude of a planar signal in dBFS.
fn signal_peak_db(signal: &[Vec<f64>]) -> f64 {
    let mut peak = 0.0f64;
    for channel in signal {
        for &sample in channel {
            peak = peak.max(sample.abs());
        }
    }
    20.0 * peak.max(1e-12).log10()
}

/// RMS level of a planar signal in dBFS.
fn signal_rms_db(signal: &[Vec<f64>]) -> f64 {
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for channel in signal {
        for &sample in channel {
            sum_sq += sample * sample;
        }
        count += channel.len();
    }
    if count == 0 {
        return -240.0;
    }
    20.0 * (sum_sq / count as f64).sqrt().max(1e-12).log10()
}

/// Stereo phase correlation in `[-1.0, +1.0]` between channels 0 and 1.
/// Returns `None` for mono or silent signals.
fn stereo_correlation(signal: &[Vec<f64>]) -> Option<f64> {
    if signal.len() < 2 {
        return None;
    }
    let left = &signal[0];
    let right = &signal[1];
    let frames = left.len().min(right.len());
    if frames == 0 {
        return None;
    }
    let mut dot = 0.0f64;
    let mut e_l = 0.0f64;
    let mut e_r = 0.0f64;
    for i in 0..frames {
        let l = left[i];
        let r = right[i];
        dot += l * r;
        e_l += l * l;
        e_r += r * r;
    }
    let denom = (e_l * e_r).sqrt();
    if denom <= 1e-18 {
        return None;
    }
    Some((dot / denom).clamp(-1.0, 1.0))
}

/// A gain in decibels as a linear gain.
fn db_to_gain(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// The compute and memory topology the mixer runs on.
///
/// Combines the host CPU core count, runtime-detected vector/matrix ISA width,
/// OS-discovered GPU/NPU/DSP accelerators, single-counted coherent/unified
/// physical memory accounting, and the active R16 resource budget policy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MixerTopology {
    /// Active R16 resource mode governing worker and memory admission.
    pub mode: crate::memory_budget::ResourceMode,
    /// The usable CPU cores the operating system reports.
    pub cores: usize,
    /// The resident-memory ceiling the active policy allows (`u64::MAX` in YOLO mode).
    pub memory_ceiling_bytes: u64,
    /// True when R16 YOLO mode lifts all software memory and thread caps.
    pub software_caps_lifted: bool,
    /// True when accelerator dispatch caps are lifted under the active policy.
    pub accelerators_uncapped: bool,
    /// True when discovered GPU/NPU/DSP shares coherent/unified physical RAM with CPU.
    pub unified_memory: bool,
    /// Combined usable memory counting coherent/unified physical memory once.
    pub effective_memory_bytes: u64,
    /// Active CPU SIMD register width in bits (`512`, `256`, `128`, or `64`).
    pub vector_width_bits: u32,
    /// Number of OS-discovered GPU compute adapters.
    pub gpu_count: usize,
    /// Number of OS-discovered dedicated NPU adapters.
    pub npu_count: usize,
    /// Number of OS-discovered CDSP/signal processors.
    pub dsp_count: usize,
}

impl MixerTopology {
    /// Builds the topology a budget policy allows.
    pub fn for_policy(policy: &crate::memory_budget::BudgetPolicy) -> Self {
        let limits = policy.runtime_limits();
        let snap = host_hardware_snapshot();
        let host_cores = thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            .max(1);
        let cores = if policy.mode.is_yolo() {
            host_cores
        } else {
            limits.cpu_cores.min(host_cores).max(1)
        };
        let gpu_count = snap.accelerators.iter().filter(|a| a.kind == "gpu").count();
        let npu_count = snap.accelerators.iter().filter(|a| a.kind == "npu").count();
        let dsp_count = snap.accelerators.iter().filter(|a| a.kind == "dsp").count();
        let unified_memory = snap.unified_memory || policy.capacity.unified;
        MixerTopology {
            mode: policy.mode,
            cores,
            memory_ceiling_bytes: policy.system_ceiling(),
            software_caps_lifted: limits.software_caps_lifted,
            accelerators_uncapped: limits.accelerators_uncapped,
            unified_memory,
            effective_memory_bytes: snap.effective_memory_bytes.max(policy.capacity.system_total),
            vector_width_bits: snap.isa.vector_width_bits,
            gpu_count,
            npu_count,
            dsp_count,
        }
    }

    /// Discovers the topology and the active resource policy.
    pub fn discover() -> Self {
        MixerTopology::for_policy(&crate::memory_budget::shared_policy())
    }

    /// Active runtime-dispatched SIMD kernel backend on the current processor.
    pub fn simd_backend(&self) -> &'static str {
        simd_backend_name()
    }

    /// The number of workers for `items` independent jobs that each hold
    /// `bytes_per_worker` bytes of working set. In YOLO mode software memory
    /// throttling is lifted so every available CPU core can participate.
    pub fn workers(&self, items: usize, bytes_per_worker: usize) -> usize {
        if items == 0 {
            return 0;
        }
        let by_cores = self.cores.min(items).max(1);
        if self.software_caps_lifted
            || self.memory_ceiling_bytes == crate::memory_budget::UNBOUNDED_CEILING
            || bytes_per_worker == 0
        {
            return by_cores;
        }
        let ceiling = self.memory_ceiling_bytes / bytes_per_worker as u64;
        let by_memory = usize::try_from(ceiling).unwrap_or(usize::MAX);
        by_cores.min(by_memory.max(1))
    }
}

/// Active runtime-dispatched SIMD kernel backend for the current processor.
pub fn simd_backend_name() -> &'static str {
    disc_os_ffi::audio_simd::simd_backend_name()
}

/// Runtime-dispatched 25-tap SIMD dot product for 4x polyphase true-peak reconstruction.
#[inline]
fn dot25(samples: &[f64; TRUE_PEAK_TAPS], kernel: &[f64; TRUE_PEAK_TAPS]) -> f64 {
    disc_os_ffi::audio_simd::dot25(samples, kernel)
}

/// The coefficients of one biquad.
#[derive(Clone, Copy, Debug, PartialEq)]
struct BiquadCoefficients {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadCoefficients {
    /// Exact squared magnitude `|H(e^{j*omega})|^2` of this biquad section.
    fn magnitude_squared(&self, omega: f64) -> f64 {
        let cos1 = omega.cos();
        let sin1 = omega.sin();
        let cos2 = (2.0 * omega).cos();
        let sin2 = (2.0 * omega).sin();
        let num_re = self.b0 + self.b1 * cos1 + self.b2 * cos2;
        let num_im = -(self.b1 * sin1 + self.b2 * sin2);
        let den_re = 1.0 + self.a1 * cos1 + self.a2 * cos2;
        let den_im = -(self.a1 * sin1 + self.a2 * sin2);
        let den_sq = (den_re * den_re + den_im * den_im).max(1e-30);
        (num_re * num_re + num_im * num_im) / den_sq
    }
}

/// One biquad section, with a state per channel.
struct Biquad {
    coefficients: BiquadCoefficients,
    z1: Vec<f64>,
    z2: Vec<f64>,
}

impl Biquad {
    fn new(channels: usize) -> Self {
        Biquad {
            coefficients: BiquadCoefficients {
                b0: 1.0,
                b1: 0.0,
                b2: 0.0,
                a1: 0.0,
                a2: 0.0,
            },
            z1: vec![0.0; channels],
            z2: vec![0.0; channels],
        }
    }

    /// Takes new coefficients. The state is kept when the coefficients do not
    /// change, so a band that is not touched keeps its filters running.
    fn set(&mut self, coefficients: BiquadCoefficients) {
        if self.coefficients == coefficients {
            return;
        }
        self.coefficients = coefficients;
        for value in self.z1.iter_mut() {
            *value = 0.0;
        }
        for value in self.z2.iter_mut() {
            *value = 0.0;
        }
    }

    /// Filters one sample of one channel and returns the result.
    fn process_sample(&mut self, channel: usize, input: f64) -> f64 {
        if channel >= self.z1.len() {
            return input;
        }
        let coefficients = self.coefficients;
        let output = coefficients.b0 * input + self.z1[channel];
        self.z1[channel] = coefficients.b1 * input - coefficients.a1 * output + self.z2[channel];
        self.z2[channel] = coefficients.b2 * input - coefficients.a2 * output;
        output
    }

    /// True when the filter has exact unity pass-through coefficients and zero
    /// residual state, allowing a bit-identical fast bypass.
    #[inline]
    fn is_unity_bypass(&self) -> bool {
        let c = self.coefficients;
        (c.b0 - 1.0).abs() <= 1e-14
            && (c.b1 - c.a1).abs() <= 1e-14
            && (c.b2 - c.a2).abs() <= 1e-14
            && self.z1.iter().all(|&v| v == 0.0)
            && self.z2.iter().all(|&v| v == 0.0)
    }

    /// Filters every channel of the signal in place using runtime-dispatched
    /// multi-channel SIMD kernels via `disc_os_ffi::audio_simd`.
    fn process(&mut self, signal: &mut [Vec<f64>]) {
        if self.z1.len() < signal.len() {
            self.z1.resize(signal.len(), 0.0);
            self.z2.resize(signal.len(), 0.0);
        }
        if self.is_unity_bypass() {
            return;
        }
        let c = self.coefficients;
        disc_os_ffi::audio_simd::biquad_process_channels(
            c.b0,
            c.b1,
            c.b2,
            c.a1,
            c.a2,
            &mut self.z1,
            &mut self.z2,
            signal,
        );
    }
}

/// Clamp a filter frequency safely below Nyquist so every biquad remains
/// unconditionally stable at every sample rate.
fn safe_frequency_hz(frequency_hz: f64, sample_rate: f64) -> f64 {
    let max_hz = (sample_rate * 0.495).max(1.0);
    if !frequency_hz.is_finite() {
        return 1000.0_f64.min(max_hz);
    }
    frequency_hz.clamp(1.0, max_hz)
}

/// Dispatch biquad coefficients for any parametric [`EqBand`].
fn band_coefficients(band: EqBand, sample_rate: f64) -> BiquadCoefficients {
    match band.kind {
        EqKind::LowShelf => low_shelf_coefficients(band.frequency_hz, band.gain_db, band.q, sample_rate),
        EqKind::Peaking => peaking_coefficients(band.frequency_hz, band.gain_db, band.q, sample_rate),
        EqKind::HighShelf => high_shelf_coefficients(band.frequency_hz, band.gain_db, band.q, sample_rate),
        EqKind::HighPass => biquad_high_pass_q_coefficients(band.frequency_hz, band.q, sample_rate),
        EqKind::LowPass => biquad_low_pass_q_coefficients(band.frequency_hz, band.q, sample_rate),
        EqKind::BandPass => band_pass_coefficients(band.frequency_hz, band.q, sample_rate),
        EqKind::Notch => notch_coefficients(band.frequency_hz, band.q, sample_rate),
        EqKind::TiltShelf => tilt_shelf_coefficients(band.frequency_hz, band.gain_db, band.q, sample_rate),
    }
}

/// Second-order high-pass filter with configurable pole Q.
fn biquad_high_pass_q_coefficients(
    frequency_hz: f64,
    q: f64,
    sample_rate: f64,
) -> BiquadCoefficients {
    let freq = safe_frequency_hz(frequency_hz, sample_rate);
    let omega = 2.0 * std::f64::consts::PI * freq / sample_rate;
    let alpha = omega.sin() / (2.0 * q.max(0.05));
    let cosine = omega.cos();
    let b0 = (1.0 + cosine) / 2.0;
    let b1 = -(1.0 + cosine);
    let b2 = (1.0 + cosine) / 2.0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cosine;
    let a2 = 1.0 - alpha;
    BiquadCoefficients {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// Second-order low-pass filter with configurable pole Q.
fn biquad_low_pass_q_coefficients(
    frequency_hz: f64,
    q: f64,
    sample_rate: f64,
) -> BiquadCoefficients {
    let freq = safe_frequency_hz(frequency_hz, sample_rate);
    let omega = 2.0 * std::f64::consts::PI * freq / sample_rate;
    let alpha = omega.sin() / (2.0 * q.max(0.05));
    let cosine = omega.cos();
    let b0 = (1.0 - cosine) / 2.0;
    let b1 = 1.0 - cosine;
    let b2 = (1.0 - cosine) / 2.0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cosine;
    let a2 = 1.0 - alpha;
    BiquadCoefficients {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// Second-order Butterworth low-pass filter (12 dB/octave).
fn low_pass_coefficients(frequency_hz: f64, sample_rate: f64) -> BiquadCoefficients {
    biquad_low_pass_q_coefficients(frequency_hz, std::f64::consts::FRAC_1_SQRT_2, sample_rate)
}

/// Second-order Butterworth high-pass filter (12 dB/octave).
fn high_pass_butterworth_coefficients(frequency_hz: f64, sample_rate: f64) -> BiquadCoefficients {
    biquad_high_pass_q_coefficients(frequency_hz, std::f64::consts::FRAC_1_SQRT_2, sample_rate)
}

/// Second-order all-pass phase-matching filter (`Q = 1/sqrt(2)`) whose phase
/// response matches an LR4 (24 dB/oct) crossover sum identically.
fn all_pass_lr4_coefficients(frequency_hz: f64, sample_rate: f64) -> BiquadCoefficients {
    let freq = safe_frequency_hz(frequency_hz, sample_rate);
    let omega = 2.0 * std::f64::consts::PI * freq / sample_rate;
    let alpha = omega.sin() / (2.0 * std::f64::consts::FRAC_1_SQRT_2);
    let cosine = omega.cos();
    let a0 = 1.0 + alpha;
    BiquadCoefficients {
        b0: (1.0 - alpha) / a0,
        b1: -2.0 * cosine / a0,
        b2: (1.0 + alpha) / a0,
        a1: -2.0 * cosine / a0,
        a2: (1.0 - alpha) / a0,
    }
}

/// Constant-peak-gain band-pass filter.
fn band_pass_coefficients(
    frequency_hz: f64,
    q: f64,
    sample_rate: f64,
) -> BiquadCoefficients {
    let freq = safe_frequency_hz(frequency_hz, sample_rate);
    let omega = 2.0 * std::f64::consts::PI * freq / sample_rate;
    let alpha = omega.sin() / (2.0 * q.max(0.000_001));
    let cosine = omega.cos();
    let a0 = 1.0 + alpha;
    BiquadCoefficients {
        b0: alpha / a0,
        b1: 0.0,
        b2: -alpha / a0,
        a1: -2.0 * cosine / a0,
        a2: (1.0 - alpha) / a0,
    }
}

/// Surgical second-order notch filter (zero gain at centre, unity elsewhere).
fn notch_coefficients(frequency_hz: f64, q: f64, sample_rate: f64) -> BiquadCoefficients {
    let freq = safe_frequency_hz(frequency_hz, sample_rate);
    let omega = 2.0 * std::f64::consts::PI * freq / sample_rate;
    let alpha = omega.sin() / (2.0 * q.max(0.05));
    let cosine = omega.cos();
    let a0 = 1.0 + alpha;
    BiquadCoefficients {
        b0: 1.0 / a0,
        b1: -2.0 * cosine / a0,
        b2: 1.0 / a0,
        a1: -2.0 * cosine / a0,
        a2: (1.0 - alpha) / a0,
    }
}

/// Spectral tilt shelf pivoted at `frequency_hz`: `-gain_db/2` at DC, `0 dB`
/// at pivot frequency, `+gain_db/2` toward Nyquist in one minimum-phase biquad.
fn tilt_shelf_coefficients(
    frequency_hz: f64,
    gain_db: f64,
    q: f64,
    sample_rate: f64,
) -> BiquadCoefficients {
    let hs = high_shelf_coefficients(frequency_hz, gain_db, q, sample_rate);
    let norm = 10f64.powf(-gain_db / 40.0);
    BiquadCoefficients {
        b0: hs.b0 * norm,
        b1: hs.b1 * norm,
        b2: hs.b2 * norm,
        a1: hs.a1,
        a2: hs.a2,
    }
}

/// The coefficients of a peaking band.
fn peaking_coefficients(
    frequency_hz: f64,
    gain_db: f64,
    q: f64,
    sample_rate: f64,
) -> BiquadCoefficients {
    let freq = safe_frequency_hz(frequency_hz, sample_rate);
    let amplitude = 10f64.powf(gain_db / 40.0);
    let omega = 2.0 * std::f64::consts::PI * freq / sample_rate;
    let alpha = omega.sin() / (2.0 * q.max(0.000_001));
    let cosine = omega.cos();
    let b0 = 1.0 + alpha * amplitude;
    let b1 = -2.0 * cosine;
    let b2 = 1.0 - alpha * amplitude;
    let a0 = 1.0 + alpha / amplitude;
    let a1 = -2.0 * cosine;
    let a2 = 1.0 - alpha / amplitude;
    BiquadCoefficients {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// The coefficients of a low shelf.
fn low_shelf_coefficients(
    frequency_hz: f64,
    gain_db: f64,
    q: f64,
    sample_rate: f64,
) -> BiquadCoefficients {
    let freq = safe_frequency_hz(frequency_hz, sample_rate);
    let amplitude = 10f64.powf(gain_db / 40.0);
    let omega = 2.0 * std::f64::consts::PI * freq / sample_rate;
    let alpha = omega.sin() / (2.0 * q.max(0.000_001));
    let cosine = omega.cos();
    let root = amplitude.sqrt();
    let b0 = amplitude * ((amplitude + 1.0) - (amplitude - 1.0) * cosine + 2.0 * root * alpha);
    let b1 = 2.0 * amplitude * ((amplitude - 1.0) - (amplitude + 1.0) * cosine);
    let b2 = amplitude * ((amplitude + 1.0) - (amplitude - 1.0) * cosine - 2.0 * root * alpha);
    let a0 = (amplitude + 1.0) + (amplitude - 1.0) * cosine + 2.0 * root * alpha;
    let a1 = -2.0 * ((amplitude - 1.0) + (amplitude + 1.0) * cosine);
    let a2 = (amplitude + 1.0) + (amplitude - 1.0) * cosine - 2.0 * root * alpha;
    BiquadCoefficients {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// The coefficients of a high shelf.
fn high_shelf_coefficients(
    frequency_hz: f64,
    gain_db: f64,
    q: f64,
    sample_rate: f64,
) -> BiquadCoefficients {
    let freq = safe_frequency_hz(frequency_hz, sample_rate);
    let amplitude = 10f64.powf(gain_db / 40.0);
    let omega = 2.0 * std::f64::consts::PI * freq / sample_rate;
    let alpha = omega.sin() / (2.0 * q.max(0.000_001));
    let cosine = omega.cos();
    let root = amplitude.sqrt();
    let b0 = amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cosine + 2.0 * root * alpha);
    let b1 = -2.0 * amplitude * ((amplitude - 1.0) + (amplitude + 1.0) * cosine);
    let b2 = amplitude * ((amplitude + 1.0) + (amplitude - 1.0) * cosine - 2.0 * root * alpha);
    let a0 = (amplitude + 1.0) - (amplitude - 1.0) * cosine + 2.0 * root * alpha;
    let a1 = 2.0 * ((amplitude - 1.0) - (amplitude + 1.0) * cosine);
    let a2 = (amplitude + 1.0) - (amplitude - 1.0) * cosine - 2.0 * root * alpha;
    BiquadCoefficients {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
    }
}

/// The coefficients of the shelving pre-filter of the loudness weighting.
///
/// The filter is the published one: a shelving filter whose centre, gain and
/// resonance the recommendation prints, built from the tangent form the
/// recommendation's annex uses.
fn shelf_coefficients(frequency_hz: f64, gain_db: f64, q: f64, sample_rate: f64) -> [f64; 5] {
    let gain = 10f64.powf(gain_db / 20.0);
    let shelf = gain.powf(0.499_666_774_154_541_6);
    let tangent = (std::f64::consts::PI * frequency_hz / sample_rate).tan();
    let a0 = 1.0 + tangent / q + tangent * tangent;
    let b0 = (gain + shelf * tangent / q + tangent * tangent) / a0;
    let b1 = 2.0 * (tangent * tangent - gain) / a0;
    let b2 = (gain - shelf * tangent / q + tangent * tangent) / a0;
    let a1 = 2.0 * (tangent * tangent - 1.0) / a0;
    let a2 = (1.0 - tangent / q + tangent * tangent) / a0;
    [b0, b1, b2, a1, a2]
}

/// The coefficients of the high-pass filter of the loudness weighting.
fn high_pass_coefficients(frequency_hz: f64, q: f64, sample_rate: f64) -> [f64; 5] {
    let tangent = (std::f64::consts::PI * frequency_hz / sample_rate).tan();
    let a0 = 1.0 + tangent / q + tangent * tangent;
    let b0 = 1.0;
    let b1 = -2.0;
    let b2 = 1.0;
    let a1 = 2.0 * (tangent * tangent - 1.0) / a0;
    let a2 = (1.0 - tangent / q + tangent * tangent) / a0;
    [b0, b1, b2, a1, a2]
}

/// The peak envelope of a signal.
struct Envelope {
    values: Vec<f64>,
    attack: f64,
    decay: f64,
}

impl Envelope {
    fn new(channels: usize, attack_ms: f64, release_ms: f64, sample_rate: u32) -> Self {
        Envelope {
            values: vec![0.0; channels],
            attack: smoothing_coefficient(attack_ms, sample_rate),
            decay: decay_factor(release_ms, sample_rate),
        }
    }

    /// Follows one frame of a signal and returns the largest level it holds.
    fn follow(&mut self, frame: &[f64]) -> f64 {
        let mut level = 0.0f64;
        for channel in 0..frame.len().min(self.values.len()) {
            let value = frame[channel].abs();
            let state = &mut self.values[channel];
            if value > *state {
                *state += (value - *state) * self.attack;
            } else {
                *state *= self.decay;
            }
            level = level.max(*state);
        }
        level
    }
}

/// The state of the noise gate.
struct GateState {
    envelope: Envelope,
    gain: f64,
    floor_gain: f64,
    open: bool,
    hold: usize,
    hold_frames: usize,
    open_threshold_db: f64,
    close_threshold_db: f64,
    attack: f64,
    release: f64,
    lookahead_frames: usize,
    delay: Vec<Vec<f64>>,
    delay_pos: usize,
    scratch_frame: Vec<f64>,
}

impl GateState {
    fn new(settings: &GateSettings, channels: usize, sample_rate: u32) -> Self {
        let hold_frames = (settings.hold_ms.max(0.0) * 0.001 * sample_rate as f64).round() as usize;
        let floor_gain = if settings.range_db.is_finite() {
            db_to_gain(-settings.range_db.abs()).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let lookahead_frames = if settings.lookahead_ms.is_finite() && settings.lookahead_ms > 0.0 {
            (settings.lookahead_ms * 0.001 * sample_rate as f64).round() as usize
        } else {
            0
        };
        let delay = if lookahead_frames > 0 {
            vec![vec![0.0; lookahead_frames]; channels]
        } else {
            Vec::new()
        };
        GateState {
            envelope: Envelope::new(
                channels,
                settings.attack_ms,
                settings.release_ms,
                sample_rate,
            ),
            gain: floor_gain,
            floor_gain,
            open: false,
            hold: hold_frames,
            hold_frames,
            open_threshold_db: settings.threshold_db,
            close_threshold_db: settings.threshold_db - settings.hysteresis_db.abs(),
            attack: smoothing_coefficient(settings.attack_ms, sample_rate),
            release: smoothing_coefficient(settings.release_ms, sample_rate),
            lookahead_frames,
            delay,
            delay_pos: 0,
            scratch_frame: vec![0.0; channels],
        }
    }

    /// Applies the gate to a signal and returns the deepest attenuation
    /// applied, in decibels. Performs zero heap allocations in steady state.
    fn process(&mut self, signal: &mut [Vec<f64>]) -> f64 {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 {
            return 0.0;
        }
        if self.scratch_frame.len() < channels {
            self.scratch_frame.resize(channels, 0.0);
        }
        let mut min_gain = 1.0f64;
        for index in 0..frames {
            for channel in 0..channels {
                self.scratch_frame[channel] = signal[channel][index];
            }
            let level = self.envelope.follow(&self.scratch_frame[..channels]);
            let level_db = 20.0 * level.max(1e-9).log10();
            if self.open {
                if level_db < self.close_threshold_db {
                    if self.hold > 0 {
                        self.hold -= 1;
                    } else {
                        self.open = false;
                    }
                } else {
                    self.hold = self.hold_frames;
                }
            } else if level_db > self.open_threshold_db {
                self.open = true;
                self.hold = self.hold_frames;
            }
            let target = if self.open { 1.0 } else { self.floor_gain };
            let coefficient = if target > self.gain {
                self.attack
            } else {
                self.release
            };
            self.gain += (target - self.gain) * coefficient;
            min_gain = min_gain.min(self.gain);
            if self.lookahead_frames > 0 && self.delay.len() == channels {
                let pos = self.delay_pos;
                for channel in 0..channels {
                    let delayed = self.delay[channel][pos];
                    self.delay[channel][pos] = signal[channel][index];
                    signal[channel][index] = delayed * self.gain;
                }
                self.delay_pos = (pos + 1) % self.lookahead_frames;
            } else {
                for channel in 0..channels {
                    signal[channel][index] *= self.gain;
                }
            }
        }
        if min_gain >= 1.0 - 1e-9 {
            0.0
        } else {
            (20.0 * min_gain.max(1e-6).log10()).min(0.0)
        }
    }
}

/// The state of the downward compressor.
struct CompressorState {
    envelope: Envelope,
    rms_coeff: f64,
    rms_power: Vec<f64>,
    use_rms: bool,
    detector_hpf: Option<Biquad>,
    reduction_db: f64,
    threshold_db: f64,
    ratio: f64,
    knee_db: f64,
    makeup_db: f64,
    mix: f64,
    attack: f64,
    release: f64,
    scratch_frame: Vec<f64>,
}

impl CompressorState {
    fn new(settings: &CompressorSettings, channels: usize, sample_rate: u32) -> Self {
        let ratio = settings.ratio.max(1.0);
        let auto_makeup_db = if settings.auto_makeup {
            (-settings.threshold_db * (1.0 - 1.0 / ratio) * 0.5).max(0.0)
        } else {
            0.0
        };
        let use_rms = settings.rms_ms.is_finite() && settings.rms_ms > 0.0;
        let detector_hpf = settings
            .sidechain_hpf_hz
            .filter(|f| f.is_finite() && *f > 0.0)
            .map(|freq| {
                let mut hpf = Biquad::new(channels);
                hpf.set(biquad_high_pass_q_coefficients(
                    freq,
                    std::f64::consts::FRAC_1_SQRT_2,
                    sample_rate.max(1) as f64,
                ));
                hpf
            });
        CompressorState {
            envelope: Envelope::new(
                channels,
                settings.attack_ms,
                settings.release_ms,
                sample_rate,
            ),
            rms_coeff: if use_rms {
                smoothing_coefficient(settings.rms_ms, sample_rate)
            } else {
                0.0
            },
            rms_power: vec![0.0; channels],
            use_rms,
            detector_hpf,
            reduction_db: 0.0,
            threshold_db: settings.threshold_db,
            ratio,
            knee_db: settings.knee_db.max(0.0),
            makeup_db: settings.makeup_db + auto_makeup_db,
            mix: settings.mix.clamp(0.0, 1.0),
            attack: smoothing_coefficient(settings.attack_ms, sample_rate),
            release: smoothing_coefficient(settings.release_ms, sample_rate),
            scratch_frame: vec![0.0; channels],
        }
    }

    /// The gain reduction the compressor asks for at a level, in decibels. The
    /// value is not positive.
    fn target_reduction_db(&self, level_db: f64) -> f64 {
        let slope = 1.0 - 1.0 / self.ratio;
        let over = level_db - self.threshold_db;
        if self.knee_db > 0.0 {
            let half = self.knee_db / 2.0;
            if over <= -half {
                0.0
            } else if over >= half {
                -over * slope
            } else {
                -slope * (over + half) * (over + half) / (2.0 * self.knee_db)
            }
        } else if over > 0.0 {
            -over * slope
        } else {
            0.0
        }
    }

    /// Applies the compression to a signal and returns the deepest reduction
    /// it applied, in decibels. Performs zero heap allocations in steady state.
    fn process(&mut self, signal: &mut [Vec<f64>]) -> f64 {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 {
            return 0.0;
        }
        if self.rms_power.len() < channels {
            self.rms_power.resize(channels, 0.0);
        }
        if self.scratch_frame.len() < channels {
            self.scratch_frame.resize(channels, 0.0);
        }
        let mut deepest = 0.0f64;
        let wet = self.mix;
        let dry = 1.0 - wet;
        for index in 0..frames {
            for channel in 0..channels {
                let sample = signal[channel][index];
                self.scratch_frame[channel] = if let Some(hpf) = &mut self.detector_hpf {
                    hpf.process_sample(channel, sample)
                } else {
                    sample
                };
            }
            let level = if self.use_rms {
                let mut worst = 0.0f64;
                for channel in 0..channels {
                    let sq = self.scratch_frame[channel] * self.scratch_frame[channel];
                    let p = &mut self.rms_power[channel];
                    *p += (sq - *p) * self.rms_coeff;
                    worst = worst.max(p.max(0.0).sqrt());
                }
                worst
            } else {
                self.envelope.follow(&self.scratch_frame[..channels])
            };
            let level_db = 20.0 * level.max(1e-9).log10();
            let target = self.target_reduction_db(level_db);
            let coefficient = if target < self.reduction_db {
                self.attack
            } else {
                self.release
            };
            self.reduction_db += (target - self.reduction_db) * coefficient;
            deepest = deepest.min(self.reduction_db);
            let gain = db_to_gain(self.reduction_db + self.makeup_db);
            if (wet - 1.0).abs() <= 1e-12 {
                for channel in 0..channels {
                    signal[channel][index] *= gain;
                }
            } else {
                for channel in 0..channels {
                    let s = signal[channel][index];
                    signal[channel][index] = s * dry + (s * gain) * wet;
                }
            }
        }
        deepest
    }
}

/// The state of the sidechain duck, including persistent key HPF and envelope
/// follower for seamless, zero-allocation real-time streaming across chunks.
struct SidechainState {
    reduction_db: f64,
    attack: f64,
    release: f64,
    threshold_db: f64,
    ratio: f64,
    depth_db: f64,
    key_hpf: Option<Biquad>,
    key_envelope: Envelope,
    scratch_key_frame: Vec<f64>,
}

impl SidechainState {
    fn new(settings: &SidechainSettings, channels: usize, sample_rate: u32) -> Self {
        let ch = channels.max(1);
        let key_hpf = settings
            .key_hpf_hz
            .filter(|f| f.is_finite() && *f > 0.0)
            .map(|freq| {
                let mut hpf = Biquad::new(ch);
                hpf.set(biquad_high_pass_q_coefficients(
                    freq,
                    std::f64::consts::FRAC_1_SQRT_2,
                    sample_rate.max(1) as f64,
                ));
                hpf
            });
        SidechainState {
            reduction_db: 0.0,
            attack: smoothing_coefficient(settings.attack_ms, sample_rate),
            release: smoothing_coefficient(settings.release_ms, sample_rate),
            threshold_db: settings.threshold_db,
            ratio: settings.ratio.max(1.0),
            depth_db: settings.depth_db.abs(),
            key_hpf,
            key_envelope: Envelope::new(ch, settings.attack_ms, settings.release_ms, sample_rate),
            scratch_key_frame: vec![0.0; ch],
        }
    }

    /// Applies the duck using pre-measured per-frame key levels (in dBFS).
    fn process(&mut self, signal: &mut [Vec<f64>], key: Option<&Vec<f64>>) -> f64 {
        let Some(key) = key else {
            return 0.0;
        };
        let mut deepest = 0.0f64;
        let slope = 1.0 - 1.0 / self.ratio;
        for index in 0..signal.first().map(Vec::len).unwrap_or(0) {
            let Some(key_db) = key.get(index).copied() else {
                continue;
            };
            let over = key_db - self.threshold_db;
            let target = if over > 0.0 {
                -(over * slope).min(self.depth_db)
            } else {
                0.0
            };
            let coefficient = if target < self.reduction_db {
                self.attack
            } else {
                self.release
            };
            self.reduction_db += (target - self.reduction_db) * coefficient;
            deepest = deepest.min(self.reduction_db);
            if self.reduction_db < 0.0 {
                let gain = db_to_gain(self.reduction_db);
                for channel in 0..signal.len() {
                    signal[channel][index] *= gain;
                }
            }
        }
        deepest
    }

    /// Applies continuous streaming sidechain ducking from an interleaved key
    /// buffer, preserving the key HPF and key envelope across chunk boundaries
    /// with zero per-chunk heap allocations.
    fn process_streaming(&mut self, signal: &mut [Vec<f64>], key_interleaved: &[f64]) -> f64 {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 {
            return 0.0;
        }
        if self.scratch_key_frame.len() < channels {
            self.scratch_key_frame.resize(channels, 0.0);
        }
        let key_frames = key_interleaved.len() / channels;
        let slope = 1.0 - 1.0 / self.ratio;
        let mut deepest = 0.0f64;
        for index in 0..frames {
            for ch in 0..channels {
                let raw = if index < key_frames {
                    key_interleaved[index * channels + ch]
                } else {
                    0.0
                };
                self.scratch_key_frame[ch] = if let Some(hpf) = &mut self.key_hpf {
                    hpf.process_sample(ch, raw)
                } else {
                    raw
                };
            }
            let level = self.key_envelope.follow(&self.scratch_key_frame[..channels]);
            let key_db = 20.0 * level.max(1e-9).log10();
            let over = key_db - self.threshold_db;
            let target = if over > 0.0 {
                -(over * slope).min(self.depth_db)
            } else {
                0.0
            };
            let coefficient = if target < self.reduction_db {
                self.attack
            } else {
                self.release
            };
            self.reduction_db += (target - self.reduction_db) * coefficient;
            deepest = deepest.min(self.reduction_db);
            if self.reduction_db < 0.0 {
                let gain = db_to_gain(self.reduction_db);
                for ch in 0..channels {
                    signal[ch][index] *= gain;
                }
            }
        }
        deepest
    }
}

/// Phase-coherent Linkwitz-Riley LR4 (24 dB/oct) split-band and wideband de-esser.
///
/// The split-band path cascades two 2nd-order Butterworth LPFs and two 2nd-order
/// Butterworth HPFs at `split_hz`, producing zero-degree phase difference and
/// exact unity all-pass summation (`|H_LP + g * H_HP| <= 1.0` for all `0 <= g <= 1`)
/// with zero magnitude bump at the crossover frequency.
struct DeEsserState {
    split_low_1: Biquad,
    split_low_2: Biquad,
    split_high_1: Biquad,
    split_high_2: Biquad,
    sibilance: Biquad,
    sibilance_envelope: Envelope,
    upper_envelope: Envelope,
    reduction_db: f64,
    threshold_db: f64,
    ratio: f64,
    max_reduction_db: f64,
    attack: f64,
    release: f64,
    listen: bool,
    wideband: bool,
    scratch_low: Vec<f64>,
    scratch_high: Vec<f64>,
    scratch_sibilance: Vec<f64>,
}

impl DeEsserState {
    fn new(settings: &DeEsserSettings, channels: usize, sample_rate: u32) -> Self {
        let rate = sample_rate.max(1) as f64;
        let lp_coeff = low_pass_coefficients(settings.split_hz, rate);
        let hp_coeff = high_pass_butterworth_coefficients(settings.split_hz, rate);
        let mut split_low_1 = Biquad::new(channels);
        split_low_1.set(lp_coeff);
        let mut split_low_2 = Biquad::new(channels);
        split_low_2.set(lp_coeff);
        let mut split_high_1 = Biquad::new(channels);
        split_high_1.set(hp_coeff);
        let mut split_high_2 = Biquad::new(channels);
        split_high_2.set(hp_coeff);
        let mut sibilance = Biquad::new(channels);
        sibilance.set(band_pass_coefficients(
            settings.frequency_hz,
            settings.q,
            rate,
        ));
        DeEsserState {
            split_low_1,
            split_low_2,
            split_high_1,
            split_high_2,
            sibilance,
            sibilance_envelope: Envelope::new(
                channels,
                settings.attack_ms,
                settings.release_ms,
                sample_rate,
            ),
            upper_envelope: Envelope::new(
                channels,
                settings.attack_ms,
                settings.release_ms,
                sample_rate,
            ),
            reduction_db: 0.0,
            threshold_db: settings.threshold_db,
            ratio: settings.ratio.max(1.0),
            max_reduction_db: settings.max_reduction_db.abs(),
            attack: smoothing_coefficient(settings.attack_ms, sample_rate),
            release: smoothing_coefficient(settings.release_ms, sample_rate),
            listen: settings.listen,
            wideband: settings.wideband,
            scratch_low: vec![0.0; channels],
            scratch_high: vec![0.0; channels],
            scratch_sibilance: vec![0.0; channels],
        }
    }

    /// Applies the de-esser to a signal and returns the deepest reduction it
    /// applied, in decibels. Performs zero heap allocations in steady state.
    fn process(&mut self, signal: &mut [Vec<f64>]) -> f64 {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 {
            return 0.0;
        }
        if self.scratch_low.len() < channels {
            self.scratch_low.resize(channels, 0.0);
            self.scratch_high.resize(channels, 0.0);
            self.scratch_sibilance.resize(channels, 0.0);
        }
        let slope = 1.0 - 1.0 / self.ratio;
        let mut deepest = 0.0f64;
        for index in 0..frames {
            for channel in 0..channels {
                let input = signal[channel][index];
                let l1 = self.split_low_1.process_sample(channel, input);
                self.scratch_low[channel] = self.split_low_2.process_sample(channel, l1);
                let h1 = self.split_high_1.process_sample(channel, input);
                self.scratch_high[channel] = self.split_high_2.process_sample(channel, h1);
                self.scratch_sibilance[channel] = self.sibilance.process_sample(channel, input);
            }
            let sibilance_level = self
                .sibilance_envelope
                .follow(&self.scratch_sibilance[..channels]);
            let upper_level = self
                .upper_envelope
                .follow(&self.scratch_high[..channels]);
            let weight = if self.wideband {
                1.0
            } else if upper_level > 1e-12 {
                (sibilance_level / upper_level).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let sibilance_db = 20.0 * sibilance_level.max(1e-9).log10();
            let over = sibilance_db - self.threshold_db;
            let target = if over > 0.0 {
                -(over * slope).min(self.max_reduction_db)
            } else {
                0.0
            };
            let coefficient = if target < self.reduction_db {
                self.attack
            } else {
                self.release
            };
            self.reduction_db += (target - self.reduction_db) * coefficient;
            let applied_db = self.reduction_db * weight;
            deepest = deepest.min(applied_db);
            let gain = db_to_gain(applied_db);
            for channel in 0..channels {
                signal[channel][index] = if self.listen {
                    self.scratch_sibilance[channel]
                } else if self.wideband {
                    signal[channel][index] * gain
                } else {
                    self.scratch_low[channel] + self.scratch_high[channel] * gain
                };
            }
        }
        deepest
    }
}

/// Dynamic EQ band using a band-pass sidechain detector and unconditionally
/// stable Cytomic trapezoidal State-Variable Filter (SVF) peaking bell.
struct DynamicEqBandState {
    g: f64,
    q: f64,
    threshold_db: f64,
    ratio: f64,
    range_db: f64,
    attack: f64,
    release: f64,
    channel_target: EqChannelTarget,
    detector: Biquad,
    envelope: Envelope,
    current_gain_db: f64,
    ic1eq: Vec<f64>,
    ic2eq: Vec<f64>,
    scratch_det: Vec<f64>,
}

impl DynamicEqBandState {
    fn new(settings: &DynamicEqBand, channels: usize, sample_rate: u32) -> Self {
        let rate = sample_rate.max(1) as f64;
        let freq = safe_frequency_hz(settings.frequency_hz, rate);
        let q = settings.q.clamp(0.1, 30.0);
        let g = (std::f64::consts::PI * freq / rate).tan();
        let mut detector = Biquad::new(channels);
        detector.set(band_pass_coefficients(freq, q, rate));
        DynamicEqBandState {
            g,
            q,
            threshold_db: settings.threshold_db,
            ratio: settings.ratio.max(1.0),
            range_db: settings.range_db.clamp(-24.0, 24.0),
            attack: smoothing_coefficient(settings.attack_ms, sample_rate),
            release: smoothing_coefficient(settings.release_ms, sample_rate),
            channel_target: settings.channel,
            detector,
            envelope: Envelope::new(channels, settings.attack_ms, settings.release_ms, sample_rate),
            current_gain_db: 0.0,
            ic1eq: vec![0.0; channels],
            ic2eq: vec![0.0; channels],
            scratch_det: vec![0.0; channels],
        }
    }

    #[inline]
    fn svf_bell_sample(&mut self, channel: usize, v0: f64, a1: f64, a2: f64, a3: f64, m1: f64) -> f64 {
        let ic1 = self.ic1eq[channel];
        let ic2 = self.ic2eq[channel];
        let v3 = v0 - ic2;
        let v1 = a1 * ic1 + a2 * v3;
        let v2 = ic2 + a2 * ic1 + a3 * v3;
        self.ic1eq[channel] = 2.0 * v1 - ic1;
        self.ic2eq[channel] = 2.0 * v2 - ic2;
        v0 + m1 * v1
    }

    fn process(&mut self, signal: &mut [Vec<f64>], already_ms: bool) {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 || self.range_db.abs() <= 1e-9 {
            return;
        }
        if self.ic1eq.len() < channels {
            self.ic1eq.resize(channels, 0.0);
            self.ic2eq.resize(channels, 0.0);
            self.scratch_det.resize(channels, 0.0);
        }
        let slope = 1.0 - 1.0 / self.ratio;
        let scale = std::f64::consts::FRAC_1_SQRT_2;
        let targeted_stereo = channels == 2
            && matches!(
                self.channel_target,
                EqChannelTarget::Left
                    | EqChannelTarget::Right
                    | EqChannelTarget::Mid
                    | EqChannelTarget::Side
            );
        let target_ch = match self.channel_target {
            EqChannelTarget::Left | EqChannelTarget::Mid => 0,
            EqChannelTarget::Right | EqChannelTarget::Side => 1,
            _ => 0,
        };
        let needs_transform = targeted_stereo
            && (matches!(self.channel_target, EqChannelTarget::Mid | EqChannelTarget::Side)
                ^ already_ms);
        let target_channels: Vec<usize> = if self.channel_target == EqChannelTarget::Stereo {
            (0..channels).collect()
        } else {
            self.channel_target.matching_channels(channels)
        };
        if !targeted_stereo && target_channels.is_empty() {
            return;
        }

        for index in 0..frames {
            let level = if needs_transform {
                let c0 = signal[0][index];
                let c1 = signal[1][index];
                let target_sample = if target_ch == 0 {
                    (c0 + c1) * scale
                } else {
                    (c0 - c1) * scale
                };
                self.scratch_det[0] = self.detector.process_sample(target_ch, target_sample);
                self.scratch_det[1] = self.scratch_det[0];
                self.envelope.follow(&self.scratch_det[..1])
            } else if targeted_stereo {
                self.scratch_det[0] = self.detector.process_sample(target_ch, signal[target_ch][index]);
                self.envelope.follow(&self.scratch_det[..1])
            } else {
                for (slot, &ch) in target_channels.iter().enumerate() {
                    self.scratch_det[slot] = self.detector.process_sample(ch, signal[ch][index]);
                }
                self.envelope.follow(&self.scratch_det[..target_channels.len()])
            };

            let level_db = 20.0 * level.max(1e-9).log10();
            let over = level_db - self.threshold_db;
            let target_db = if over > 0.0 {
                let mag = (over * slope).min(self.range_db.abs());
                if self.range_db < 0.0 { -mag } else { mag }
            } else {
                0.0
            };
            let coeff = if target_db.abs() > self.current_gain_db.abs() {
                self.attack
            } else {
                self.release
            };
            self.current_gain_db += (target_db - self.current_gain_db) * coeff;

            let amp = 10f64.powf(self.current_gain_db / 40.0);
            let k = 1.0 / (self.q * amp);
            let a1 = 1.0 / (1.0 + self.g * (self.g + k));
            let a2 = self.g * a1;
            let a3 = self.g * a2;
            let m1 = k * (amp * amp - 1.0);

            if needs_transform {
                let c0 = signal[0][index];
                let c1 = signal[1][index];
                let mut a = (c0 + c1) * scale;
                let mut b = (c0 - c1) * scale;
                if target_ch == 0 {
                    a = self.svf_bell_sample(0, a, a1, a2, a3, m1);
                } else {
                    b = self.svf_bell_sample(1, b, a1, a2, a3, m1);
                }
                signal[0][index] = (a + b) * scale;
                signal[1][index] = (a - b) * scale;
            } else if targeted_stereo {
                signal[target_ch][index] =
                    self.svf_bell_sample(target_ch, signal[target_ch][index], a1, a2, a3, m1);
            } else {
                for &ch in &target_channels {
                    signal[ch][index] = self.svf_bell_sample(ch, signal[ch][index], a1, a2, a3, m1);
                }
            }
        }
    }
}

/// 3-band Linkwitz-Riley LR4 (24 dB/oct) multiband compressor with all-pass
/// phase alignment on the Low band for flat unity summation.
struct MultibandState {
    low_lp_1: Biquad,
    low_lp_2: Biquad,
    low_hp_1: Biquad,
    low_hp_2: Biquad,
    low_phase_ap: Biquad,
    high_lp_1: Biquad,
    high_lp_2: Biquad,
    high_hp_1: Biquad,
    high_hp_2: Biquad,
    low_comp: CompressorState,
    mid_comp: CompressorState,
    high_comp: CompressorState,
    low_buf: Vec<Vec<f64>>,
    mid_buf: Vec<Vec<f64>>,
    high_buf: Vec<Vec<f64>>,
}

impl MultibandState {
    fn new(settings: &MultibandSettings, channels: usize, sample_rate: u32) -> Self {
        let rate = sample_rate.max(1) as f64;
        let low_hz = settings.low_crossover_hz.clamp(20.0, rate * 0.4);
        let high_hz = settings
            .high_crossover_hz
            .clamp((low_hz * 1.25).min(rate * 0.45), rate * 0.45);
        let mk = |c: BiquadCoefficients| {
            let mut b = Biquad::new(channels);
            b.set(c);
            b
        };
        let low_lp = low_pass_coefficients(low_hz, rate);
        let low_hp = high_pass_butterworth_coefficients(low_hz, rate);
        let high_lp = low_pass_coefficients(high_hz, rate);
        let high_hp = high_pass_butterworth_coefficients(high_hz, rate);
        let low_ap = all_pass_lr4_coefficients(high_hz, rate);
        MultibandState {
            low_lp_1: mk(low_lp),
            low_lp_2: mk(low_lp),
            low_hp_1: mk(low_hp),
            low_hp_2: mk(low_hp),
            low_phase_ap: mk(low_ap),
            high_lp_1: mk(high_lp),
            high_lp_2: mk(high_lp),
            high_hp_1: mk(high_hp),
            high_hp_2: mk(high_hp),
            low_comp: CompressorState::new(&settings.low, channels, sample_rate),
            mid_comp: CompressorState::new(&settings.mid, channels, sample_rate),
            high_comp: CompressorState::new(&settings.high, channels, sample_rate),
            low_buf: (0..channels).map(|_| Vec::with_capacity(4096)).collect(),
            mid_buf: (0..channels).map(|_| Vec::with_capacity(4096)).collect(),
            high_buf: (0..channels).map(|_| Vec::with_capacity(4096)).collect(),
        }
    }

    fn process(&mut self, signal: &mut [Vec<f64>]) -> f64 {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 {
            return 0.0;
        }
        for buf in [&mut self.low_buf, &mut self.mid_buf, &mut self.high_buf] {
            if buf.len() != channels {
                *buf = (0..channels).map(|_| Vec::with_capacity(frames)).collect();
            }
            for ch_buf in buf.iter_mut() {
                ch_buf.resize(frames, 0.0);
            }
        }
        for ch in 0..channels {
            for frame in 0..frames {
                let x = signal[ch][frame];
                let l1 = self.low_lp_1.process_sample(ch, x);
                let l2 = self.low_lp_2.process_sample(ch, l1);
                self.low_buf[ch][frame] = self.low_phase_ap.process_sample(ch, l2);

                let mh1 = self.low_hp_1.process_sample(ch, x);
                let mh = self.low_hp_2.process_sample(ch, mh1);

                let m1 = self.high_lp_1.process_sample(ch, mh);
                self.mid_buf[ch][frame] = self.high_lp_2.process_sample(ch, m1);

                let h1 = self.high_hp_1.process_sample(ch, mh);
                self.high_buf[ch][frame] = self.high_hp_2.process_sample(ch, h1);
            }
        }
        let r_lo = self.low_comp.process(&mut self.low_buf);
        let r_mid = self.mid_comp.process(&mut self.mid_buf);
        let r_hi = self.high_comp.process(&mut self.high_buf);
        for ch in 0..channels {
            for frame in 0..frames {
                signal[ch][frame] =
                    self.low_buf[ch][frame] + self.mid_buf[ch][frame] + self.high_buf[ch][frame];
            }
        }
        r_lo.min(r_mid).min(r_hi)
    }
}

/// Dual-envelope transient shaper controlling attack punch and sustain tail.
struct TransientShaperState {
    fast_env: Envelope,
    slow_env: Envelope,
    sustain_env: Envelope,
    attack_db: f64,
    sustain_db: f64,
    gain_db: f64,
    smooth_coeff: f64,
    scratch_frame: Vec<f64>,
}

impl TransientShaperState {
    fn new(settings: &TransientShaperSettings, channels: usize, sample_rate: u32) -> Self {
        let atk = settings.attack_ms.clamp(0.5, 100.0);
        let rel = settings.release_ms.clamp(10.0, 2000.0);
        TransientShaperState {
            fast_env: Envelope::new(channels, 0.5, atk * 4.0, sample_rate),
            slow_env: Envelope::new(channels, atk * 6.0, rel, sample_rate),
            sustain_env: Envelope::new(channels, atk * 2.0, rel * 4.0, sample_rate),
            attack_db: settings.attack_db.clamp(-24.0, 24.0),
            sustain_db: settings.sustain_db.clamp(-24.0, 24.0),
            gain_db: 0.0,
            smooth_coeff: smoothing_coefficient(2.0, sample_rate),
            scratch_frame: vec![0.0; channels],
        }
    }

    fn process(&mut self, signal: &mut [Vec<f64>]) {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 {
            return;
        }
        if self.attack_db.abs() <= 1e-9 && self.sustain_db.abs() <= 1e-9 {
            return;
        }
        if self.scratch_frame.len() < channels {
            self.scratch_frame.resize(channels, 0.0);
        }
        for index in 0..frames {
            for ch in 0..channels {
                self.scratch_frame[ch] = signal[ch][index];
            }
            let fast = self.fast_env.follow(&self.scratch_frame[..channels]);
            let slow = self.slow_env.follow(&self.scratch_frame[..channels]);
            let sust = self.sustain_env.follow(&self.scratch_frame[..channels]);
            let atk_ratio = ((fast - slow).max(0.0) / (fast + 1e-6)).clamp(0.0, 1.0);
            let sus_ratio = ((sust - fast).max(0.0) / (sust + 1e-6)).clamp(0.0, 1.0);
            let target_db = (atk_ratio * self.attack_db + sus_ratio * self.sustain_db)
                .clamp(-24.0, 24.0);
            self.gain_db += (target_db - self.gain_db) * self.smooth_coeff;
            let gain = db_to_gain(self.gain_db);
            for ch in 0..channels {
                signal[ch][index] *= gain;
            }
        }
    }
}

/// Damped comb filter stage for algorithmic Aux reverb.
struct DampedComb {
    buf: Vec<f64>,
    pos: usize,
    feedback: f64,
    damp1: f64,
    damp2: f64,
    filter_store: f64,
}

impl DampedComb {
    fn new(len: usize, feedback: f64, damping: f64) -> Self {
        DampedComb {
            buf: vec![0.0; len.max(1)],
            pos: 0,
            feedback: feedback.clamp(0.0, 0.98),
            damp1: damping.clamp(0.0, 0.95),
            damp2: 1.0 - damping.clamp(0.0, 0.95),
            filter_store: 0.0,
        }
    }

    #[inline]
    fn tick(&mut self, input: f64) -> f64 {
        let out = self.buf[self.pos];
        self.filter_store = out * self.damp2 + self.filter_store * self.damp1;
        self.buf[self.pos] = input + self.filter_store * self.feedback;
        self.pos += 1;
        if self.pos >= self.buf.len() {
            self.pos = 0;
        }
        out
    }
}

/// All-pass diffuser stage for algorithmic Aux reverb.
struct AllPassDiffuser {
    buf: Vec<f64>,
    pos: usize,
    feedback: f64,
}

impl AllPassDiffuser {
    fn new(len: usize, feedback: f64) -> Self {
        AllPassDiffuser {
            buf: vec![0.0; len.max(1)],
            pos: 0,
            feedback,
        }
    }

    #[inline]
    fn tick(&mut self, input: f64) -> f64 {
        let buf_out = self.buf[self.pos];
        let out = -input + buf_out;
        self.buf[self.pos] = input + buf_out * self.feedback;
        self.pos += 1;
        if self.pos >= self.buf.len() {
            self.pos = 0;
        }
        out
    }
}

/// Pure-Rust Aux FX processor (algorithmic stereo reverb or damped stereo feedback delay).
enum AuxFxEngine {
    Reverb {
        pre_delay: Vec<Vec<f64>>,
        pre_pos: usize,
        combs: Vec<[DampedComb; 4]>,
        allpasses: Vec<[AllPassDiffuser; 2]>,
    },
    Delay {
        lines: Vec<Vec<f64>>,
        positions: Vec<usize>,
        lp_state: Vec<f64>,
        feedback: f64,
        damping: f64,
    },
}

struct AuxFxState {
    wet: f64,
    engine: AuxFxEngine,
}

impl AuxFxState {
    fn new(settings: &AuxFxSettings, channels: usize, sample_rate: u32) -> Self {
        let ch = channels.max(1);
        let rate = sample_rate.max(1) as f64;
        let wet = settings.wet.clamp(0.0, 1.0);
        let damping = settings.damping.clamp(0.0, 0.95);
        let engine = match settings.kind {
            AuxFxKind::Reverb => {
                let pre_len = ((settings.pre_delay_ms.clamp(0.0, 200.0) * 0.001 * rate).round()
                    as usize)
                    .max(1);
                let rt60 = settings.decay_seconds.clamp(0.1, 15.0);
                // Mutually prime comb lengths (scaled from 44.1 kHz Freeverb geometry)
                let base_combs: [f64; 4] = [1116.0, 1277.0, 1422.0, 1617.0];
                let base_ap: [f64; 2] = [556.0, 341.0];
                let scale = rate / 44_100.0;
                let mut combs = Vec::with_capacity(ch);
                let mut allpasses = Vec::with_capacity(ch);
                for c in 0..ch {
                    let spread = (c as f64) * 23.0 * scale;
                    let comb_arr = std::array::from_fn(|k| {
                        let len = ((base_combs[k] * scale + spread).round() as usize).max(8);
                        let delay_s = len as f64 / rate;
                        let fb = 10f64.powf(-3.0 * delay_s / rt60).clamp(0.1, 0.96);
                        DampedComb::new(len, fb, damping)
                    });
                    let ap_arr = std::array::from_fn(|k| {
                        let len = ((base_ap[k] * scale + spread * 0.5).round() as usize).max(4);
                        AllPassDiffuser::new(len, 0.5)
                    });
                    combs.push(comb_arr);
                    allpasses.push(ap_arr);
                }
                AuxFxEngine::Reverb {
                    pre_delay: vec![vec![0.0; pre_len]; ch],
                    pre_pos: 0,
                    combs,
                    allpasses,
                }
            }
            AuxFxKind::Delay => {
                let left_len = ((settings.delay_ms.clamp(1.0, 2000.0) * 0.001 * rate).round()
                    as usize)
                    .max(1);
                let right_len = ((settings.right_delay_ms.clamp(1.0, 2000.0) * 0.001 * rate).round()
                    as usize)
                    .max(1);
                let lines = (0..ch)
                    .map(|c| {
                        let len = if c % 2 == 0 { left_len } else { right_len };
                        vec![0.0; len]
                    })
                    .collect();
                AuxFxEngine::Delay {
                    lines,
                    positions: vec![0; ch],
                    lp_state: vec![0.0; ch],
                    feedback: settings.feedback.clamp(0.0, 0.95),
                    damping,
                }
            }
        };
        AuxFxState { wet, engine }
    }

    fn process(&mut self, signal: &mut [Vec<f64>]) {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 {
            return;
        }
        let wet = self.wet;
        let dry = 1.0 - wet;
        match &mut self.engine {
            AuxFxEngine::Reverb {
                pre_delay,
                pre_pos,
                combs,
                allpasses,
            } => {
                let pre_len = pre_delay.first().map(Vec::len).unwrap_or(1);
                for frame in 0..frames {
                    for ch in 0..channels.min(combs.len()) {
                        let dry_s = signal[ch][frame];
                        let delayed = if pre_len > 1 {
                            let d = pre_delay[ch][*pre_pos];
                            pre_delay[ch][*pre_pos] = dry_s;
                            d
                        } else {
                            dry_s
                        };
                        let mut acc = 0.0;
                        for comb in combs[ch].iter_mut() {
                            acc += comb.tick(delayed);
                        }
                        acc *= 0.25;
                        for ap in allpasses[ch].iter_mut() {
                            acc = ap.tick(acc);
                        }
                        signal[ch][frame] = dry_s * dry + acc * wet;
                    }
                    *pre_pos += 1;
                    if *pre_pos >= pre_len {
                        *pre_pos = 0;
                    }
                }
            }
            AuxFxEngine::Delay {
                lines,
                positions,
                lp_state,
                feedback,
                damping,
            } => {
                let d1 = *damping;
                let d2 = 1.0 - d1;
                let fb = *feedback;
                for frame in 0..frames {
                    for ch in 0..channels.min(lines.len()) {
                        let dry_s = signal[ch][frame];
                        let pos = positions[ch];
                        let delayed = lines[ch][pos];
                        lp_state[ch] = delayed * d2 + lp_state[ch] * d1;
                        lines[ch][pos] = dry_s + lp_state[ch] * fb;
                        positions[ch] = (pos + 1) % lines[ch].len();
                        signal[ch][frame] = dry_s * dry + delayed * wet;
                    }
                }
            }
        }
    }
}

/// Exact L1-norm upper bound over inter-sample phases `1..TRUE_PEAK_PHASES`
/// of the 4x Kaiser-windowed sinc kernel. By Hölder's inequality, when every
/// sample in a 25-sample window has magnitude `<= ceiling / L1_max`, no
/// inter-sample peak can exceed `ceiling`.
fn true_peak_kernel_l1_max() -> f64 {
    static L1_MAX: OnceLock<f64> = OnceLock::new();
    *L1_MAX.get_or_init(|| {
        true_peak_kernels()[1..]
            .iter()
            .map(|k| k.iter().map(|w| w.abs()).sum::<f64>())
            .fold(1.0f64, f64::max)
    })
}

/// Causal, zero-allocation streaming true-peak lookahead limiter for live
/// `RealTimeStrip` audio callbacks. Uses a persistent 4x Kaiser-windowed sinc
/// history ring, an exact Hölder-inequality quiet-window fast path, a
/// fixed-capacity O(1)-amortized monotonic deque, a persistent audio delay
/// line, and a causal boxcar attack smoother guaranteeing `g[k] <= req[k]`
/// with zero chunk-boundary clicks.
struct StreamingLimiterState {
    ceiling: f64,
    fast_thresh: f64,
    channels: usize,
    lookahead: usize,
    attack_len: usize,
    release_coeff: f64,
    delay_len: usize,
    delay: Vec<Vec<f64>>,
    delay_pos: usize,
    tp_hist: Vec<Vec<f64>>,
    tp_pos: usize,
    hot_countdown: Vec<usize>,
    deque_idx: Vec<u64>,
    deque_val: Vec<f64>,
    deque_head: usize,
    deque_len: usize,
    deque_cap: usize,
    sample_clock: u64,
    release_gain: f64,
    attack_ring: Vec<f64>,
    attack_pos: usize,
    attack_sum: f64,
    resum_counter: u32,
    reduction_db: f64,
    scratch_window: [f64; TRUE_PEAK_TAPS],
}

impl StreamingLimiterState {
    fn new(settings: LimiterSettings, channels: usize, sample_rate: u32) -> Self {
        let rate = sample_rate.max(1);
        let ch = channels.max(1);
        let ceiling = db_to_gain(settings.ceiling_db);
        let fast_thresh = (ceiling / true_peak_kernel_l1_max()) * (1.0 - 1e-12);
        let lookahead = ((settings.lookahead_ms.max(0.0) * 0.001 * rate as f64).round() as usize)
            .max(1);
        let attack_len = ((settings.attack_ms.max(0.0) * 0.001 * rate as f64).round() as usize)
            .clamp(1, lookahead);
        let release_coeff = smoothing_coefficient(settings.release_ms, rate);
        let delay_len = (TRUE_PEAK_HALF + lookahead - 1).max(1);
        let deque_cap = lookahead + 2;
        StreamingLimiterState {
            ceiling,
            fast_thresh,
            channels: ch,
            lookahead,
            attack_len,
            release_coeff,
            delay_len,
            delay: vec![vec![0.0; delay_len]; ch],
            delay_pos: 0,
            tp_hist: vec![vec![0.0; TRUE_PEAK_TAPS]; ch],
            tp_pos: 0,
            hot_countdown: vec![0; ch],
            deque_idx: vec![0; deque_cap],
            deque_val: vec![1.0; deque_cap],
            deque_head: 0,
            deque_len: 0,
            deque_cap,
            sample_clock: 0,
            release_gain: 1.0,
            attack_ring: vec![1.0; attack_len],
            attack_pos: 0,
            attack_sum: attack_len as f64,
            resum_counter: 0,
            reduction_db: 0.0,
            scratch_window: [0.0; TRUE_PEAK_TAPS],
        }
    }

    fn latency_frames(&self) -> usize {
        self.delay_len
    }

    /// Process one streaming chunk in place with zero heap allocations and
    /// continuous causal lookahead across arbitrary chunk boundaries.
    fn process(&mut self, signal: &mut [Vec<f64>]) -> f64 {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len().min(self.channels);
        if frames == 0 || channels == 0 {
            return self.reduction_db;
        }
        let kernels = true_peak_kernels();
        let lookahead_u64 = self.lookahead as u64;
        let cap = self.deque_cap;
        let mut deepest = 1.0f64;

        for frame in 0..frames {
            // 1. Push incoming samples into the 25-tap FIR ring; only evaluate
            //    the 4x polyphase sinc dot products on channels whose window
            //    contains a sample above `ceiling / L1_max` (exact Hölder bound).
            let mut peak = 0.0f64;
            let tp_pos = self.tp_pos;
            let mut any_hot = false;
            for ch in 0..channels {
                let x = signal[ch][frame];
                self.tp_hist[ch][tp_pos] = x;
                if x.abs() > self.fast_thresh {
                    self.hot_countdown[ch] = TRUE_PEAK_TAPS;
                    any_hot = true;
                } else if self.hot_countdown[ch] > 0 {
                    self.hot_countdown[ch] -= 1;
                    any_hot = true;
                }
            }
            if any_hot {
                for ch in 0..channels {
                    if self.hot_countdown[ch] == 0 {
                        continue;
                    }
                    let mut idx = tp_pos + 1;
                    if idx == TRUE_PEAK_TAPS {
                        idx = 0;
                    }
                    for tap in 0..TRUE_PEAK_TAPS {
                        self.scratch_window[tap] = self.tp_hist[ch][idx];
                        idx += 1;
                        if idx == TRUE_PEAK_TAPS {
                            idx = 0;
                        }
                    }
                    peak = peak.max(self.scratch_window[TRUE_PEAK_HALF].abs());
                    for kernel in &kernels[1..] {
                        peak = peak.max(dot25(&self.scratch_window, kernel).abs());
                    }
                }
            }
            self.tp_pos = if tp_pos + 1 == TRUE_PEAK_TAPS {
                0
            } else {
                tp_pos + 1
            };

            // 2. Push `(clock, req)` into the fixed-capacity monotonic deque.
            let req = if any_hot && peak > self.ceiling {
                (self.ceiling / peak).min(1.0)
            } else {
                1.0
            };
            while self.deque_len > 0 {
                let back_slot = (self.deque_head + self.deque_len - 1) % cap;
                if self.deque_val[back_slot] >= req {
                    self.deque_len -= 1;
                } else {
                    break;
                }
            }
            let push_slot = (self.deque_head + self.deque_len) % cap;
            self.deque_idx[push_slot] = self.sample_clock;
            self.deque_val[push_slot] = req;
            self.deque_len += 1;

            while self.deque_len > 0
                && self.deque_idx[self.deque_head] + lookahead_u64 <= self.sample_clock
            {
                self.deque_head = (self.deque_head + 1) % cap;
                self.deque_len -= 1;
            }
            let window_min = self.deque_val[self.deque_head];

            // 3. Asymmetric release follower (always <= window_min) followed by
            //    causal boxcar attack smoother of length `attack_len <= lookahead`.
            if window_min < self.release_gain {
                self.release_gain = window_min;
            } else {
                self.release_gain += (window_min - self.release_gain) * self.release_coeff;
            }
            let old = self.attack_ring[self.attack_pos];
            self.attack_ring[self.attack_pos] = self.release_gain;
            self.attack_sum += self.release_gain - old;
            self.attack_pos += 1;
            if self.attack_pos >= self.attack_len {
                self.attack_pos = 0;
            }
            self.resum_counter = self.resum_counter.wrapping_add(1);
            if self.resum_counter & 4095 == 0 {
                self.attack_sum = self.attack_ring.iter().sum();
            }
            let gain = (self.attack_sum / self.attack_len as f64).clamp(0.0, 1.0);
            deepest = deepest.min(gain);

            // 4. Advance the causal audio delay line and apply smooth gain.
            let dpos = self.delay_pos;
            for ch in 0..channels {
                let delayed = self.delay[ch][dpos];
                self.delay[ch][dpos] = signal[ch][frame];
                signal[ch][frame] = delayed * gain;
            }
            self.delay_pos = if dpos + 1 == self.delay_len {
                0
            } else {
                dpos + 1
            };
            self.sample_clock = self.sample_clock.wrapping_add(1);
        }

        self.reduction_db = if deepest > 0.0 {
            (20.0 * deepest.log10()).min(0.0)
        } else {
            0.0
        };
        self.reduction_db
    }
}

/// The key levels of one sidechain, one per frame, in decibels.
fn sidechain_levels(
    source: &Block,
    settings: &SidechainSettings,
    sync_offset_ms: f64,
    sample_rate: u32,
    frames: usize,
) -> Vec<f64> {
    let channels = source.channels();
    let mut planar = vec![vec![0.0; frames]; channels];
    let samples = source.samples();
    let copy_frames = source.frames().min(frames);
    for frame in 0..copy_frames {
        for ch in 0..channels {
            planar[ch][frame] = f64::from(samples[frame * channels + ch]);
        }
    }
    if sync_offset_ms != 0.0 {
        apply_sync_offset(&mut planar, sync_offset_ms, sample_rate);
    }
    if let Some(hpf_hz) = settings.key_hpf_hz.filter(|f| f.is_finite() && *f > 0.0) {
        let mut hpf = Biquad::new(channels);
        hpf.set(biquad_high_pass_q_coefficients(
            hpf_hz,
            std::f64::consts::FRAC_1_SQRT_2,
            sample_rate.max(1) as f64,
        ));
        hpf.process(&mut planar);
    }
    let mut envelope = Envelope::new(
        channels,
        settings.attack_ms,
        settings.release_ms,
        sample_rate,
    );
    let mut levels = Vec::with_capacity(frames);
    let mut frame = vec![0.0; channels];
    for index in 0..frames {
        for channel in 0..channels {
            frame[channel] = planar[channel][index];
        }
        let level = envelope.follow(&frame);
        levels.push(20.0 * level.max(1e-9).log10());
    }
    levels
}

/// The modified Bessel function of the first kind at zero order, by its
/// series. It shapes the true-peak kernel.
fn bessel_zero(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for step in 1..80 {
        term *= x * x / (4.0 * (step * step) as f64);
        sum += term;
    }
    sum
}

/// Cached 4x polyphase Kaiser-windowed sinc true-peak reconstruction kernels.
fn true_peak_kernels() -> &'static [[f64; TRUE_PEAK_TAPS]; TRUE_PEAK_PHASES] {
    static KERNELS: OnceLock<[[f64; TRUE_PEAK_TAPS]; TRUE_PEAK_PHASES]> = OnceLock::new();
    KERNELS.get_or_init(|| {
        let scale = bessel_zero(TRUE_PEAK_WINDOW);
        let mut kernels = [[0.0f64; TRUE_PEAK_TAPS]; TRUE_PEAK_PHASES];
        for (phase_index, taps) in kernels.iter_mut().enumerate() {
            let phase = phase_index as f64 / TRUE_PEAK_PHASES as f64;
            let mut sum = 0.0;
            for (index, slot) in taps.iter_mut().enumerate() {
                let offset = TRUE_PEAK_HALF as f64 - index as f64;
                let argument = offset + phase;
                let sinc = if argument == 0.0 {
                    1.0
                } else {
                    (std::f64::consts::PI * argument).sin() / (std::f64::consts::PI * argument)
                };
                let edge = (offset / TRUE_PEAK_RADIUS).abs().min(1.0);
                let window =
                    bessel_zero(TRUE_PEAK_WINDOW * (1.0 - edge * edge).max(0.0).sqrt()) / scale;
                let tap = sinc * window;
                sum += tap;
                *slot = tap;
            }
            if sum != 0.0 {
                for tap in taps.iter_mut() {
                    *tap /= sum;
                }
            }
        }
        kernels
    })
}

/// Exact O(N) centred sliding-window minimum over `[i - radius, i + radius]`
/// using a monotonic deque.
fn centered_sliding_min(values: &[f64], radius: usize) -> Vec<f64> {
    let n = values.len();
    if n == 0 {
        return Vec::new();
    }
    if radius == 0 {
        return values.to_vec();
    }
    let mut out = vec![1.0f64; n];
    let mut deque: VecDeque<usize> = VecDeque::with_capacity((2 * radius + 2).min(n));
    let mut right = 0usize;
    for (i, slot) in out.iter_mut().enumerate() {
        let target_right = (i + radius).min(n - 1);
        while right <= target_right {
            let v = values[right];
            while let Some(&back) = deque.back() {
                if values[back] >= v {
                    deque.pop_back();
                } else {
                    break;
                }
            }
            deque.push_back(right);
            right += 1;
        }
        let left = i.saturating_sub(radius);
        while let Some(&front) = deque.front() {
            if front < left {
                deque.pop_front();
            } else {
                break;
            }
        }
        if let Some(&front) = deque.front() {
            *slot = values[front];
        }
    }
    out
}

/// The look-ahead limiter that holds the true peak under a ceiling.
struct LimiterState {
    settings: LimiterSettings,
    channels: usize,
    sample_rate: u32,
    /// The gain the limiter is holding between blocks.
    gain: f64,
    /// The deepest reduction the limiter has applied, in decibels.
    reduction_db: f64,
}

impl LimiterState {
    fn new(settings: LimiterSettings, channels: usize, sample_rate: u32) -> Self {
        LimiterState {
            settings,
            channels,
            sample_rate,
            gain: 1.0,
            reduction_db: 0.0,
        }
    }

    /// Takes new settings and the channel count of the mix.
    fn ensure(&mut self, settings: LimiterSettings, channels: usize, sample_rate: u32) {
        if self.channels != channels || self.sample_rate != sample_rate {
            self.gain = 1.0;
        }
        self.settings = settings;
        self.channels = channels;
        self.sample_rate = sample_rate;
    }

    /// Limits the signal and returns the reduction the limiter applied.
    fn process(&mut self, signal: &mut [Vec<f64>], workers: usize) -> f64 {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        if frames == 0 {
            return self.reduction_db;
        }
        let ceiling = db_to_gain(self.settings.ceiling_db);
        let lookahead = ((self.settings.lookahead_ms.max(0.0) * 0.001 * self.sample_rate as f64)
            .round() as usize)
            .max(1);
        let attack = smoothing_coefficient(self.settings.attack_ms, self.sample_rate);
        let release = smoothing_coefficient(self.settings.release_ms, self.sample_rate);

        // The gain every frame needs on its own.
        let peaks = frame_peaks(signal, frames, workers);
        let mut required = vec![1.0f64; frames];
        for frame in 0..frames {
            required[frame] = if peaks[frame] > 1e-12 {
                (ceiling / peaks[frame]).min(1.0)
            } else {
                1.0
            };
        }

        // O(N) centred sliding-window minimum over the look-ahead span.
        let window = centered_sliding_min(&required, lookahead);

        // Smooth attack/release gain trajectory charged to the opening lookahead window.
        let mut gain = self.gain.min(window[0]);
        let mut applied = vec![1.0f64; frames];
        for frame in 0..frames {
            let target = window[frame];
            let coefficient = if target < gain { attack } else { release };
            gain += coefficient * (target - gain);
            applied[frame] = gain.min(1.0);
        }
        self.gain = gain;

        // Iterative true-peak guarantee pass (at most 3 passes, O(N) per pass).
        let original: Vec<Vec<f64>> = signal.to_vec();
        for _ in 0..3 {
            for channel in 0..signal.len() {
                for frame in 0..frames {
                    signal[channel][frame] = original[channel][frame] * applied[frame];
                }
            }
            let measured = frame_peaks(signal, frames, workers);
            let mut over = false;
            let mut factors = vec![1.0f64; frames];
            for frame in 0..frames {
                if measured[frame] > ceiling * (1.0 + 1e-9) {
                    over = true;
                    factors[frame] = ceiling / measured[frame];
                }
            }
            if !over {
                break;
            }
            let correction = centered_sliding_min(&factors, TRUE_PEAK_HALF);
            for frame in 0..frames {
                applied[frame] *= correction[frame];
            }
        }

        let mut deepest = 1.0f64;
        for &g in &applied {
            deepest = deepest.min(g);
        }
        self.reduction_db = if deepest > 0.0 {
            (20.0 * deepest.log10()).min(0.0)
        } else {
            0.0
        };
        self.reduction_db
    }
}

/// Evaluate true-peak frame envelopes for a slice range `[start..end)` using
/// runtime-dispatched SIMD 25-tap dot products.
fn frame_peaks_range(signal: &[Vec<f64>], frames: usize, start: usize, end: usize, out: &mut [f64]) {
    let kernels = true_peak_kernels();
    let mut window = [0.0f64; TRUE_PEAK_TAPS];
    for (local, frame) in (start..end).enumerate() {
        let mut peak = 0.0f64;
        let interior = frame >= TRUE_PEAK_HALF && frame + TRUE_PEAK_HALF < frames;
        for channel in signal {
            peak = peak.max(channel[frame].abs());
            if interior {
                let slice: &[f64; TRUE_PEAK_TAPS] = channel
                    [frame - TRUE_PEAK_HALF..=frame + TRUE_PEAK_HALF]
                    .try_into()
                    .expect("interior 25-sample window");
                for kernel in &kernels[1..] {
                    peak = peak.max(dot25(slice, kernel).abs());
                }
            } else {
                for (tap, slot) in window.iter_mut().enumerate() {
                    let index = frame as isize + tap as isize - TRUE_PEAK_HALF as isize;
                    *slot = if index < 0 || index as usize >= frames {
                        0.0
                    } else {
                        channel[index as usize]
                    };
                }
                for kernel in &kernels[1..] {
                    peak = peak.max(dot25(&window, kernel).abs());
                }
            }
        }
        out[local] = peak;
    }
}

/// The largest magnitude every frame of a signal reaches, counting the
/// band-limited reconstruction of the frame. Parallelizes deterministically
/// over frame chunks when multiple workers are admitted.
fn frame_peaks(signal: &[Vec<f64>], frames: usize, workers: usize) -> Vec<f64> {
    let mut peaks = vec![0.0f64; frames];
    let active_workers = workers.max(1);
    if active_workers == 1 || frames < 16_384 {
        frame_peaks_range(signal, frames, 0, frames, &mut peaks);
        return peaks;
    }
    let chunk_size = frames.div_ceil(active_workers).max(4096);
    thread::scope(|scope| {
        let mut handles = Vec::new();
        for (chunk_idx, out_chunk) in peaks.chunks_mut(chunk_size).enumerate() {
            let start = chunk_idx * chunk_size;
            let end = start + out_chunk.len();
            handles.push(scope.spawn(move || {
                frame_peaks_range(signal, frames, start, end, out_chunk);
            }));
        }
        for handle in handles {
            let _ = handle.join().expect("a true-peak worker finished");
        }
    });
    peaks
}

/// The loudness meter of one mix.
struct LoudnessMeter {
    channels: usize,
    sample_rate: u32,
    /// The K-weighting filters of every channel: the shelf and the high-pass
    /// that follows it.
    filters: Vec<(Biquad, Biquad)>,
    /// The running sum of squares of the current hop.
    hop: Vec<f64>,
    /// The number of frames in the current hop.
    frames_in_hop: usize,
    /// The frames one hop holds.
    hop_frames: usize,
    /// The energy of the hops that are still inside the short-term window.
    recent: VecDeque<f64>,
    /// The energy of every gating block the programme has produced.
    blocks: Vec<f64>,
    /// The energy of every 3-second short-term block (for EBU R128 LRA).
    short_term_blocks: Vec<f64>,
    /// The loudness of the last block.
    momentary: Option<f64>,
    /// The loudness of the short-term window.
    short_term: Option<f64>,
}

impl LoudnessMeter {
    fn new(channels: usize, sample_rate: u32) -> Self {
        let mut meter = LoudnessMeter {
            channels,
            sample_rate,
            filters: Vec::new(),
            hop: vec![0.0; channels],
            frames_in_hop: 0,
            hop_frames: 0,
            recent: VecDeque::new(),
            blocks: Vec::new(),
            short_term_blocks: Vec::new(),
            momentary: None,
            short_term: None,
        };
        meter.build_filters();
        meter
    }

    /// Rebuilds the weighting filters. The channel count and the rate of the
    /// mix decide the filters, so a change of either rebuilds them.
    fn build_filters(&mut self) {
        let (shelf, rlb) = k_weighting_coefficients(self.sample_rate);
        let shelf = BiquadCoefficients {
            b0: shelf[0],
            b1: shelf[1],
            b2: shelf[2],
            a1: shelf[3],
            a2: shelf[4],
        };
        let rlb = BiquadCoefficients {
            b0: rlb[0],
            b1: rlb[1],
            b2: rlb[2],
            a1: rlb[3],
            a2: rlb[4],
        };
        self.filters.clear();
        for _ in 0..self.channels {
            let mut first = Biquad::new(1);
            first.set(shelf);
            let mut second = Biquad::new(1);
            second.set(rlb);
            self.filters.push((first, second));
        }
        self.hop = vec![0.0; self.channels];
        self.frames_in_hop = 0;
        self.hop_frames = ((HOP_MS * 0.001 * self.sample_rate as f64).round() as usize).max(1);
    }

    /// Makes sure the meter matches the mix it measures.
    fn ensure(&mut self, channels: usize, sample_rate: u32) {
        if self.channels != channels || self.sample_rate != sample_rate {
            self.channels = channels;
            self.sample_rate = sample_rate;
            self.build_filters();
        }
    }

    /// Reads a signal into the meter.
    fn feed(&mut self, signal: &[Vec<f64>]) {
        let frames = signal.first().map(|channel| channel.len()).unwrap_or(0);
        for index in 0..frames {
            for channel in 0..self.channels.min(signal.len()) {
                let value = self.filters[channel]
                    .0
                    .process_sample(0, signal[channel][index]);
                let value = self.filters[channel].1.process_sample(0, value);
                self.hop[channel] += value * value;
            }
            self.frames_in_hop += 1;
            if self.frames_in_hop >= self.hop_frames {
                self.close_hop();
            }
        }
    }

    /// Closes the hop and updates the readings using ITU-R BS.1770-4 channel
    /// weighting (`1.0` front/center, `0.0` LFE at channel 3 in 5.1/7.1,
    /// `1.41` surrounds/backs).
    fn close_hop(&mut self) {
        self.frames_in_hop = 0;
        let channels = self.channels.min(self.hop.len());
        let mut energy = 0.0;
        for channel in 0..channels {
            let weight = loudness_channel_weight(channels, channel);
            energy += self.hop[channel] * weight;
        }
        for value in self.hop.iter_mut() {
            *value = 0.0;
        }
        let energy = energy / self.hop_frames as f64;
        self.recent.push_back(energy);
        let short_hops = (SHORT_TERM_MS / HOP_MS) as usize;
        while self.recent.len() > short_hops {
            self.recent.pop_front();
        }
        if self.recent.len() == short_hops {
            let mean = self.recent.iter().sum::<f64>() / short_hops as f64;
            self.short_term = Some(energy_to_loudness(mean));
            self.short_term_blocks.push(mean);
        }
        if self.recent.len() < BLOCK_HOPS {
            return;
        }
        let total: f64 = self.recent.iter().rev().take(BLOCK_HOPS).sum::<f64>() / BLOCK_HOPS as f64;
        self.momentary = Some(energy_to_loudness(total));
        self.blocks.push(total);
    }

    /// EBU Tech 3342 loudness range (LRA): 95th percentile minus 10th
    /// percentile of short-term (3 s) blocks above -70 LUFS and within 20 LU
    /// of the ungated average.
    fn loudness_range_lu(&self) -> Option<f64> {
        let kept: Vec<f64> = self
            .short_term_blocks
            .iter()
            .copied()
            .filter(|e| energy_to_loudness(*e) > ABSOLUTE_GATE)
            .collect();
        if kept.len() < 2 {
            return None;
        }
        let mean = kept.iter().sum::<f64>() / kept.len() as f64;
        let relative = energy_to_loudness(mean) - 20.0;
        let mut lufs: Vec<f64> = kept
            .into_iter()
            .map(energy_to_loudness)
            .filter(|&l| l > relative)
            .collect();
        if lufs.len() < 2 {
            return None;
        }
        lufs.sort_by(|a, b| a.total_cmp(b));
        let p10 = percentile(&lufs, 0.10);
        let p95 = percentile(&lufs, 0.95);
        Some((p95 - p10).max(0.0))
    }

    /// The reading the meter holds.
    fn reading(&self) -> LoudnessReading {
        LoudnessReading {
            integrated_lufs: self.integrated(),
            momentary_lufs: self.momentary,
            short_term_lufs: self.short_term,
        }
    }

    /// The gated loudness over the whole programme.
    ///
    /// The first gate throws away the blocks that are below the absolute
    /// gate. The second gate throws away the blocks that are more than one
    /// step below the average of what is left.
    fn integrated(&self) -> Option<f64> {
        let kept: Vec<f64> = self
            .blocks
            .iter()
            .copied()
            .filter(|energy| energy_to_loudness(*energy) > ABSOLUTE_GATE)
            .collect();
        if kept.is_empty() {
            return None;
        }
        let mean = kept.iter().sum::<f64>() / kept.len() as f64;
        let relative = energy_to_loudness(mean) - RELATIVE_GATE_STEP;
        let gated: Vec<f64> = kept
            .iter()
            .copied()
            .filter(|energy| energy_to_loudness(*energy) > relative)
            .collect();
        if gated.is_empty() {
            return None;
        }
        Some(energy_to_loudness(
            gated.iter().sum::<f64>() / gated.len() as f64,
        ))
    }
}

/// Linear-interpolated percentile over a sorted non-empty slice.
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let pos = p.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lo = pos.floor() as usize;
    let hi = pos.ceil() as usize;
    let frac = pos - lo as f64;
    sorted[lo] * (1.0 - frac) + sorted[hi] * frac
}

/// ITU-R BS.1770-4 channel weighting factor `G_i` (SMPTE / WAV channel order).
/// Fronts/Center = 1.0, LFE (index 3 in 6/7/8-channel layouts) = 0.0,
/// Surrounds/Backs = 1.41 (~+1.5 dB).
fn loudness_channel_weight(channels: usize, channel: usize) -> f64 {
    const SURROUND_WEIGHT: f64 = 1.41;
    match channels {
        1..=3 => 1.0,
        4 => if channel >= 2 { SURROUND_WEIGHT } else { 1.0 },
        5 => if channel >= 3 { SURROUND_WEIGHT } else { 1.0 },
        6..=8 => match channel {
            0..=2 => 1.0,
            3 => 0.0,
            _ => SURROUND_WEIGHT,
        },
        _ => 1.0,
    }
}

/// The loudness of an energy, in loudness units.
fn energy_to_loudness(energy: f64) -> f64 {
    LOUDNESS_OFFSET + 10.0 * energy.max(1e-30).log10()
}

// ============================================================================
// Extended EQ Slopes, Natural Phase 2x Oversampling, Linear Phase FIR
// ============================================================================

/// First-order (6 dB/oct) bilinear high-pass encoded as a biquad section.
fn first_order_high_pass_coefficients(frequency_hz: f64, sample_rate: f64) -> BiquadCoefficients {
    let freq = safe_frequency_hz(frequency_hz, sample_rate);
    let k = (std::f64::consts::PI * freq / sample_rate).tan();
    let norm = 1.0 / (1.0 + k);
    BiquadCoefficients {
        b0: norm,
        b1: -norm,
        b2: 0.0,
        a1: (k - 1.0) * norm,
        a2: 0.0,
    }
}

/// First-order (6 dB/oct) bilinear low-pass encoded as a biquad section.
fn first_order_low_pass_coefficients(frequency_hz: f64, sample_rate: f64) -> BiquadCoefficients {
    let freq = safe_frequency_hz(frequency_hz, sample_rate);
    let k = (std::f64::consts::PI * freq / sample_rate).tan();
    let norm = 1.0 / (1.0 + k);
    BiquadCoefficients {
        b0: k * norm,
        b1: k * norm,
        b2: 0.0,
        a1: (k - 1.0) * norm,
        a2: 0.0,
    }
}

/// Cascaded biquad stages for any `EqSlope` high-pass filter.
fn slope_high_pass_biquads(
    frequency_hz: f64,
    slope: EqSlope,
    sample_rate: f64,
) -> Vec<BiquadCoefficients> {
    let mut out = Vec::new();
    if slope.has_first_order_stage() {
        out.push(first_order_high_pass_coefficients(frequency_hz, sample_rate));
    }
    for q in slope.butterworth_qs() {
        out.push(biquad_high_pass_q_coefficients(frequency_hz, q, sample_rate));
    }
    out
}

/// Cascaded biquad stages for any `EqSlope` low-pass filter.
fn slope_low_pass_biquads(
    frequency_hz: f64,
    slope: EqSlope,
    sample_rate: f64,
) -> Vec<BiquadCoefficients> {
    let mut out = Vec::new();
    if slope.has_first_order_stage() {
        out.push(first_order_low_pass_coefficients(frequency_hz, sample_rate));
    }
    for q in slope.butterworth_qs() {
        out.push(biquad_low_pass_q_coefficients(frequency_hz, q, sample_rate));
    }
    out
}

/// Exact squared magnitude `|H(f)|^2` for high-pass slopes including fractional
/// and Brickwall curves.
fn slope_high_pass_mag_sq(
    cutoff_hz: f64,
    slope: EqSlope,
    freq_hz: f64,
    omega: f64,
    sample_rate: f64,
) -> f64 {
    match slope {
        EqSlope::Fractional(_) => {
            if freq_hz <= 0.0 {
                return 0.0;
            }
            let order = (slope.db_per_octave_f64() / 6.0).clamp(0.5, 24.0);
            let ratio = cutoff_hz.max(1.0) / freq_hz.max(1e-6);
            1.0 / (1.0 + ratio.powf(2.0 * order))
        }
        EqSlope::Brickwall => {
            let ratio = cutoff_hz.max(1.0) / freq_hz.max(1e-6);
            1.0 / (1.0 + ratio.powf(48.0))
        }
        _ => {
            let mut m = 1.0;
            for c in slope_high_pass_biquads(cutoff_hz, slope, sample_rate) {
                m *= c.magnitude_squared(omega);
            }
            m
        }
    }
}

/// Exact squared magnitude `|H(f)|^2` for low-pass slopes including fractional
/// and Brickwall curves.
fn slope_low_pass_mag_sq(
    cutoff_hz: f64,
    slope: EqSlope,
    freq_hz: f64,
    omega: f64,
    sample_rate: f64,
) -> f64 {
    match slope {
        EqSlope::Fractional(_) => {
            let order = (slope.db_per_octave_f64() / 6.0).clamp(0.5, 24.0);
            let ratio = freq_hz.max(0.0) / cutoff_hz.max(1.0);
            1.0 / (1.0 + ratio.powf(2.0 * order))
        }
        EqSlope::Brickwall => {
            let ratio = freq_hz.max(0.0) / cutoff_hz.max(1.0);
            1.0 / (1.0 + ratio.powf(48.0))
        }
        _ => {
            let mut m = 1.0;
            for c in slope_low_pass_biquads(cutoff_hz, slope, sample_rate) {
                m *= c.magnitude_squared(omega);
            }
            m
        }
    }
}

/// Modified Bessel function of the first kind I_0(x) for Kaiser windowing.
fn bessel_i0(x: f64) -> f64 {
    let ax = x.abs();
    let half = ax * 0.5;
    let half_sq = half * half;
    let mut sum = 1.0;
    let mut term = 1.0;
    for k in 1..=32 {
        let kf = k as f64;
        term *= half_sq / (kf * kf);
        sum += term;
        if term < sum * 1.0e-15 {
            break;
        }
    }
    sum
}

/// Ensure Linear Phase FIR tap count is odd and safely bounded.
fn sanitize_linear_taps(taps: usize) -> usize {
    let clamped = taps.clamp(65, 2049);
    if clamped % 2 == 0 {
        clamped + 1
    } else {
        clamped
    }
}

/// Synthesize a zero-phase-distortion symmetric FIR kernel matching the exact
/// combined magnitude response of `settings` for a specific `target`.
fn design_linear_phase_fir(
    settings: &EqSettings,
    target: EqChannelTarget,
    sample_rate: u32,
    taps: usize,
) -> Vec<f64> {
    let rate = sample_rate.max(1) as f64;
    let half = taps / 2;
    let grid = (taps * 2).next_power_of_two().max(1024);
    let bins = grid / 2 + 1;
    let mut mag = vec![1.0f64; bins];
    for (k, slot) in mag.iter_mut().enumerate() {
        let freq_hz = (k as f64 / grid as f64) * rate;
        let omega = 2.0 * std::f64::consts::PI * k as f64 / grid as f64;
        let mut mag_sq = 1.0f64;
        if target == EqChannelTarget::Stereo {
            if let Some(hp) = settings.high_pass_hz.filter(|f| f.is_finite() && *f > 0.0) {
                mag_sq *= slope_high_pass_mag_sq(hp, settings.high_pass_slope, freq_hz, omega, rate);
            }
            if let Some(lp) = settings.low_pass_hz.filter(|f| f.is_finite() && *f > 0.0) {
                mag_sq *= slope_low_pass_mag_sq(lp, settings.low_pass_slope, freq_hz, omega, rate);
            }
        }
        for band in &settings.bands {
            if band.channel == target {
                let omega_2x = omega * 0.5;
                mag_sq *= band_coefficients(*band, rate * 2.0).magnitude_squared(omega_2x);
            }
        }
        *slot = mag_sq.max(0.0).sqrt();
    }

    let mut kernel = vec![0.0f64; taps];
    let inv_grid = 1.0 / grid as f64;
    let beta = 7.5;
    let i0_beta = bessel_i0(beta);
    for m in 0..=half {
        let mut acc = mag[0] + if m % 2 == 0 { mag[bins - 1] } else { -mag[bins - 1] };
        let step = 2.0 * std::f64::consts::PI * m as f64 * inv_grid;
        for k in 1..(bins - 1) {
            acc += 2.0 * mag[k] * (step * k as f64).cos();
        }
        let h_m = acc * inv_grid;
        let u = m as f64 / half.max(1) as f64;
        let w = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) / i0_beta;
        let val = h_m * w;
        kernel[half + m] = val;
        kernel[half - m] = val;
    }
    kernel
}

/// Apply a causal symmetric FIR kernel with persistent overlap history onto the
/// selected channel target, dispatching to hardware GPU compute when enabled
/// and falling back deterministically to multicore CPU SIMD (`dot_f64`).
fn apply_fir_with_target(
    signal: &mut [Vec<f64>],
    target: EqChannelTarget,
    kernel: &[f64],
    history: &mut Vec<Vec<f64>>,
    already_ms: bool,
    tracker: Option<&ComputeDispatchTracker>,
) {
    let channels = signal.len();
    let frames = signal.first().map(Vec::len).unwrap_or(0);
    let taps = kernel.len();
    if channels == 0 || frames == 0 || taps == 0 {
        return;
    }
    let hist_len = taps.saturating_sub(1);
    if history.len() != channels || history.first().map(Vec::len).unwrap_or(0) != hist_len {
        *history = vec![vec![0.0; hist_len]; channels];
    }
    let rev_kernel: Vec<f64> = kernel.iter().rev().copied().collect();

    let convolve_slice = |data: &mut [f64], hist: &mut [f64]| {
        let mut ext = Vec::with_capacity(hist.len() + data.len());
        ext.extend_from_slice(hist);
        ext.extend_from_slice(data);
        for i in 0..data.len() {
            data[i] = disc_os_ffi::audio_simd::dot_f64(&ext[i..i + taps], &rev_kernel);
        }
        let ext_len = ext.len();
        hist.copy_from_slice(&ext[ext_len - hist.len()..]);
    };

    if target == EqChannelTarget::Stereo {
        if tracker.is_some_and(|t| t.gpu_allowed) && frames.saturating_mul(taps) >= 1024 {
            let mut exts: Vec<Vec<f64>> = Vec::with_capacity(channels);
            for ch in 0..channels {
                let mut ext = Vec::with_capacity(hist_len + frames);
                ext.extend_from_slice(&history[ch]);
                ext.extend_from_slice(&signal[ch]);
                exts.push(ext);
            }
            let ext_refs: Vec<&[f64]> = exts.iter().map(Vec::as_slice).collect();
            if let Ok((gpu_out, rcpt)) =
                disc_os_ffi::audio_gpu::gpu_fir_convolve(&ext_refs, &rev_kernel, frames)
            {
                for ch in 0..channels {
                    signal[ch].copy_from_slice(&gpu_out[ch]);
                    let ext_len = exts[ch].len();
                    history[ch].copy_from_slice(&exts[ch][ext_len - hist_len..]);
                }
                if let Some(t) = tracker {
                    t.record(OperationComputeReceipt {
                        operation: "linear_phase_fir",
                        executed_device: "gpu_compute".into(),
                        executed_engine: format!("{} ({})", rcpt.engine, rcpt.adapter_name),
                        precision: rcpt.precision,
                        bytes_processed: rcpt.bytes_processed,
                        transfer_bytes: rcpt.transfer_bytes,
                        execution_time_us: rcpt.execution_time_us,
                    });
                }
                return;
            }
        }
        let started = Instant::now();
        for ch in 0..channels {
            convolve_slice(&mut signal[ch], &mut history[ch]);
        }
        if let Some(t) = tracker {
            t.record(OperationComputeReceipt {
                operation: "linear_phase_fir",
                executed_device: "cpu_simd".into(),
                executed_engine: format!(
                    "multicore_cpu_{}",
                    disc_os_ffi::audio_simd::dot_f64_kernel()
                ),
                precision: "f64",
                bytes_processed: (channels * (frames + hist_len) * std::mem::size_of::<f64>())
                    as u64,
                transfer_bytes: 0,
                execution_time_us: started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64,
            });
        }
        return;
    }

    if channels == 2
        && matches!(
            target,
            EqChannelTarget::Left
                | EqChannelTarget::Right
                | EqChannelTarget::Mid
                | EqChannelTarget::Side
        )
    {
        let target_ch = match target {
            EqChannelTarget::Left | EqChannelTarget::Mid => 0,
            EqChannelTarget::Right | EqChannelTarget::Side => 1,
            _ => unreachable!(),
        };
        let needs_transform =
            matches!(target, EqChannelTarget::Mid | EqChannelTarget::Side) ^ already_ms;
        if needs_transform {
            encode_mid_side(signal);
            convolve_slice(&mut signal[target_ch], &mut history[target_ch]);
            let other = 1 - target_ch;
            let delay = taps / 2;
            if delay > 0 {
                let mut ext = Vec::with_capacity(hist_len + frames);
                ext.extend_from_slice(&history[other]);
                ext.extend_from_slice(&signal[other]);
                let start = hist_len - delay;
                signal[other].copy_from_slice(&ext[start..start + frames]);
                history[other].copy_from_slice(&ext[ext.len() - hist_len..]);
            }
            decode_mid_side(signal);
        } else {
            convolve_slice(&mut signal[target_ch], &mut history[target_ch]);
        }
        return;
    }

    for ch in target.matching_channels(channels) {
        convolve_slice(&mut signal[ch], &mut history[ch]);
    }
}

/// 31-tap Kaiser-windowed half-band FIR kernel for 2x oversampled Natural Phase EQ.
fn halfband_31_kernel() -> &'static [f64; 31] {
    static KERNEL: OnceLock<[f64; 31]> = OnceLock::new();
    KERNEL.get_or_init(|| {
        let mut h = [0.0f64; 31];
        let half = 15isize;
        let beta = 7.0;
        let i0_b = bessel_i0(beta);
        let mut sum = 0.0;
        for i in 0..31usize {
            let n = i as isize - half;
            let sinc = if n == 0 {
                0.5
            } else if n % 2 == 0 {
                0.0
            } else {
                let x = std::f64::consts::PI * n as f64 * 0.5;
                x.sin() / (std::f64::consts::PI * n as f64)
            };
            let u = n as f64 / half as f64;
            let w = bessel_i0(beta * (1.0 - u * u).max(0.0).sqrt()) / i0_b;
            h[i] = sinc * w;
            sum += h[i];
        }
        for v in &mut h {
            *v /= sum;
        }
        h
    })
}

/// 2x half-band zero-stuffed upsampler with gain compensation (`2.0x`).
fn upsample_2x_halfband(src: &[f64], hist: &mut Vec<f64>, kernel: &[f64; 31], dst: &mut [f64]) {
    let taps = 31usize;
    let hlen = taps - 1;
    if hist.len() != hlen {
        *hist = vec![0.0; hlen];
    }
    let mut stuffed = Vec::with_capacity(hlen + src.len() * 2);
    stuffed.extend_from_slice(hist);
    for &s in src {
        stuffed.push(s * 2.0);
        stuffed.push(0.0);
    }
    for i in 0..dst.len() {
        dst[i] = disc_os_ffi::audio_simd::dot_f64(&stuffed[i..i + taps], kernel);
    }
    let len = stuffed.len();
    hist.copy_from_slice(&stuffed[len - hlen..]);
}

/// 2x half-band anti-aliasing decimator.
fn downsample_2x_halfband(src: &[f64], hist: &mut Vec<f64>, kernel: &[f64; 31], dst: &mut [f64]) {
    let taps = 31usize;
    let hlen = taps - 1;
    if hist.len() != hlen {
        *hist = vec![0.0; hlen];
    }
    let mut ext = Vec::with_capacity(hlen + src.len());
    ext.extend_from_slice(hist);
    ext.extend_from_slice(src);
    for i in 0..dst.len() {
        let pos = i * 2;
        dst[i] = disc_os_ffi::audio_simd::dot_f64(&ext[pos..pos + taps], kernel);
    }
    let len = ext.len();
    hist.copy_from_slice(&ext[len - hlen..]);
}

// ============================================================================
// Pure-Rust Radix-2 Cooley-Tukey FFT & STFT Spectral Dynamic EQ
// ============================================================================

/// In-place radix-2 Cooley-Tukey FFT (`inverse == false`) or IFFT (`inverse == true`).
fn fft_radix2_in_place(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert!(n.is_power_of_two() && im.len() == n);
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * std::f64::consts::PI / len as f64;
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let half = len >> 1;
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0;
            let mut w_im = 0.0;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                w_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
            }
            i += len;
        }
        len <<= 1;
    }
    if inverse {
        let inv_n = 1.0 / n as f64;
        for i in 0..n {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

/// Per-bin STFT spectral dynamic EQ processor (512-point Hann window, 75% overlap).
struct SpectralDynamicEqState {
    bands: Vec<SpectralDynamicEqBand>,
    sample_rate: u32,
    fft_size: usize,
    hop: usize,
    window: Vec<f64>,
    bin_env_db: Vec<Vec<f64>>,
}

impl SpectralDynamicEqState {
    fn new(bands: &[SpectralDynamicEqBand], channels: usize, sample_rate: u32) -> Self {
        let fft_size = 512usize;
        let hop = 128usize;
        let window: Vec<f64> = (0..fft_size)
            .map(|i| {
                0.5 * (1.0 - (2.0 * std::f64::consts::PI * i as f64 / fft_size as f64).cos())
            })
            .collect();
        let bins = fft_size / 2 + 1;
        SpectralDynamicEqState {
            bands: bands.to_vec(),
            sample_rate: sample_rate.max(1),
            fft_size,
            hop,
            window,
            bin_env_db: vec![vec![-120.0; bins]; channels.max(1)],
        }
    }

    fn process(&mut self, signal: &mut [Vec<f64>], already_ms: bool) {
        let channels = signal.len();
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        if channels == 0 || frames == 0 || self.bands.is_empty() {
            return;
        }
        let bins = self.fft_size / 2 + 1;
        if self.bin_env_db.len() < channels {
            self.bin_env_db.resize(channels, vec![-120.0; bins]);
        }

        let has_ms_band = channels == 2
            && self
                .bands
                .iter()
                .any(|b| matches!(b.channel, EqChannelTarget::Mid | EqChannelTarget::Side));
        let has_lr_band = self
            .bands
            .iter()
            .any(|b| !matches!(b.channel, EqChannelTarget::Mid | EqChannelTarget::Side));

        if has_lr_band {
            let lr_bands: Vec<SpectralDynamicEqBand> = self
                .bands
                .iter()
                .copied()
                .filter(|b| !matches!(b.channel, EqChannelTarget::Mid | EqChannelTarget::Side))
                .collect();
            self.process_band_group(signal, &lr_bands);
        }
        if has_ms_band {
            let ms_bands: Vec<SpectralDynamicEqBand> = self
                .bands
                .iter()
                .copied()
                .filter(|b| matches!(b.channel, EqChannelTarget::Mid | EqChannelTarget::Side))
                .collect();
            if !already_ms {
                encode_mid_side(signal);
            }
            let mapped: Vec<SpectralDynamicEqBand> = ms_bands
                .into_iter()
                .map(|mut b| {
                    b.channel = if b.channel == EqChannelTarget::Mid {
                        EqChannelTarget::Left
                    } else {
                        EqChannelTarget::Right
                    };
                    b
                })
                .collect();
            self.process_band_group(signal, &mapped);
            if !already_ms {
                decode_mid_side(signal);
            }
        }
    }

    fn process_band_group(&mut self, signal: &mut [Vec<f64>], bands: &[SpectralDynamicEqBand]) {
        let channels = signal.len();
        let frames = signal[0].len();
        let n = self.fft_size;
        let hop = self.hop;
        let bins = n / 2 + 1;
        let rate = self.sample_rate as f64;
        let hop_ms = hop as f64 * 1000.0 / rate;
        let pad = n / 2;

        let mut weights: Vec<Vec<f64>> = Vec::with_capacity(bands.len());
        for b in bands {
            let fc = b.frequency_hz.clamp(20.0, rate * 0.49);
            let q = b.q.max(0.2);
            let sigma_oct = (0.5 / q).max(0.05);
            let mut w_row = vec![0.0; bins];
            for (k, slot) in w_row.iter_mut().enumerate() {
                let fk = k as f64 * rate / n as f64;
                if fk <= 0.0 {
                    continue;
                }
                let oct = (fk / fc).log2();
                let g = (-0.5 * (oct / sigma_oct).powi(2)).exp();
                *slot = if g > 1e-4 { g } else { 0.0 };
            }
            weights.push(w_row);
        }

        let mut re = vec![0.0; n];
        let mut im = vec![0.0; n];

        for ch in 0..channels {
            let active_for_ch: Vec<usize> = bands
                .iter()
                .enumerate()
                .filter(|(_, b)| {
                    b.channel == EqChannelTarget::Stereo
                        || b.channel.matching_channels(channels).contains(&ch)
                })
                .map(|(idx, _)| idx)
                .collect();
            if active_for_ch.is_empty() {
                continue;
            }
            let total_len = frames + n;
            let mut padded = vec![0.0; total_len];
            padded[pad..pad + frames].copy_from_slice(&signal[ch]);
            let mut accum = vec![0.0; total_len];
            let mut norm = vec![0.0; total_len];
            let mut pos = 0usize;
            while pos + n <= total_len {
                for i in 0..n {
                    re[i] = padded[pos + i] * self.window[i];
                    im[i] = 0.0;
                }
                fft_radix2_in_place(&mut re, &mut im, false);
                let env_row = &mut self.bin_env_db[ch];
                for k in 0..bins {
                    let fk = (k as f64 * rate / n as f64).max(20.0);
                    let bin_mag = (re[k] * re[k] + im[k] * im[k]).sqrt() * (4.0 / n as f64);
                    let raw_db = 20.0 * bin_mag.max(1e-9).log10();
                    let mut total_gain_db = 0.0;
                    for &b_idx in &active_for_ch {
                        let w = weights[b_idx][k];
                        if w <= 0.0 {
                            continue;
                        }
                        let band = &bands[b_idx];
                        let tilt = band.tilt_db_per_oct * (fk / 1000.0).log2();
                        let det_db = raw_db + tilt;
                        let coeff = if det_db > env_row[k] {
                            1.0 - (-hop_ms / band.attack_ms.max(0.5)).exp()
                        } else {
                            1.0 - (-hop_ms / band.release_ms.max(1.0)).exp()
                        };
                        env_row[k] += (det_db - env_row[k]) * coeff;
                        let over = env_row[k] - band.threshold_db;
                        if over > 0.0 && band.ratio > 1.0 {
                            let slope = 1.0 - 1.0 / band.ratio;
                            let mag_db = (over * slope * w).min(band.range_db.abs());
                            total_gain_db += if band.range_db < 0.0 { -mag_db } else { mag_db };
                        }
                    }
                    if total_gain_db.abs() > 1e-6 {
                        let gain = db_to_gain(total_gain_db);
                        re[k] *= gain;
                        im[k] *= gain;
                        if k > 0 && k < n / 2 {
                            let mirror = n - k;
                            re[mirror] *= gain;
                            im[mirror] *= gain;
                        }
                    }
                }
                fft_radix2_in_place(&mut re, &mut im, true);
                for i in 0..n {
                    let w = self.window[i];
                    accum[pos + i] += re[i] * w;
                    norm[pos + i] += w * w;
                }
                pos += hop;
            }
            for i in 0..frames {
                let d = norm[pad + i];
                if d > 1e-9 {
                    signal[ch][i] = accum[pad + i] / d;
                }
            }
        }
    }
}

// ============================================================================
// Immersive Spatial Engine: 3D Objects, VBAP, Ambisonics FOA/HOA3, Binaural HRTF,
// and ITU-R BS.775 / BS.2051 Layout-Aware Downmix
// ============================================================================

fn spherical_to_unit_vec(azimuth_deg: f64, elevation_deg: f64) -> [f64; 3] {
    let az = azimuth_deg.to_radians();
    let el = elevation_deg.clamp(-90.0, 90.0).to_radians();
    let cos_el = el.cos();
    [cos_el * az.sin(), cos_el * az.cos(), el.sin()]
}

fn ambisonics_sn3d_weights(azimuth_deg: f64, elevation_deg: f64, order: usize) -> Vec<f64> {
    let count = (order + 1) * (order + 1);
    let mut y = vec![0.0; count];
    let phi = (-azimuth_deg).to_radians();
    let el = elevation_deg.clamp(-90.0, 90.0).to_radians();
    let sin_el = el.sin();
    let cos_el = el.cos();
    let sin_p = phi.sin();
    let cos_p = phi.cos();
    let sin_2p = (2.0 * phi).sin();
    let cos_2p = (2.0 * phi).cos();
    let sin_3p = (3.0 * phi).sin();
    let cos_3p = (3.0 * phi).cos();

    y[0] = 1.0;
    if order >= 1 {
        y[1] = cos_el * sin_p;
        y[2] = sin_el;
        y[3] = cos_el * cos_p;
    }
    if order >= 2 {
        let s3_2 = (3.0f64).sqrt() * 0.5;
        let s3 = (3.0f64).sqrt();
        y[4] = s3_2 * cos_el * cos_el * sin_2p;
        y[5] = s3 * sin_el * cos_el * sin_p;
        y[6] = 0.5 * (3.0 * sin_el * sin_el - 1.0);
        y[7] = s3 * sin_el * cos_el * cos_p;
        y[8] = s3_2 * cos_el * cos_el * cos_2p;
    }
    if order >= 3 {
        let c33 = (5.0 / 8.0f64).sqrt();
        let c32 = (15.0f64).sqrt() * 0.5;
        let c31 = (3.0 / 8.0f64).sqrt();
        let cos2 = cos_el * cos_el;
        let cos3 = cos2 * cos_el;
        let sin2 = sin_el * sin_el;
        let sin3 = sin2 * sin_el;
        y[9] = c33 * cos3 * sin_3p;
        y[10] = c32 * sin_el * cos2 * sin_2p;
        y[11] = c31 * cos_el * (5.0 * sin2 - 1.0) * sin_p;
        y[12] = 0.5 * (5.0 * sin3 - 3.0 * sin_el);
        y[13] = c31 * cos_el * (5.0 * sin2 - 1.0) * cos_p;
        y[14] = c32 * sin_el * cos2 * cos_2p;
        y[15] = c33 * cos3 * cos_3p;
    }
    y
}

fn rotate_ambisonics(signal: &mut [Vec<f64>], yaw_deg: f64, pitch_deg: f64, roll_deg: f64) {
    let ch = signal.len();
    let order = match ch {
        4 => 1,
        16 => 3,
        _ => return,
    };
    let frames = signal.first().map(Vec::len).unwrap_or(0);
    if frames == 0 || (yaw_deg.abs() < 1e-6 && pitch_deg.abs() < 1e-6 && roll_deg.abs() < 1e-6) {
        return;
    }
    let (sy, cy) = yaw_deg.to_radians().sin_cos();
    let (sp, cp) = pitch_deg.to_radians().sin_cos();
    let (sr, cr) = roll_deg.to_radians().sin_cos();

    let mut dirs = Vec::with_capacity(32);
    let golden = std::f64::consts::PI * (3.0 - (5.0f64).sqrt());
    let n_pts = 32usize;
    for i in 0..n_pts {
        let z = 1.0 - 2.0 * (i as f64 + 0.5) / n_pts as f64;
        let r = (1.0 - z * z).max(0.0).sqrt();
        let theta = golden * i as f64;
        dirs.push([r * theta.sin(), r * theta.cos(), z]);
    }
    let mut mat = vec![vec![0.0; ch]; ch];
    for p in &dirs {
        let az = p[0].atan2(p[1]).to_degrees();
        let el = p[2].clamp(-1.0, 1.0).asin().to_degrees();
        let y_in = ambisonics_sn3d_weights(az, el, order);
        let x1 = p[0] * cr + p[2] * sr;
        let y1 = p[1];
        let z1 = -p[0] * sr + p[2] * cr;
        let x2 = x1;
        let y2 = y1 * cp - z1 * sp;
        let z2 = y1 * sp + z1 * cp;
        let x3 = x2 * cy + y2 * sy;
        let y3 = -x2 * sy + y2 * cy;
        let z3 = z2;
        let az_r = x3.atan2(y3).to_degrees();
        let el_r = z3.clamp(-1.0, 1.0).asin().to_degrees();
        let y_out = ambisonics_sn3d_weights(az_r, el_r, order);
        for row in 0..ch {
            let l_in = (row as f64).sqrt().floor() as usize;
            let norm = (2 * l_in + 1) as f64 / n_pts as f64;
            for col in 0..ch {
                let l_col = (col as f64).sqrt().floor() as usize;
                if l_in == l_col {
                    mat[row][col] += y_out[row] * y_in[col] * norm;
                }
            }
        }
    }
    let mut tmp = vec![0.0; ch];
    for f in 0..frames {
        for r in 0..ch {
            let mut sum = 0.0;
            for c in 0..ch {
                sum += mat[r][c] * signal[c][f];
            }
            tmp[r] = sum;
        }
        for r in 0..ch {
            signal[r][f] = tmp[r];
        }
    }
}

fn object_bed_gains(
    layout: SpeakerLayout,
    azimuth_deg: f64,
    elevation_deg: f64,
    spread: f64,
) -> Vec<f64> {
    let positions = layout.speaker_positions();
    let mut gains = vec![0.0; positions.len()];
    if positions.is_empty() {
        return gains;
    }
    let src = spherical_to_unit_vec(azimuth_deg, elevation_deg);
    let spread = spread.clamp(0.0, 1.0);
    let sharpness = 4.0 * (1.0 - spread * 0.85) + 0.5;
    let mut energy = 0.0;
    let mut active_count = 0usize;
    for (i, &(s_az, s_el, is_lfe)) in positions.iter().enumerate() {
        if is_lfe {
            continue;
        }
        active_count += 1;
        let spk = spherical_to_unit_vec(s_az, s_el);
        let dot = (src[0] * spk[0] + src[1] * spk[1] + src[2] * spk[2]).clamp(-1.0, 1.0);
        let w = (0.5 * (dot + 1.0)).powf(sharpness);
        gains[i] = w;
        energy += w * w;
    }
    let inv_norm = if energy > 1e-12 {
        1.0 / energy.sqrt()
    } else if active_count > 0 {
        1.0 / (active_count as f64).sqrt()
    } else {
        0.0
    };
    let diffuse_gain = if active_count > 0 {
        1.0 / (active_count as f64).sqrt()
    } else {
        0.0
    };
    let mut final_energy = 0.0;
    for (i, &(_, _, is_lfe)) in positions.iter().enumerate() {
        if is_lfe {
            gains[i] = 0.0;
            continue;
        }
        let g = gains[i] * inv_norm * (1.0 - spread) + diffuse_gain * spread;
        gains[i] = g;
        final_energy += g * g;
    }
    if final_energy > 1e-12 {
        let s = 1.0 / final_energy.sqrt();
        for g in &mut gains {
            *g *= s;
        }
    }
    gains
}

fn accumulate_binaural_source(
    left_dst: &mut [f64],
    right_dst: &mut [f64],
    mono: &[f64],
    azimuth_deg: f64,
    elevation_deg: f64,
    gain: f64,
    sample_rate: u32,
) {
    let frames = mono.len().min(left_dst.len()).min(right_dst.len());
    if frames == 0 || gain.abs() <= 1e-12 {
        return;
    }
    let az = azimuth_deg.clamp(-180.0, 180.0).to_radians();
    let el = elevation_deg.clamp(-90.0, 90.0).to_radians();
    let lateral = (az.sin() * el.cos()).clamp(-1.0, 1.0).asin();
    let itd_sec = (0.0875 / 343.0) * (lateral.abs() + lateral.abs().sin());
    let itd_samples = itd_sec * sample_rate.max(1) as f64;
    let (l_delay, r_delay) = if lateral >= 0.0 {
        (itd_samples, 0.0)
    } else {
        (0.0, itd_samples)
    };
    let shadow_db = -7.5 * lateral.abs() / (std::f64::consts::FRAC_PI_2);
    let (l_ild, r_ild) = if lateral >= 0.0 {
        (db_to_gain(shadow_db), 1.0)
    } else {
        (1.0, db_to_gain(shadow_db))
    };
    let front_back = az.cos();
    let elev_bright = 1.0 + 0.14 * el.sin() + 0.08 * front_back;
    let l_hf_alpha = (0.18 + 0.35 * if lateral > 0.0 { lateral.abs() / std::f64::consts::FRAC_PI_2 } else { 0.0 }).clamp(0.05, 0.7);
    let r_hf_alpha = (0.18 + 0.35 * if lateral < 0.0 { lateral.abs() / std::f64::consts::FRAC_PI_2 } else { 0.0 }).clamp(0.05, 0.7);

    let mut l_lp = 0.0;
    let mut r_lp = 0.0;
    for i in 0..frames {
        let l_raw = interpolate(mono, i as f64 - l_delay);
        let r_raw = interpolate(mono, i as f64 - r_delay);
        l_lp += (l_raw - l_lp) * (1.0 - l_hf_alpha);
        r_lp += (r_raw - r_lp) * (1.0 - r_hf_alpha);
        let l_out = (l_raw * (1.0 - l_hf_alpha * 0.5) + l_lp * (l_hf_alpha * 0.5)) * l_ild * elev_bright;
        let r_out = (r_raw * (1.0 - r_hf_alpha * 0.5) + r_lp * (r_hf_alpha * 0.5)) * r_ild * elev_bright;
        left_dst[i] += l_out * gain;
        right_dst[i] += r_out * gain;
    }
}

#[allow(clippy::too_many_arguments)]
fn render_spatial_object_into_bus(
    bus: &mut [Vec<f64>],
    signal: &[Vec<f64>],
    obj: SpatialObjectSettings,
    target_layout: SpeakerLayout,
    tap: Tap,
    route_level_db: f64,
    track_gain_db: f64,
    vca_gain_db: f64,
    vca_muted: bool,
    gain_auto: Option<&AutomationLane>,
    send_auto: Option<&AutomationLane>,
    az_auto: Option<&AutomationLane>,
    el_auto: Option<&AutomationLane>,
    dist_auto: Option<&AutomationLane>,
    frames: usize,
    sample_rate: u32,
) {
    if signal.is_empty() || bus.is_empty() || frames == 0 {
        return;
    }
    let inv_rate = 1.0 / sample_rate.max(1) as f64;
    let src_ch = signal.len();
    let inv_ch = 1.0 / src_ch as f64;
    let mut mono = vec![0.0; frames];
    for f in 0..frames {
        let mut s = 0.0;
        for c in 0..src_ch {
            s += signal[c][f];
        }
        mono[f] = s * inv_ch;
    }

    let base_fader = if vca_muted {
        0.0
    } else {
        db_to_gain(track_gain_db + vca_gain_db)
    };
    let has_pos_auto = az_auto.is_some() || el_auto.is_some() || dist_auto.is_some();

    if target_layout == SpeakerLayout::Binaural && bus.len() >= 2 && !has_pos_auto {
        let dist_gain = 1.0 / (1.0 + 0.35 * (obj.distance.clamp(0.1, 10.0) - 1.0).max(0.0));
        let mut scaled = vec![0.0; frames];
        for f in 0..frames {
            let t = f as f64 * inv_rate;
            let send = db_to_gain(send_auto.and_then(|l| l.evaluate(t)).unwrap_or(route_level_db));
            let fader = if vca_muted {
                0.0
            } else if let Some(lane) = gain_auto {
                db_to_gain(lane.evaluate(t).unwrap_or(track_gain_db) + vca_gain_db)
            } else {
                base_fader
            };
            let g = match tap {
                Tap::PreFader => send,
                Tap::PostFader => send * fader,
            };
            scaled[f] = mono[f] * g * dist_gain;
        }
        let (left_slice, rest) = bus.split_at_mut(1);
        accumulate_binaural_source(
            &mut left_slice[0],
            &mut rest[0],
            &scaled,
            obj.azimuth_deg,
            obj.elevation_deg,
            1.0,
            sample_rate,
        );
        return;
    }

    let lfe_send_gain = if obj.lfe_send_db.is_finite() {
        db_to_gain(obj.lfe_send_db)
    } else {
        0.0
    };
    let lfe_index = target_layout.speaker_positions().iter().position(|p| p.2);

    let static_gains = if !has_pos_auto {
        if target_layout.is_ambisonics() {
            Some(ambisonics_sn3d_weights(
                obj.azimuth_deg,
                obj.elevation_deg,
                target_layout.ambisonics_order(),
            ))
        } else {
            Some(object_bed_gains(
                target_layout,
                obj.azimuth_deg,
                obj.elevation_deg,
                obj.spread,
            ))
        }
    } else {
        None
    };

    for f in 0..frames {
        let t = f as f64 * inv_rate;
        let send = db_to_gain(send_auto.and_then(|l| l.evaluate(t)).unwrap_or(route_level_db));
        let fader = if vca_muted {
            0.0
        } else if let Some(lane) = gain_auto {
            db_to_gain(lane.evaluate(t).unwrap_or(track_gain_db) + vca_gain_db)
        } else {
            base_fader
        };
        let g = match tap {
            Tap::PreFader => send,
            Tap::PostFader => send * fader,
        };
        if g == 0.0 {
            continue;
        }
        let dist = dist_auto
            .and_then(|l| l.evaluate(t))
            .unwrap_or(obj.distance)
            .clamp(0.1, 10.0);
        let dist_gain = 1.0 / (1.0 + 0.35 * (dist - 1.0).max(0.0));
        let sample = mono[f] * g * dist_gain;

        if let Some(ref weights) = static_gains {
            for (c, &w) in weights.iter().enumerate().take(bus.len()) {
                bus[c][f] += sample * w;
            }
        } else {
            let az = az_auto
                .and_then(|l| l.evaluate(t))
                .unwrap_or(obj.azimuth_deg);
            let el = el_auto
                .and_then(|l| l.evaluate(t))
                .unwrap_or(obj.elevation_deg);
            let weights = if target_layout.is_ambisonics() {
                ambisonics_sn3d_weights(az, el, target_layout.ambisonics_order())
            } else if target_layout == SpeakerLayout::Binaural {
                let lat = (az.to_radians().sin() * el.to_radians().cos()).clamp(-1.0, 1.0);
                let angle = (lat + 1.0) * 0.25 * std::f64::consts::PI;
                vec![angle.cos(), angle.sin()]
            } else {
                object_bed_gains(target_layout, az, el, obj.spread)
            };
            for (c, &w) in weights.iter().enumerate().take(bus.len()) {
                bus[c][f] += sample * w;
            }
        }
        if lfe_send_gain > 0.0 {
            if let Some(lfe_ch) = lfe_index {
                if lfe_ch < bus.len() {
                    bus[lfe_ch][f] += sample * lfe_send_gain;
                }
            }
        }
    }
}

/// Convert any speaker bed, Ambisonics FOA/HOA3 soundfield, or Binaural signal
/// into any target [`SpeakerLayout`] using ITU-R BS.775 / BS.2051 matrices,
/// max-rE Ambisonics decoding, or Woodworth/ILD/Pinna Binaural HRTF rendering.
pub fn convert_layout(
    src: &[Vec<f64>],
    src_layout: SpeakerLayout,
    dst_layout: SpeakerLayout,
    downmix: DownmixSettings,
    sample_rate: u32,
) -> Vec<Vec<f64>> {
    let frames = src.first().map(Vec::len).unwrap_or(0);
    let dst_ch = dst_layout.channels();
    if frames == 0 || dst_ch == 0 {
        return vec![vec![0.0; frames]; dst_ch];
    }
    if src_layout == dst_layout && src.len() == dst_ch && downmix.mode != DownmixMode::Binaural {
        return src.to_vec();
    }

    let mut out = vec![vec![0.0; frames]; dst_ch];

    if src_layout.is_ambisonics() {
        let order = src_layout.ambisonics_order();
        let decode_layout = if dst_layout == SpeakerLayout::Binaural {
            SpeakerLayout::Immersive714
        } else if dst_layout.is_ambisonics() {
            for c in 0..dst_ch.min(src.len()) {
                out[c].copy_from_slice(&src[c]);
            }
            return out;
        } else {
            dst_layout
        };
        let positions = decode_layout.speaker_positions();
        let mut bed = vec![vec![0.0; frames]; positions.len()];
        let non_lfe = positions.iter().filter(|p| !p.2).count().max(1) as f64;
        let max_re: &[f64] = match order {
            1 => &[1.0, 0.577_350_269],
            _ => &[1.0, 0.861_136_312, 0.612_372_436, 0.304_841_832],
        };
        for (spk_idx, &(az, el, is_lfe)) in positions.iter().enumerate() {
            if is_lfe {
                continue;
            }
            let y = ambisonics_sn3d_weights(az, el, order);
            for (acn, &weight) in y.iter().enumerate().take(src.len()) {
                let deg = (acn as f64).sqrt().floor() as usize;
                let re_w = max_re.get(deg).copied().unwrap_or(1.0);
                let g = weight * re_w * ((2 * deg + 1) as f64 / non_lfe).sqrt();
                disc_os_ffi::audio_simd::scale_accumulate(&mut bed[spk_idx], &src[acn], g);
            }
        }
        if dst_layout == SpeakerLayout::Binaural {
            return convert_layout(&bed, decode_layout, SpeakerLayout::Binaural, downmix, sample_rate);
        }
        return bed;
    }

    if dst_layout.is_ambisonics() {
        let order = dst_layout.ambisonics_order();
        let positions = src_layout.speaker_positions();
        for (spk_idx, &(az, el, is_lfe)) in positions.iter().enumerate().take(src.len()) {
            if is_lfe {
                continue;
            }
            let y = ambisonics_sn3d_weights(az, el, order);
            for (acn, &w) in y.iter().enumerate().take(dst_ch) {
                disc_os_ffi::audio_simd::scale_accumulate(&mut out[acn], &src[spk_idx], w);
            }
        }
        return out;
    }

    if dst_layout == SpeakerLayout::Binaural
        || (dst_layout == SpeakerLayout::Stereo && downmix.mode == DownmixMode::Binaural)
    {
        let positions = src_layout.speaker_positions();
        let (left_slice, rest) = out.split_at_mut(1);
        let norm =
            (1.0 / (positions.iter().filter(|p| !p.2).count().max(1) as f64).sqrt()).max(0.35);
        for (spk_idx, &(az, el, is_lfe)) in positions.iter().enumerate().take(src.len()) {
            if is_lfe {
                let lfe_g = match downmix.lfe_policy {
                    LfeDownmixPolicy::Drop => 0.0,
                    LfeDownmixPolicy::FoldMinus10Db => db_to_gain(-10.0),
                    LfeDownmixPolicy::FoldMinus3Db => db_to_gain(-3.0),
                };
                if lfe_g > 0.0 {
                    disc_os_ffi::audio_simd::scale_accumulate(
                        &mut left_slice[0],
                        &src[spk_idx],
                        lfe_g,
                    );
                    disc_os_ffi::audio_simd::scale_accumulate(&mut rest[0], &src[spk_idx], lfe_g);
                }
                continue;
            }
            accumulate_binaural_source(
                &mut left_slice[0],
                &mut rest[0],
                &src[spk_idx],
                az,
                el,
                norm,
                sample_rate,
            );
        }
        return out;
    }

    if dst_layout == SpeakerLayout::Mono {
        let positions = src_layout.speaker_positions();
        let mut active = 0usize;
        for (i, &(_, _, is_lfe)) in positions.iter().enumerate().take(src.len()) {
            if !is_lfe {
                active += 1;
                disc_os_ffi::audio_simd::scale_accumulate(&mut out[0], &src[i], 1.0);
            }
        }
        if active > 1 {
            let inv = 1.0 / active as f64;
            for s in &mut out[0] {
                *s *= inv;
            }
        }
        return out;
    }

    if dst_layout == SpeakerLayout::Stereo {
        let c_gain = db_to_gain(downmix.center_mix_db);
        let s_gain = db_to_gain(downmix.surround_mix_db);
        let h_gain = db_to_gain(downmix.height_mix_db);
        let lfe_gain = match downmix.lfe_policy {
            LfeDownmixPolicy::Drop => 0.0,
            LfeDownmixPolicy::FoldMinus10Db => db_to_gain(-10.0),
            LfeDownmixPolicy::FoldMinus3Db => db_to_gain(-3.0),
        };
        let positions = src_layout.speaker_positions();
        for (i, &(az, el, is_lfe)) in positions.iter().enumerate().take(src.len()) {
            if is_lfe {
                if lfe_gain > 0.0 {
                    disc_os_ffi::audio_simd::scale_accumulate(&mut out[0], &src[i], lfe_gain);
                    disc_os_ffi::audio_simd::scale_accumulate(&mut out[1], &src[i], lfe_gain);
                }
                continue;
            }
            let is_height = el.abs() > 15.0;
            let is_surround = !is_height && az.abs() >= 75.0;
            let is_center = !is_height && az.abs() < 5.0;
            if is_center {
                disc_os_ffi::audio_simd::scale_accumulate(&mut out[0], &src[i], c_gain);
                disc_os_ffi::audio_simd::scale_accumulate(&mut out[1], &src[i], c_gain);
            } else if is_height {
                if az < 0.0 {
                    disc_os_ffi::audio_simd::scale_accumulate(&mut out[0], &src[i], h_gain);
                } else {
                    disc_os_ffi::audio_simd::scale_accumulate(&mut out[1], &src[i], h_gain);
                }
            } else if is_surround {
                if downmix.mode == DownmixMode::LtRt {
                    let sign = if az < 0.0 { 1.0 } else { -1.0 };
                    disc_os_ffi::audio_simd::scale_accumulate(&mut out[0], &src[i], s_gain * sign);
                    disc_os_ffi::audio_simd::scale_accumulate(&mut out[1], &src[i], -s_gain * sign);
                } else if az < 0.0 {
                    disc_os_ffi::audio_simd::scale_accumulate(&mut out[0], &src[i], s_gain);
                } else {
                    disc_os_ffi::audio_simd::scale_accumulate(&mut out[1], &src[i], s_gain);
                }
            } else if az < 0.0 {
                disc_os_ffi::audio_simd::scale_accumulate(&mut out[0], &src[i], 1.0);
            } else {
                disc_os_ffi::audio_simd::scale_accumulate(&mut out[1], &src[i], 1.0);
            }
        }
        return out;
    }

    let src_positions = src_layout.speaker_positions();
    let dst_lfe = dst_layout.speaker_positions().iter().position(|p| p.2);
    for (i, &(az, el, is_lfe)) in src_positions.iter().enumerate().take(src.len()) {
        if is_lfe {
            if let Some(d_lfe) = dst_lfe {
                disc_os_ffi::audio_simd::scale_accumulate(&mut out[d_lfe], &src[i], 1.0);
            }
            continue;
        }
        let weights = object_bed_gains(dst_layout, az, el, 0.0);
        for (d_idx, &w) in weights.iter().enumerate().take(dst_ch) {
            if w > 1e-6 {
                disc_os_ffi::audio_simd::scale_accumulate(&mut out[d_idx], &src[i], w);
            }
        }
    }
    out
}

// ============================================================================
// Modular Insert DSP Rack (Built-in Rust DSP Modules + Local Declarative Recipes)
// ============================================================================

enum PluginBackend {
    TapeSaturator {
        drive: f64,
        bias: f64,
        tone: Biquad,
    },
    StereoImager {
        width: f64,
        low_lp_l: Biquad,
        low_lp_r: Biquad,
    },
    ChorusEnsemble {
        rate_hz: f64,
        depth_ms: f64,
        phase: f64,
        delay_bufs: Vec<Vec<f64>>,
        write_idx: usize,
    },
    HarmonicExciter {
        drive: f64,
        harmonics: f64,
        hp: Biquad,
    },
    ConvolutionReverb {
        aux: AuxFxState,
    },
    DcBlocker {
        hp: Biquad,
    },
    Waveshaper {
        drive: f64,
        asymmetry: f64,
        output_gain: f64,
    },
    DeHum {
        notches: Vec<Biquad>,
    },
    DeclarativeChain {
        stages: Vec<PluginSlotState>,
    },
}

struct PluginSlotState {
    settings: PluginSlotSettings,
    display_name: String,
    abi_name: String,
    latency: usize,
    backend: PluginBackend,
}

impl PluginSlotState {
    fn new(
        settings: &PluginSlotSettings,
        channels: usize,
        sample_rate: u32,
    ) -> Result<Self, MixerError> {
        Self::new_with_depth(settings, channels, sample_rate, 0)
    }

    fn new_with_depth(
        settings: &PluginSlotSettings,
        channels: usize,
        sample_rate: u32,
        depth: usize,
    ) -> Result<Self, MixerError> {
        if depth > 4 {
            return Err(MixerError::InvalidSetting {
                field: "plugin.path",
                reason: "declarative DSP module recipe nesting exceeds maximum depth",
            });
        }
        let ch = channels.max(1);
        let rate = sample_rate.max(1) as f64;
        if let Some(ref recipe_path) = settings.path {
            let loaded = disc_os_ffi::plugin_host::load_module_recipe(Path::new(recipe_path))
                .map_err(|_| MixerError::InvalidSetting {
                    field: "plugin.path",
                    reason: "DSP module recipe path could not be validated or loaded (external binary modules are refused)",
                })?;
            let doc: serde_json::Value =
                serde_json::from_str(&loaded.contents).map_err(|_| MixerError::InvalidSetting {
                    field: "plugin.path",
                    reason: "declarative DSP module recipe is not valid JSON",
                })?;
            let obj = doc.as_object().ok_or(MixerError::InvalidSetting {
                field: "plugin.path",
                reason: "declarative DSP module recipe must be a JSON object",
            })?;
            let display_name = obj
                .get("name")
                .and_then(serde_json::Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .unwrap_or_else(|| loaded.stem.clone());
            let mut stage_specs = Vec::new();
            if let Some(stages_val) = obj.get("stages") {
                let arr = stages_val.as_array().ok_or(MixerError::InvalidSetting {
                    field: "plugin.path",
                    reason: "declarative DSP module recipe stages must be an array",
                })?;
                if arr.is_empty() {
                    return Err(MixerError::InvalidSetting {
                        field: "plugin.path",
                        reason: "declarative DSP module recipe must define at least one active stage",
                    });
                }
                for item in arr {
                    stage_specs.push(Self::parse_recipe_stage(item, &settings.params)?);
                }
            } else {
                stage_specs.push(Self::parse_recipe_stage(&doc, &settings.params)?);
            }
            let mut stages = Vec::with_capacity(stage_specs.len());
            for stage_cfg in &stage_specs {
                stages.push(Self::new_with_depth(stage_cfg, ch, sample_rate, depth + 1)?);
            }
            let latency = stages
                .iter()
                .filter(|s| !s.settings.bypass)
                .map(PluginSlotState::latency_frames)
                .sum();
            return Ok(Self {
                settings: settings.clone(),
                display_name,
                abi_name: loaded.format.key().to_owned(),
                latency,
                backend: PluginBackend::DeclarativeChain { stages },
            });
        }
        let id = settings.id.trim().to_ascii_lowercase();
        let param = |k: &str, def: f64| -> f64 {
            settings
                .params
                .get(k)
                .copied()
                .filter(|v| v.is_finite())
                .unwrap_or(def)
        };
        let (display_name, backend) = match id.as_str() {
            "builtin:tape_saturator" | "tape_saturator" => {
                let drive = param("drive", 2.5).clamp(0.5, 20.0);
                let bias = param("bias", 0.08).clamp(-0.5, 0.5);
                let tone_hz = param("tone_hz", 12_000.0).clamp(1_000.0, rate * 0.45);
                let mut tone = Biquad::new(ch);
                tone.set(low_pass_coefficients(tone_hz, rate));
                (
                    "Tape Saturator".to_owned(),
                    PluginBackend::TapeSaturator { drive, bias, tone },
                )
            }
            "builtin:stereo_imager" | "stereo_imager" => {
                let width = param("width", 1.35).clamp(0.0, 2.5);
                let mono_below = param("mono_below_hz", 140.0).clamp(20.0, 1000.0);
                let mut low_lp_l = Biquad::new(1);
                let mut low_lp_r = Biquad::new(1);
                let c = low_pass_coefficients(mono_below, rate);
                low_lp_l.set(c);
                low_lp_r.set(c);
                (
                    "Multiband Stereo Imager".to_owned(),
                    PluginBackend::StereoImager {
                        width,
                        low_lp_l,
                        low_lp_r,
                    },
                )
            }
            "builtin:chorus_ensemble" | "chorus_ensemble" => {
                let rate_hz = param("rate_hz", 0.75).clamp(0.05, 8.0);
                let depth_ms = param("depth_ms", 6.0).clamp(0.5, 25.0);
                let max_delay = ((0.05 * rate).ceil() as usize).max(64);
                (
                    "Chorus Ensemble".to_owned(),
                    PluginBackend::ChorusEnsemble {
                        rate_hz,
                        depth_ms,
                        phase: 0.0,
                        delay_bufs: vec![vec![0.0; max_delay]; ch],
                        write_idx: 0,
                    },
                )
            }
            "builtin:harmonic_exciter" | "harmonic_exciter" => {
                let cutoff_hz = param("cutoff_hz", 3_500.0).clamp(500.0, rate * 0.45);
                let drive = param("drive", 3.0).clamp(0.5, 16.0);
                let harmonics = param("harmonics", 0.35).clamp(0.0, 1.0);
                let mut hp = Biquad::new(ch);
                hp.set(high_pass_butterworth_coefficients(cutoff_hz, rate));
                (
                    "Harmonic Exciter".to_owned(),
                    PluginBackend::HarmonicExciter {
                        drive,
                        harmonics,
                        hp,
                    },
                )
            }
            "builtin:convolution_reverb" | "convolution_reverb" => {
                let fx = AuxFxSettings {
                    kind: AuxFxKind::Reverb,
                    decay_seconds: param("decay_seconds", 1.6).clamp(0.1, 10.0),
                    damping: param("damping", 0.35).clamp(0.0, 0.95),
                    pre_delay_ms: param("pre_delay_ms", 12.0).clamp(0.0, 200.0),
                    wet: 1.0,
                    ..AuxFxSettings::default()
                };
                (
                    "Convolution Room Reverb".to_owned(),
                    PluginBackend::ConvolutionReverb {
                        aux: AuxFxState::new(&fx, ch, sample_rate),
                    },
                )
            }
            "builtin:dc_blocker" | "dc_blocker" => {
                let cutoff_hz = param("cutoff_hz", 18.0).clamp(5.0, 80.0);
                let mut hp = Biquad::new(ch);
                hp.set(first_order_high_pass_coefficients(cutoff_hz, rate));
                ("DC Blocker".to_owned(), PluginBackend::DcBlocker { hp })
            }
            "builtin:waveshaper" | "waveshaper" => {
                let drive = param("drive", 2.0).clamp(0.25, 24.0);
                let asymmetry = param("asymmetry", 0.15).clamp(-0.5, 0.5);
                let output_gain = param("output_gain", 1.0).clamp(0.1, 4.0);
                (
                    "Asymmetric Harmonic Waveshaper".to_owned(),
                    PluginBackend::Waveshaper {
                        drive,
                        asymmetry,
                        output_gain,
                    },
                )
            }
            "builtin:de_hum" | "de_hum" => {
                let fundamental = param("fundamental_hz", 60.0).clamp(40.0, 120.0);
                let harmonics = (param("harmonics", 4.0).round() as usize).clamp(1, 8);
                let q = param("q", 24.0).clamp(2.0, 80.0);
                let mut notches = Vec::with_capacity(harmonics);
                for h in 1..=harmonics {
                    let freq = fundamental * h as f64;
                    if freq < rate * 0.45 {
                        let mut bq = Biquad::new(ch);
                        bq.set(notch_coefficients(freq, q, rate));
                        notches.push(bq);
                    }
                }
                (
                    "Mains Hum Harmonic Notch Bank".to_owned(),
                    PluginBackend::DeHum { notches },
                )
            }
            _ => {
                return Err(MixerError::InvalidSetting {
                    field: "plugin.id",
                    reason: "unknown built-in audio plugin identifier",
                });
            }
        };
        Ok(Self {
            settings: settings.clone(),
            display_name,
            abi_name: "builtin".to_owned(),
            latency: 0,
            backend,
        })
    }

    fn parse_recipe_stage(
        val: &serde_json::Value,
        override_params: &BTreeMap<String, f64>,
    ) -> Result<PluginSlotSettings, MixerError> {
        let map = val.as_object().ok_or(MixerError::InvalidSetting {
            field: "plugin.path",
            reason: "declarative DSP module stage must be a JSON object",
        })?;
        let id = map
            .get("id")
            .or_else(|| map.get("kind"))
            .and_then(serde_json::Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .ok_or(MixerError::InvalidSetting {
                field: "plugin.path",
                reason: "declarative DSP module stage requires non-empty id or kind",
            })?
            .to_owned();
        if map.get("path").is_some_and(|p| !p.is_null()) {
            return Err(MixerError::InvalidSetting {
                field: "plugin.path",
                reason: "declarative DSP module stage must reference a built-in DSP module, not a nested path",
            });
        }
        let bypass = map
            .get("bypass")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false);
        let mix = map
            .get("mix")
            .and_then(serde_json::Value::as_f64)
            .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
            .unwrap_or(1.0);
        let mut params = BTreeMap::new();
        if let Some(pobj) = map.get("params").and_then(serde_json::Value::as_object) {
            for (k, v) in pobj {
                if let Some(num) = v.as_f64().filter(|n| n.is_finite()) {
                    params.insert(k.clone(), num);
                }
            }
        }
        for (k, &v) in override_params {
            if v.is_finite() {
                params.insert(k.clone(), v);
            }
        }
        Ok(PluginSlotSettings {
            id,
            path: None,
            bypass,
            mix,
            params,
        })
    }

    fn latency_frames(&self) -> usize {
        self.latency
    }

    fn report(&self, owner: &str) -> PluginExecutionReport {
        PluginExecutionReport {
            owner: owner.to_owned(),
            id: self.settings.id.clone(),
            name: self.display_name.clone(),
            abi: self.abi_name.clone(),
            bypassed: self.settings.bypass,
            latency_frames: if self.settings.bypass { 0 } else { self.latency },
        }
    }

    fn process(&mut self, signal: &mut [Vec<f64>], sample_rate: u32) {
        if self.settings.bypass || signal.is_empty() || signal[0].is_empty() {
            return;
        }
        let mix = self.settings.mix.clamp(0.0, 1.0);
        if mix <= 0.0 {
            return;
        }
        let dry = if mix < 1.0 {
            Some(signal.to_vec())
        } else {
            None
        };
        match &mut self.backend {
            PluginBackend::TapeSaturator { drive, bias, tone } => {
                let norm = 1.0 / (drive.tanh().max(1e-6));
                let bias_dc = (*bias * *drive).tanh() * norm;
                for ch in signal.iter_mut() {
                    for s in ch.iter_mut() {
                        *s = ((*s + *bias) * *drive).tanh() * norm - bias_dc;
                    }
                }
                tone.process(signal);
            }
            PluginBackend::StereoImager {
                width,
                low_lp_l,
                low_lp_r,
            } => {
                if signal.len() >= 2 {
                    let frames = signal[0].len();
                    for i in 0..frames {
                        let l = signal[0][i];
                        let r = signal[1][i];
                        let low_l = low_lp_l.process_sample(0, l);
                        let low_r = low_lp_r.process_sample(0, r);
                        let low_mono = 0.5 * (low_l + low_r);
                        let hi_l = l - low_l;
                        let hi_r = r - low_r;
                        let hi_m = 0.5 * (hi_l + hi_r);
                        let hi_s = 0.5 * (hi_l - hi_r) * *width;
                        signal[0][i] = low_mono + hi_m + hi_s;
                        signal[1][i] = low_mono + hi_m - hi_s;
                    }
                }
            }
            PluginBackend::ChorusEnsemble {
                rate_hz,
                depth_ms,
                phase,
                delay_bufs,
                write_idx,
            } => {
                let channels = signal.len();
                let frames = signal[0].len();
                let rate = sample_rate.max(1) as f64;
                if delay_bufs.len() < channels {
                    let cap = delay_bufs.first().map(Vec::len).unwrap_or(2400);
                    delay_bufs.resize(channels, vec![0.0; cap]);
                }
                let buf_len = delay_bufs[0].len();
                let base_delay = (0.012 * rate).min((buf_len / 3) as f64);
                let depth_samp = (*depth_ms * 0.001 * rate).min((buf_len / 4) as f64);
                let phase_inc = 2.0 * std::f64::consts::PI * *rate_hz / rate;
                for f in 0..frames {
                    for ch in 0..channels {
                        let x = signal[ch][f];
                        delay_bufs[ch][*write_idx] = x;
                        let lfo = (*phase + ch as f64 * std::f64::consts::FRAC_PI_2).sin();
                        let d = (base_delay + depth_samp * lfo).clamp(1.0, (buf_len - 2) as f64);
                        let read_pos = (*write_idx as f64 + buf_len as f64 - d) % buf_len as f64;
                        let i0 = read_pos.floor() as usize % buf_len;
                        let i1 = (i0 + 1) % buf_len;
                        let frac = read_pos - read_pos.floor();
                        let delayed = delay_bufs[ch][i0] * (1.0 - frac) + delay_bufs[ch][i1] * frac;
                        signal[ch][f] = 0.65 * x + 0.35 * delayed;
                    }
                    *write_idx = (*write_idx + 1) % buf_len;
                    *phase = (*phase + phase_inc) % (2.0 * std::f64::consts::PI);
                }
            }
            PluginBackend::HarmonicExciter {
                drive,
                harmonics,
                hp,
            } => {
                let mut high = signal.to_vec();
                hp.process(&mut high);
                for (ch_dst, ch_hi) in signal.iter_mut().zip(high.iter()) {
                    for (dst, &h) in ch_dst.iter_mut().zip(ch_hi.iter()) {
                        let sat = (h * *drive).tanh() / drive.tanh().max(1e-6);
                        let even = h * h.abs() * 0.5;
                        *dst += ((sat - h) + even) * *harmonics;
                    }
                }
            }
            PluginBackend::ConvolutionReverb { aux } => {
                aux.process(signal);
            }
            PluginBackend::DcBlocker { hp } => {
                hp.process(signal);
            }
            PluginBackend::Waveshaper {
                drive,
                asymmetry,
                output_gain,
            } => {
                let norm = 1.0 / (drive.tanh().max(1e-6));
                let dc = (*asymmetry * *drive).tanh() * norm;
                for ch in signal.iter_mut() {
                    for s in ch.iter_mut() {
                        let shaped = ((*s + *asymmetry) * *drive).tanh() * norm - dc;
                        *s = shaped * *output_gain;
                    }
                }
            }
            PluginBackend::DeHum { notches } => {
                for notch in notches.iter_mut() {
                    notch.process(signal);
                }
            }
            PluginBackend::DeclarativeChain { stages } => {
                for stage in stages.iter_mut() {
                    stage.process(signal, sample_rate);
                }
            }
        }
        if let Some(dry_sig) = dry {
            let dry_mix = 1.0 - mix;
            for (ch_wet, ch_dry) in signal.iter_mut().zip(dry_sig.iter()) {
                for (w, &d) in ch_wet.iter_mut().zip(ch_dry.iter()) {
                    *w = *w * mix + d * dry_mix;
                }
            }
        }
    }
}

// ============================================================================
// Heterogeneous Compute & Coherent/Unified Memory Topology Discovery (R20)
// ============================================================================

struct HostHardwareSnapshot {
    isa: disc_os_ffi::audio_simd::CpuVectorIsaReport,
    system_memory_bytes: u64,
    accelerators: Vec<DiscoveredAccelerator>,
    unified_memory: bool,
    accelerator_dedicated_bytes: u64,
    accelerator_shared_bytes: u64,
    effective_memory_bytes: u64,
}

fn host_hardware_snapshot() -> &'static HostHardwareSnapshot {
    static SNAPSHOT: OnceLock<HostHardwareSnapshot> = OnceLock::new();
    SNAPSHOT.get_or_init(|| {
        let isa = disc_os_ffi::audio_simd::detect_cpu_isa();
        let mem = crate::memory_budget::measure();
        let mut accelerators = Vec::new();
        let mut any_unified = mem.unified;
        let mut dedicated_total = 0u64;
        let mut shared_max = 0u64;

        for os_acc in disc_os_ffi::accel::accelerators() {
            let kind = match os_acc.device.kind {
                disc_os_ffi::accel::Kind::Gpu => "gpu",
                disc_os_ffi::accel::Kind::Npu => "npu",
            };
            if os_acc.unified {
                any_unified = true;
            } else {
                dedicated_total = dedicated_total.saturating_add(os_acc.device_bytes);
            }
            shared_max = shared_max.max(os_acc.shared_bytes);
            accelerators.push(DiscoveredAccelerator {
                kind: kind.to_owned(),
                name: os_acc.device.name,
                path: os_acc.device.path,
                vendor_id: os_acc.vendor_id,
                device_id: os_acc.device_id,
                dedicated_bytes: os_acc.device_bytes,
                shared_bytes: os_acc.shared_bytes,
                unified_memory: os_acc.unified,
                compute_capable: os_acc.compute,
                ml_engine_count: os_acc.ml.as_ref().map(|m| m.engines.len()).unwrap_or(0),
                enabled: true,
            });
        }

        let sig = disc_os_ffi::signal::probe();
        if sig.unsigned.is_ok() {
            accelerators.push(DiscoveredAccelerator {
                kind: "dsp".to_owned(),
                name: "Signal Processor".to_owned(),
                path: "cdsp".to_owned(),
                vendor_id: 0,
                device_id: 0,
                dedicated_bytes: 0,
                shared_bytes: mem.system_total,
                unified_memory: true,
                compute_capable: true,
                ml_engine_count: 0,
                enabled: true,
            });
            any_unified = true;
        }

        let effective_memory_bytes = if any_unified && dedicated_total == 0 {
            mem.system_total
        } else {
            mem.system_total.saturating_add(dedicated_total)
        };

        HostHardwareSnapshot {
            isa,
            system_memory_bytes: mem.system_total,
            accelerators,
            unified_memory: any_unified,
            accelerator_dedicated_bytes: dedicated_total,
            accelerator_shared_bytes: shared_max,
            effective_memory_bytes,
        }
    })
}

/// Public snapshot of discovered heterogeneous accelerators on this host.
pub fn discovered_accelerators() -> Vec<DiscoveredAccelerator> {
    host_hardware_snapshot().accelerators.clone()
}

/// Public snapshot of the host's CPU vector/matrix ISA capabilities.
pub fn cpu_isa_report() -> disc_os_ffi::audio_simd::CpuVectorIsaReport {
    host_hardware_snapshot().isa.clone()
}

struct ComputeDispatchTracker {
    gpu_allowed: bool,
    receipts: std::sync::Mutex<Vec<OperationComputeReceipt>>,
}

impl ComputeDispatchTracker {
    fn new(gpu_allowed: bool) -> Self {
        Self {
            gpu_allowed,
            receipts: std::sync::Mutex::new(Vec::new()),
        }
    }

    fn record(&self, receipt: OperationComputeReceipt) {
        if let Ok(mut g) = self.receipts.lock() {
            g.push(receipt);
        }
    }

    fn into_receipts(self) -> Vec<OperationComputeReceipt> {
        self.receipts.into_inner().unwrap_or_default()
    }
}

fn is_gpu_dispatch_allowed(policy: &ComputePolicy) -> bool {
    if !matches!(
        policy.preferred_backend,
        ComputeBackendPreference::Auto | ComputeBackendPreference::Gpu
    ) {
        return false;
    }
    let disabled_lower: Vec<String> = policy
        .disabled_accelerators
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    if disabled_lower.iter().any(|d| d == "all" || d == "gpu") {
        return false;
    }
    let snap = host_hardware_snapshot();
    let gpu_disabled_by_name = snap
        .accelerators
        .iter()
        .filter(|a| a.kind == "gpu")
        .any(|a| {
            disabled_lower.iter().any(|d| {
                a.name.to_ascii_lowercase().contains(d) || a.path.to_ascii_lowercase() == *d
            })
        });
    if gpu_disabled_by_name {
        return false;
    }
    disc_os_ffi::audio_gpu::is_available()
}

/// Sum destination buses into a final mix buffer, dispatching to the hardware
/// GPU compute matrix mixer when enabled and falling back deterministically to
/// multicore CPU SIMD (`scale_accumulate`).
fn sum_destination_buses(
    bus_inputs: &[Vec<Vec<f64>>],
    out_channels: usize,
    frames: usize,
    tracker: &ComputeDispatchTracker,
) -> Vec<Vec<f64>> {
    if out_channels == 0 || frames == 0 || bus_inputs.is_empty() {
        return vec![vec![0.0; frames]; out_channels];
    }
    if tracker.gpu_allowed && frames >= 64 {
        let mut flat_refs: Vec<&[f64]> = Vec::new();
        let mut channel_targets: Vec<usize> = Vec::new();
        for bus_sig in bus_inputs {
            for (c, ch_vec) in bus_sig.iter().enumerate() {
                if c < out_channels && ch_vec.len() >= frames {
                    flat_refs.push(&ch_vec[..frames]);
                    channel_targets.push(c);
                }
            }
        }
        let in_ch = flat_refs.len();
        if in_ch > 0 {
            let mut gains = vec![0.0f64; out_channels * in_ch];
            for (ic, &oc) in channel_targets.iter().enumerate() {
                gains[oc * in_ch + ic] = 1.0;
            }
            if let Ok((gpu_mix, rcpt)) =
                disc_os_ffi::audio_gpu::gpu_matrix_mix(&flat_refs, &gains, out_channels, frames)
            {
                tracker.record(OperationComputeReceipt {
                    operation: "bus_matrix_mix",
                    executed_device: "gpu_compute".into(),
                    executed_engine: format!("{} ({})", rcpt.engine, rcpt.adapter_name),
                    precision: rcpt.precision,
                    bytes_processed: rcpt.bytes_processed,
                    transfer_bytes: rcpt.transfer_bytes,
                    execution_time_us: rcpt.execution_time_us,
                });
                return gpu_mix;
            }
        }
    }
    let started = Instant::now();
    let mut out = vec![vec![0.0; frames]; out_channels];
    let mut total_ch = 0usize;
    for bus_sig in bus_inputs {
        total_ch += bus_sig.len();
        add_into(&mut out, bus_sig, 1.0);
    }
    tracker.record(OperationComputeReceipt {
        operation: "bus_matrix_mix",
        executed_device: "cpu_simd".into(),
        executed_engine: format!(
            "multicore_cpu_{}",
            disc_os_ffi::audio_simd::scale_accumulate_kernel()
        ),
        precision: "f64",
        bytes_processed: ((total_ch + out_channels) * frames * std::mem::size_of::<f64>()) as u64,
        transfer_bytes: 0,
        execution_time_us: started.elapsed().as_micros().min(u128::from(u64::MAX)) as u64,
    });
    out
}

/// Build a truthful, measured compute execution receipt aggregated directly from
/// the per-operation receipts actually executed during this mix pass.
fn build_compute_receipt(
    _topology: &MixerTopology,
    policy: &ComputePolicy,
    bytes_processed: u64,
    execution_time_us: u64,
    operation_receipts: Vec<OperationComputeReceipt>,
) -> ComputeExecutionReceipt {
    let snap = host_hardware_snapshot();
    let disabled_lower: Vec<String> = policy
        .disabled_accelerators
        .iter()
        .map(|s| s.trim().to_ascii_lowercase())
        .collect();
    let is_disabled = |acc: &DiscoveredAccelerator| -> bool {
        policy.preferred_backend == ComputeBackendPreference::Cpu
            || disabled_lower.iter().any(|d| {
                d == "all"
                    || d == &acc.kind
                    || acc.name.to_ascii_lowercase().contains(d)
                    || acc.path.to_ascii_lowercase() == *d
            })
    };

    let accelerators: Vec<DiscoveredAccelerator> = snap
        .accelerators
        .iter()
        .cloned()
        .map(|mut a| {
            a.enabled = !is_disabled(&a);
            a
        })
        .collect();

    let enabled_kinds: Vec<&str> = accelerators
        .iter()
        .filter(|a| a.enabled)
        .map(|a| a.kind.as_str())
        .collect();

    let any_gpu = operation_receipts
        .iter()
        .any(|o| o.executed_device == "gpu_compute");
    let any_cpu = operation_receipts
        .iter()
        .any(|o| o.executed_device == "cpu_simd");
    let transfer_bytes: u64 = operation_receipts
        .iter()
        .map(|o| o.transfer_bytes)
        .fold(0u64, u64::saturating_add);

    let executed_device = match (any_gpu, any_cpu) {
        (true, true) => "gpu_compute+cpu_simd".to_owned(),
        (true, false) => "gpu_compute".to_owned(),
        _ => "cpu_simd".to_owned(),
    };

    let mut distinct_engines: Vec<String> = Vec::new();
    for op in &operation_receipts {
        if !distinct_engines.iter().any(|e| e == &op.executed_engine) {
            distinct_engines.push(op.executed_engine.clone());
        }
    }
    let executed_engine = if distinct_engines.is_empty() {
        format!("multicore_cpu_{}", snap.isa.active_backend)
    } else {
        distinct_engines.join(" + ")
    };

    let precision = if operation_receipts
        .iter()
        .any(|o| o.precision == "double_float_48bit")
    {
        if any_cpu {
            "f64+double_float_48bit"
        } else {
            "double_float_48bit"
        }
    } else {
        "f64"
    };

    let fallback_reason = match policy.preferred_backend {
        ComputeBackendPreference::Cpu => Some("CPU SIMD baseline explicitly requested".to_owned()),
        ComputeBackendPreference::Gpu => {
            if any_gpu {
                None
            } else if enabled_kinds.contains(&"gpu") {
                Some("Hardware GPU audio compute unavailable for this block; executed on deterministic multicore CPU SIMD baseline".to_owned())
            } else {
                Some("No enabled GPU accelerator available; executed on deterministic multicore CPU SIMD baseline".to_owned())
            }
        }
        ComputeBackendPreference::Npu => {
            if enabled_kinds.contains(&"npu") {
                Some("Discovered NPU supports quantized FP16/INT8 neural graphs rather than studio audio DSP; executed on deterministic multicore CPU SIMD baseline".to_owned())
            } else {
                Some("No enabled NPU accelerator available; executed on deterministic multicore CPU SIMD baseline".to_owned())
            }
        }
        ComputeBackendPreference::Dsp => {
            if enabled_kinds.contains(&"dsp") {
                Some("CDSP transport does not expose studio audio mixer graph; executed on deterministic multicore CPU SIMD baseline".to_owned())
            } else {
                Some("No enabled CDSP accelerator available; executed on deterministic multicore CPU SIMD baseline".to_owned())
            }
        }
        ComputeBackendPreference::Auto => {
            if any_gpu {
                None
            } else if enabled_kinds.is_empty() {
                if accelerators.is_empty() {
                    None
                } else {
                    Some("All discovered accelerators disabled by user policy; executed on deterministic multicore CPU SIMD baseline".to_owned())
                }
            } else {
                Some("Block below GPU dispatch threshold or GPU compute unavailable on this host; executed on deterministic multicore CPU SIMD baseline".to_owned())
            }
        }
    };

    let residency = match (any_gpu, snap.unified_memory) {
        (true, true) => "unified_shared_gpu_staging",
        (true, false) => "host_and_device_staging",
        (false, true) => "coherent_unified_zero_copy",
        (false, false) => "host_ram",
    };

    ComputeExecutionReceipt {
        executed_device,
        executed_engine,
        requested_backend: policy.preferred_backend.key().to_owned(),
        memory_residency: residency.to_owned(),
        unified_memory: snap.unified_memory,
        system_memory_bytes: snap.system_memory_bytes,
        accelerator_dedicated_bytes: snap.accelerator_dedicated_bytes,
        accelerator_shared_bytes: snap.accelerator_shared_bytes,
        effective_memory_bytes: snap.effective_memory_bytes,
        bytes_processed,
        transfer_bytes,
        execution_time_us,
        precision,
        cpu_arch: snap.isa.arch,
        simd_backend: snap.isa.active_backend,
        vector_width_bits: snap.isa.vector_width_bits,
        vector_extensions: snap.isa.vector_extensions.clone(),
        matrix_extensions: snap.isa.matrix_extensions.clone(),
        discovered_accelerators: accelerators,
        operation_receipts,
        fallback_reason,
    }
}
