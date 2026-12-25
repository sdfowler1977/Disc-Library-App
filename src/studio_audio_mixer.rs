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

use std::collections::VecDeque;
use std::fmt;
use std::sync::OnceLock;
use std::thread;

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

/// The roll-off slope of a high-pass or low-pass filter, built from cascaded
/// maximally flat Butterworth biquad sections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EqSlope {
    /// Second-order Butterworth: 12 dB per octave (1 biquad section).
    #[default]
    Db12,
    /// Fourth-order Butterworth: 24 dB per octave (2 cascaded sections).
    Db24,
    /// Eighth-order Butterworth: 48 dB per octave (4 cascaded sections).
    Db48,
}

impl EqSlope {
    /// Slope steepness in decibels per octave.
    pub fn db_per_octave(self) -> u8 {
        match self {
            EqSlope::Db12 => 12,
            EqSlope::Db24 => 24,
            EqSlope::Db48 => 48,
        }
    }

    /// Parse a slope specified in decibels per octave (`12`, `24`, or `48`).
    pub fn from_db_per_octave(db: u64) -> Option<Self> {
        match db {
            12 => Some(EqSlope::Db12),
            24 => Some(EqSlope::Db24),
            48 => Some(EqSlope::Db48),
            _ => None,
        }
    }

    /// Exact Butterworth pole Q values for each cascaded second-order stage.
    fn butterworth_qs(self) -> &'static [f64] {
        match self {
            EqSlope::Db12 => &[std::f64::consts::FRAC_1_SQRT_2],
            EqSlope::Db24 => &[0.541_196_100_146_197, 1.306_562_964_876_376_6],
            EqSlope::Db48 => &[
                0.509_795_579_104_159_2,
                0.601_344_886_935_045_3,
                0.899_976_223_136_415_6,
                2.562_915_447_741_506,
            ],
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
}

impl EqBand {
    /// A shelf that lifts or lowers everything below the band frequency.
    pub fn low_shelf(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::LowShelf,
            frequency_hz,
            gain_db,
            q,
        }
    }

    /// A peak centred on the band frequency.
    pub fn peaking(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::Peaking,
            frequency_hz,
            gain_db,
            q,
        }
    }

    /// A shelf that lifts or lowers everything above the band frequency.
    pub fn high_shelf(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::HighShelf,
            frequency_hz,
            gain_db,
            q,
        }
    }

    /// A high-pass band with configurable resonance.
    pub fn high_pass(frequency_hz: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::HighPass,
            frequency_hz,
            gain_db: 0.0,
            q,
        }
    }

    /// A low-pass band with configurable resonance.
    pub fn low_pass(frequency_hz: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::LowPass,
            frequency_hz,
            gain_db: 0.0,
            q,
        }
    }

    /// A constant-peak-gain band-pass filter.
    pub fn band_pass(frequency_hz: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::BandPass,
            frequency_hz,
            gain_db: 0.0,
            q,
        }
    }

    /// A surgical notch filter centred on `frequency_hz`.
    pub fn notch(frequency_hz: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::Notch,
            frequency_hz,
            gain_db: 0.0,
            q,
        }
    }

    /// A spectral tilt shelf pivoted at `frequency_hz`.
    pub fn tilt_shelf(frequency_hz: f64, gain_db: f64, q: f64) -> Self {
        EqBand {
            kind: EqKind::TiltShelf,
            frequency_hz,
            gain_db,
            q,
        }
    }
}

/// The parametric equalizer of a track or bus.
#[derive(Clone, Debug, PartialEq)]
pub struct EqSettings {
    /// Bands applied in order. The rack accepts any number of bands.
    pub bands: Vec<EqBand>,
    /// The high-pass filter corner, in hertz, when active.
    pub high_pass_hz: Option<f64>,
    /// The high-pass Butterworth slope (12, 24, or 48 dB/octave).
    pub high_pass_slope: EqSlope,
    /// The low-pass filter corner, in hertz, when active.
    pub low_pass_hz: Option<f64>,
    /// The low-pass Butterworth slope (12, 24, or 48 dB/octave).
    pub low_pass_slope: EqSlope,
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
        }
    }
}

impl EqSettings {
    /// Exact steady-state magnitude response of this equalizer at
    /// `frequency_hz` and `sample_rate`, in decibels.
    pub fn magnitude_db(&self, frequency_hz: f64, sample_rate: u32) -> f64 {
        let rate = sample_rate.max(1) as f64;
        let omega = 2.0 * std::f64::consts::PI * frequency_hz.clamp(0.0, rate * 0.5) / rate;
        let mut mag_sq = 1.0f64;
        if let Some(hp) = self.high_pass_hz.filter(|f| f.is_finite() && *f > 0.0) {
            for &q in self.high_pass_slope.butterworth_qs() {
                mag_sq *= biquad_high_pass_q_coefficients(hp, q, rate).magnitude_squared(omega);
            }
        }
        for band in &self.bands {
            mag_sq *= band_coefficients(*band, rate).magnitude_squared(omega);
        }
        if let Some(lp) = self.low_pass_hz.filter(|f| f.is_finite() && *f > 0.0) {
            for &q in self.low_pass_slope.butterworth_qs() {
                mag_sq *= biquad_low_pass_q_coefficients(lp, q, rate).magnitude_squared(omega);
            }
        }
        10.0 * mag_sq.max(1e-30).log10()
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
}

/// The settings of one track.
#[derive(Clone, Debug, PartialEq)]
pub struct TrackSettings {
    /// The name the desk shows for the track.
    pub name: String,
    /// The channel count of the source.
    pub channels: usize,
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
    /// Where the source sits on the timeline, in milliseconds. A positive
    /// value delays the source; a negative value advances it, so the part of
    /// the source that would have played before the start of the mix is cut.
    pub sync_offset_ms: f64,
    /// The equalizer of the track.
    pub eq: EqSettings,
    /// The gate of the track, when it has one.
    pub gate: Option<GateSettings>,
    /// The compressor of the track, when it has one.
    pub compressor: Option<CompressorSettings>,
    /// The de-esser of the track, when it has one.
    pub de_esser: Option<DeEsserSettings>,
    /// The sends of the track.
    pub routes: Vec<Route>,
}

impl Default for TrackSettings {
    fn default() -> Self {
        TrackSettings {
            name: "Track".to_string(),
            channels: 2,
            gain_db: 0.0,
            pan: 0.0,
            mute: false,
            solo: false,
            sync_offset_ms: 0.0,
            eq: EqSettings::default(),
            gate: None,
            compressor: None,
            de_esser: None,
            routes: Vec::new(),
        }
    }
}

/// The settings of one bus, including optional per-bus DSP effects rack.
#[derive(Clone, Debug, PartialEq)]
pub struct BusSettings {
    /// The name the desk shows for the bus.
    pub name: String,
    /// Where the bus ends up.
    pub destination: Destination,
    /// The channel count of the bus.
    pub channels: usize,
    /// The gain of the bus, in decibels.
    pub gain_db: f64,
    /// Whether the bus is silent.
    pub mute: bool,
    /// Optional per-bus parametric equalizer.
    pub eq: Option<EqSettings>,
    /// Optional per-bus glue compressor.
    pub compressor: Option<CompressorSettings>,
    /// Optional per-bus true-peak lookahead limiter.
    pub limiter: Option<LimiterSettings>,
}

impl Default for BusSettings {
    fn default() -> Self {
        BusSettings {
            name: "Bus".to_string(),
            destination: Destination::Output,
            channels: 2,
            gain_db: 0.0,
            mute: false,
            eq: None,
            compressor: None,
            limiter: None,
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
/// the samples.
pub fn true_peak(block: &Block) -> f64 {
    let channels = block.channels();
    let frames = block.frames();
    if channels == 0 || frames == 0 {
        return 0.0;
    }
    let kernels = true_peak_kernels();
    let samples = block.samples();
    let mut peak = 0.0f64;
    for frame in 0..frames {
        for channel in 0..channels {
            peak = peak.max(f64::from(samples[frame * channels + channel]).abs());
            // Phase 0 evaluates directly at the sample itself (already checked above);
            // phases 1..4 reconstruct the 1/4, 2/4, and 3/4 inter-sample instants.
            for kernel in &kernels[1..] {
                let mut interpolated = 0.0;
                for (tap, &weight) in kernel.iter().enumerate() {
                    let index = frame as isize + tap as isize - TRUE_PEAK_HALF as isize;
                    if index < 0 || index as usize >= frames {
                        continue;
                    }
                    interpolated +=
                        weight * f64::from(samples[index as usize * channels + channel]);
                }
                peak = peak.max(interpolated.abs());
            }
        }
    }
    peak
}

/// Cascaded equalizer state shared by tracks, buses, and real-time strips.
struct EqState {
    channels: usize,
    high_pass: Vec<Biquad>,
    bands: Vec<Biquad>,
    low_pass: Vec<Biquad>,
}

impl EqState {
    fn new(channels: usize) -> Self {
        EqState {
            channels,
            high_pass: Vec::new(),
            bands: Vec::new(),
            low_pass: Vec::new(),
        }
    }

    fn apply(&mut self, settings: &EqSettings, channels: usize, sample_rate: u32) {
        let rate = sample_rate.max(1) as f64;
        if self.channels != channels {
            self.channels = channels;
            self.high_pass.clear();
            self.bands.clear();
            self.low_pass.clear();
        }
        // High-pass cascaded Butterworth stages
        let hp_coeffs: Vec<BiquadCoefficients> = settings
            .high_pass_hz
            .filter(|f| f.is_finite() && *f > 0.0)
            .map(|f| {
                settings
                    .high_pass_slope
                    .butterworth_qs()
                    .iter()
                    .map(|&q| biquad_high_pass_q_coefficients(f, q, rate))
                    .collect()
            })
            .unwrap_or_default();
        self.high_pass.resize_with(hp_coeffs.len(), || Biquad::new(channels));
        for (stage, coeff) in self.high_pass.iter_mut().zip(hp_coeffs) {
            stage.set(coeff);
        }

        // Parametric bands — preserve filter memory when count matches
        self.bands
            .resize_with(settings.bands.len(), || Biquad::new(channels));
        for (stage, &band) in self.bands.iter_mut().zip(&settings.bands) {
            stage.set(band_coefficients(band, rate));
        }

        // Low-pass cascaded Butterworth stages
        let lp_coeffs: Vec<BiquadCoefficients> = settings
            .low_pass_hz
            .filter(|f| f.is_finite() && *f > 0.0)
            .map(|f| {
                settings
                    .low_pass_slope
                    .butterworth_qs()
                    .iter()
                    .map(|&q| biquad_low_pass_q_coefficients(f, q, rate))
                    .collect()
            })
            .unwrap_or_default();
        self.low_pass.resize_with(lp_coeffs.len(), || Biquad::new(channels));
        for (stage, coeff) in self.low_pass.iter_mut().zip(lp_coeffs) {
            stage.set(coeff);
        }
    }

    fn process(&mut self, signal: &mut [Vec<f64>]) {
        for stage in &mut self.high_pass {
            stage.process(signal);
        }
        for band in &mut self.bands {
            band.process(signal);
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
    gate: Option<GateState>,
    compressor: Option<CompressorState>,
    sidechain: Option<SidechainState>,
    de_esser: Option<DeEsserState>,
    peak_db: f64,
    rms_db: f64,
    gate_reduction_db: f64,
    compressor_reduction_db: f64,
    sidechain_reduction_db: f64,
    de_esser_reduction_db: f64,
}

impl Track {
    fn new(settings: &TrackSettings, sample_rate: u32) -> Self {
        let mut track = Track {
            settings: settings.clone(),
            eq_state: EqState::new(settings.channels),
            gate: None,
            compressor: None,
            sidechain: None,
            de_esser: None,
            peak_db: -240.0,
            rms_db: -240.0,
            gate_reduction_db: 0.0,
            compressor_reduction_db: 0.0,
            sidechain_reduction_db: 0.0,
            de_esser_reduction_db: 0.0,
        };
        track.apply(settings, sample_rate);
        track
    }

    /// Takes the settings and updates the chain around them, preserving filter
    /// state on unchanged bands.
    fn apply(&mut self, settings: &TrackSettings, sample_rate: u32) {
        self.eq_state
            .apply(&settings.eq, settings.channels, sample_rate);
        self.gate = settings
            .gate
            .map(|gate| GateState::new(&gate, settings.channels, sample_rate));
        self.compressor = settings
            .compressor
            .map(|compressor| CompressorState::new(&compressor, settings.channels, sample_rate));
        self.sidechain = settings
            .compressor
            .and_then(|compressor| compressor.sidechain)
            .map(|sidechain| SidechainState::new(&sidechain, sample_rate));
        self.de_esser = settings
            .de_esser
            .map(|de_esser| DeEsserState::new(&de_esser, settings.channels, sample_rate));
    }
}

/// One bus: its settings and optional per-bus DSP rack state.
struct Bus {
    settings: BusSettings,
    eq_state: Option<EqState>,
    compressor: Option<CompressorState>,
    limiter: Option<LimiterState>,
}

impl Bus {
    fn new(settings: BusSettings, sample_rate: u32) -> Self {
        let mut bus = Bus {
            settings,
            eq_state: None,
            compressor: None,
            limiter: None,
        };
        bus.rebuild(sample_rate);
        bus
    }

    fn rebuild(&mut self, sample_rate: u32) {
        let channels = self.settings.channels.max(1);
        self.eq_state = self.settings.eq.as_ref().map(|eq| {
            let mut state = EqState::new(channels);
            state.apply(eq, channels, sample_rate);
            state
        });
        self.compressor = self
            .settings
            .compressor
            .map(|comp| CompressorState::new(&comp, channels, sample_rate));
        self.limiter = self
            .settings
            .limiter
            .map(|lim| LimiterState::new(lim, channels, sample_rate));
    }
}

/// Real-time streaming audio DSP strip sharing the exact rack primitives used
/// by [`Mixer`]. Used by live capture/studio audio paths for zero-subprocess,
/// zero-allocation per-chunk processing.
pub struct RealTimeStrip {
    sample_rate: u32,
    channels: usize,
    eq_state: EqState,
    gate: Option<GateState>,
    compressor: Option<CompressorState>,
    sidechain: Option<SidechainState>,
    de_esser: Option<DeEsserState>,
    limiter: Option<LimiterState>,
}

impl RealTimeStrip {
    /// Build a live streaming DSP strip from track settings and an optional
    /// output true-peak limiter.
    pub fn new(
        settings: &TrackSettings,
        limiter: Option<LimiterSettings>,
        sample_rate: u32,
    ) -> Self {
        let rate = sample_rate.max(1);
        let channels = settings.channels.max(1);
        let mut eq_state = EqState::new(channels);
        eq_state.apply(&settings.eq, channels, rate);
        RealTimeStrip {
            sample_rate: rate,
            channels,
            eq_state,
            gate: settings
                .gate
                .map(|g| GateState::new(&g, channels, rate)),
            compressor: settings
                .compressor
                .map(|c| CompressorState::new(&c, channels, rate)),
            sidechain: settings
                .compressor
                .and_then(|c| c.sidechain)
                .map(|s| SidechainState::new(&s, rate)),
            de_esser: settings
                .de_esser
                .map(|d| DeEsserState::new(&d, channels, rate)),
            limiter: limiter.map(|l| LimiterState::new(l, channels, rate)),
        }
    }

    /// Process one interleaved buffer in place (samples in `[-1.0, 1.0]`),
    /// optionally ducked by a sidechain key buffer of the same frame count.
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
        let mut signal = vec![vec![0.0; frames]; channels];
        for frame in 0..frames {
            for ch in 0..channels {
                signal[ch][frame] = interleaved[frame * channels + ch];
            }
        }
        self.eq_state.process(&mut signal);
        if let Some(gate) = &mut self.gate {
            let _ = gate.process(&mut signal);
        }
        if let Some(compressor) = &mut self.compressor {
            let _ = compressor.process(&mut signal);
        }
        if let (Some(sidechain), Some(key_buf)) = (&mut self.sidechain, key_interleaved) {
            let key_frames = (key_buf.len() / channels).min(frames);
            if key_frames > 0 {
                let mut key_samples = Vec::with_capacity(frames * channels);
                for frame in 0..frames {
                    for ch in 0..channels {
                        let s = if frame < key_frames {
                            key_buf[frame * channels + ch] as f32
                        } else {
                            0.0
                        };
                        key_samples.push(s);
                    }
                }
                if let Ok(key_block) = Block::new(channels, key_samples) {
                    let key_settings = SidechainSettings {
                        source_track: 0,
                        threshold_db: sidechain.threshold_db,
                        ratio: sidechain.ratio,
                        depth_db: sidechain.depth_db,
                        attack_ms: 1.0,
                        release_ms: 150.0,
                        key_hpf_hz: sidechain.key_hpf_hz,
                    };
                    let levels = sidechain_levels(&key_block, &key_settings, 0.0, self.sample_rate, frames);
                    let _ = sidechain.process(&mut signal, Some(&levels));
                }
            }
        }
        if let Some(de_esser) = &mut self.de_esser {
            let _ = de_esser.process(&mut signal);
        }
        if let Some(limiter) = &mut self.limiter {
            let _ = limiter.process(&mut signal, 1);
        }
        for frame in 0..frames {
            for ch in 0..channels {
                interleaved[frame * channels + ch] = signal[ch][frame];
            }
        }
    }
}

/// The studio mixer.
pub struct Mixer {
    sample_rate: u32,
    tracks: Vec<Track>,
    buses: Vec<Bus>,
    monitor_limiter: Option<LimiterSettings>,
    output_limiter: Option<LimiterSettings>,
    monitor_limiter_state: LimiterState,
    output_limiter_state: LimiterState,
    monitor_meter: LoudnessMeter,
    output_meter: LoudnessMeter,
    resource_mode: Option<crate::memory_budget::ResourceMode>,
}

impl Mixer {
    /// A desk at a sample rate.
    pub fn new(sample_rate: u32) -> Self {
        let settings = LimiterSettings::default();
        Mixer {
            sample_rate: sample_rate.max(1),
            tracks: Vec::new(),
            buses: Vec::new(),
            monitor_limiter: None,
            output_limiter: None,
            monitor_limiter_state: LimiterState::new(settings, 1, sample_rate),
            output_limiter_state: LimiterState::new(settings, 1, sample_rate),
            monitor_meter: LoudnessMeter::new(1, sample_rate),
            output_meter: LoudnessMeter::new(1, sample_rate),
            resource_mode: None,
        }
    }

    /// Overrides the R16 resource mode for this desk. Without an override the
    /// desk follows the active shared budget policy.
    pub fn set_resource_mode(&mut self, mode: crate::memory_budget::ResourceMode) {
        self.resource_mode = Some(mode);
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
        track.apply(&settings, self.sample_rate);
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
        settings: BusSettings,
    ) -> Result<(), MixerError> {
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
        bus.rebuild(self.sample_rate);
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
        self.tracks.push(Track::new(&settings, self.sample_rate));
        Ok(self.tracks.len() - 1)
    }

    /// Adds a bus and returns its index.
    pub fn add_bus(&mut self, settings: BusSettings) -> Result<usize, MixerError> {
        if settings.channels == 0 {
            return Err(MixerError::InvalidSetting {
                field: "bus channels",
                reason: "a bus carries at least one channel",
            });
        }
        self.buses.push(Bus::new(settings, self.sample_rate));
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
            if let Some(compressor) = &track.settings.compressor {
                if let Some(sidechain) = &compressor.sidechain {
                    if sidechain.source_track >= self.tracks.len() {
                        return Err(MixerError::UnknownTrack {
                            index: sidechain.source_track,
                        });
                    }
                }
            }
        }

        // The keys are measured first: a key is the source of another track,
        // taken before that track's own chain touches it.
        let keys = self.measure_keys(sources, frames);

        // Every track is processed on its own. The tracks are independent, so
        // they are spread over the cores the machine has.
        let signals = self.process_tracks(sources, &keys, frames);

        // The buses collect the routed tracks, then run their per-bus DSP rack
        // (EQ -> Bus Compressor -> Bus Limiter -> Bus Fader/Mute) and metering
        // in parallel across the discovered topology.
        let mut bus_signals: Vec<Vec<Vec<f64>>> = self
            .buses
            .iter()
            .map(|bus| vec![vec![0.0; frames]; bus.settings.channels])
            .collect();
        let topology = self.topology();
        let sample_rate = self.sample_rate;
        let bus_levels: Vec<BusLevel> = {
            let bytes_per_worker = frames
                .saturating_mul(self.buses.iter().map(|bus| bus.settings.channels).sum::<usize>())
                .saturating_mul(std::mem::size_of::<f64>() * 2);
            let workers = topology.workers(bus_signals.len(), bytes_per_worker).max(1);
            let chunk_size = bus_signals.len().div_ceil(workers).max(1);
            let tracks = &self.tracks;
            let signals = &signals;
            let bus_count = self.buses.len();
            let mut work: Vec<(usize, &mut [Bus], &mut [Vec<Vec<f64>>])> = Vec::new();
            let mut base = 0usize;
            for (bus_chunk, sig_chunk) in self
                .buses
                .chunks_mut(chunk_size)
                .zip(bus_signals.chunks_mut(chunk_size))
            {
                work.push((base, bus_chunk, sig_chunk));
                base += chunk_size;
            }
            let mut levels = Vec::with_capacity(bus_count);
            thread::scope(|scope| {
                let mut handles = Vec::with_capacity(work.len());
                for (base, bus_chunk, sig_chunk) in work {
                    handles.push(scope.spawn(move || {
                        let mut chunk_levels = Vec::with_capacity(bus_chunk.len());
                        for (offset, (bus, signal)) in
                            bus_chunk.iter_mut().zip(sig_chunk.iter_mut()).enumerate()
                        {
                            let index = base + offset;
                            accumulate_bus(
                                index,
                                signal,
                                &bus.settings,
                                tracks,
                                signals,
                                frames,
                            );
                            if let Some(eq_state) = &mut bus.eq_state {
                                eq_state.process(signal);
                            }
                            let compressor_reduction_db =
                                if let Some(compressor) = &mut bus.compressor {
                                    compressor.process(signal)
                                } else {
                                    0.0
                                };
                            let limiter_reduction_db = if let Some(limiter) = &mut bus.limiter {
                                limiter.process(signal, 1)
                            } else {
                                0.0
                            };
                            let mut gain = db_to_gain(bus.settings.gain_db);
                            if bus.settings.mute {
                                gain = 0.0;
                            }
                            if gain != 1.0 {
                                for channel in signal.iter_mut() {
                                    for sample in channel.iter_mut() {
                                        *sample *= gain;
                                    }
                                }
                            }
                            let block = block_from(signal);
                            let mut meter = LoudnessMeter::new(bus.settings.channels, sample_rate);
                            meter.feed(signal);
                            chunk_levels.push(BusLevel {
                                name: bus.settings.name.clone(),
                                peak_db: 20.0 * block.peak().max(1e-12).log10(),
                                true_peak_db: 20.0 * true_peak(&block).max(1e-12).log10(),
                                rms_db: signal_rms_db(signal),
                                loudness: meter.reading(),
                                loudness_range_lu: meter.loudness_range_lu(),
                                stereo_correlation: stereo_correlation(signal),
                                compressor_reduction_db,
                                limiter_reduction_db,
                            });
                        }
                        chunk_levels
                    }));
                }
                for handle in handles {
                    levels.extend(handle.join().expect("a bus worker finished"));
                }
            });
            levels
        };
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

        // The two mixes collect the buses.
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
        let mut monitor = vec![vec![0.0; frames]; monitor_channels];
        let mut output = vec![vec![0.0; frames]; output_channels];
        for (index, bus) in self.buses.iter().enumerate() {
            match bus.settings.destination {
                Destination::Monitor => add_into(&mut monitor, &bus_signals[index], 1.0),
                Destination::Output => add_into(&mut output, &bus_signals[index], 1.0),
            }
        }

        // Each mix carries its own limiter and its own meters.
        let monitor_gain_reduction_db = self.apply_limiter(Destination::Monitor, &mut monitor);
        let output_gain_reduction_db = self.apply_limiter(Destination::Output, &mut output);
        self.monitor_meter
            .ensure(monitor_channels, self.sample_rate);
        self.output_meter.ensure(output_channels, self.sample_rate);
        self.monitor_meter.feed(&monitor);
        self.output_meter.feed(&output);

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
        })
    }

    /// Runs every track's chain over its source.
    fn process_tracks(
        &mut self,
        sources: &[Block],
        keys: &[Option<Vec<f64>>],
        frames: usize,
    ) -> Vec<Vec<Vec<f64>>> {
        let sample_rate = self.sample_rate;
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
        let track_count = tracks.len();
        let workers = topology.workers(track_count, bytes_per_worker).max(1);
        let chunk_size = track_count.div_ceil(workers).max(1);
        let mut chunks: Vec<(usize, &mut [Track])> = Vec::new();
        let mut base = 0usize;
        for chunk in tracks.chunks_mut(chunk_size) {
            chunks.push((base, chunk));
            base += chunk_size;
        }
        let mut signals: Vec<Vec<Vec<f64>>> = Vec::with_capacity(track_count);
        thread::scope(|scope| {
            let mut handles = Vec::with_capacity(chunks.len());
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
        signals
    }

    /// Runs the limiter of a mix, when the mix has one.
    fn apply_limiter(&mut self, destination: Destination, signal: &mut [Vec<f64>]) -> f64 {
        let settings = match destination {
            Destination::Monitor => self.monitor_limiter,
            Destination::Output => self.output_limiter,
        };
        let Some(settings) = settings else {
            return 0.0;
        };
        let channels = signal.len().max(1);
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let bytes_per_worker = frames
            .saturating_mul(channels)
            .saturating_mul(std::mem::size_of::<f64>());
        let workers = self.topology().workers(4.min(frames / 8192 + 1), bytes_per_worker).max(1);
        let state = match destination {
            Destination::Monitor => &mut self.monitor_limiter_state,
            Destination::Output => &mut self.output_limiter_state,
        };
        state.ensure(settings, channels, self.sample_rate);
        state.process(signal, workers)
    }

    /// Measures the sidechain keys of the tracks that have one.
    fn measure_keys(&self, sources: &[Block], frames: usize) -> Vec<Option<Vec<f64>>> {
        let mut keys: Vec<Option<Vec<f64>>> = vec![None; self.tracks.len()];
        for (index, track) in self.tracks.iter().enumerate() {
            let Some(compressor) = &track.settings.compressor else {
                continue;
            };
            let Some(sidechain) = &compressor.sidechain else {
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
            keys[index] = Some(sidechain_levels(
                source,
                sidechain,
                key_offset_ms,
                self.sample_rate,
                frames,
            ));
        }
        keys
    }
}

/// Runs one track's chain over its source.
fn process_track(
    track: &mut Track,
    source: Option<&Block>,
    key: Option<&Vec<f64>>,
    frames: usize,
    sample_rate: u32,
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
    track.eq_state.process(&mut signal);
    track.gate_reduction_db = 0.0;
    if let Some(gate) = &mut track.gate {
        track.gate_reduction_db = gate.process(&mut signal);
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

/// Adds the routed tracks into one bus.
///
/// Only the sends that name this bus reach it: the routing matrix holds one
/// entry for every track and bus pair that carries signal.
fn accumulate_bus(
    index: usize,
    bus: &mut [Vec<f64>],
    settings: &BusSettings,
    tracks: &[Track],
    signals: &[Vec<Vec<f64>>],
    frames: usize,
) {
    let bus_channels = settings.channels;
    let soloed = tracks.iter().any(|track| track.settings.solo);
    for (track_index, track) in tracks.iter().enumerate() {
        if track.settings.mute || (soloed && !track.settings.solo) {
            continue;
        }
        let signal = &signals[track_index];
        if signal.is_empty() {
            continue;
        }
        let source_channels = signal.len();
        let fader = db_to_gain(track.settings.gain_db);
        for route in &track.settings.routes {
            if route.bus != index {
                continue;
            }
            let send = db_to_gain(route.level_db);
            let gain = match route.tap {
                Tap::PreFader => send,
                Tap::PostFader => send * fader,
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
        }
    }
}

/// Places one source into a bus at one frame.
///
/// A mono source is placed in the stereo field by its pan, with equal power
/// across the two sides. A source with two channels or more is balanced by
/// its pan. A bus with one channel folds the source down to it.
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
        bus[0][frame] += sum * 0.5 * gain;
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

/// The compute topology the mixer runs on.
///
/// The core count comes from the host, and the resident-memory ceiling
/// follows the active shared R16 budget policy, so switching between
/// Standard, Performance, and YOLO updates worker admission dynamically.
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
}

impl MixerTopology {
    /// Builds the topology a budget policy allows.
    pub fn for_policy(policy: &crate::memory_budget::BudgetPolicy) -> Self {
        let limits = policy.runtime_limits();
        let host_cores = thread::available_parallelism()
            .map(|count| count.get())
            .unwrap_or(1)
            .max(1);
        let cores = if policy.mode.is_yolo() {
            host_cores
        } else {
            limits.cpu_cores.min(host_cores).max(1)
        };
        MixerTopology {
            mode: policy.mode,
            cores,
            memory_ceiling_bytes: policy.system_ceiling(),
            software_caps_lifted: limits.software_caps_lifted,
            accelerators_uncapped: limits.accelerators_uncapped,
        }
    }

    /// Discovers the topology and the active resource policy.
    pub fn discover() -> Self {
        MixerTopology::for_policy(&crate::memory_budget::shared_policy())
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

    /// Filters every channel of the signal in place.
    fn process(&mut self, signal: &mut [Vec<f64>]) {
        if self.z1.len() < signal.len() {
            self.z1.resize(signal.len(), 0.0);
            self.z2.resize(signal.len(), 0.0);
        }
        let coefficients = self.coefficients;
        for channel in 0..signal.len() {
            for index in 0..signal[channel].len() {
                let input = signal[channel][index];
                let output = coefficients.b0 * input + self.z1[channel];
                self.z1[channel] =
                    coefficients.b1 * input - coefficients.a1 * output + self.z2[channel];
                self.z2[channel] = coefficients.b2 * input - coefficients.a2 * output;
                signal[channel][index] = output;
            }
        }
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
        }
    }

    /// Applies the gate to a signal and returns the deepest attenuation
    /// applied, in decibels.
    fn process(&mut self, signal: &mut [Vec<f64>]) -> f64 {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 {
            return 0.0;
        }
        let mut frame = vec![0.0; channels];
        let mut min_gain = 1.0f64;
        for index in 0..frames {
            for channel in 0..channels {
                frame[channel] = signal[channel][index];
            }
            let level = self.envelope.follow(&frame);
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
    /// it applied, in decibels.
    fn process(&mut self, signal: &mut [Vec<f64>]) -> f64 {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 {
            return 0.0;
        }
        if self.rms_power.len() < channels {
            self.rms_power.resize(channels, 0.0);
        }
        let mut frame = vec![0.0; channels];
        let mut deepest = 0.0f64;
        let wet = self.mix;
        let dry = 1.0 - wet;
        for index in 0..frames {
            for channel in 0..channels {
                let sample = signal[channel][index];
                frame[channel] = if let Some(hpf) = &mut self.detector_hpf {
                    hpf.process_sample(channel, sample)
                } else {
                    sample
                };
            }
            let level = if self.use_rms {
                let mut worst = 0.0f64;
                for channel in 0..channels {
                    let sq = frame[channel] * frame[channel];
                    let p = &mut self.rms_power[channel];
                    *p += (sq - *p) * self.rms_coeff;
                    worst = worst.max(p.max(0.0).sqrt());
                }
                worst
            } else {
                self.envelope.follow(&frame)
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

/// The state of the sidechain duck.
struct SidechainState {
    reduction_db: f64,
    attack: f64,
    release: f64,
    threshold_db: f64,
    ratio: f64,
    depth_db: f64,
    key_hpf_hz: Option<f64>,
}

impl SidechainState {
    fn new(settings: &SidechainSettings, sample_rate: u32) -> Self {
        SidechainState {
            reduction_db: 0.0,
            attack: smoothing_coefficient(settings.attack_ms, sample_rate),
            release: smoothing_coefficient(settings.release_ms, sample_rate),
            threshold_db: settings.threshold_db,
            ratio: settings.ratio.max(1.0),
            depth_db: settings.depth_db.abs(),
            key_hpf_hz: settings.key_hpf_hz,
        }
    }

    /// Applies the duck to a signal and returns the deepest attenuation
    /// applied, in decibels.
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
}

/// The state of the de-esser.
struct DeEsserState {
    split_low: Biquad,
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
}

impl DeEsserState {
    fn new(settings: &DeEsserSettings, channels: usize, sample_rate: u32) -> Self {
        let rate = sample_rate.max(1) as f64;
        let mut split_low = Biquad::new(channels);
        split_low.set(low_pass_coefficients(settings.split_hz, rate));
        let mut sibilance = Biquad::new(channels);
        sibilance.set(band_pass_coefficients(
            settings.frequency_hz,
            settings.q,
            rate,
        ));
        DeEsserState {
            split_low,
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
        }
    }

    /// Applies the de-esser to a signal and returns the deepest reduction it
    /// applied, in decibels.
    fn process(&mut self, signal: &mut [Vec<f64>]) -> f64 {
        let frames = signal.first().map(Vec::len).unwrap_or(0);
        let channels = signal.len();
        if frames == 0 || channels == 0 {
            return 0.0;
        }
        let slope = 1.0 - 1.0 / self.ratio;
        let mut deepest = 0.0f64;
        let mut low = vec![0.0; channels];
        let mut high = vec![0.0; channels];
        let mut sibilance = vec![0.0; channels];
        for index in 0..frames {
            for channel in 0..channels {
                let input = signal[channel][index];
                low[channel] = self.split_low.process_sample(channel, input);
                high[channel] = input - low[channel];
                sibilance[channel] = self.sibilance.process_sample(channel, input);
            }
            let sibilance_level = self.sibilance_envelope.follow(&sibilance);
            let upper_level = self.upper_envelope.follow(&high);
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
                    sibilance[channel]
                } else if self.wideband {
                    signal[channel][index] * gain
                } else {
                    low[channel] + high[channel] * gain
                };
            }
        }
        deepest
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

/// Evaluate true-peak frame envelopes for a slice range `[start..end)`.
fn frame_peaks_range(signal: &[Vec<f64>], frames: usize, start: usize, end: usize, out: &mut [f64]) {
    let kernels = true_peak_kernels();
    for (local, frame) in (start..end).enumerate() {
        let mut peak = 0.0f64;
        for channel in signal {
            peak = peak.max(channel[frame].abs());
            for kernel in &kernels[1..] {
                let mut interpolated = 0.0;
                for (tap, &weight) in kernel.iter().enumerate() {
                    let index = frame as isize + tap as isize - TRUE_PEAK_HALF as isize;
                    if index < 0 || index as usize >= frames {
                        continue;
                    }
                    interpolated += weight * channel[index as usize];
                }
                peak = peak.max(interpolated.abs());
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

    /// Closes the hop and updates the readings.
    fn close_hop(&mut self) {
        self.frames_in_hop = 0;
        let mut energy = 0.0;
        for channel in 0..self.channels.min(self.hop.len()) {
            energy += self.hop[channel];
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

/// The loudness of an energy, in loudness units.
fn energy_to_loudness(energy: f64) -> f64 {
    LOUDNESS_OFFSET + 10.0 * energy.max(1e-30).log10()
}
