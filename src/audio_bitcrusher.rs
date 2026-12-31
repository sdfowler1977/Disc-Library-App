// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Interleaved bitcrusher with continuous fractional quantization, low-bit
//! floor handling, bit-grid logic operations, ITU-T G.711 mu-law amplitude
//! scaling, deterministic jittered decimation with causal interpolation
//! smoothing, post-crush Butterworth high-pass/low-pass filtering, and
//! input/output gain staging. Neither frame count nor playback rate changes.

use crate::media_pipeline::compute::ConversionSchedule;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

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

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Rectangular => "rectangular",
            Self::Triangular => "triangular",
            Self::Highpass => "highpass",
        }
    }

    fn noise(self, channel_key: u64, event: u64) -> f64 {
        // Index random draws by capture number, not callback or worker.
        // High-pass triangular dither (Lipshitz, Wannamaker & Vanderkooy, AES 1992)
        // takes the first difference of consecutive uniform draws.
        match self {
            Self::Off => 0.0,
            Self::Rectangular => draw_unit(channel_key, event) - 0.5,
            Self::Triangular => {
                draw_unit(channel_key, event) - draw_unit(channel_key, event ^ (1 << 63))
            }
            Self::Highpass => {
                draw_unit(channel_key, event) - draw_unit(channel_key, event.wrapping_sub(1))
            }
        }
    }
}

/// Handling of signal components below the 1-LSB quantization floor.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LowBitMode {
    /// Discard signal components below the quantization step.
    #[default]
    Truncate,
    /// Retain signal components below the quantization step unquantized.
    Preserve,
    /// Replace signal components below the quantization step with seeded noise.
    Noise,
}

impl LowBitMode {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "truncate" => Ok(Self::Truncate),
            "preserve" => Ok(Self::Preserve),
            "noise" => Ok(Self::Noise),
            _ => Err(format!("Unknown bitcrusher low_bit_mode {name:?}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Truncate => "truncate",
            Self::Preserve => "preserve",
            Self::Noise => "noise",
        }
    }
}

/// Bit-grid logic operations applied to quantized integer sample codes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum BitOp {
    #[default]
    None,
    /// Invert bits selected by `bit_mask` (bitwise XOR).
    Invert,
    /// Clear bits selected by `bit_mask` to zero (bitwise AND NOT).
    Zero,
    /// Copy the bit at `bit_copy_source` into every bit selected by `bit_mask`.
    Copy,
}

impl BitOp {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "none" => Ok(Self::None),
            "invert" => Ok(Self::Invert),
            "zero" => Ok(Self::Zero),
            "copy" => Ok(Self::Copy),
            _ => Err(format!("Unknown bitcrusher bit_op {name:?}")),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Invert => "invert",
            Self::Zero => "zero",
            Self::Copy => "copy",
        }
    }
}

// IEEE 754 binary64 has 53 significand bits (f64::MANTISSA_DIGITS == 53).
// Extracting the top 53 bits of a 64-bit SplitMix64 word yields a uniform
// value in [0, 1) with full mantissa resolution.
fn draw_unit(channel_key: u64, index: u64) -> f64 {
    let shift = u64::BITS - f64::MANTISSA_DIGITS;
    let bits = scramble(channel_key.wrapping_add(index));
    (bits >> shift) as f64 / (1u64 << f64::MANTISSA_DIGITS) as f64
}

// SplitMix64 finalizer constants (Steele, Lea & Flood, OOPSLA 2014).
fn scramble(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

/// ITU-T G.711 mu-law companding constant (`mu = 255`), scaled by `Settings::scale`
/// to increase quantization precision at lower amplitudes.
const MU_LAW_STANDARD: f64 = 255.0;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Continuous quantization resolution in bits. Must be finite and at least
    /// 1.0 (the mathematical minimum of binary quantization: 2 levels = 1 bit).
    /// There is no artificial upper cap.
    pub bit_depth: f64,
    /// Decimation hold period in source frames (at least 1.0; decimation
    /// cannot exceed the source sample clock). Used when `downsample_hz == 0`.
    pub rate_divisor: f64,
    /// Optional target decimation rate in Hz (`0.0` uses `rate_divisor`).
    /// Positive values derive `effective_divisor = (sample_rate / downsample_hz).max(1.0)`.
    pub downsample_hz: f64,
    /// Dither distribution added prior to rounding.
    pub dither: Dither,
    /// Handling of signals below the 1-LSB quantization floor.
    pub low_bit_mode: LowBitMode,
    /// Bit-grid logic operation applied to quantized sample codes.
    pub bit_op: BitOp,
    /// Bitmask selecting which bit positions `bit_op` modifies (bit 0 = LSB).
    pub bit_mask: u64,
    /// Source bit index copied into `bit_mask` when `bit_op == BitOp::Copy`.
    pub bit_copy_source: u32,
    /// Pre-crush input gain in decibels (`gain = 10^(dB / 20)`). Any finite
    /// value whose linear gain stays finite is accepted.
    pub in_gain_db: f64,
    /// Post-crush wet output gain in decibels (`gain = 10^(dB / 20)`). Any
    /// finite value whose linear gain stays finite is accepted.
    pub out_gain_db: f64,
    /// Interpolation smoothing blend in `[0.0, 1.0]` (`0.0` = stepped
    /// zero-order sample-and-hold, `1.0` = full causal linear interpolation).
    pub smooth: f64,
    /// Low-amplitude quantization precision scale in `[0.0, 1.0]` using
    /// ITU-T G.711 mu-law companding (`mu = 255 * scale`).
    pub scale: f64,
    /// Sample-hold clock randomization depth in `[0.0, 1.0]`.
    pub jitter: f64,
    /// Post-crush 2nd-order Butterworth high-pass filter cutoff in Hz (`0.0` off).
    /// Positive values must stay strictly below Nyquist (`sample_rate / 2`).
    pub hp_cutoff_hz: f64,
    /// Post-crush 2nd-order Butterworth low-pass filter cutoff in Hz (`0.0` off).
    /// Positive values must stay strictly below Nyquist (`sample_rate / 2`).
    pub lp_cutoff_hz: f64,
    /// Unsigned 64-bit seed for deterministic dither, low-bit noise, and jitter.
    pub seed: u64,
    /// Dry/wet linear blend fraction in `[0.0, 1.0]` (`0.0` = dry, `1.0` = wet).
    pub mix: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            bit_depth: 8.0,
            rate_divisor: 4.0,
            downsample_hz: 0.0,
            dither: Dither::Off,
            low_bit_mode: LowBitMode::Truncate,
            bit_op: BitOp::None,
            bit_mask: 0,
            bit_copy_source: 0,
            in_gain_db: 0.0,
            out_gain_db: 0.0,
            smooth: 0.0,
            scale: 0.0,
            jitter: 0.0,
            hp_cutoff_hz: 0.0,
            lp_cutoff_hz: 0.0,
            seed: 0,
            mix: 1.0,
        }
    }
}

impl Settings {
    pub fn validate(self) -> Result<(), String> {
        // Binary quantization requires at least 2 levels (log2(2) = 1 bit).
        if !self.bit_depth.is_finite() || self.bit_depth < 1.0 {
            return Err("bit_depth must be finite and at least 1 bit".into());
        }
        // Decimation holds at least 1 input frame per capture.
        if !self.rate_divisor.is_finite() || self.rate_divisor < 1.0 {
            return Err("rate_divisor must be finite and at least 1".into());
        }
        if !self.downsample_hz.is_finite() || self.downsample_hz < 0.0 {
            return Err("downsample_hz must be finite and at least 0 (0 uses rate_divisor)".into());
        }
        // Normalized unit-interval controls [0, 1].
        if !self.mix.is_finite() || !(0.0..=1.0).contains(&self.mix) {
            return Err("mix must be between 0 (dry) and 1 (wet)".into());
        }
        if !self.smooth.is_finite() || !(0.0..=1.0).contains(&self.smooth) {
            return Err(
                "smooth must be between 0 (stepped hold) and 1 (linear interpolation)".into(),
            );
        }
        if !self.scale.is_finite() || !(0.0..=1.0).contains(&self.scale) {
            return Err(
                "scale must be between 0 (linear) and 1 (full mu-law low-level precision)".into(),
            );
        }
        if !self.jitter.is_finite() || !(0.0..=1.0).contains(&self.jitter) {
            return Err(
                "jitter must be between 0 (steady clock) and 1 (maximum monotonic jitter)".into(),
            );
        }
        // Decibel-to-linear amplitude ratio: gain = 10^(dB / 20).
        if !self.in_gain_db.is_finite() || !db_to_gain(self.in_gain_db).is_finite() {
            return Err("in_gain_db must be finite with a finite linear amplitude ratio".into());
        }
        if !self.out_gain_db.is_finite() || !db_to_gain(self.out_gain_db).is_finite() {
            return Err("out_gain_db must be finite with a finite linear amplitude ratio".into());
        }
        if !self.hp_cutoff_hz.is_finite() || self.hp_cutoff_hz < 0.0 {
            return Err("hp_cutoff_hz must be finite and at least 0 (0 disables filter)".into());
        }
        if !self.lp_cutoff_hz.is_finite() || self.lp_cutoff_hz < 0.0 {
            return Err("lp_cutoff_hz must be finite and at least 0 (0 disables filter)".into());
        }
        Ok(())
    }

    pub fn validate_for_sample_rate(self, sample_rate: u32) -> Result<(), String> {
        self.validate()?;
        if sample_rate == 0 {
            return Err("Bitcrusher requires a positive sample rate".into());
        }
        // Nyquist-Shannon sampling theorem: discrete-time filter cutoff must lie
        // strictly below half the sampling rate.
        let nyquist = f64::from(sample_rate) * 0.5;
        if self.hp_cutoff_hz > 0.0 && self.hp_cutoff_hz >= nyquist {
            return Err(format!(
                "hp_cutoff_hz ({}) must be below Nyquist ({nyquist} Hz)",
                self.hp_cutoff_hz
            ));
        }
        if self.lp_cutoff_hz > 0.0 && self.lp_cutoff_hz >= nyquist {
            return Err(format!(
                "lp_cutoff_hz ({}) must be below Nyquist ({nyquist} Hz)",
                self.lp_cutoff_hz
            ));
        }
        Ok(())
    }

    pub fn effective_divisor(self, sample_rate: u32) -> f64 {
        if self.downsample_hz > 0.0 && sample_rate > 0 {
            // Downsampling cannot exceed the source sample rate (minimum divisor = 1).
            (f64::from(sample_rate) / self.downsample_hz).max(1.0)
        } else {
            self.rate_divisor
        }
    }
}

fn db_to_gain(db: f64) -> f64 {
    if db == 0.0 {
        1.0
    } else {
        10.0_f64.powf(db / 20.0)
    }
}

// 2nd-order Butterworth biquad coefficients (Audio EQ Cookbook, Bristow-Johnson;
// Butterworth Q = 1 / sqrt(2) gives maximally flat passband response).
#[derive(Clone, Copy, Debug)]
struct BiquadCoeffs {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
}

impl BiquadCoeffs {
    fn highpass(cutoff_hz: f64, sample_rate: u32) -> Self {
        let omega = 2.0 * PI * cutoff_hz / f64::from(sample_rate);
        let cos_w = omega.cos();
        let sin_w = omega.sin();
        let alpha = sin_w / (2.0 * FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 + cos_w) * 0.5) / a0,
            b1: -(1.0 + cos_w) / a0,
            b2: ((1.0 + cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }

    fn lowpass(cutoff_hz: f64, sample_rate: u32) -> Self {
        let omega = 2.0 * PI * cutoff_hz / f64::from(sample_rate);
        let cos_w = omega.cos();
        let sin_w = omega.sin();
        let alpha = sin_w / (2.0 * FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        Self {
            b0: ((1.0 - cos_w) * 0.5) / a0,
            b1: (1.0 - cos_w) / a0,
            b2: ((1.0 - cos_w) * 0.5) / a0,
            a1: (-2.0 * cos_w) / a0,
            a2: (1.0 - alpha) / a0,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
struct BiquadState {
    z1: f64,
    z2: f64,
}

impl BiquadState {
    #[inline]
    fn step(&mut self, c: BiquadCoeffs, x: f64) -> f64 {
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }
}

// IEEE 754 binary64 has 53 significand bits, so 2^52 ticks per frame represents
// fractional divisors >= 1 without loss while keeping u64 frame * TICKS within u128.
const TICKS: u128 = 1 << (f64::MANTISSA_DIGITS - 1);

// Maximum divisor whose single-period tick count still fits inside a u64-indexed
// stream without overflowing u128 multiplication (2^64 frames = u64::MAX + 1).
const MAX_FINITE_STREAM_DIVISOR: f64 = 18_446_744_073_709_551_616.0; // 2^64

pub struct Bitcrusher {
    settings: Settings,
    sample_rate: u32,
    effective_divisor: f64,
    period: Option<u128>,
    quant_scale: f64,
    in_gain: f64,
    out_gain: f64,
    mu: f64,
    inv_ln1p_mu: f64,
    hp_coeffs: Option<BiquadCoeffs>,
    lp_coeffs: Option<BiquadCoeffs>,
    keys: Vec<u64>,
    low_bit_keys: Vec<u64>,
    jitter_key: u64,
    held: Vec<f64>,
    prev_held: Vec<f64>,
    hp_state: Vec<BiquadState>,
    lp_state: Vec<BiquadState>,
    position: u64,
}

impl Bitcrusher {
    pub fn new(settings: Settings, channels: usize, sample_rate: u32) -> Result<Self, String> {
        settings.validate_for_sample_rate(sample_rate)?;
        if channels == 0 {
            return Err("Bitcrusher needs at least one channel".into());
        }
        let mut keys = Vec::new();
        keys.try_reserve_exact(channels)
            .map_err(|e| e.to_string())?;
        keys.extend((0..channels).map(|ch| scramble(settings.seed.wrapping_add(ch as u64))));

        let mut low_bit_keys = Vec::new();
        low_bit_keys
            .try_reserve_exact(channels)
            .map_err(|e| e.to_string())?;
        low_bit_keys.extend((0..channels).map(|ch| {
            scramble(
                settings
                    .seed
                    .wrapping_add(0x517c_c1b7_2722_0a95)
                    .wrapping_add(ch as u64),
            )
        }));
        let jitter_key = scramble(settings.seed ^ 0xa076_1d64_78bd_642f);

        let mut held = Vec::new();
        held.try_reserve_exact(channels)
            .map_err(|e| e.to_string())?;
        held.resize(channels, 0.0);

        let mut prev_held = Vec::new();
        prev_held
            .try_reserve_exact(channels)
            .map_err(|e| e.to_string())?;
        prev_held.resize(channels, 0.0);

        let mut hp_state = Vec::new();
        hp_state
            .try_reserve_exact(channels)
            .map_err(|e| e.to_string())?;
        hp_state.resize(channels, BiquadState::default());

        let mut lp_state = Vec::new();
        lp_state
            .try_reserve_exact(channels)
            .map_err(|e| e.to_string())?;
        lp_state.resize(channels, BiquadState::default());

        let effective_divisor = settings.effective_divisor(sample_rate);
        let period = if effective_divisor < MAX_FINITE_STREAM_DIVISOR {
            Some(((effective_divisor * TICKS as f64).round() as u128).max(TICKS))
        } else {
            // Divisor exceeds the entire u64 frame clock; every frame holds capture 0.
            None
        };

        let mu = MU_LAW_STANDARD * settings.scale;
        let inv_ln1p_mu = if mu > 0.0 { 1.0 / mu.ln_1p() } else { 0.0 };

        let hp_coeffs = (settings.hp_cutoff_hz > 0.0)
            .then(|| BiquadCoeffs::highpass(settings.hp_cutoff_hz, sample_rate));
        let lp_coeffs = (settings.lp_cutoff_hz > 0.0)
            .then(|| BiquadCoeffs::lowpass(settings.lp_cutoff_hz, sample_rate));

        Ok(Self {
            settings,
            sample_rate,
            effective_divisor,
            period,
            // Compute 2^(bit_depth - 1) in IEEE 754 binary64 for continuous
            // fractional and arbitrary high bit depths; overflows gracefully to
            // infinity above f64::MAX_EXP (1024), where quantization step is
            // finer than binary64 subnormal precision.
            quant_scale: 2.0_f64.powf(settings.bit_depth - 1.0),
            in_gain: db_to_gain(settings.in_gain_db),
            out_gain: db_to_gain(settings.out_gain_db),
            mu,
            inv_ln1p_mu,
            hp_coeffs,
            lp_coeffs,
            keys,
            low_bit_keys,
            jitter_key,
            held,
            prev_held,
            hp_state,
            lp_state,
            position: 0,
        })
    }

    pub fn frames(&self) -> u64 {
        self.position
    }

    pub fn effective_divisor(&self) -> f64 {
        self.effective_divisor
    }

    pub fn effective_rate_hz(&self) -> f64 {
        f64::from(self.sample_rate) / self.effective_divisor
    }

    /// Capture frame index for decimation event `event`.
    /// When `jitter > 0`, shifts events > 0 within +/-((period / 2) - 1) ticks,
    /// the mathematical supremum that preserves strict monotonic event ordering.
    fn capture_frame(&self, event: u64) -> u128 {
        if event == 0 {
            return 0;
        }
        let Some(period) = self.period else {
            return u128::from(u64::MAX) + 1;
        };
        let nom = u128::from(event).saturating_mul(period);
        let tick = if self.settings.jitter == 0.0 {
            nom
        } else {
            let max_shift = ((period / 2).saturating_sub(1) as f64 * self.settings.jitter).floor();
            let u = draw_unit(self.jitter_key, event) * 2.0 - 1.0;
            let delta = (u * max_shift).round() as i128;
            if delta >= 0 {
                nom.saturating_add(delta as u128)
            } else {
                nom.saturating_sub(delta.unsigned_abs())
            }
        };
        tick.div_ceil(TICKS)
    }

    /// Find the unique event whose capture interval contains `frame`:
    /// `capture_frame(ev) <= frame < capture_frame(ev + 1)`.
    fn event_at(&self, frame: u64) -> u64 {
        let Some(period) = self.period else {
            return 0;
        };
        let f = u128::from(frame);
        let mut ev = ((f * TICKS) / period) as u64;
        while ev > 0 && self.capture_frame(ev) > f {
            ev -= 1;
        }
        while ev < u64::MAX && self.capture_frame(ev + 1) <= f {
            ev += 1;
        }
        ev
    }

    fn quantize(&self, dry: f64, channel: usize, event: u64) -> f64 {
        let driven = if self.in_gain == 1.0 {
            dry
        } else {
            dry * self.in_gain
        };

        // Forward ITU-T G.711 mu-law compression when scale > 0.
        let comp = if self.mu > 0.0 {
            driven.signum() * (self.mu * driven.abs()).ln_1p() * self.inv_ln1p_mu
        } else {
            driven
        };

        // Quantize with signed two's-complement N-bit PCM range [-2^(B-1), 2^(B-1) - 1]
        // (RIFF WAVE / ISO PCM signed integer convention).
        let step = if self.quant_scale.is_finite() {
            1.0 / self.quant_scale
        } else {
            0.0
        };
        let sub_floor = step > 0.0 && comp.abs() < step;
        let mut q = match self.settings.low_bit_mode {
            LowBitMode::Preserve if sub_floor => comp,
            LowBitMode::Noise if sub_floor => {
                (2.0 * draw_unit(self.low_bit_keys[channel], event) - 1.0) * step
            }
            _ => {
                if self.settings.bit_depth == 1.0 {
                    // Two symmetric reconstruction levels avoid a DC-biased signal.
                    let x = comp * self.quant_scale
                        + self.settings.dither.noise(self.keys[channel], event);
                    if x < 0.0 {
                        -0.5
                    } else {
                        0.5
                    }
                } else if self.quant_scale.is_finite() {
                    let x = comp * self.quant_scale
                        + self.settings.dither.noise(self.keys[channel], event);
                    x.round().clamp(-self.quant_scale, self.quant_scale - 1.0) / self.quant_scale
                } else {
                    // Quantization step is smaller than binary64 subnormal precision;
                    // clamp to normalized 0 dBFS digital full-scale PCM range [-1, 1].
                    comp.clamp(-1.0, 1.0)
                }
            }
        };

        // Apply bit-grid logic operations over up to u64::BITS (64) bits, matching
        // the width of `bit_mask: u64`.
        if self.settings.bit_op != BitOp::None && self.settings.bit_mask != 0 {
            let bits = (self.settings.bit_depth.round() as u32).clamp(1, u64::BITS);
            let full_mask = u64::MAX >> (u64::BITS - bits);
            let active_mask = self.settings.bit_mask & full_mask;
            if active_mask != 0 {
                let mut code = if bits == 1 {
                    u64::from(q >= 0.0)
                } else {
                    let half = 1i128 << (bits - 1);
                    let max_code = i128::from(full_mask);
                    ((q * half as f64).round() as i128 + half).clamp(0, max_code) as u64
                };
                match self.settings.bit_op {
                    BitOp::None => {}
                    BitOp::Invert => code ^= active_mask,
                    BitOp::Zero => code &= !active_mask,
                    BitOp::Copy => {
                        let src_bit = if self.settings.bit_copy_source < bits {
                            (code >> self.settings.bit_copy_source) & 1
                        } else {
                            0
                        };
                        if src_bit != 0 {
                            code |= active_mask;
                        } else {
                            code &= !active_mask;
                        }
                    }
                }
                q = if bits == 1 {
                    if code == 0 {
                        -0.5
                    } else {
                        0.5
                    }
                } else {
                    let half = (1u64 << (bits - 1)) as f64;
                    (code as f64 - half) / half
                };
            }
        }

        // Inverse ITU-T G.711 mu-law expansion when scale > 0.
        if self.mu > 0.0 {
            q.signum() * ((1.0 + self.mu).powf(q.abs()) - 1.0) / self.mu
        } else {
            q
        }
    }

    fn stripe(
        &self,
        input: &[f64],
        first: usize,
        end: usize,
        apply_output_mix: bool,
        cancelled: &impl Fn() -> bool,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>), String> {
        let channels = self.held.len();
        let mut samples = Vec::new();
        samples
            .try_reserve_exact((end - first) * channels)
            .map_err(|e| e.to_string())?;

        let pos = u128::from(self.position);
        let start_frame = self.position + first as u64;
        let mut event = self.event_at(start_frame);
        let mut cap = self.capture_frame(event);

        // Initialize (prev, curr) holds identically whether the stripe starts at
        // the buffer boundary or mid-buffer in parallel across workers.
        let (mut prev, mut wet) = if cap >= pos {
            let at = (cap - pos) as usize * channels;
            let mut curr = Vec::with_capacity(channels);
            for ch in 0..channels {
                curr.push(self.quantize(input[at + ch], ch, event));
            }
            let prev_vals = if event == 0 {
                curr.clone()
            } else {
                // Find the preceding distinct capture event.
                let mut prev_ev = event - 1;
                let mut prev_cap = self.capture_frame(prev_ev);
                while prev_ev > 0 && prev_cap == cap {
                    prev_ev -= 1;
                    prev_cap = self.capture_frame(prev_ev);
                }
                if prev_cap == cap {
                    curr.clone()
                } else if prev_cap >= pos {
                    let pat = (prev_cap - pos) as usize * channels;
                    (0..channels)
                        .map(|ch| self.quantize(input[pat + ch], ch, prev_ev))
                        .collect()
                } else {
                    self.held.clone()
                }
            };
            (prev_vals, curr)
        } else {
            (self.prev_held.clone(), self.held.clone())
        };

        let smooth = self.settings.smooth;
        let mix = self.settings.mix;
        let out_gain = self.out_gain;

        let mut frame = first;
        while frame < end {
            if cancelled() {
                return Err("Bitcrusher cancelled".into());
            }
            // Advance to next capture boundary strictly past `cap`.
            let mut next_ev = event.saturating_add(1);
            let mut next_cap = self.capture_frame(next_ev);
            while next_ev < u64::MAX && next_cap <= cap {
                next_ev += 1;
                next_cap = self.capture_frame(next_ev);
            }

            let until = next_cap.saturating_sub(pos).min(end as u128) as usize;
            let span = next_cap.saturating_sub(cap).max(1) as f64;

            for (offset, dry) in input[frame * channels..until * channels]
                .chunks_exact(channels)
                .enumerate()
            {
                let cur_frame = pos + (frame + offset) as u128;
                let alpha = if smooth == 0.0 {
                    0.0
                } else {
                    cur_frame.saturating_sub(cap) as f64 / span
                };
                for (ch, &x) in dry.iter().enumerate() {
                    if !x.is_finite() {
                        return Err("Bitcrusher input contains a non-finite sample".into());
                    }
                    let y = if smooth == 0.0 {
                        wet[ch]
                    } else {
                        let interp = prev[ch] + (wet[ch] - prev[ch]) * alpha;
                        wet[ch] * (1.0 - smooth) + interp * smooth
                    };
                    if apply_output_mix {
                        let scaled = if out_gain == 1.0 { y } else { y * out_gain };
                        samples.push(if mix == 0.0 {
                            x
                        } else {
                            x * (1.0 - mix) + scaled * mix
                        });
                    } else {
                        samples.push(y);
                    }
                }
            }

            frame = until;
            if frame < end {
                event = next_ev;
                cap = next_cap;
                let at = (cap - pos) as usize * channels;
                prev.copy_from_slice(&wet);
                for (ch, value) in wet.iter_mut().enumerate() {
                    *value = self.quantize(input[at + ch], ch, event);
                }
            }
        }
        Ok((samples, wet, prev))
    }

    /// Render a whole number of frames, keeping per-channel holds, filter
    /// states, and the fractional clock across calls. A rejected buffer
    /// advances no state.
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
        let has_filters = self.hp_coeffs.is_some() || self.lp_coeffs.is_some();
        let lanes = schedule.workers.min(frames);
        if lanes > 1 {
            schedule.require_workers()?;
        }
        let boundary = |i: usize| i * (frames / lanes) + i.min(frames % lanes);
        let parts = schedule.ordered(lanes, |i| {
            self.stripe(input, boundary(i), boundary(i + 1), !has_filters, cancelled)
        });
        let mut output = Vec::new();
        output
            .try_reserve_exact(input.len())
            .map_err(|e| e.to_string())?;
        let mut last = None;
        for part in parts {
            let (samples, held, prev_held) = part?;
            output.extend(samples);
            last = Some((held, prev_held));
        }
        if cancelled() {
            return Err("Bitcrusher cancelled".into());
        }

        // Apply per-channel Butterworth HP/LP filters concurrently across
        // channels when filters are active, preserving rollback on cancellation.
        let mut next_hp = self.hp_state.clone();
        let mut next_lp = self.lp_state.clone();
        if has_filters {
            let hp = self.hp_coeffs;
            let lp = self.lp_coeffs;
            let out_gain = self.out_gain;
            let mix = self.settings.mix;
            let wet_buf = &output;
            let ch_lanes = schedule.workers.min(channels);
            if ch_lanes > 1 {
                schedule.require_workers()?;
            }
            let ch_results = schedule.ordered(
                channels,
                |ch| -> Result<(Vec<f64>, BiquadState, BiquadState), String> {
                    let mut hps = self.hp_state[ch];
                    let mut lps = self.lp_state[ch];
                    let mut col = Vec::new();
                    col.try_reserve_exact(frames).map_err(|e| e.to_string())?;
                    for f in 0..frames {
                        if cancelled() {
                            return Err("Bitcrusher cancelled".into());
                        }
                        let idx = f * channels + ch;
                        let mut y = wet_buf[idx];
                        if let Some(c) = hp {
                            y = hps.step(c, y);
                        }
                        if let Some(c) = lp {
                            y = lps.step(c, y);
                        }
                        let scaled = if out_gain == 1.0 { y } else { y * out_gain };
                        let dry = input[idx];
                        col.push(if mix == 0.0 {
                            dry
                        } else {
                            dry * (1.0 - mix) + scaled * mix
                        });
                    }
                    Ok((col, hps, lps))
                },
            );
            for (ch, res) in ch_results.into_iter().enumerate() {
                let (col, hps, lps) = res?;
                next_hp[ch] = hps;
                next_lp[ch] = lps;
                for (f, val) in col.into_iter().enumerate() {
                    output[f * channels + ch] = val;
                }
            }
            if cancelled() {
                return Err("Bitcrusher cancelled".into());
            }
        }

        let (held, prev_held) = last.unwrap();
        self.held = held;
        self.prev_held = prev_held;
        self.hp_state = next_hp;
        self.lp_state = next_lp;
        self.position = next;
        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings() -> Settings {
        Settings {
            bit_depth: 3.0,
            rate_divisor: 2.5,
            dither: Dither::Off,
            seed: 87,
            mix: 1.0,
            ..Settings::default()
        }
    }

    fn render_at(
        config: Settings,
        channels: usize,
        sample_rate: u32,
        workers: usize,
        block: usize,
        data: &[f64],
    ) -> Vec<f64> {
        let mut chain = Bitcrusher::new(config, channels, sample_rate).unwrap();
        let schedule = ConversionSchedule::new(workers, 1024);
        let output = data
            .chunks(block * channels)
            .flat_map(|x| chain.process(x, &schedule, &|| false).unwrap())
            .collect();
        assert_eq!(chain.frames(), (data.len() / channels) as u64);
        output
    }

    fn render(
        config: Settings,
        channels: usize,
        workers: usize,
        block: usize,
        data: &[f64],
    ) -> Vec<f64> {
        let mut chain = Bitcrusher::new(config, channels, 48000).unwrap();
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
        let mut effect = Bitcrusher::new(settings(), 1, 48000).unwrap();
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
        config.bit_depth = 1.0;
        config.mix = 1.0;
        config.rate_divisor = 1.0;
        assert_eq!(render(config, 1, 2, 2, &[-0.2, 0.2]), [-0.5, 0.5]);
    }

    #[test]
    fn fractional_and_unbounded_high_bit_depths_validate_and_render_accurately() {
        for depth in [1.0, 1.5, 4.25, 33.0, 64.0, 255.0, 256.0, 512.0, 2048.0] {
            Settings {
                bit_depth: depth,
                ..settings()
            }
            .validate()
            .unwrap_or_else(|e| panic!("bit_depth {depth} rejected: {e}"));
        }
        for bad in [0.0, 0.5, -2.0, f64::NAN, f64::INFINITY] {
            assert!(
                Settings {
                    bit_depth: bad,
                    ..settings()
                }
                .validate()
                .is_err(),
                "bit_depth {bad} must fail"
            );
        }

        // High depths stay effectively lossless at divisor 1, with no arbitrary 255 cap.
        let dry = [0.3, -0.7, 0.99, -0.01, 0.5, -1.0, 1.0];
        for depth in [64.0, 256.0, 2048.0] {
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

        // Fractional bit depth (e.g. 1.5 bits) differs from 1 and 2 bits.
        let tone: Vec<f64> = (0..128).map(|i| (i as f64 * 0.1).sin() * 0.8).collect();
        let b1 = render(
            Settings {
                bit_depth: 1.0,
                rate_divisor: 1.0,
                ..settings()
            },
            1,
            1,
            64,
            &tone,
        );
        let b15 = render(
            Settings {
                bit_depth: 1.5,
                rate_divisor: 1.0,
                ..settings()
            },
            1,
            1,
            64,
            &tone,
        );
        let b2 = render(
            Settings {
                bit_depth: 2.0,
                rate_divisor: 1.0,
                ..settings()
            },
            1,
            1,
            64,
            &tone,
        );
        assert_ne!(b15, b1);
        assert_ne!(b15, b2);
    }

    #[test]
    fn low_bit_modes_preserve_or_replace_sub_resolution_signals() {
        // At bit_depth = 3, scale = 4, step = 0.25. Quiet signal 0.05 is below 1 LSB.
        let quiet = [0.05, -0.08, 0.03, -0.02, 0.6, -0.6];
        let base = Settings {
            bit_depth: 3.0,
            rate_divisor: 1.0,
            ..settings()
        };
        let trunc = render(
            Settings {
                low_bit_mode: LowBitMode::Truncate,
                ..base
            },
            1,
            2,
            3,
            &quiet,
        );
        let pres = render(
            Settings {
                low_bit_mode: LowBitMode::Preserve,
                ..base
            },
            1,
            2,
            3,
            &quiet,
        );
        let noise = render(
            Settings {
                low_bit_mode: LowBitMode::Noise,
                ..base
            },
            1,
            2,
            3,
            &quiet,
        );

        // Truncate crushes quiet samples to 0.
        assert_eq!(&trunc[..4], &[0.0, 0.0, 0.0, 0.0]);
        // Preserve keeps quiet samples verbatim while quantizing loud ones.
        assert_eq!(&pres[..4], &quiet[..4]);
        assert_eq!(&pres[4..], &trunc[4..]);
        // Noise replaces quiet samples with non-zero seeded noise within [-step, step].
        assert!(noise[..4].iter().all(|&v| v.abs() <= 0.25));
        assert!(noise[..4].iter().any(|&v| v.abs() > 0.001));
        assert_eq!(&noise[4..], &trunc[4..]);
    }

    #[test]
    fn bit_operations_invert_zero_and_copy_bits_deterministically() {
        let dry = [0.5, -0.5, 0.25, -0.25, 0.75, -0.75];
        let base = Settings {
            bit_depth: 8.0,
            rate_divisor: 1.0,
            ..settings()
        };
        let plain = render(base, 1, 2, 3, &dry);
        // Inverting MSB (bit 7 = 0x80) flips offset-binary sign.
        let inverted = render(
            Settings {
                bit_op: BitOp::Invert,
                bit_mask: 0x80,
                ..base
            },
            1,
            2,
            3,
            &dry,
        );
        assert_ne!(inverted, plain);
        // Zeroing lower 4 bits (0x0f) coarsens 8-bit samples to multiples of 16/128 = 0.125.
        let zeroed = render(
            Settings {
                bit_op: BitOp::Zero,
                bit_mask: 0x0f,
                ..base
            },
            1,
            2,
            3,
            &[0.11, -0.23, 0.37, -0.49],
        );
        for s in &zeroed {
            assert!(((s * 8.0) - (s * 8.0).round()).abs() < 1e-9, "{s}");
        }
        // Copying MSB (bit 7) into all lower 7 bits (0x7f) drives signal to full rails.
        let copied = render(
            Settings {
                bit_op: BitOp::Copy,
                bit_mask: 0x7f,
                bit_copy_source: 7,
                ..base
            },
            1,
            2,
            3,
            &dry,
        );
        for (&x, &y) in dry.iter().zip(&copied) {
            if x >= 0.0 {
                assert!((y - 127.0 / 128.0).abs() < 1e-9, "{x} -> {y}");
            } else {
                assert!((y - (-1.0)).abs() < 1e-9, "{x} -> {y}");
            }
        }
        // Full 64-bit word mask (bit 63 = MSB) flips sign at bit_depth = 64 without overflow.
        let inv64 = render(
            Settings {
                bit_depth: 64.0,
                bit_op: BitOp::Invert,
                bit_mask: 1u64 << 63,
                ..base
            },
            1,
            2,
            3,
            &[0.5, -0.5],
        );
        assert!((inv64[0] - (-0.5)).abs() < 1e-9, "{}", inv64[0]);
        assert!((inv64[1] - 0.5).abs() < 1e-9, "{}", inv64[1]);
    }

    #[test]
    fn smooth_scale_jitter_downsample_gain_and_filters_are_block_and_worker_invariant() {
        let dry: Vec<f64> = (0..2 * 640)
            .map(|i| {
                let t = (i / 2) as f64 / 48000.0;
                0.15 * (2.0 * PI * 220.0 * t).sin() + 0.08 * (2.0 * PI * 4200.0 * t).sin()
            })
            .collect();
        let config = Settings {
            bit_depth: 5.5,
            rate_divisor: 4.0,
            downsample_hz: 8000.0,
            dither: Dither::Triangular,
            low_bit_mode: LowBitMode::Preserve,
            bit_op: BitOp::Invert,
            bit_mask: 0x02,
            bit_copy_source: 0,
            in_gain_db: 3.5,
            out_gain_db: -2.0,
            smooth: 0.75,
            scale: 0.6,
            jitter: 0.5,
            hp_cutoff_hz: 120.0,
            lp_cutoff_hz: 6000.0,
            seed: 42,
            mix: 0.85,
        };
        let whole = render_at(config, 2, 48000, 1, 640, &dry);
        let parallel = render_at(config, 2, 48000, 4, 37, &dry);
        let single_frame = render_at(config, 2, 48000, 1, 1, &dry);
        for (a, b) in whole.iter().zip(&parallel) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }
        for (a, b) in whole.iter().zip(&single_frame) {
            assert!((a - b).abs() < 1e-12, "{a} vs {b}");
        }

        // Smoothing measurably reduces step-discontinuity (first-difference) energy.
        let sine: Vec<f64> = (0..1024)
            .map(|i| (2.0 * PI * 440.0 * i as f64 / 48000.0).sin() * 0.7)
            .collect();
        let stepped = render_at(
            Settings {
                bit_depth: 8.0,
                rate_divisor: 12.0,
                smooth: 0.0,
                ..Settings::default()
            },
            1,
            48000,
            2,
            256,
            &sine,
        );
        let smoothed = render_at(
            Settings {
                bit_depth: 8.0,
                rate_divisor: 12.0,
                smooth: 1.0,
                ..Settings::default()
            },
            1,
            48000,
            2,
            256,
            &sine,
        );
        let diff_energy = |v: &[f64]| v.windows(2).map(|w| (w[1] - w[0]).powi(2)).sum::<f64>();
        assert!(
            diff_energy(&smoothed) < diff_energy(&stepped) * 0.5,
            "smooth should reduce stair-step HF discontinuities"
        );

        // Scale increases low-amplitude quantization fidelity.
        let quiet_sine: Vec<f64> = (0..512)
            .map(|i| (2.0 * PI * 300.0 * i as f64 / 48000.0).sin() * 0.04)
            .collect();
        let linear_q = render_at(
            Settings {
                bit_depth: 4.0,
                rate_divisor: 1.0,
                scale: 0.0,
                ..Settings::default()
            },
            1,
            48000,
            2,
            128,
            &quiet_sine,
        );
        let scaled_q = render_at(
            Settings {
                bit_depth: 4.0,
                rate_divisor: 1.0,
                scale: 1.0,
                ..Settings::default()
            },
            1,
            48000,
            2,
            128,
            &quiet_sine,
        );
        let err = |v: &[f64]| {
            v.iter()
                .zip(&quiet_sine)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f64>()
        };
        assert!(
            err(&scaled_q) < err(&linear_q) * 0.1,
            "scale=1 should preserve low-level detail far better than linear 4-bit"
        );

        // Filters attenuate out-of-band energy.
        let low_tone: Vec<f64> = (0..2048)
            .map(|i| (2.0 * PI * 80.0 * i as f64 / 48000.0).sin() * 0.5)
            .collect();
        let high_tone: Vec<f64> = (0..2048)
            .map(|i| (2.0 * PI * 12000.0 * i as f64 / 48000.0).sin() * 0.5)
            .collect();
        let hp_out = render_at(
            Settings {
                bit_depth: 24.0,
                rate_divisor: 1.0,
                hp_cutoff_hz: 1500.0,
                ..Settings::default()
            },
            1,
            48000,
            2,
            512,
            &low_tone,
        );
        let lp_out = render_at(
            Settings {
                bit_depth: 24.0,
                rate_divisor: 1.0,
                lp_cutoff_hz: 1500.0,
                ..Settings::default()
            },
            1,
            48000,
            2,
            512,
            &high_tone,
        );
        let rms = |v: &[f64]| {
            (v[512..].iter().map(|x| x * x).sum::<f64>() / (v.len() - 512) as f64).sqrt()
        };
        assert!(
            rms(&hp_out) < rms(&low_tone) * 0.05,
            "HP filter must attenuate 80 Hz"
        );
        assert!(
            rms(&lp_out) < rms(&high_tone) * 0.05,
            "LP filter must attenuate 12 kHz"
        );

        // Jitter alters decimation hold timing relative to steady clock.
        let steady = render_at(
            Settings {
                bit_depth: 8.0,
                rate_divisor: 8.0,
                jitter: 0.0,
                seed: 9,
                ..Settings::default()
            },
            1,
            48000,
            2,
            256,
            &sine,
        );
        let jittered = render_at(
            Settings {
                bit_depth: 8.0,
                rate_divisor: 8.0,
                jitter: 0.8,
                seed: 9,
                ..Settings::default()
            },
            1,
            48000,
            2,
            256,
            &sine,
        );
        assert_ne!(steady, jittered);

        // Nyquist rejection for filters.
        assert!(Settings {
            hp_cutoff_hz: 24000.0,
            ..Settings::default()
        }
        .validate_for_sample_rate(48000)
        .is_err());
        assert!(Settings {
            lp_cutoff_hz: 24000.0,
            ..Settings::default()
        }
        .validate_for_sample_rate(48000)
        .is_err());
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
        let mut chain = Bitcrusher::new(settings(), 2, 48000).unwrap();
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
