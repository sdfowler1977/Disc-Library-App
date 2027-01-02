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

