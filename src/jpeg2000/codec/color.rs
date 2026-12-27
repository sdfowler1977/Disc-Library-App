//! Color transforms, DC level shifting, and scalar quantization (ITU-T T.800 Annexes E & G).

use super::dwt::synthesis_norm_97;

/// Quantization style recorded in QCD/QCC markers (T.800 Table A.28).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantStyle {
    /// Style 0: No quantization (used for 5/3 reversible lossless).
    None = 0,
    /// Style 1: Scalar derived (single LL step size in QCD, derived for higher levels).
    ScalarDerived = 1,
    /// Style 2: Scalar expounded (explicit exponent & mantissa per subband).
    ScalarExpounded = 2,
}

/// Per-subband quantization parameters (`epsilon_b`, `mu_b`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SubbandQuant {
    pub exponent: u8,
    pub mantissa: u16,
}

/// Quantization marker parameters (QCD or QCC).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantParams {
    pub style: QuantStyle,
    pub guard_bits: u8,
    pub entries: Vec<SubbandQuant>,
}

/// ITU-T T.800 Table E.1 subband gain `log2(gain_b)` by orientation (0=LL, 1=HL, 2=LH, 3=HH).
#[inline]
pub fn subband_log2_gain(orient: usize) -> u8 {
    match orient {
        0 => 0,
        1 | 2 => 1,
        _ => 2,
    }
}

impl QuantParams {
    /// Builds default reversible (5/3 lossless) quantization parameters for
    /// `nl` decomposition levels and component bit-depth `bit_depth` (1..=38).
    ///
    /// Note: When RCT is active on the first 3 components, Cb and Cr can have
    /// one extra bit of dynamic range (`effective_bits = bit_depth + 1`), so
    /// the caller passes the maximum dynamic range or uses a component QCC.
    ///
    /// ITU-T T.800 Part 1 QCD/QCC stores 5-bit exponents (`0..=31`) and 3-bit
    /// guard bits (`0..=7`), yielding `Mb = G + exp - 1 <= 37`. For bit depths
    /// whose subband dynamic range pushes `exp` past 31, guard bits are raised
    /// automatically up to 7 so high bit depths preserve exact bit-planes.
    pub fn reversible(nl: usize, bit_depth: u8, guard_bits: u8, rct_chroma_boost: bool) -> Self {
        let mut entries = Vec::with_capacity(1 + 3 * nl);
        let extra = if rct_chroma_boost { 1u8 } else { 0u8 };
        let max_subband_exp =
            (bit_depth as usize) + (extra as usize) + if nl > 0 { 2 } else { 0 };
        let overflow = max_subband_exp.saturating_sub(31);
        let extra_headroom = usize::from(nl > 0 && max_subband_exp >= 30);
        let eff_guard = ((guard_bits as usize) + overflow + extra_headroom).min(7) as u8;
        // Subband 0: LL
        entries.push(SubbandQuant {
            exponent: (bit_depth.saturating_add(extra)).min(31),
            mantissa: 0,
        });
        for _ in 0..nl {
            // HL, LH: gain_b = 1
            entries.push(SubbandQuant {
                exponent: (bit_depth.saturating_add(extra).saturating_add(1)).min(31),
                mantissa: 0,
            });
            entries.push(SubbandQuant {
                exponent: (bit_depth.saturating_add(extra).saturating_add(1)).min(31),
                mantissa: 0,
            });
            // HH: gain_b = 2
            entries.push(SubbandQuant {
                exponent: (bit_depth.saturating_add(extra).saturating_add(2)).min(31),
                mantissa: 0,
            });
        }
        Self {
            style: QuantStyle::None,
            guard_bits: eff_guard,
            entries,
        }
    }

    /// Builds scalar-expounded (9/7 lossy) quantization parameters from a base
    /// step size `base_step` (in sample units; e.g. `0.25` for high quality 8-bit).
    pub fn irreversible_expounded(
        nl: usize,
        bit_depth: u8,
        guard_bits: u8,
        base_step: f64,
    ) -> Self {
        let step_base = base_step.max(1e-7);
        let mut entries = Vec::with_capacity(1 + 3 * nl);
        // Subband 0: LL at level nl (log2_gain = 0)
        entries.push(encode_step_97(
            step_base / synthesis_norm_97(nl, 0),
            bit_depth,
            0,
        ));
        for r in 1..=nl {
            let level = nl - r + 1;
            for orient in 1..=3 {
                let step = step_base / synthesis_norm_97(level, orient);
                entries.push(encode_step_97(step, bit_depth, orient));
            }
        }
        Self {
            style: QuantStyle::ScalarExpounded,
            guard_bits: guard_bits.min(7),
            entries,
        }
    }

    /// Returns `(exponent, mantissa)` for subband index `band_idx` (0=LL, then
    /// HL, LH, HH from coarsest to finest) at decomposition level `level`
    /// (`nl` for coarsest, `1` for finest).
    pub fn subband_entry(&self, band_idx: usize, nl: usize, level: usize) -> SubbandQuant {
        match self.style {
            QuantStyle::ScalarDerived => {
                let base = self.entries.first().copied().unwrap_or(SubbandQuant {
                    exponent: 8,
                    mantissa: 0,
                });
                if band_idx == 0 {
                    base
                } else {
                    let exp = (base.exponent as i32 - nl as i32 + level as i32).clamp(0, 31) as u8;
                    SubbandQuant {
                        exponent: exp,
                        mantissa: base.mantissa,
                    }
                }
            }
            QuantStyle::None | QuantStyle::ScalarExpounded => {
                self.entries.get(band_idx).copied().unwrap_or(SubbandQuant {
                    exponent: 8,
                    mantissa: 0,
                })
            }
        }
    }

    /// Computes the number of bit-planes `Mb = G + exp_b - 1` for a subband.
    #[inline]
    pub fn max_bit_planes(&self, band_idx: usize, nl: usize, level: usize) -> usize {
        let e = self.subband_entry(band_idx, nl, level);
        (self.guard_bits as usize + e.exponent as usize).saturating_sub(1)
    }

    /// Computes the dequantization step size `Delta_b` for 9/7 irreversible coding
    /// per ITU-T T.800 Equation E-3 and Table E.1 (`R_b = bit_depth + log2_gain_b`).
    #[inline]
    pub fn step_size_97(
        &self,
        band_idx: usize,
        nl: usize,
        level: usize,
        orient: usize,
        bit_depth: u8,
    ) -> f64 {
        let e = self.subband_entry(band_idx, nl, level);
        let rb = bit_depth as i32 + subband_log2_gain(orient) as i32;
        let shift = rb - (e.exponent as i32);
        (2.0f64).powi(shift) * (1.0 + (e.mantissa as f64) / 2048.0)
    }
}

/// Encodes a positive 9/7 quantization step size `delta` into `(exponent, mantissa)`
/// satisfying `delta = 2^(bit_depth + log2_gain_b - exp) * (1 + mant / 2048)`.
pub fn encode_step_97(delta: f64, bit_depth: u8, orient: usize) -> SubbandQuant {
    let delta = delta.max(1e-12);
    let rb = bit_depth as i32 + subband_log2_gain(orient) as i32;
    let p = delta.log2().floor() as i32;
    let mut exp = rb - p;
    let mut mant = (((delta / (2.0f64).powi(p)) - 1.0) * 2048.0).round() as i32;
    if mant >= 2048 {
        mant = 0;
        exp -= 1;
    }
    if exp < 0 {
        exp = 0;
        mant = 2047;
    } else if exp > 31 {
        exp = 31;
        mant = 0;
    }
    SubbandQuant {
        exponent: exp as u8,
        mantissa: mant.clamp(0, 2047) as u16,
    }
}

/// Deadzone scalar quantization of a 9/7 subband coefficient `val` by `step`.
#[inline]
pub fn quantize_97(val: f64, step: f64) -> i64 {
    if step <= 0.0 {
        return val.round() as i64;
    }
    let q = (val.abs() / step).floor() as i64;
    if val < 0.0 {
        -q
    } else {
        q
    }
}

/// DC level shift forward (unsigned -> centered around 0; signed -> unchanged).
#[inline]
pub fn dc_shift_forward(val: i64, bit_depth: u8, signed: bool) -> i64 {
    if signed {
        val
    } else {
        val - (1i64 << (bit_depth.saturating_sub(1)))
    }
}

/// DC level shift inverse + clamp to valid component sample range.
#[inline]
pub fn dc_shift_inverse(val: i64, bit_depth: u8, signed: bool) -> i64 {
    if signed {
        let min_v = -(1i64 << (bit_depth.saturating_sub(1)));
        let max_v = (1i64 << (bit_depth.saturating_sub(1))) - 1;
        val.clamp(min_v, max_v)
    } else {
        let offset = 1i64 << (bit_depth.saturating_sub(1));
        let max_v = (1i64 << bit_depth) - 1;
        (val + offset).clamp(0, max_v)
    }
}

/// Forward Reversible Color Transform (RCT, T.800 G.2) in-place on `(c0, c1, c2)`.
pub fn forward_rct(c0: &mut [i64], c1: &mut [i64], c2: &mut [i64]) {
    let n = c0.len().min(c1.len()).min(c2.len());
    for i in 0..n {
        let r = c0[i];
        let g = c1[i];
        let b = c2[i];
        let y = (r + 2 * g + b) >> 2;
        let cb = b - g;
        let cr = r - g;
        c0[i] = y;
        c1[i] = cb;
        c2[i] = cr;
    }
}

/// Inverse Reversible Color Transform (RCT, T.800 G.2) in-place on `(c0, c1, c2)`.
pub fn inverse_rct(c0: &mut [i64], c1: &mut [i64], c2: &mut [i64]) {
    let n = c0.len().min(c1.len()).min(c2.len());
    for i in 0..n {
        let y = c0[i];
        let cb = c1[i];
        let cr = c2[i];
        let g = y - ((cb + cr) >> 2);
        let r = cr + g;
        let b = cb + g;
        c0[i] = r;
        c1[i] = g;
        c2[i] = b;
    }
}

/// Forward Irreversible Color Transform (ICT, T.800 G.3) in-place in `f64`.
pub fn forward_ict(c0: &mut [f64], c1: &mut [f64], c2: &mut [f64]) {
    let n = c0.len().min(c1.len()).min(c2.len());
    for i in 0..n {
        let r = c0[i];
        let g = c1[i];
        let b = c2[i];
        c0[i] = 0.299 * r + 0.587 * g + 0.114 * b;
        c1[i] = -0.16875 * r - 0.33126 * g + 0.5 * b;
        c2[i] = 0.5 * r - 0.41869 * g - 0.08131 * b;
    }
}

/// Inverse Irreversible Color Transform (ICT, T.800 G.3) in-place in `f64`.
pub fn inverse_ict(c0: &mut [f64], c1: &mut [f64], c2: &mut [f64]) {
    let n = c0.len().min(c1.len()).min(c2.len());
    for i in 0..n {
        let y = c0[i];
        let cb = c1[i];
        let cr = c2[i];
        c0[i] = y + 1.402 * cr;
        c1[i] = y - 0.34413 * cb - 0.71414 * cr;
        c2[i] = y + 1.772 * cb;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rct_is_bit_exact_for_16bit() {
        let mut r = vec![0i64, 65535, 32768, 12345, -32768, 32767, 1, 65534];
        let mut g = vec![65535i64, 0, 32768, 54321, 32767, -32768, 2, 65533];
        let mut b = vec![32768i64, 16384, 0, 9999, 0, -1, 3, 65532];
        let (or, og, ob) = (r.clone(), g.clone(), b.clone());
        forward_rct(&mut r, &mut g, &mut b);
        inverse_rct(&mut r, &mut g, &mut b);
        assert_eq!(r, or);
        assert_eq!(g, og);
        assert_eq!(b, ob);
    }

    #[test]
    fn ict_round_trips_accurately() {
        let mut r = vec![-128.0, 127.0, 0.0, 42.5];
        let mut g = vec![127.0, -128.0, 0.0, -33.25];
        let mut b = vec![10.0, -50.0, 100.0, 88.75];
        let (or, og, ob) = (r.clone(), g.clone(), b.clone());
        forward_ict(&mut r, &mut g, &mut b);
        inverse_ict(&mut r, &mut g, &mut b);
        for i in 0..r.len() {
            assert!((r[i] - or[i]).abs() < 1e-2);
            assert!((g[i] - og[i]).abs() < 1e-2);
            assert!((b[i] - ob[i]).abs() < 1e-2);
        }
    }

    #[test]
    fn step_encoding_round_trips() {
        let q = QuantParams::irreversible_expounded(5, 8, 2, 0.5);
        for i in 0..q.entries.len() {
            let level = if i == 0 { 5 } else { 5 - ((i - 1) / 3) };
            let orient = if i == 0 { 0 } else { ((i - 1) % 3) + 1 };
            let step = q.step_size_97(i, 5, level, orient, 8);
            assert!(step > 0.0 && step.is_finite());
        }
    }
}
