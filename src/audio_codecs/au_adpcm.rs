//! Pure-Rust ITU-T ADPCM decoders for the Sun/NeXT AU container.
//!
//! Two ADPCM families share the AU encoding codes this module expands:
//!
//! * The G.726 family (ITU-T G.721 32 kbit/s and G.723 16/24/40 kbit/s,
//!   unified in G.726): AU encoding 23 (4 bits), 25 (3 bits), 26 (5 bits)
//!   and the private NeXT tag `0x3732_3632` (`'7262'`, 2 bits). Codewords
//!   are packed least-significant-bit first — the first codeword occupies
//!   the low bits of the first payload byte — and one codeword yields one
//!   16-bit sample.
//! * ITU-T G.722 64 kbit/s sub-band ADPCM: AU encoding 24. Each octet is
//!   read most-significant-bit first and all eight bits are used: the top two
//!   bits code the high band and the remaining six bits code the low band
//!   (all six bits index the 64-level low-band inverse quantizer, while the
//!   upper four of those six bits drive the embedded 4-bit low-band predictor
//!   update per ITU-T G.722 section 4). QMF synthesis expands every octet into
//!   two full-band 16-bit samples.
//!
//! Both decoders are direct integer renditions of the ITU-T G.726 section 4
//! and ITU-T G.722 section 4 (including Table 11 QMF synthesis) arithmetic.
//! Everything is integer-only: no floating point, no external tools, no
//! dependencies.

/// G.726 tables for one codeword width (ITU-T G.726 section 4, tables 2-4).
struct G726Tables {
    /// Inverse quantizer levels; `i16::MIN` marks a zero-level codeword.
    iquant: &'static [i16],
    /// Scale-factor adaptation table W.
    w: &'static [i16],
    /// Quantizer step table F.
    f: &'static [u8],
}

const IQUANT_TBL16: [i16; 4] = [116, 365, 365, 116];
const W_TBL16: [i16; 4] = [-22, 439, 439, -22];
const F_TBL16: [u8; 4] = [0, 7, 7, 0];

const IQUANT_TBL24: [i16; 8] = [
    i16::MIN, 135, 273, 373, 373, 273, 135, i16::MIN,
];
const W_TBL24: [i16; 8] = [-4, 30, 137, 582, 582, 137, 30, -4];
const F_TBL24: [u8; 8] = [0, 1, 2, 7, 7, 2, 1, 0];

const IQUANT_TBL32: [i16; 16] = [
    i16::MIN, 4, 135, 213, 273, 323, 373, 425, 425, 373, 323, 273, 213, 135, 4, i16::MIN,
];
const W_TBL32: [i16; 16] = [
    -12, 18, 41, 64, 112, 198, 355, 1122, 1122, 355, 198, 112, 64, 41, 18, -12,
];
const F_TBL32: [u8; 16] = [0, 0, 0, 1, 1, 1, 3, 7, 7, 3, 1, 1, 1, 0, 0, 0];

const IQUANT_TBL40: [i16; 32] = [
    i16::MIN, -66, 28, 104, 169, 224, 274, 318, 358, 395, 429, 459, 488, 514, 539, 566, 566,
    539, 514, 488, 459, 429, 395, 358, 318, 274, 224, 169, 104, 28, -66, i16::MIN,
];
const W_TBL40: [i16; 32] = [
    14, 14, 24, 39, 40, 41, 58, 100, 141, 179, 219, 280, 358, 440, 529, 696, 696, 529, 440, 358,
    280, 219, 179, 141, 100, 58, 41, 40, 39, 24, 14, 14,
];
const F_TBL40: [u8; 32] = [
    0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 2, 3, 4, 5, 6, 6, 6, 6, 5, 4, 3, 2, 1, 1, 1, 1, 1, 0, 0, 0, 0,
    0,
];

const TABLES_2BIT: G726Tables = G726Tables {
    iquant: &IQUANT_TBL16,
    w: &W_TBL16,
    f: &F_TBL16,
};
const TABLES_3BIT: G726Tables = G726Tables {
    iquant: &IQUANT_TBL24,
    w: &W_TBL24,
    f: &F_TBL24,
};
const TABLES_4BIT: G726Tables = G726Tables {
    iquant: &IQUANT_TBL32,
    w: &W_TBL32,
    f: &F_TBL32,
};
const TABLES_5BIT: G726Tables = G726Tables {
    iquant: &IQUANT_TBL40,
    w: &W_TBL40,
    f: &F_TBL40,
};

/// G.726's 11-bit float: 1 sign bit, 4 exponent bits, 6 mantissa bits.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Float11 {
    sign: u8,
    exp: u8,
    mant: u8,
}

/// Position of the highest set bit of a 16-bit value; 0 for zero, used to
/// form the 4-bit exponent in ITU-T G.726 section 4.2.1 floating-point
/// conversion.
fn log2_16bit(value: i32) -> u8 {
    if value <= 0 {
        0
    } else {
        (31 - value.leading_zeros()) as u8
    }
}

/// Encode an integer as a G.726 11-bit float (G.726 section 4.2.1).
fn i2f(value: i32) -> Float11 {
    let sign = u8::from(value < 0);
    let magnitude = if sign != 0 { -value } else { value };
    let exp = log2_16bit(magnitude) + u8::from(magnitude != 0);
    let mant = if magnitude != 0 {
        ((magnitude << 6) >> exp) as u8
    } else {
        1 << 5
    };
    Float11 { sign, exp, mant }
}

/// Multiply two G.726 11-bit floats in 16-bit signed integer arithmetic
/// (ITU-T G.726 section 4.2.1).
fn mult(f1: &Float11, f2: &Float11) -> i16 {
    let exp = i32::from(f1.exp) + i32::from(f2.exp);
    let mut res = (i32::from(f1.mant) * i32::from(f2.mant) + 0x30) >> 4;
    res = if exp > 19 {
        res << (exp - 19)
    } else {
        res >> (19 - exp)
    };
    let signed = if (f1.sign ^ f2.sign) != 0 { -res } else { res };
    signed as i16
}

/// Sign function per ITU-T G.726 section 4.2.6: -1 for negative values, +1 otherwise.
fn sgn(value: i32) -> i32 {
    if value < 0 {
        -1
    } else {
        1
    }
}

/// Signed two's-complement saturation to `[-(1 << n), (1 << n) - 1]`.
fn clip_intp2(value: i32, n: u32) -> i32 {
    value.clamp(-(1 << n), (1 << n) - 1)
}

/// The mutable decoder state of one G.726 channel.
struct G726State {
    tables: &'static G726Tables,
    code_size: usize,
    /// Previous reconstructed samples (float form).
    sr: [Float11; 2],
    /// Previous reconstructed differences (float form).
    dq: [Float11; 6],
    /// Second-order predictor coefficients A2 and A1.
    a: [i32; 2],
    /// Sixth-order predictor coefficients.
    b: [i32; 6],
    /// Signs of the previous two (sez + dq) values.
    pk: [i32; 2],
    /// Scale-factor control.
    ap: i32,
    /// Fast scale factor.
    yu: i32,
    /// Slow scale factor.
    yl: i32,
    /// Short average magnitude of F[i].
    dms: i32,
    /// Long average magnitude of F[i].
    dml: i32,
    /// Tone detect flag.
    td: i32,
    /// Estimated signal for the next iteration.
    se: i32,
    /// Estimated second-order prediction.
    sez: i32,
    /// Quantizer scaling factor for the next iteration.
    y: i32,
}

impl G726State {
    /// The G.726 reset state: quantizer scaling initialized, predictors and
    /// sign history neutral (G.726 section 4.2.4 initial values).
    fn new(tables: &'static G726Tables, code_size: usize) -> Self {
        Self {
            tables,
            code_size,
            sr: [Float11 { sign: 0, exp: 0, mant: 1 << 5 }; 2],
            dq: [Float11 { sign: 0, exp: 0, mant: 1 << 5 }; 6],
            a: [0; 2],
            b: [0; 6],
            pk: [1; 2],
            ap: 0,
            yu: 544,
            yl: 34816,
            dms: 0,
            dml: 0,
            td: 0,
            se: 0,
            sez: 0,
            y: 544,
        }
    }
}

/// Inverse adaptive quantizer (G.726 section 4.2.3): codeword `i` at the
/// current quantizer scale.
fn inverse_quant(state: &G726State, i: usize) -> i32 {
    let dql = i32::from(state.tables.iquant[i]) + (state.y >> 2);
    let dex = (dql >> 7) & 0xf;
    let dqt = (1 << 7) + (dql & 0x7f);
    if dql < 0 {
        0
    } else {
        (dqt << dex) >> 7
    }
}

/// Decode one G.726 codeword to a 16-bit sample, updating the whole adaptive
/// state (ITU-T G.726 section 4 "Computational Details"). The final clip to
/// `[-0xFFFF, 0xFFFF]` followed by the 16-bit signed store preserves exact
/// 16-bit integer output behavior on extreme overshoot.
fn g726_decode_codeword(state: &mut G726State, i: usize) -> i16 {
    let i_sig = (i >> (state.code_size - 1)) as i32;

    let mut dq = inverse_quant(state, i);

    // Transition detect.
    let ylint = state.yl >> 15;
    let ylfrac = (state.yl >> 10) & 0x1f;
    let thr2 = if ylint > 9 {
        0x1f << 10
    } else {
        (0x20 + ylfrac) << ylint
    };
    let tr = state.td == 1 && dq > ((3 * thr2) >> 2);

    if i_sig != 0 {
        dq = -dq;
    }
    let re_signal = (state.se + dq) as i16;

    // Update the second-order predictor coefficients A2 and A1.
    let pk0 = if state.sez + dq != 0 { sgn(state.sez + dq) } else { 0 };
    let dq0 = if dq != 0 { sgn(dq) } else { 0 };
    if tr {
        state.a[0] = 0;
        state.a[1] = 0;
        for b in state.b.iter_mut() {
            *b = 0;
        }
    } else {
        let fa1 = clip_intp2((-(state.a[0]) * state.pk[0] * pk0) >> 5, 8);
        state.a[1] += 128 * pk0 * state.pk[1] + fa1 - (state.a[1] >> 7);
        state.a[1] = state.a[1].clamp(-12288, 12288);
        state.a[0] += 64 * 3 * pk0 * state.pk[0] - (state.a[0] >> 8);
        let a0_limit = 15360 - state.a[1];
        state.a[0] = state.a[0].clamp(-a0_limit, a0_limit);
        for (bi, dqi) in state.b.iter_mut().zip(state.dq.iter()) {
            // The stored dq sign is 1 for negative: -1 for a negative history
            // and +1 otherwise (ITU-T G.726 section 4.2.6).
            let history_sign = if dqi.sign != 0 { -1 } else { 1 };
            *bi += 128 * dq0 * history_sign - (*bi >> 8);
        }
    }

    // Update Dq, Sr and Pk.
    state.pk[1] = state.pk[0];
    state.pk[0] = if pk0 != 0 { pk0 } else { 1 };
    state.sr[1] = state.sr[0];
    state.sr[0] = i2f(i32::from(re_signal));
    for k in (1..6).rev() {
        state.dq[k] = state.dq[k - 1];
    }
    let mut dqf = i2f(dq);
    dqf.sign = i_sig as u8;
    state.dq[0] = dqf;

    state.td = i32::from(state.a[1] < -11776);

    // Update Ap.
    state.dms += (i32::from(state.tables.f[i]) << 4) + ((-state.dms) >> 5);
    state.dml += (i32::from(state.tables.f[i]) << 4) + ((-state.dml) >> 7);
    if tr {
        state.ap = 256;
    } else {
        state.ap += (-state.ap) >> 4;
        if state.y <= 1535 || state.td != 0 || ((state.dms << 2) - state.dml).abs() >= (state.dml >> 3) {
            state.ap += 0x20;
        }
    }

    // Update Yu and Yl.
    state.yu = (state.y + i32::from(state.tables.w[i]) + ((-state.y) >> 5)).clamp(544, 5120);
    state.yl += state.yu + ((-state.yl) >> 6);

    // Next iteration for Y.
    let al = if state.ap >= 256 { 1 << 6 } else { state.ap >> 2 };
    state.y = (state.yl + (state.yu - (state.yl >> 6)) * al) >> 6;

    // Next iteration for SE and SEZ.
    state.se = 0;
    for k in 0..6 {
        state.se += i32::from(mult(&i2f(state.b[k] >> 2), &state.dq[k]));
    }
    state.sez = state.se >> 1;
    for k in 0..2 {
        state.se += i32::from(mult(&i2f(state.a[k] >> 2), &state.sr[k]));
    }
    state.se >>= 1;

    (i32::from(re_signal) * 4).clamp(-0xffff, 0xffff) as i16
}

/// Decode a whole least-significant-bit-first G.726 codeword stream to 16-bit
/// samples. `bits_per_codeword` must be 2, 3, 4 or 5. The caller guarantees
/// the payload holds a whole number of codewords.
pub fn g726_decode(payload: &[u8], bits_per_codeword: usize) -> Vec<i16> {
    assert!(
        matches!(bits_per_codeword, 2 | 3 | 4 | 5),
        "G.726 codeword width must be 2-5 bits, got {bits_per_codeword}"
    );
    let tables = match bits_per_codeword {
        2 => &TABLES_2BIT,
        3 => &TABLES_3BIT,
        4 => &TABLES_4BIT,
        _ => &TABLES_5BIT,
    };
    let mut state = G726State::new(tables, bits_per_codeword);
    let count = payload.len() * 8 / bits_per_codeword;
    let mut samples = Vec::with_capacity(count);
    // The Sun/NeXT AU ADPCM stream packs codewords least-significant-bit
    // first: the low bits of the first byte hold the first codeword and each
    // codeword continues in the bits above the previous one.
    let mut window = 0u32;
    let mut filled = 0u32;
    let mut next = 0usize;
    let bits = bits_per_codeword as u32;
    let mask = (1u32 << bits) - 1;
    for _ in 0..count {
        while filled < bits {
            window |= u32::from(payload[next]) << filled;
            filled += 8;
            next += 1;
        }
        samples.push(g726_decode_codeword(&mut state, (window & mask) as usize));
        window >>= bits;
        filled -= bits;
    }
    samples
}

// ---------------------------------------------------------------------------
// ITU-T G.722 64 kbit/s sub-band ADPCM (AU encoding 24).
// ---------------------------------------------------------------------------

/// Quantizer step table for the high band (G.722 section 4.3).
const HIGH_INV_QUANT: [i16; 4] = [-926, -202, 926, 202];
/// Inverse quantizer for the low band, 4-bit predictor index.
const LOW_INV_QUANT4: [i16; 16] = [
    0, -2557, -1612, -1121, -786, -530, -323, -150, 2557, 1612, 1121, 786, 530, 323, 150, 0,
];
/// Inverse quantizer for the low band, full 6-bit codeword.
const LOW_INV_QUANT6: [i16; 64] = [
    -17, -17, -17, -17, -3101, -2738, -2376, -2088, -1873, -1689, -1535, -1399, -1279, -1170,
    -1072, -982, -899, -822, -750, -682, -618, -558, -501, -447, -396, -347, -300, -254, -211,
    -170, -130, -91, 3101, 2738, 2376, 2088, 1873, 1689, 1535, 1399, 1279, 1170, 1072, 982, 899,
    822, 750, 682, 618, 558, 501, 447, 396, 347, 300, 254, 211, 170, 130, 91, 54, 17, -54, -17,
];
/// Quantizer adaptation steps, low band.
const LOW_LOG_FACTOR_STEP: [i16; 16] = [
    -60, 3042, 1198, 538, 334, 172, 58, -30, 3042, 1198, 538, 334, 172, 58, -30, -60,
];
/// Quantizer adaptation steps, high band.
const HIGH_LOG_FACTOR_STEP: [i16; 2] = [798, -214];
/// Reciprocal of the 2-logarithmic quantizer scale.
const INV_LOG2_TABLE: [i16; 32] = [
    2048, 2093, 2139, 2186, 2233, 2282, 2332, 2383, 2435, 2489, 2543, 2599, 2656, 2714, 2774,
    2834, 2896, 2960, 3025, 3091, 3158, 3228, 3298, 3371, 3444, 3520, 3597, 3676, 3756, 3838,
    3922, 4008,
];
/// QMF synthesis coefficients on the even-position sub-band sums (ITU-T
/// G.722 Table 11).
const QMF_EVEN: [i32; 12] = [3, -11, 12, 32, -210, 951, 3876, -805, 362, -156, 53, -11];
/// QMF synthesis coefficients on the odd-position sub-band differences.
const QMF_ODD: [i32; 12] = [-11, 53, -156, 362, -805, 3876, 951, -210, 32, 12, -11, 3];

/// One adaptive sub-band of the G.722 decoder.
struct G722Band {
    s_predictor: i16,
    s_zero: i32,
    part_reconst_mem: [i8; 2],
    prev_qtzd_reconst: i16,
    pole_mem: [i16; 2],
    diff_mem: [i32; 6],
    zero_mem: [i16; 6],
    log_factor: i16,
    scale_factor: i16,
}

/// The G.722 decoder state: two adaptive bands plus the QMF history window.
struct G722State {
    prev_samples: [i16; 1024],
    prev_samples_pos: usize,
    band: [G722Band; 2],
}

impl G722State {
    fn new() -> Self {
        Self {
            prev_samples: [0i16; 1024],
            prev_samples_pos: 22,
            band: [
                G722Band {
                    s_predictor: 0,
                    s_zero: 0,
                    part_reconst_mem: [0; 2],
                    prev_qtzd_reconst: 0,
                    pole_mem: [0; 2],
                    diff_mem: [0; 6],
                    zero_mem: [0; 6],
                    log_factor: 0,
                    scale_factor: 8,
                },
                G722Band {
                    s_predictor: 0,
                    s_zero: 0,
                    part_reconst_mem: [0; 2],
                    prev_qtzd_reconst: 0,
                    pole_mem: [0; 2],
                    diff_mem: [0; 6],
                    zero_mem: [0; 6],
                    log_factor: 0,
                    scale_factor: 2,
                },
            ],
        }
    }
}

/// The seventh-order zero-section output for `cur_diff` (G.722 section 4.2).
fn g722_s_zero(cur_diff: i32, band: &mut G722Band) {
    let mut s_zero = 0i32;
    let d = if cur_diff != 0 { 1 } else { 0 };
    for k in (0..=5).rev() {
        let tmp = if k == 0 { cur_diff * 2 } else { band.diff_mem[k - 1] };
        let sign = if (band.diff_mem[k] ^ cur_diff) < 0 {
            -128
        } else {
            128
        };
        band.zero_mem[k] = (((band.zero_mem[k] as i32 * 255) >> 8) + d * sign) as i16;
        band.diff_mem[k] = tmp;
        s_zero += (tmp * i32::from(band.zero_mem[k])) >> 15;
    }
    band.s_zero = s_zero;
}

/// The shared second-order adaptive predictor of both bands (G.722
/// section 4.2).
fn do_adaptive_prediction(band: &mut G722Band, cur_diff: i32) {
    let cur_part_reconst = band.s_zero + cur_diff < 0;

    let sg0 = if cur_part_reconst != (band.part_reconst_mem[0] != 0) {
        1
    } else {
        -1
    };
    let sg1 = if cur_part_reconst == (band.part_reconst_mem[1] != 0) {
        1
    } else {
        -1
    };
    band.part_reconst_mem[1] = band.part_reconst_mem[0];
    band.part_reconst_mem[0] = cur_part_reconst as i8;

    band.pole_mem[1] = (((sg0 * i32::from(band.pole_mem[0]).clamp(-8191, 8191)) >> 5)
        + sg1 * 128
        + ((i32::from(band.pole_mem[1]) * 127) >> 7))
        .clamp(-12288, 12288) as i16;

    let limit = 15360 - i32::from(band.pole_mem[1]);
    band.pole_mem[0] = (-192 * sg0 + (i32::from(band.pole_mem[0]) * 255 >> 8)).clamp(-limit, limit)
        as i16;

    g722_s_zero(cur_diff, band);

    let cur_qtzd_reconst =
        ((i32::from(band.s_predictor) + cur_diff) * 2).clamp(-32768, 32767) as i16;
    band.s_predictor = (band.s_zero
        + (i32::from(band.pole_mem[0]) * i32::from(cur_qtzd_reconst) >> 15)
        + (i32::from(band.pole_mem[1]) * i32::from(band.prev_qtzd_reconst) >> 15))
        .clamp(-32768, 32767) as i16;
    band.prev_qtzd_reconst = cur_qtzd_reconst;
}

/// Convert a logarithmic quantizer factor back to a linear scale factor.
fn linear_scale_factor(log_factor: i32) -> i16 {
    let wd1 = i32::from(INV_LOG2_TABLE[((log_factor >> 6) & 31) as usize]);
    let shift = log_factor >> 11;
    (if shift < 0 { wd1 >> (-shift) } else { wd1 << shift }) as i16
}

fn update_low_predictor(band: &mut G722Band, ilow4: usize) {
    do_adaptive_prediction(
        band,
        (i32::from(band.scale_factor) * i32::from(LOW_INV_QUANT4[ilow4])) >> 10,
    );
    band.log_factor = ((i32::from(band.log_factor) * 127 >> 7) + i32::from(LOW_LOG_FACTOR_STEP[ilow4]))
        .clamp(0, 18432) as i16;
    band.scale_factor = linear_scale_factor(i32::from(band.log_factor) - (8 << 11));
}

fn update_high_predictor(band: &mut G722Band, dhigh: i32, ihigh: usize) {
    do_adaptive_prediction(band, dhigh);
    band.log_factor = ((i32::from(band.log_factor) * 127 >> 7)
        + i32::from(HIGH_LOG_FACTOR_STEP[ihigh & 1]))
        .clamp(0, 22528) as i16;
    band.scale_factor = linear_scale_factor(i32::from(band.log_factor) - (10 << 11));
}

/// Quadrature mirror filter synthesis over the last 12 sub-band pairs
/// (ITU-T G.722 Table 11). `prev` holds interleaved (low+high, low-high)
/// sums; `xout` receives the two full-band samples.
fn apply_qmf(prev: &[i16], xout: &mut [i32; 2]) {
    let mut even = 0i32;
    let mut odd = 0i32;
    for k in 0..12 {
        even += i32::from(prev[2 * k]) * QMF_EVEN[k];
        odd += i32::from(prev[2 * k + 1]) * QMF_ODD[k];
    }
    xout[0] = odd;
    xout[1] = even;
}

/// Decode a whole G.722 octet stream: every octet is read most-significant-bit
/// first (two high-band bits, six low-band bits; at 64 kbit/s the octet is
/// fully used and no bits are ignored) and QMF synthesis yields two full-band
/// 16-bit samples. The caller guarantees a whole number of octets (trivially
/// true for a byte payload).
pub fn g722_decode(payload: &[u8]) -> Vec<i16> {
    let mut state = G722State::new();
    let mut samples = Vec::with_capacity(payload.len() * 2);
    for &byte in payload {
        let ihigh = usize::from(byte >> 6);
        let ilow = usize::from(byte & 0x3f);

        let rlow = ((i32::from(state.band[0].scale_factor) * i32::from(LOW_INV_QUANT6[ilow]) >> 10)
            + i32::from(state.band[0].s_predictor))
            .clamp(-16384, 16383) as i16;
        update_low_predictor(&mut state.band[0], ilow >> 2);

        let dhigh = (i32::from(state.band[1].scale_factor) * i32::from(HIGH_INV_QUANT[ihigh])) >> 10;
        let rhigh =
            (dhigh + i32::from(state.band[1].s_predictor)).clamp(-16384, 16383) as i16;
        update_high_predictor(&mut state.band[1], dhigh, ihigh);

        let pos = state.prev_samples_pos;
        state.prev_samples[pos] = (i32::from(rlow) + i32::from(rhigh)) as i16;
        state.prev_samples[pos + 1] = (i32::from(rlow) - i32::from(rhigh)) as i16;
        state.prev_samples_pos = pos + 2;

        let mut xout = [0i32; 2];
        apply_qmf(
            &state.prev_samples[state.prev_samples_pos - 24..state.prev_samples_pos],
            &mut xout,
        );
        samples.push((xout[0] >> 11).clamp(-32768, 32767) as i16);
        samples.push((xout[1] >> 11).clamp(-32768, 32767) as i16);

        if state.prev_samples_pos >= 1024 {
            state
                .prev_samples
                .copy_within(state.prev_samples_pos - 22..state.prev_samples_pos, 0);
            state.prev_samples_pos = 22;
        }
    }
    samples
}
