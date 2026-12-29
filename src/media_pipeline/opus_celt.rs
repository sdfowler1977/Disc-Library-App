//! Pure-Rust RFC 6716 Opus CELT-only Fullband (48 kHz Stereo, 20 ms / 960 samples)
//! encoder and decoder for studio-quality WebRTC (WHIP) streaming and verification.
//!
//! Zero `unsafe` code, zero third-party codec libraries, zero external binaries:
//!
//! - **RFC 6716 §3.1 TOC framing**: Config 31 (CELT-only Fullband 20 ms), stereo (`0xFC`)
//!   or mono (`0xF8`), single frame per packet (code 0).
//! - **RFC 6716 §4.1 / §5.1 Bit-Exact Range Coder**: Front MSB range stream + tail
//!   LSB-first raw-bits stream with exact `ec_tell()`, `ec_tell_frac()`, Laplace coding,
//!   and minimal-bit overlap-safe finalization.
//! - **RFC 6716 §4.3.7 Fast 1920-point Low-Overlap MDCT / IMDCT**: Pre-emphasis
//!   (`alpha_p = 0.8500061035`), exact 120-sample Vorbis overlap window, and a
//!   zero-dependency mixed-radix `480 = 32 * 3 * 5` FFT.
//! - **RFC 6716 §4.3.2–4.3.4 CELT Spectral Envelope & PVQ**: 21 Bark bands (0–20 kHz),
//!   2D inter/intra coarse energy prediction + fine/final refinement, bit-exact static +
//!   interpolated bit allocation (`compute_allocation`), recursive band splitting,
//!   mid-side & dual stereo (`itheta`), spreading rotations (`exp_rotation`), and
//!   Pyramid Vector Quantization (`alg_quant` / `encode_pulses` / `decode_pulses`).

use std::f32::consts::PI;

type R<T> = Result<T, String>;

/// Standard Opus Fullband sample rate (48 kHz).
pub const OPUS_SAMPLE_RATE: u32 = 48_000;
/// 20 ms frame length at 48 kHz (`LM = 3`, `120 << 3 = 960` samples per channel).
pub const OPUS_FRAME_SAMPLES: usize = 960;
/// Low-overlap window length (`2.5 ms` = 120 samples).
const OVERLAP: usize = 120;
/// Number of Bark-scale critical bands in Fullband CELT (0–20 kHz).
const NB_EBANDS: usize = 21;
/// Log2 frame size shift for 20 ms (`960 / 120 = 8 = 1 << 3`).
const LM_20MS: usize = 3;
/// Fractional bit resolution (`1 << 3 = 1/8` bit).
const BITRES: i32 = 3;
const MAX_FINE_BITS: i32 = 8;
const FINE_OFFSET: i32 = 21;
const QTHETA_OFFSET: i32 = 4;
const QTHETA_OFFSET_TWOPHASE: i32 = 16;
const LOG_MAX_PSEUDO: usize = 6;
const ALLOC_STEPS: usize = 6;
/// Pre-emphasis / de-emphasis coefficient at 48 kHz (RFC 6716 §4.3.7.2).
const PREEMPH_ALPHA: f32 = 0.8500061035;
/// RFC 6716 TOC byte for CELT-only Fullband 20 ms Stereo, 1 frame (`config=31, s=1, c=0`).
pub const OPUS_TOC_CELT_FB_20MS_STEREO: u8 = 0xFC;
/// RFC 6716 TOC byte for CELT-only Fullband 20 ms Mono, 1 frame (`config=31, s=0, c=0`).
pub const OPUS_TOC_CELT_FB_20MS_MONO: u8 = 0xF8;

// ============================================================================
// 1. Normative RFC 6716 Section 4.3 Tables (48 kHz, 20 ms / 960 samples)
// ============================================================================

/// Bark band boundaries in 2.5 ms bins (Table 55; multiply by `1 << LM = 8` for 20 ms).
const E_BANDS: [usize; NB_EBANDS + 1] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 28, 34, 40, 48, 60, 78, 100,
];

/// Fixed-point log2 of 2.5 ms band widths in Q3 (`BITRES = 3`).
const LOG_N400: [i32; NB_EBANDS] = [
    0, 0, 0, 0, 0, 0, 0, 0, 8, 8, 8, 8, 16, 16, 16, 21, 21, 24, 29, 34, 36,
];

/// Mean energy baseline per band (RFC 6716 §4.3.2).
const E_MEANS: [f32; NB_EBANDS] = [
    6.437500, 6.250000, 5.750000, 5.312500, 5.062500, 4.812500, 4.500000, 4.375000, 4.875000,
    4.687500, 4.562500, 4.437500, 4.875000, 4.625000, 4.312500, 4.500000, 4.375000, 4.625000,
    4.750000, 4.437500, 3.750000,
];

/// Coarse energy prediction coefficients for `LM = 3` (20 ms, RFC 6716 §4.3.2.1).
const PRED_COEF_LM3: f32 = 16384.0 / 32768.0; // 0.5
const BETA_COEF_LM3: f32 = 6554.0 / 32768.0;
const BETA_INTRA: f32 = 4915.0 / 32768.0;

/// Coarse energy Laplace probability models `(prob0_q8, decay_q8)` for 960-sample (`LM = 3`) frames.
const E_PROB_MODEL_960: [[u8; 42]; 2] = [
    // Inter-frame (intra = 0)
    [
        42, 121, 96, 66, 108, 43, 111, 40, 117, 44, 123, 32, 120, 36, 119, 33, 127, 33, 134, 34,
        139, 21, 147, 23, 152, 20, 158, 25, 154, 26, 166, 21, 173, 16, 184, 13, 184, 10, 150, 13,
        139, 15,
    ],
    // Intra-frame (intra = 1)
    [
        22, 178, 63, 114, 74, 82, 84, 83, 92, 82, 103, 62, 96, 72, 96, 67, 101, 73, 107, 72, 113,
        55, 118, 52, 125, 52, 118, 52, 117, 55, 135, 49, 137, 39, 157, 32, 145, 29, 97, 33, 77, 40,
    ],
];

const SMALL_ENERGY_ICDF: [u8; 3] = [2, 1, 0];
const TRIM_ICDF: [u8; 11] = [126, 124, 119, 109, 87, 41, 19, 9, 4, 2, 0];
const SPREAD_ICDF: [u8; 4] = [25, 23, 2, 0];

const LOG2_FRAC_TABLE: [i32; 24] = [
    0, 8, 13, 16, 19, 21, 23, 24, 26, 27, 28, 29, 30, 31, 32, 32, 33, 34, 34, 35, 36, 36, 37, 37,
];

const TF_SELECT_TABLE: [[i32; 8]; 4] = [
    [0, -1, 0, -1, 0, -1, 0, -1],
    [0, -1, 0, -2, 1, 0, 1, -1],
    [0, -2, 0, -3, 2, 0, 1, -1],
    [0, -2, 0, -3, 3, 0, 1, -1],
];

/// RFC 6716 Table 57: Static Allocation Table (`[11][21]`, 1/32 bit per MDCT bin).
const BAND_ALLOCATION: [[i32; NB_EBANDS]; 11] = [
    [
        0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        90, 80, 75, 69, 63, 56, 49, 40, 34, 29, 20, 18, 10, 0, 0, 0, 0, 0, 0, 0, 0,
    ],
    [
        110, 100, 90, 84, 78, 71, 65, 58, 51, 45, 39, 32, 26, 20, 12, 0, 0, 0, 0, 0, 0,
    ],
    [
        118, 110, 103, 93, 86, 80, 75, 70, 65, 59, 53, 47, 40, 31, 23, 15, 4, 0, 0, 0, 0,
    ],
    [
        126, 119, 112, 104, 95, 89, 83, 78, 72, 66, 60, 54, 47, 39, 32, 25, 17, 12, 1, 0, 0,
    ],
    [
        134, 127, 120, 114, 103, 97, 91, 85, 78, 72, 66, 60, 54, 47, 41, 35, 29, 23, 16, 10, 1,
    ],
    [
        144, 137, 130, 124, 113, 107, 101, 95, 88, 82, 76, 70, 64, 57, 51, 45, 39, 33, 26, 15, 1,
    ],
    [
        152, 145, 138, 132, 123, 117, 111, 105, 98, 92, 86, 80, 74, 67, 61, 55, 49, 43, 36, 20, 1,
    ],
    [
        162, 155, 148, 142, 133, 127, 121, 115, 108, 102, 96, 90, 84, 77, 71, 65, 59, 53, 46, 30, 1,
    ],
    [
        172, 165, 158, 152, 143, 137, 131, 125, 118, 112, 106, 100, 94, 87, 81, 75, 69, 63, 56, 45,
        20,
    ],
    [
        200, 200, 200, 200, 200, 200, 200, 200, 198, 193, 188, 183, 178, 173, 168, 163, 158, 153,
        148, 129, 104,
    ],
];

/// Pulse cache index table (`(LM + 1) * 21 + band`, `LM = -1..=3`).
const CACHE_INDEX50: [i16; 105] = [
    -1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 41, 41, 41, 82, 82, 123, 164, 200, 222, 0, 0, 0, 0,
    0, 0, 0, 0, 41, 41, 41, 41, 123, 123, 123, 164, 164, 240, 266, 283, 295, 41, 41, 41, 41, 41,
    41, 41, 41, 123, 123, 123, 123, 240, 240, 240, 266, 266, 305, 318, 328, 336, 123, 123, 123,
    123, 123, 123, 123, 123, 240, 240, 240, 240, 305, 305, 305, 318, 318, 343, 351, 358, 364, 240,
    240, 240, 240, 240, 240, 240, 240, 305, 305, 305, 305, 343, 343, 343, 351, 351, 370, 376, 382,
    387,
];

/// Packed PVQ pulse-cost cache (1/8-bit units minus 1; entry 0 is max pseudo-pulse index).
const CACHE_BITS50: [u8; 392] = [
    40, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 7,
    7, 7, 7, 7, 7, 7, 7, 7, 7, 7, 40, 15, 23, 28, 31, 34, 36, 38, 39, 41, 42, 43, 44, 45, 46, 47,
    47, 49, 50, 51, 52, 53, 54, 55, 55, 57, 58, 59, 60, 61, 62, 63, 63, 65, 66, 67, 68, 69, 70, 71,
    71, 40, 20, 33, 41, 48, 53, 57, 61, 64, 66, 69, 71, 73, 75, 76, 78, 80, 82, 85, 87, 89, 91, 92,
    94, 96, 98, 101, 103, 105, 107, 108, 110, 112, 114, 117, 119, 121, 123, 124, 126, 128, 40, 23,
    39, 51, 60, 67, 73, 79, 83, 87, 91, 94, 97, 100, 102, 105, 107, 111, 115, 118, 121, 124, 126,
    129, 131, 135, 139, 142, 145, 148, 150, 153, 155, 159, 163, 166, 169, 172, 174, 177, 179, 35,
    28, 49, 65, 78, 89, 99, 107, 114, 120, 126, 132, 136, 141, 145, 149, 153, 159, 165, 171, 176,
    180, 185, 189, 192, 199, 205, 211, 216, 220, 225, 229, 232, 239, 245, 251, 21, 33, 58, 79, 97,
    112, 125, 137, 148, 157, 166, 174, 182, 189, 195, 201, 207, 217, 227, 235, 243, 251, 17, 35,
    63, 86, 106, 123, 139, 152, 165, 177, 187, 197, 206, 214, 222, 230, 237, 250, 25, 31, 55, 75,
    91, 105, 117, 128, 138, 146, 154, 161, 168, 174, 180, 185, 190, 200, 208, 215, 222, 229, 235,
    240, 245, 255, 16, 36, 65, 89, 110, 128, 144, 159, 173, 185, 196, 207, 217, 226, 234, 242, 250,
    11, 41, 74, 103, 128, 151, 172, 191, 209, 225, 241, 255, 9, 43, 79, 110, 138, 163, 186, 207,
    227, 246, 12, 39, 71, 99, 123, 144, 164, 182, 198, 214, 228, 241, 253, 9, 44, 81, 113, 142,
    168, 192, 214, 235, 255, 7, 49, 90, 127, 160, 191, 220, 247, 6, 51, 95, 134, 170, 203, 234, 7,
    47, 87, 123, 155, 184, 212, 237, 6, 52, 97, 137, 174, 208, 240, 5, 57, 106, 151, 192, 231, 5,
    59, 111, 158, 202, 243, 5, 55, 103, 147, 187, 224, 5, 60, 113, 161, 206, 248, 4, 65, 122, 175,
    224, 4, 67, 127, 182, 234,
];

/// Band maximum allocation caps (`index = 21 * (2 * LM + (C - 1)) + band`).
const CACHE_CAPS50: [u8; 168] = [
    224, 224, 224, 224, 224, 224, 224, 224, 160, 160, 160, 160, 185, 185, 185, 178, 178, 168, 134,
    61, 37, 224, 224, 224, 224, 224, 224, 224, 224, 240, 240, 240, 240, 207, 207, 207, 198, 198,
    183, 144, 66, 40, 160, 160, 160, 160, 160, 160, 160, 160, 185, 185, 185, 185, 193, 193, 193,
    183, 183, 172, 138, 64, 38, 240, 240, 240, 240, 240, 240, 240, 240, 207, 207, 207, 207, 204,
    204, 204, 193, 193, 180, 143, 66, 40, 185, 185, 185, 185, 185, 185, 185, 185, 193, 193, 193,
    193, 193, 193, 193, 183, 183, 172, 138, 65, 39, 207, 207, 207, 207, 207, 207, 207, 207, 204,
    204, 204, 204, 201, 201, 201, 188, 188, 176, 141, 66, 40, 193, 193, 193, 193, 193, 193, 193,
    193, 193, 193, 193, 193, 194, 194, 194, 184, 184, 173, 139, 65, 39, 204, 204, 204, 204, 204,
    204, 204, 204, 201, 201, 201, 201, 198, 198, 198, 187, 187, 175, 140, 66, 40,
];

/// Exact 120-sample low-overlap Vorbis window (`sin(pi/2 * sin^2(pi*(n+0.5)/240))`).
fn build_window120() -> [f32; OVERLAP] {
    let mut w = [0.0f32; OVERLAP];
    for (n, slot) in w.iter_mut().enumerate() {
        let s = (0.5 * PI * (n as f32 + 0.5) / (OVERLAP as f32)).sin();
        *slot = (0.5 * PI * s * s).sin();
    }
    w
}

#[inline]
fn ec_ilog(v: u32) -> i32 {
    (32 - v.leading_zeros()) as i32
}

#[inline]
fn frac_mul16(a: i32, b: i32) -> i32 {
    (16384 + a * b) >> 15
}

#[inline]
fn bitexact_cos(x: i32) -> i32 {
    let tmp = (4096 + x * x) >> 13;
    let x2 = tmp;
    let r = (32767 - x2) + frac_mul16(x2, -7651 + frac_mul16(x2, 8277 + frac_mul16(-626, x2)));
    1 + r
}

#[inline]
fn bitexact_log2tan(mut isin: i32, mut icos: i32) -> i32 {
    let lc = ec_ilog(icos as u32);
    let ls = ec_ilog(isin as u32);
    icos <<= 15 - lc;
    isin <<= 15 - ls;
    ((ls - lc) << 11) + frac_mul16(isin, frac_mul16(isin, -2597) + 7932)
        - frac_mul16(icos, frac_mul16(icos, -2597) + 7932)
}

#[inline]
fn isqrt32(mut val: u32) -> u32 {
    if val == 0 {
        return 0;
    }
    let mut g = 0u32;
    let mut bshift = (ec_ilog(val) - 1) >> 1;
    let mut b = 1u32 << bshift;
    while bshift >= 0 {
        let t = ((g << 1) + b) << bshift;
        if t <= val {
            g += b;
            val -= t;
        }
        b >>= 1;
        bshift -= 1;
    }
    g
}

#[inline]
fn celt_lcg_rand(seed: u32) -> u32 {
    seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223)
}

// ============================================================================
// 2. RFC 6716 §4.1 / §5.1 Bit-Exact Range Coder (Encoder & Decoder)
// ============================================================================

const EC_CODE_BITS: i32 = 32;
const EC_SYM_BITS: i32 = 8;
const EC_CODE_TOP: u32 = 1u32 << 31;
const EC_CODE_BOT: u32 = EC_CODE_TOP >> 8; // 1 << 23
const EC_CODE_SHIFT: i32 = EC_CODE_BITS - EC_SYM_BITS - 1; // 23
const EC_UINT_BITS: i32 = 8;

#[derive(Clone)]
struct RangeEncoder {
    buf: Vec<u8>,
    storage: usize,
    offs: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: i32,
    nbits_total: i32,
    val: u32,
    rng: u32,
    rem: i32,
    ext: u32,
    error: bool,
}

impl RangeEncoder {
    fn new(storage: usize) -> Self {
        Self {
            buf: vec![0u8; storage],
            storage,
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: EC_CODE_BITS + 1,
            val: 0,
            rng: EC_CODE_TOP,
            rem: -1,
            ext: 0,
            error: false,
        }
    }

    #[inline]
    fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng)
    }

    #[inline]
    fn tell_frac(&self) -> i32 {
        let nbits = self.nbits_total << BITRES;
        let mut l = ec_ilog(self.rng);
        let mut r = self.rng >> (l - 16);
        for _ in 0..3 {
            r = (r * r) >> 15;
            let b = (r >> 16) as i32;
            l = (l << 1) | b;
            r >>= b;
        }
        nbits - l
    }

    #[inline]
    fn write_byte(&mut self, byte: u8) {
        if self.offs + self.end_offs >= self.storage {
            self.error = true;
            return;
        }
        self.buf[self.offs] = byte;
        self.offs += 1;
    }

    #[inline]
    fn write_byte_at_end(&mut self, byte: u8) {
        if self.offs + self.end_offs >= self.storage {
            self.error = true;
            return;
        }
        self.end_offs += 1;
        self.buf[self.storage - self.end_offs] = byte;
    }

    fn carry_out(&mut self, c: i32) {
        if c != 0xFF {
            let carry = c >> EC_SYM_BITS;
            if self.rem >= 0 {
                self.write_byte(((self.rem + carry) & 0xFF) as u8);
            }
            if self.ext > 0 {
                let sym = ((0xFF + carry) & 0xFF) as u8;
                while self.ext > 0 {
                    self.write_byte(sym);
                    self.ext -= 1;
                }
            }
            self.rem = c & 0xFF;
        } else {
            self.ext += 1;
        }
    }

    #[inline]
    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.carry_out((self.val >> EC_CODE_SHIFT) as i32);
            self.val = (self.val << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            self.rng <<= EC_SYM_BITS;
            self.nbits_total += EC_SYM_BITS;
        }
    }

    fn encode(&mut self, fl: u32, fh: u32, ft: u32) {
        let r = self.rng / ft;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng - r * (ft - fl));
            self.rng = r * (fh - fl);
        } else {
            self.rng -= r * (ft - fh);
        }
        self.normalize();
    }

    fn encode_bin(&mut self, fl: u32, fh: u32, bits: u32) {
        let r = self.rng >> bits;
        let ft = 1u32 << bits;
        if fl > 0 {
            self.val = self.val.wrapping_add(self.rng - r * (ft - fl));
            self.rng = r * (fh - fl);
        } else {
            self.rng -= r * (ft - fh);
        }
        self.normalize();
    }

    fn enc_bit_logp(&mut self, val: i32, logp: u32) {
        let r = self.rng;
        let s = r >> logp;
        let l = r - s;
        if val != 0 {
            self.val = self.val.wrapping_add(l);
            self.rng = s;
        } else {
            self.rng = l;
        }
        self.normalize();
    }

    fn enc_icdf(&mut self, s: usize, icdf: &[u8], ftb: u32) {
        let r = self.rng >> ftb;
        if s > 0 {
            self.val = self.val.wrapping_add(self.rng - r * u32::from(icdf[s - 1]));
            self.rng = r * u32::from(icdf[s - 1] - icdf[s]);
        } else {
            self.rng -= r * u32::from(icdf[s]);
        }
        self.normalize();
    }

    fn enc_bits(&mut self, fl: u32, bits: u32) {
        let bits_i = bits as i32;
        if self.nend_bits + bits_i > 32 {
            while self.nend_bits >= EC_SYM_BITS {
                let b = (self.end_window & 0xFF) as u8;
                self.write_byte_at_end(b);
                self.end_window >>= EC_SYM_BITS;
                self.nend_bits -= EC_SYM_BITS;
            }
        }
        self.end_window |= fl << (self.nend_bits as u32);
        self.nend_bits += bits_i;
        self.nbits_total += bits_i;
    }

    fn enc_uint(&mut self, fl: u32, mut ft: u32) {
        debug_assert!(ft > 1);
        ft -= 1;
        let ftb = ec_ilog(ft);
        if ftb > EC_UINT_BITS {
            let rem_bits = (ftb - EC_UINT_BITS) as u32;
            let top_ft = (ft >> rem_bits) + 1;
            let top_fl = fl >> rem_bits;
            self.encode(top_fl, top_fl + 1, top_ft);
            self.enc_bits(fl & ((1u32 << rem_bits) - 1), rem_bits);
        } else {
            self.encode(fl, fl + 1, ft + 1);
        }
    }

    fn finish(mut self) -> Vec<u8> {
        let mut l = EC_CODE_BITS - ec_ilog(self.rng);
        let mut msk = (EC_CODE_TOP - 1) >> (l as u32);
        let mut end = self.val.wrapping_add(msk) & !msk;
        if (end | msk) >= self.val.wrapping_add(self.rng) {
            l += 1;
            msk >>= 1;
            end = self.val.wrapping_add(msk) & !msk;
        }
        while l > 0 {
            self.carry_out((end >> EC_CODE_SHIFT) as i32);
            end = (end << EC_SYM_BITS) & (EC_CODE_TOP - 1);
            l -= EC_SYM_BITS;
        }
        if self.rem >= 0 || self.ext > 0 {
            self.carry_out(0);
        }
        let mut window = self.end_window;
        let mut used = self.nend_bits;
        while used >= EC_SYM_BITS {
            self.write_byte_at_end((window & 0xFF) as u8);
            window >>= EC_SYM_BITS;
            used -= EC_SYM_BITS;
        }
        if !self.error {
            for b in &mut self.buf[self.offs..self.storage - self.end_offs] {
                *b = 0;
            }
            if used > 0 && self.end_offs < self.storage {
                let avail = -l;
                if self.offs + self.end_offs >= self.storage && avail < used {
                    if avail > 0 {
                        window &= (1u32 << (avail as u32)) - 1;
                    } else {
                        window = 0;
                    }
                }
                let idx = self.storage - self.end_offs - 1;
                self.buf[idx] |= (window & 0xFF) as u8;
            }
        }
        self.buf
    }
}

struct RangeDecoder<'a> {
    buf: &'a [u8],
    storage: usize,
    offs: usize,
    end_offs: usize,
    end_window: u32,
    nend_bits: i32,
    nbits_total: i32,
    val: u32,
    rng: u32,
    rem: i32,
}

impl<'a> RangeDecoder<'a> {
    fn new(buf: &'a [u8]) -> Self {
        let mut dec = Self {
            buf,
            storage: buf.len(),
            offs: 0,
            end_offs: 0,
            end_window: 0,
            nend_bits: 0,
            nbits_total: EC_CODE_BITS + 1 - ((EC_CODE_BITS - 7) / EC_SYM_BITS) * EC_SYM_BITS,
            val: 0,
            rng: 1u32 << 7,
            rem: 0,
        };
        let b0 = dec.read_byte() as i32;
        dec.rem = b0;
        dec.val = dec.rng - 1 - ((b0 >> 1) as u32);
        dec.normalize();
        dec
    }

    #[inline]
    fn tell(&self) -> i32 {
        self.nbits_total - ec_ilog(self.rng)
    }

    #[inline]
    fn tell_frac(&self) -> i32 {
        let nbits = self.nbits_total << BITRES;
        let mut l = ec_ilog(self.rng);
        let mut r = self.rng >> (l - 16);
        for _ in 0..3 {
            r = (r * r) >> 15;
            let b = (r >> 16) as i32;
            l = (l << 1) | b;
            r >>= b;
        }
        nbits - l
    }

    #[inline]
    fn read_byte(&mut self) -> u8 {
        if self.offs < self.storage {
            let b = self.buf[self.offs];
            self.offs += 1;
            b
        } else {
            0
        }
    }

    #[inline]
    fn read_byte_from_end(&mut self) -> u8 {
        if self.end_offs < self.storage {
            self.end_offs += 1;
            self.buf[self.storage - self.end_offs]
        } else {
            0
        }
    }

    #[inline]
    fn normalize(&mut self) {
        while self.rng <= EC_CODE_BOT {
            self.nbits_total += EC_SYM_BITS;
            self.rng <<= EC_SYM_BITS;
            let mut sym = self.rem;
            self.rem = self.read_byte() as i32;
            sym = ((sym << EC_SYM_BITS) | self.rem) >> 1;
            self.val = ((self.val << EC_SYM_BITS).wrapping_add((0xFF - (sym & 0xFF)) as u32))
                & (EC_CODE_TOP - 1);
        }
    }

    fn decode(&mut self, ft: u32) -> (u32, u32) {
        let ext = self.rng / ft;
        let s = self.val / ext;
        (ft - (s + 1).min(ft), ext)
    }

    fn decode_bin(&mut self, bits: u32) -> (u32, u32) {
        let ft = 1u32 << bits;
        let ext = self.rng >> bits;
        let s = self.val / ext;
        (ft - (s + 1).min(ft), ext)
    }

    fn dec_update(&mut self, fl: u32, fh: u32, ft: u32, ext: u32) {
        let s = ext * (ft - fh);
        self.val -= s;
        if fl > 0 {
            self.rng = ext * (fh - fl);
        } else {
            self.rng -= s;
        }
        self.normalize();
    }

    fn dec_bit_logp(&mut self, logp: u32) -> i32 {
        let r = self.rng;
        let d = self.val;
        let s = r >> logp;
        let ret = if d < s { 1 } else { 0 };
        if ret == 0 {
            self.val = d - s;
            self.rng = r - s;
        } else {
            self.rng = s;
        }
        self.normalize();
        ret
    }

    fn dec_icdf(&mut self, icdf: &[u8], ftb: u32) -> usize {
        let mut s = self.rng;
        let d = self.val;
        let r = s >> ftb;
        let mut ret = 0usize;
        loop {
            let t = s;
            s = r * u32::from(icdf[ret]);
            if d >= s {
                self.val = d - s;
                self.rng = t - s;
                self.normalize();
                return ret;
            }
            ret += 1;
            if ret >= icdf.len() {
                self.normalize();
                return icdf.len() - 1;
            }
        }
    }

    fn dec_bits(&mut self, bits: u32) -> u32 {
        let bits_i = bits as i32;
        while self.nend_bits < bits_i {
            let b = u32::from(self.read_byte_from_end());
            self.end_window |= b << (self.nend_bits as u32);
            self.nend_bits += EC_SYM_BITS;
        }
        let mask = if bits == 32 {
            u32::MAX
        } else {
            (1u32 << bits) - 1
        };
        let ret = self.end_window & mask;
        self.end_window >>= bits;
        self.nend_bits -= bits_i;
        self.nbits_total += bits_i;
        ret
    }

    fn dec_uint(&mut self, mut ft: u32) -> u32 {
        debug_assert!(ft > 1);
        ft -= 1;
        let ftb = ec_ilog(ft);
        if ftb > EC_UINT_BITS {
            let rem_bits = (ftb - EC_UINT_BITS) as u32;
            let top_ft = (ft >> rem_bits) + 1;
            let (top_t, ext) = self.decode(top_ft);
            self.dec_update(top_t, top_t + 1, top_ft, ext);
            let low = self.dec_bits(rem_bits);
            let t = (top_t << rem_bits) | low;
            t.min(ft)
        } else {
            let full_ft = ft + 1;
            let (t, ext) = self.decode(full_ft);
            self.dec_update(t, t + 1, full_ft, ext);
            t
        }
    }
}

/// Unified trait so shared RFC 6716 bit-allocation & recursive band splitting
/// execute bit-for-bit identically on encoder and decoder.
enum EcCtx<'a, 'b> {
    Enc(&'a mut RangeEncoder),
    Dec(&'a mut RangeDecoder<'b>),
}

impl<'a, 'b> EcCtx<'a, 'b> {
    fn is_encode(&self) -> bool {
        matches!(self, EcCtx::Enc(_))
    }

    fn tell_frac(&self) -> i32 {
        match self {
            EcCtx::Enc(e) => e.tell_frac(),
            EcCtx::Dec(d) => d.tell_frac(),
        }
    }

    fn bit_logp(&mut self, val: i32, logp: u32) -> i32 {
        match self {
            EcCtx::Enc(e) => {
                e.enc_bit_logp(val, logp);
                val
            }
            EcCtx::Dec(d) => d.dec_bit_logp(logp),
        }
    }

    fn uint(&mut self, val: u32, ft: u32) -> u32 {
        match self {
            EcCtx::Enc(e) => {
                e.enc_uint(val, ft);
                val
            }
            EcCtx::Dec(d) => d.dec_uint(ft),
        }
    }

    fn bits(&mut self, val: u32, bits: u32) -> u32 {
        match self {
            EcCtx::Enc(e) => {
                e.enc_bits(val, bits);
                val
            }
            EcCtx::Dec(d) => d.dec_bits(bits),
        }
    }
}

// ============================================================================
// 3. RFC 6716 Laplace Energy Coding & Coarse/Fine/Final Envelope Quantization
// ============================================================================

const LAPLACE_MINP: u32 = 1;
const LAPLACE_NMIN: u32 = 16;

#[inline]
fn laplace_get_freq1(fs0: u32, decay: i32) -> u32 {
    let ft = 32768u32 - LAPLACE_MINP * (2 * LAPLACE_NMIN) - fs0;
    ((ft as i64 * (16384 - decay) as i64) >> 15) as u32
}

fn ec_laplace_encode(enc: &mut RangeEncoder, value: &mut i32, mut fs: u32, decay: i32) {
    let mut fl = 0u32;
    let mut val = *value;
    if val != 0 {
        let neg = val < 0;
        let s: i32 = if neg { -1 } else { 0 };
        val = (val + s) ^ s;
        fl = fs;
        fs = laplace_get_freq1(fs, decay);
        let mut i = 1i32;
        while fs > 0 && i < val {
            fs *= 2;
            fl += fs + 2 * LAPLACE_MINP;
            fs = ((fs as i64 * decay as i64) >> 15) as u32;
            i += 1;
        }
        if fs == 0 {
            let mut ndi_max = (32768 - fl as i32 + LAPLACE_MINP as i32 - 1) as i32;
            ndi_max = (ndi_max - s) >> 1;
            let di = (val - i).min(ndi_max - 1);
            fl = (fl as i32 + (2 * di + 1 + s) * LAPLACE_MINP as i32) as u32;
            fs = LAPLACE_MINP.min(32768 - fl);
            *value = (i + di + s) ^ s;
        } else {
            fs += LAPLACE_MINP;
            if !neg {
                fl += fs;
            }
        }
    }
    enc.encode_bin(fl, fl + fs, 15);
}

fn ec_laplace_decode(dec: &mut RangeDecoder<'_>, mut fs: u32, decay: i32) -> i32 {
    let (fm, ext) = dec.decode_bin(15);
    let mut val = 0i32;
    let mut fl = 0u32;
    if fm >= fs {
        val += 1;
        fl = fs;
        fs = laplace_get_freq1(fs, decay) + LAPLACE_MINP;
        while fs > LAPLACE_MINP && fm >= fl + 2 * fs {
            fs *= 2;
            fl += fs;
            fs = (((fs - 2 * LAPLACE_MINP) as i64 * decay as i64) >> 15) as u32 + LAPLACE_MINP;
            val += 1;
        }
        if fs <= LAPLACE_MINP {
            let di = (fm - fl) >> 1;
            val += di as i32;
            fl += 2 * di * LAPLACE_MINP;
        }
        if fm < fl + fs {
            val = -val;
        } else {
            fl += fs;
        }
    }
    dec.dec_update(fl, (fl + fs).min(32768), 32768, ext);
    val
}

fn quant_coarse_energy(
    e_bands: &[f32],
    old_e_bands: &mut [f32],
    error: &mut [f32],
    budget: i32,
    enc: &mut RangeEncoder,
    channels: usize,
    intra: bool,
    nb_available_bytes: usize,
) {
    let tell0 = enc.tell();
    let use_intra = if tell0 + 3 <= budget {
        enc.enc_bit_logp(i32::from(intra), 3);
        intra
    } else {
        false
    };
    let (coef, beta) = if use_intra {
        (0.0f32, BETA_INTRA)
    } else {
        (PRED_COEF_LM3, BETA_COEF_LM3)
    };
    let prob_model = &E_PROB_MODEL_960[usize::from(use_intra)];
    let max_decay = 16.0f32.min(0.125 * nb_available_bytes as f32);
    let mut prev = [0.0f32; 2];

    for i in 0..NB_EBANDS {
        for c in 0..channels {
            let idx = c * NB_EBANDS + i;
            let x = e_bands[idx];
            let old_e = old_e_bands[idx].max(-9.0);
            let f = x - coef * old_e - prev[c];
            let mut qi = (f + 0.5).floor() as i32;
            let decay_bound = old_e_bands[idx].max(-28.0) - max_decay;
            if qi < 0 && x < decay_bound {
                qi += (decay_bound - x) as i32;
                if qi > 0 {
                    qi = 0;
                }
            }
            let tell = enc.tell();
            let bits_left = budget - tell - 3 * channels as i32 * (NB_EBANDS - i) as i32;
            if i != 0 && bits_left < 30 {
                if bits_left < 24 {
                    qi = qi.min(1);
                }
                if bits_left < 16 {
                    qi = qi.max(-1);
                }
            }
            if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                ec_laplace_encode(
                    enc,
                    &mut qi,
                    u32::from(prob_model[pi]) << 7,
                    i32::from(prob_model[pi + 1]) << 6,
                );
            } else if budget - tell >= 2 {
                qi = qi.clamp(-1, 1);
                let sym = ((2 * qi) ^ if qi < 0 { -1 } else { 0 }) as usize;
                enc.enc_icdf(sym, &SMALL_ENERGY_ICDF, 2);
            } else if budget - tell >= 1 {
                qi = qi.min(0);
                enc.enc_bit_logp(-qi, 1);
            } else {
                qi = -1;
            }
            error[idx] = f - qi as f32;
            let q = qi as f32;
            old_e_bands[idx] = coef * old_e + prev[c] + q;
            prev[c] = prev[c] + q - beta * q;
        }
    }
}

fn unquant_coarse_energy(
    old_e_bands: &mut [f32],
    intra: bool,
    dec: &mut RangeDecoder<'_>,
    channels: usize,
) {
    let (coef, beta) = if intra {
        (0.0f32, BETA_INTRA)
    } else {
        (PRED_COEF_LM3, BETA_COEF_LM3)
    };
    let prob_model = &E_PROB_MODEL_960[usize::from(intra)];
    let budget = (dec.storage * 8) as i32;
    let mut prev = [0.0f32; 2];

    for i in 0..NB_EBANDS {
        for c in 0..channels {
            let idx = c * NB_EBANDS + i;
            let tell = dec.tell();
            let qi = if budget - tell >= 15 {
                let pi = 2 * i.min(20);
                ec_laplace_decode(
                    dec,
                    u32::from(prob_model[pi]) << 7,
                    i32::from(prob_model[pi + 1]) << 6,
                )
            } else if budget - tell >= 2 {
                let s = dec.dec_icdf(&SMALL_ENERGY_ICDF, 2) as i32;
                (s >> 1) ^ -(s & 1)
            } else if budget - tell >= 1 {
                -dec.dec_bit_logp(1)
            } else {
                -1
            };
            let q = qi as f32;
            old_e_bands[idx] = old_e_bands[idx].max(-9.0);
            old_e_bands[idx] = coef * old_e_bands[idx] + prev[c] + q;
            prev[c] = prev[c] + q - beta * q;
        }
    }
}

fn quant_fine_energy(
    old_e_bands: &mut [f32],
    error: &mut [f32],
    fine_quant: &[i32; NB_EBANDS],
    enc: &mut RangeEncoder,
    channels: usize,
) {
    for i in 0..NB_EBANDS {
        let fq = fine_quant[i];
        if fq <= 0 {
            continue;
        }
        let frac = 1i32 << fq;
        for c in 0..channels {
            let idx = c * NB_EBANDS + i;
            let q2 = (((error[idx] + 0.5) * frac as f32).floor() as i32).clamp(0, frac - 1);
            enc.enc_bits(q2 as u32, fq as u32);
            let offset = (q2 as f32 + 0.5) * ((1 << (14 - fq)) as f32) * (1.0 / 16384.0) - 0.5;
            old_e_bands[idx] += offset;
            error[idx] -= offset;
        }
    }
}

fn unquant_fine_energy(
    old_e_bands: &mut [f32],
    fine_quant: &[i32; NB_EBANDS],
    dec: &mut RangeDecoder<'_>,
    channels: usize,
) {
    for i in 0..NB_EBANDS {
        let fq = fine_quant[i];
        if fq <= 0 {
            continue;
        }
        for c in 0..channels {
            let idx = c * NB_EBANDS + i;
            let q2 = dec.dec_bits(fq as u32) as i32;
            let offset = (q2 as f32 + 0.5) * ((1 << (14 - fq)) as f32) * (1.0 / 16384.0) - 0.5;
            old_e_bands[idx] += offset;
        }
    }
}

fn quant_energy_finalise(
    old_e_bands: &mut [f32],
    error: &[f32],
    fine_quant: &[i32; NB_EBANDS],
    fine_priority: &[i32; NB_EBANDS],
    mut bits_left: i32,
    enc: &mut RangeEncoder,
    channels: usize,
) {
    for prio in 0..2 {
        for i in 0..NB_EBANDS {
            if bits_left < channels as i32 {
                break;
            }
            if fine_quant[i] >= MAX_FINE_BITS || fine_priority[i] != prio {
                continue;
            }
            for c in 0..channels {
                let idx = c * NB_EBANDS + i;
                let q2 = i32::from(error[idx] >= 0.0);
                enc.enc_bits(q2 as u32, 1);
                let offset =
                    (q2 as f32 - 0.5) * ((1 << (14 - fine_quant[i] - 1)) as f32) * (1.0 / 16384.0);
                old_e_bands[idx] += offset;
                bits_left -= 1;
            }
        }
    }
}

fn unquant_energy_finalise(
    old_e_bands: &mut [f32],
    fine_quant: &[i32; NB_EBANDS],
    fine_priority: &[i32; NB_EBANDS],
    mut bits_left: i32,
    dec: &mut RangeDecoder<'_>,
    channels: usize,
) {
    for prio in 0..2 {
        for i in 0..NB_EBANDS {
            if bits_left < channels as i32 {
                break;
            }
            if fine_quant[i] >= MAX_FINE_BITS || fine_priority[i] != prio {
                continue;
            }
            for c in 0..channels {
                let idx = c * NB_EBANDS + i;
                let q2 = dec.dec_bits(1) as i32;
                let offset =
                    (q2 as f32 - 0.5) * ((1 << (14 - fine_quant[i] - 1)) as f32) * (1.0 / 16384.0);
                old_e_bands[idx] += offset;
                bits_left -= 1;
            }
        }
    }
}

// ============================================================================
// 4. RFC 6716 §4.3.3 Bit-Exact Allocation (`compute_allocation`)
// ============================================================================

#[inline]
fn get_pulses(i: i32) -> i32 {
    if i < 8 {
        i
    } else {
        (8 + (i & 7)) << ((i >> 3) - 1)
    }
}

#[inline]
fn pulse_cache_slice(band: usize, lm: i32) -> &'static [u8] {
    let idx = CACHE_INDEX50[(lm + 1) as usize * NB_EBANDS + band] as usize;
    &CACHE_BITS50[idx..]
}

#[inline]
fn bits2pulses(band: usize, lm: i32, bits: i32) -> i32 {
    let cache = pulse_cache_slice(band, lm);
    let mut lo = 0i32;
    let mut hi = i32::from(cache[0]);
    let target = bits - 1;
    for _ in 0..LOG_MAX_PSEUDO {
        let mid = (lo + hi + 1) >> 1;
        if i32::from(cache[mid as usize]) >= target {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    let lo_v = if lo == 0 {
        -1
    } else {
        i32::from(cache[lo as usize])
    };
    if target - lo_v <= i32::from(cache[hi as usize]) - target {
        lo
    } else {
        hi
    }
}

#[inline]
fn pulses2bits(band: usize, lm: i32, pulses: i32) -> i32 {
    if pulses == 0 {
        0
    } else {
        i32::from(pulse_cache_slice(band, lm)[pulses as usize]) + 1
    }
}

fn init_caps(channels: usize) -> [i32; NB_EBANDS] {
    let mut cap = [0i32; NB_EBANDS];
    let base = NB_EBANDS * (2 * LM_20MS + (channels - 1));
    for i in 0..NB_EBANDS {
        let n = (E_BANDS[i + 1] - E_BANDS[i]) << LM_20MS;
        cap[i] = ((i32::from(CACHE_CAPS50[base + i]) + 64) * channels as i32 * n as i32) >> 2;
    }
    cap
}

#[allow(clippy::too_many_arguments)]
fn compute_allocation(
    offsets: &[i32; NB_EBANDS],
    cap: &[i32; NB_EBANDS],
    alloc_trim: i32,
    intensity: &mut usize,
    dual_stereo: &mut i32,
    mut total: i32,
    balance_out: &mut i32,
    pulses: &mut [i32; NB_EBANDS],
    ebits: &mut [i32; NB_EBANDS],
    fine_priority: &mut [i32; NB_EBANDS],
    channels: usize,
    ec: &mut EcCtx<'_, '_>,
    prev_coded_bands: usize,
) -> usize {
    let start = 0usize;
    let end = NB_EBANDS;
    let c_i32 = channels as i32;
    let lm = LM_20MS as i32;
    let stereo = usize::from(channels > 1);

    total = total.max(0);
    let mut skip_start = start;
    let skip_rsv = if total >= (1 << BITRES) {
        1 << BITRES
    } else {
        0
    };
    total -= skip_rsv;

    let mut intensity_rsv = 0i32;
    let mut dual_stereo_rsv = 0i32;
    if channels == 2 {
        intensity_rsv = LOG2_FRAC_TABLE[end - start];
        if intensity_rsv > total {
            intensity_rsv = 0;
        } else {
            total -= intensity_rsv;
            dual_stereo_rsv = if total >= (1 << BITRES) {
                1 << BITRES
            } else {
                0
            };
            total -= dual_stereo_rsv;
        }
    }

    let mut thresh = [0i32; NB_EBANDS];
    let mut trim_offset = [0i32; NB_EBANDS];
    for j in start..end {
        let w0 = (E_BANDS[j + 1] - E_BANDS[j]) as i32;
        thresh[j] = (c_i32 << BITRES).max((3 * w0 << lm << BITRES) >> 4);
        trim_offset[j] =
            (c_i32 * w0 * (alloc_trim - 5 - lm) * (end - j - 1) as i32 * (1 << (lm + BITRES))) >> 6;
        if (w0 << lm) == 1 {
            trim_offset[j] -= c_i32 << BITRES;
        }
    }

    let mut lo = 1i32;
    let mut hi = (BAND_ALLOCATION.len() - 1) as i32;
    while lo <= hi {
        let mut done = false;
        let mut psum = 0i32;
        let mid = (lo + hi) >> 1;
        for j in (start..end).rev() {
            let n0 = (E_BANDS[j + 1] - E_BANDS[j]) as i32;
            let mut bitsj = (c_i32 * n0 * BAND_ALLOCATION[mid as usize][j] << lm) >> 2;
            if bitsj > 0 {
                bitsj = (bitsj + trim_offset[j]).max(0);
            }
            bitsj += offsets[j];
            if bitsj >= thresh[j] || done {
                done = true;
                psum += bitsj.min(cap[j]);
            } else if bitsj >= (c_i32 << BITRES) {
                psum += c_i32 << BITRES;
            }
        }
        if psum > total {
            hi = mid - 1;
        } else {
            lo = mid + 1;
        }
    }
    let hi_idx = lo as usize;
    let lo_idx = (lo - 1) as usize;

    let mut bits1 = [0i32; NB_EBANDS];
    let mut bits2 = [0i32; NB_EBANDS];
    for j in start..end {
        let n0 = (E_BANDS[j + 1] - E_BANDS[j]) as i32;
        let mut b1 = (c_i32 * n0 * BAND_ALLOCATION[lo_idx][j] << lm) >> 2;
        let mut b2 = if hi_idx >= BAND_ALLOCATION.len() {
            cap[j]
        } else {
            (c_i32 * n0 * BAND_ALLOCATION[hi_idx][j] << lm) >> 2
        };
        if b1 > 0 {
            b1 = (b1 + trim_offset[j]).max(0);
        }
        if b2 > 0 {
            b2 = (b2 + trim_offset[j]).max(0);
        }
        if lo_idx > 0 {
            b1 += offsets[j];
        }
        b2 += offsets[j];
        if offsets[j] > 0 {
            skip_start = j;
        }
        bits1[j] = b1;
        bits2[j] = (b2 - b1).max(0);
    }

    // interp_bits2pulses (exact RFC 6716 §4.3.3)
    let alloc_floor = c_i32 << BITRES;
    let log_m = lm << BITRES;
    let mut ilo = 0i32;
    let mut ihi = 1i32 << ALLOC_STEPS;
    for _ in 0..ALLOC_STEPS {
        let mid = (ilo + ihi) >> 1;
        let mut psum = 0i32;
        let mut done = false;
        for j in (start..end).rev() {
            let tmp = bits1[j] + ((mid * bits2[j]) >> ALLOC_STEPS);
            if tmp >= thresh[j] || done {
                done = true;
                psum += tmp.min(cap[j]);
            } else if tmp >= alloc_floor {
                psum += alloc_floor;
            }
        }
        if psum > total {
            ihi = mid;
        } else {
            ilo = mid;
        }
    }

    let mut psum = 0i32;
    let mut done = false;
    for j in (start..end).rev() {
        let mut tmp = bits1[j] + ((ilo * bits2[j]) >> ALLOC_STEPS);
        if tmp < thresh[j] && !done {
            tmp = if tmp >= alloc_floor { alloc_floor } else { 0 };
        } else {
            done = true;
        }
        tmp = tmp.min(cap[j]);
        pulses[j] = tmp;
        psum += tmp;
    }

    // Decide which high bands to skip working backwards.
    let mut coded_bands = end;
    loop {
        let j = coded_bands - 1;
        if j <= skip_start {
            total += skip_rsv;
            break;
        }
        let mut left = total - psum;
        let span = (E_BANDS[coded_bands] - E_BANDS[start]) as i32;
        let percoeff = left / span;
        left -= span * percoeff;
        let rem = (left - (E_BANDS[j] - E_BANDS[start]) as i32).max(0);
        let band_width = (E_BANDS[coded_bands] - E_BANDS[j]) as i32;
        let mut band_bits = pulses[j] + percoeff * band_width + rem;

        if band_bits >= thresh[j].max(alloc_floor + (1 << BITRES)) {
            let keep = if ec.is_encode() {
                let thresh_num = if j < prev_coded_bands { 7 } else { 9 };
                let stop_skip = band_bits > ((thresh_num * band_width << lm << BITRES) >> 4);
                ec.bit_logp(i32::from(stop_skip), 1) != 0
            } else {
                ec.bit_logp(0, 1) != 0
            };
            if keep {
                break;
            }
            psum += 1 << BITRES;
            band_bits -= 1 << BITRES;
        }
        psum -= pulses[j] + intensity_rsv;
        if intensity_rsv > 0 {
            intensity_rsv = LOG2_FRAC_TABLE[j - start];
        }
        psum += intensity_rsv;
        if band_bits >= alloc_floor {
            psum += alloc_floor;
            pulses[j] = alloc_floor;
        } else {
            pulses[j] = 0;
        }
        coded_bands -= 1;
    }

    if intensity_rsv > 0 {
        if ec.is_encode() {
            *intensity = (*intensity).min(coded_bands);
            ec.uint(
                (*intensity - start) as u32,
                (coded_bands + 1 - start) as u32,
            );
        } else {
            *intensity = start + ec.uint(0, (coded_bands + 1 - start) as u32) as usize;
        }
    } else {
        *intensity = 0;
    }
    if *intensity <= start {
        total += dual_stereo_rsv;
        dual_stereo_rsv = 0;
    }
    if dual_stereo_rsv > 0 {
        if ec.is_encode() {
            ec.bit_logp(*dual_stereo, 1);
        } else {
            *dual_stereo = ec.bit_logp(0, 1);
        }
    } else {
        *dual_stereo = 0;
    }

    // Distribute remaining bits across coded bands.
    let mut left = total - psum;
    let span = (E_BANDS[coded_bands] - E_BANDS[start]) as i32;
    let percoeff = left / span;
    left -= span * percoeff;
    for j in start..coded_bands {
        pulses[j] += percoeff * (E_BANDS[j + 1] - E_BANDS[j]) as i32;
    }
    for j in start..coded_bands {
        let tmp = left.min((E_BANDS[j + 1] - E_BANDS[j]) as i32);
        pulses[j] += tmp;
        left -= tmp;
    }

    let mut balance = 0i32;
    for j in start..coded_bands {
        let n0 = (E_BANDS[j + 1] - E_BANDS[j]) as i32;
        let n = n0 << lm;
        pulses[j] += balance;
        let mut excess;
        if n > 1 {
            excess = (pulses[j] - cap[j]).max(0);
            pulses[j] -= excess;
            let extra_dof =
                i32::from(channels == 2 && n > 2 && *dual_stereo == 0 && j < *intensity);
            let den = c_i32 * n + extra_dof;
            let nc_log_n = den * (LOG_N400[j] + log_m);
            let mut offset = (nc_log_n >> 1) - den * FINE_OFFSET;
            if n == 2 {
                offset += (den << BITRES) >> 2;
            }
            if pulses[j] + offset < (den * 2 << BITRES) {
                offset += nc_log_n >> 2;
            } else if pulses[j] + offset < (den * 3 << BITRES) {
                offset += nc_log_n >> 3;
            }
            ebits[j] = ((pulses[j] + offset + (den << (BITRES - 1))) / (den << BITRES)).max(0);
            if c_i32 * ebits[j] > (pulses[j] >> BITRES) {
                ebits[j] = pulses[j] >> stereo >> BITRES;
            }
            ebits[j] = ebits[j].min(MAX_FINE_BITS);
            fine_priority[j] = i32::from(ebits[j] * (den << BITRES) >= pulses[j] + offset);
            pulses[j] -= (c_i32 * ebits[j]) << BITRES;
        } else {
            excess = (pulses[j] - (c_i32 << BITRES)).max(0);
            pulses[j] -= excess;
            ebits[j] = 0;
            fine_priority[j] = 1;
        }
        if excess > 0 {
            let extra_fine = (excess >> (stereo as i32 + BITRES)).min(MAX_FINE_BITS - ebits[j]);
            ebits[j] += extra_fine;
            let extra_bits = (extra_fine * c_i32) << BITRES;
            fine_priority[j] = i32::from(extra_bits >= excess - balance);
            excess -= extra_bits;
        }
        balance = excess;
    }
    *balance_out = balance;

    for j in coded_bands..end {
        ebits[j] = pulses[j] >> stereo >> BITRES;
        pulses[j] = 0;
        fine_priority[j] = i32::from(ebits[j] < 1);
    }
    coded_bands
}

// ============================================================================
// 5. RFC 6716 §4.3.4 PVQ Combinatorics (`U(N,K)`), Rotation & Band Splitting
// ============================================================================

#[inline]
fn unext(u: &mut [u32]) {
    if u.len() <= 2 {
        return;
    }
    let mut prev_old = u[1];
    u[1] = 1;
    for j in 2..u.len() {
        let cur_old = u[j];
        u[j] = cur_old + u[j - 1] + prev_old;
        prev_old = cur_old;
    }
}

#[inline]
fn uprev(u: &mut [u32]) {
    if u.len() <= 2 {
        return;
    }
    let mut prev_new = u[1];
    u[1] = 1;
    for j in 2..u.len() {
        let cur_new = u[j];
        u[j] = cur_new - prev_new - u[j - 1];
        prev_new = cur_new;
    }
}

fn encode_pulses(y: &[i32], k_total: usize, enc: &mut RangeEncoder) {
    let n = y.len();
    debug_assert!(n >= 2 && k_total >= 1);
    let mut u = vec![0u32; k_total + 2];
    for k in 1..=k_total + 1 {
        u[k] = (2 * k - 1) as u32;
    }
    let mut k = y[n - 1].unsigned_abs() as usize;
    let mut idx = u32::from(y[n - 1] < 0);
    let mut j = n - 2;
    idx += u[k];
    k += y[j].unsigned_abs() as usize;
    if y[j] < 0 {
        idx += u[k + 1];
    }
    while j > 0 {
        j -= 1;
        unext(&mut u);
        idx += u[k];
        k += y[j].unsigned_abs() as usize;
        if y[j] < 0 {
            idx += u[k + 1];
        }
    }
    let nc = u[k] + u[k + 1];
    enc.enc_uint(idx, nc);
}

fn decode_pulses(y: &mut [i32], k_total: usize, dec: &mut RangeDecoder<'_>) {
    let n = y.len();
    debug_assert!(n >= 2 && k_total >= 1);
    let mut u = vec![0u32; k_total + 2];
    for k in 1..=k_total + 1 {
        u[k] = (2 * k - 1) as u32;
    }
    for _ in 2..n {
        unext(&mut u);
    }
    let nc = u[k_total] + u[k_total + 1];
    let mut idx = dec.dec_uint(nc);
    let mut k = k_total;
    for (j, slot) in y.iter_mut().enumerate() {
        let p = u[k + 1];
        let neg = idx >= p;
        if neg {
            idx -= p;
        }
        let k0 = k;
        let mut pp = u[k];
        while pp > idx {
            k -= 1;
            pp = u[k];
        }
        idx -= pp;
        let mag = (k0 - k) as i32;
        *slot = if neg { -mag } else { mag };
        if j + 1 < n {
            uprev(&mut u[..k + 2]);
        }
    }
}

fn exp_rotation1(x: &mut [f32], stride: usize, c: f32, s: f32) {
    let len = x.len();
    if len <= stride {
        return;
    }
    for i in 0..(len - stride) {
        let x1 = x[i];
        let x2 = x[i + stride];
        x[i + stride] = c * x2 + s * x1;
        x[i] = c * x1 - s * x2;
    }
    if len > 2 * stride {
        for i in (0..=(len - 2 * stride - 1)).rev() {
            let x1 = x[i];
            let x2 = x[i + stride];
            x[i + stride] = c * x2 + s * x1;
            x[i] = c * x1 - s * x2;
        }
    }
}

fn exp_rotation(x: &mut [f32], dir: i32, stride: usize, k: usize, spread: usize) {
    const SPREAD_FACTOR: [usize; 3] = [15, 10, 5];
    let len = x.len();
    if 2 * k >= len || spread == 0 {
        return;
    }
    let factor = SPREAD_FACTOR[(spread - 1).min(2)];
    let gain = (len as f32) / ((len + factor * k) as f32);
    let theta = 0.5 * gain * gain;
    let c = (0.5 * PI * theta).cos();
    let s = (0.5 * PI * (1.0 - theta)).cos();

    let mut stride2 = 0usize;
    if len >= 8 * stride {
        stride2 = 1;
        while (stride2 * stride2 + stride2) * stride + (stride >> 2) < len {
            stride2 += 1;
        }
    }
    let sub_len = len / stride;
    for i in 0..stride {
        let slice = &mut x[i * sub_len..(i + 1) * sub_len];
        if dir < 0 {
            if stride2 > 0 {
                exp_rotation1(slice, stride2, s, c);
            }
            exp_rotation1(slice, 1, c, s);
        } else {
            exp_rotation1(slice, 1, c, -s);
            if stride2 > 0 {
                exp_rotation1(slice, stride2, s, -c);
            }
        }
    }
}

fn renormalise_vector(x: &mut [f32], gain: f32) {
    let e: f32 = x.iter().map(|&v| v * v).sum::<f32>() + 1e-15;
    let g = gain / e.sqrt();
    for v in x.iter_mut() {
        *v *= g;
    }
}

fn alg_quant(
    x: &mut [f32],
    k: usize,
    spread: usize,
    b_blocks: usize,
    enc: &mut RangeEncoder,
    gain: f32,
) -> u32 {
    let n = x.len();
    exp_rotation(x, 1, b_blocks, k, spread);

    let mut signx = vec![1i32; n];
    let mut ax = vec![0.0f32; n];
    let mut sum = 0.0f32;
    for j in 0..n {
        if x[j] >= 0.0 {
            signx[j] = 1;
            ax[j] = x[j];
        } else {
            signx[j] = -1;
            ax[j] = -x[j];
        }
        sum += ax[j];
    }

    let mut iy = vec![0i32; n];
    let mut y = vec![0.0f32; n];
    let mut xy = 0.0f32;
    let mut yy = 0.0f32;
    let mut pulses_left = k;

    if k > (n >> 1) {
        if !(sum > 1e-15 && sum < 64.0) {
            ax.fill(0.0);
            ax[0] = 1.0;
            sum = 1.0;
        }
        let rcp = ((k - 1) as f32) / sum;
        for j in 0..n {
            let p = (rcp * ax[j]).floor() as i32;
            iy[j] = p;
            let pf = p as f32;
            yy += pf * pf;
            xy += ax[j] * pf;
            y[j] = 2.0 * pf;
            pulses_left = pulses_left.saturating_sub(p as usize);
        }
    }
    if pulses_left > n + 3 {
        let pf = pulses_left as f32;
        yy += pf * pf + pf * y[0];
        iy[0] += pulses_left as i32;
        pulses_left = 0;
    }

    for _ in 0..pulses_left {
        yy += 1.0;
        let mut best_id = 0usize;
        let mut best_num = -1e30f32;
        let mut best_den = 1.0f32;
        for j in 0..n {
            let rxy = xy + ax[j];
            let ryy = yy + y[j];
            let num = rxy * rxy;
            if best_den * num > ryy * best_num {
                best_den = ryy;
                best_num = num;
                best_id = j;
            }
        }
        xy += ax[best_id];
        yy += y[best_id];
        y[best_id] += 2.0;
        iy[best_id] += 1;
    }

    for j in 0..n {
        if signx[j] < 0 {
            iy[j] = -iy[j];
        }
    }
    encode_pulses(&iy, k, enc);

    // Resynthesize quantized vector so folding / stereo_merge match decoder identically.
    let mut ryy_sum = 0.0f32;
    for &p in &iy {
        ryy_sum += (p as f32) * (p as f32);
    }
    let scale = gain / (ryy_sum + 1e-15).sqrt();
    for j in 0..n {
        x[j] = (iy[j] as f32) * scale;
    }
    exp_rotation(x, -1, b_blocks, k, spread);
    extract_collapse_mask(&iy, b_blocks)
}

fn alg_unquant(
    x: &mut [f32],
    k: usize,
    spread: usize,
    b_blocks: usize,
    dec: &mut RangeDecoder<'_>,
    gain: f32,
) -> u32 {
    let n = x.len();
    let mut iy = vec![0i32; n];
    decode_pulses(&mut iy, k, dec);
    let mut ryy_sum = 0.0f32;
    for &p in &iy {
        ryy_sum += (p as f32) * (p as f32);
    }
    let scale = gain / (ryy_sum + 1e-15).sqrt();
    for j in 0..n {
        x[j] = (iy[j] as f32) * scale;
    }
    exp_rotation(x, -1, b_blocks, k, spread);
    extract_collapse_mask(&iy, b_blocks)
}

fn extract_collapse_mask(iy: &[i32], b_blocks: usize) -> u32 {
    if b_blocks <= 1 {
        return 1;
    }
    let n0 = iy.len() / b_blocks;
    let mut mask = 0u32;
    for i in 0..b_blocks {
        for j in 0..n0 {
            if iy[i * n0 + j] != 0 {
                mask |= 1u32 << i;
                break;
            }
        }
    }
    mask
}

fn compute_qn(n: usize, b: i32, offset: i32, pulse_cap: i32, stereo: bool) -> i32 {
    const EXP2_TABLE8: [i32; 8] = [16384, 17866, 19483, 21247, 23170, 25267, 27554, 30048];
    let mut n2 = (2 * n as i32) - 1;
    if stereo && n == 2 {
        n2 -= 1;
    }
    let mut qb = (b - pulse_cap - (4 << BITRES)).min((b + n2 * offset) / n2);
    qb = qb.min(8 << BITRES);
    if qb < (1 << (BITRES - 1)) {
        1
    } else {
        let qn = EXP2_TABLE8[(qb & 7) as usize] >> (14 - (qb >> BITRES));
        ((qn + 1) >> 1) << 1
    }
}

fn stereo_itheta(x: &[f32], y: &[f32], stereo: bool) -> i32 {
    let mut emid = 1e-15f32;
    let mut eside = 1e-15f32;
    if stereo {
        for (&a, &b) in x.iter().zip(y.iter()) {
            let m = a + b;
            let s = a - b;
            emid += m * m;
            eside += s * s;
        }
    } else {
        for (&a, &b) in x.iter().zip(y.iter()) {
            emid += a * a;
            eside += b * b;
        }
    }
    let mid = emid.sqrt();
    let side = eside.sqrt();
    let angle = side.atan2(mid) * (16384.0 / (0.5 * PI));
    (angle + 0.5).floor().clamp(0.0, 16384.0) as i32
}

fn stereo_split(x: &mut [f32], y: &mut [f32]) {
    const INV_SQRT2: f32 = 0.70710678;
    for (a, b) in x.iter_mut().zip(y.iter_mut()) {
        let l = INV_SQRT2 * *a;
        let r = INV_SQRT2 * *b;
        *a = l + r;
        *b = r - l;
    }
}

fn stereo_merge(x: &mut [f32], y: &mut [f32], mid: f32) {
    let mut xp = 0.0f32;
    let mut side = 0.0f32;
    for (&a, &b) in x.iter().zip(y.iter()) {
        xp += a * b;
        side += b * b;
    }
    xp *= mid;
    let mid2 = mid;
    let el = mid2 * mid2 + side - 2.0 * xp;
    let er = mid2 * mid2 + side + 2.0 * xp;
    if er < 6e-4 || el < 6e-4 {
        y.copy_from_slice(x);
        return;
    }
    let lgain = 1.0 / el.sqrt();
    let rgain = 1.0 / er.sqrt();
    for (a, b) in x.iter_mut().zip(y.iter_mut()) {
        let l = mid * *a;
        let r = *b;
        *a = lgain * (l - r);
        *b = rgain * (l + r);
    }
}

fn intensity_stereo(x: &mut [f32], y: &[f32], left_e: f32, right_e: f32) {
    let norm = 1e-15 + (1e-15 + left_e * left_e + right_e * right_e).sqrt();
    let a1 = left_e / norm;
    let a2 = right_e / norm;
    for (a, &b) in x.iter_mut().zip(y.iter()) {
        *a = a1 * *a + a2 * b;
    }
}

#[allow(clippy::too_many_arguments)]
fn quant_band(
    band: usize,
    x: &mut [f32],
    mut y: Option<&mut [f32]>,
    mut b: i32,
    spread: usize,
    mut b_blocks: usize,
    intensity: usize,
    lowband: Option<&[f32]>,
    ec: &mut EcCtx<'_, '_>,
    remaining_bits: &mut i32,
    mut lm: i32,
    mut lowband_out: Option<&mut [f32]>,
    band_e_lr: Option<(f32, f32)>,
    level: usize,
    seed: &mut u32,
    gain: f32,
    mut fill: u32,
) -> u32 {
    let n0 = x.len();
    let stereo = y.is_some();
    let mut split = stereo;
    let mut inv = false;
    let mut mid = 0.0f32;
    let mut cm = 0u32;
    let b0 = b_blocks;

    // Special case: 1-bin band.
    if n0 == 1 {
        let channels = 1 + usize::from(stereo);
        for c in 0..channels {
            let slot = if c == 0 {
                &mut x[0]
            } else {
                &mut y.as_mut().unwrap()[0]
            };
            let mut sign = 0u32;
            if *remaining_bits >= (1 << BITRES) {
                sign = if ec.is_encode() {
                    ec.bits(u32::from(*slot < 0.0), 1)
                } else {
                    ec.bits(0, 1)
                };
                *remaining_bits -= 1 << BITRES;
            }
            *slot = if sign != 0 { -1.0 } else { 1.0 };
        }
        if let Some(lo) = lowband_out {
            lo[0] = x[0];
        }
        return 1;
    }

    // Decide whether a mono/sub-band exceeds 32-bit PVQ capacity and must split.
    let cache = pulse_cache_slice(band, lm);
    let do_mono_split =
        !stereo && lm != -1 && b > i32::from(cache[cache[0] as usize]) + 12 && n0 > 2;
    if do_mono_split {
        split = true;
        lm -= 1;
        if b_blocks == 1 {
            fill = (fill & 1) | (fill << 1);
        }
        b_blocks = (b_blocks + 1) >> 1;
    }

    if split {
        let sub_n = if do_mono_split { n0 >> 1 } else { n0 };
        let pulse_cap = LOG_N400[band] + lm * (1 << BITRES);
        let offset = (pulse_cap >> 1)
            - if stereo && sub_n == 2 {
                QTHETA_OFFSET_TWOPHASE
            } else {
                QTHETA_OFFSET
            };
        let mut qn = compute_qn(sub_n, b, offset, pulse_cap, stereo);
        if stereo && band >= intensity {
            qn = 1;
        }

        let mut itheta = if ec.is_encode() {
            if do_mono_split {
                let (xa, xb) = x.split_at(sub_n);
                stereo_itheta(xa, xb, false)
            } else {
                stereo_itheta(x, y.as_deref().unwrap(), true)
            }
        } else {
            0
        };

        let tell = ec.tell_frac();
        if qn != 1 {
            if ec.is_encode() {
                itheta = (itheta * qn + 8192) >> 14;
            }
            if stereo && sub_n > 2 {
                let p0 = 3i32;
                let x0 = qn / 2;
                let ft = (p0 * (x0 + 1) + x0) as u32;
                match ec {
                    EcCtx::Enc(e) => {
                        let fl = if itheta <= x0 {
                            p0 * itheta
                        } else {
                            (itheta - 1 - x0) + (x0 + 1) * p0
                        } as u32;
                        let fh = if itheta <= x0 {
                            p0 * (itheta + 1)
                        } else {
                            (itheta - x0) + (x0 + 1) * p0
                        } as u32;
                        e.encode(fl, fh, ft);
                    }
                    EcCtx::Dec(d) => {
                        let (fs, ext) = d.decode(ft);
                        let fs_i = fs as i32;
                        let xv = if fs_i < (x0 + 1) * p0 {
                            fs_i / p0
                        } else {
                            x0 + 1 + (fs_i - (x0 + 1) * p0)
                        };
                        let fl = if xv <= x0 {
                            p0 * xv
                        } else {
                            (xv - 1 - x0) + (x0 + 1) * p0
                        } as u32;
                        let fh = if xv <= x0 {
                            p0 * (xv + 1)
                        } else {
                            (xv - x0) + (x0 + 1) * p0
                        } as u32;
                        d.dec_update(fl, fh, ft, ext);
                        itheta = xv;
                    }
                }
            } else if b0 > 1 || stereo {
                itheta = ec.uint(itheta as u32, (qn + 1) as u32) as i32;
            } else {
                let ft = (((qn >> 1) + 1) * ((qn >> 1) + 1)) as u32;
                match ec {
                    EcCtx::Enc(e) => {
                        let fs = if itheta <= (qn >> 1) {
                            itheta + 1
                        } else {
                            qn + 1 - itheta
                        };
                        let fl = if itheta <= (qn >> 1) {
                            (itheta * (itheta + 1)) >> 1
                        } else {
                            ft as i32 - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1)
                        };
                        e.encode(fl as u32, (fl + fs) as u32, ft);
                    }
                    EcCtx::Dec(d) => {
                        let (fm, ext) = d.decode(ft);
                        let half_tri = (((qn >> 1) * ((qn >> 1) + 1)) >> 1) as u32;
                        let (fl, fs);
                        if fm < half_tri {
                            itheta = ((isqrt32(8 * fm + 1) - 1) >> 1) as i32;
                            fs = itheta + 1;
                            fl = (itheta * (itheta + 1)) >> 1;
                        } else {
                            itheta = ((2 * (qn + 1) as u32 - isqrt32(8 * (ft - fm - 1) + 1)) >> 1)
                                as i32;
                            fs = qn + 1 - itheta;
                            fl = ft as i32 - (((qn + 1 - itheta) * (qn + 2 - itheta)) >> 1);
                        }
                        d.dec_update(fl as u32, (fl + fs) as u32, ft, ext);
                    }
                }
            }
            itheta = (itheta * 16384) / qn;
            if ec.is_encode() && stereo {
                let y_ref = y.as_deref_mut().unwrap();
                if itheta == 0 {
                    let (le, re) = band_e_lr.unwrap_or((1.0, 1.0));
                    intensity_stereo(x, y_ref, le, re);
                } else {
                    stereo_split(x, y_ref);
                }
            }
        } else if stereo {
            if ec.is_encode() {
                inv = itheta > 8192;
                let y_ref = y.as_deref_mut().unwrap();
                if inv {
                    for v in y_ref.iter_mut() {
                        *v = -*v;
                    }
                }
                let (le, re) = band_e_lr.unwrap_or((1.0, 1.0));
                intensity_stereo(x, y_ref, le, re);
            }
            if b > (2 << BITRES) && *remaining_bits > (2 << BITRES) {
                inv = ec.bit_logp(i32::from(inv), 2) != 0;
            } else {
                inv = false;
            }
            itheta = 0;
        }

        let qalloc = ec.tell_frac() - tell;
        b -= qalloc;

        let orig_fill = fill;
        let (imid, iside, mut delta) = if itheta == 0 {
            fill &= (1u32 << b_blocks) - 1;
            (32767, 0, -16384)
        } else if itheta == 16384 {
            fill &= ((1u32 << b_blocks) - 1) << b_blocks;
            (0, 32767, 16384)
        } else {
            let im = bitexact_cos(itheta);
            let is = bitexact_cos(16384 - itheta);
            let d = frac_mul16((sub_n as i32 - 1) << 7, bitexact_log2tan(is, im));
            (im, is, d)
        };
        mid = imid as f32 * (1.0 / 32768.0);
        let side = iside as f32 * (1.0 / 32768.0);

        if sub_n == 2 && stereo {
            let y_ref = y.as_deref_mut().unwrap();
            let sbits = if itheta != 0 && itheta != 16384 {
                1 << BITRES
            } else {
                0
            };
            let mbits = b - sbits;
            let c_swap = itheta > 8192;
            *remaining_bits -= qalloc + sbits;
            let (x2, y2): (&mut [f32], &mut [f32]) = if c_swap {
                (y_ref, &mut *x)
            } else {
                (&mut *x, y_ref)
            };
            let mut sign = 0u32;
            if sbits > 0 {
                sign = if ec.is_encode() {
                    ec.bits(u32::from(x2[0] * y2[1] - x2[1] * y2[0] < 0.0), 1)
                } else {
                    ec.bits(0, 1)
                };
            }
            let sgn = (1 - 2 * sign as i32) as f32;
            cm = quant_band(
                band,
                x2,
                None,
                mbits,
                spread,
                b_blocks,
                intensity,
                lowband,
                ec,
                remaining_bits,
                lm,
                lowband_out.as_deref_mut(),
                None,
                level,
                seed,
                gain,
                orig_fill,
            );
            y2[0] = -sgn * x2[1];
            y2[1] = sgn * x2[0];
            // Unswap reference to apply mid/side merge on X and Y
            let (xr, yr) = if c_swap { (y2, x2) } else { (x2, y2) };
            xr[0] *= mid;
            xr[1] *= mid;
            yr[0] *= side;
            yr[1] *= side;
            let t0 = xr[0];
            xr[0] = t0 - yr[0];
            yr[0] = t0 + yr[0];
            let t1 = xr[1];
            xr[1] = t1 - yr[1];
            yr[1] = t1 + yr[1];
        } else {
            if b0 > 1 && !stereo && (itheta & 0x3FFF) != 0 {
                if itheta > 8192 {
                    delta -= delta >> (4 - lm);
                } else {
                    delta = (delta + ((sub_n as i32) << BITRES >> (5 - lm))).min(0);
                }
            }
            let mut mbits = ((b - delta) / 2).clamp(0, b);
            let mut sbits = b - mbits;
            *remaining_bits -= qalloc;

            let next_lowband2 = if !stereo {
                lowband.map(|lb| &lb[sub_n..])
            } else {
                None
            };
            let next_lowband1 = lowband.map(|lb| &lb[..sub_n]);
            let next_level = if stereo { 0 } else { level + 1 };

            let (x_part, y_part): (&mut [f32], &mut [f32]) = if do_mono_split {
                x.split_at_mut(sub_n)
            } else {
                (&mut *x, y.as_deref_mut().unwrap())
            };
            let shift_cm = if stereo { 0 } else { b0 >> 1 };
            let next_lo_x = if stereo {
                lowband_out.as_deref_mut()
            } else {
                None
            };
            let mid_gain = if stereo { 1.0 } else { gain * mid };
            let side_gain = gain * side;

            let rebalance_start = *remaining_bits;
            if mbits >= sbits {
                cm = quant_band(
                    band,
                    x_part,
                    None,
                    mbits,
                    spread,
                    b_blocks,
                    intensity,
                    next_lowband1,
                    ec,
                    remaining_bits,
                    lm,
                    next_lo_x,
                    None,
                    next_level,
                    seed,
                    mid_gain,
                    fill,
                );
                let reb = mbits - (rebalance_start - *remaining_bits);
                if reb > (3 << BITRES) && itheta != 0 {
                    sbits += reb - (3 << BITRES);
                }
                cm |= quant_band(
                    band,
                    y_part,
                    None,
                    sbits,
                    spread,
                    b_blocks,
                    intensity,
                    next_lowband2,
                    ec,
                    remaining_bits,
                    lm,
                    None,
                    None,
                    next_level,
                    seed,
                    side_gain,
                    fill >> b_blocks,
                ) << shift_cm;
            } else {
                cm = quant_band(
                    band,
                    y_part,
                    None,
                    sbits,
                    spread,
                    b_blocks,
                    intensity,
                    next_lowband2,
                    ec,
                    remaining_bits,
                    lm,
                    None,
                    None,
                    next_level,
                    seed,
                    side_gain,
                    fill >> b_blocks,
                ) << shift_cm;
                let reb = sbits - (rebalance_start - *remaining_bits);
                if reb > (3 << BITRES) && itheta != 16384 {
                    mbits += reb - (3 << BITRES);
                }
                cm |= quant_band(
                    band,
                    x_part,
                    None,
                    mbits,
                    spread,
                    b_blocks,
                    intensity,
                    next_lowband1,
                    ec,
                    remaining_bits,
                    lm,
                    next_lo_x,
                    None,
                    next_level,
                    seed,
                    mid_gain,
                    fill,
                );
            }
        }
    } else {
        // Basic no-split PVQ leaf.
        let mut q = bits2pulses(band, lm, b);
        let mut curr_bits = pulses2bits(band, lm, q);
        *remaining_bits -= curr_bits;
        while *remaining_bits < 0 && q > 0 {
            *remaining_bits += curr_bits;
            q -= 1;
            curr_bits = pulses2bits(band, lm, q);
            *remaining_bits -= curr_bits;
        }
        if q != 0 {
            let k = get_pulses(q) as usize;
            cm = match ec {
                EcCtx::Enc(e) => alg_quant(x, k, spread, b_blocks, e, gain),
                EcCtx::Dec(d) => alg_unquant(x, k, spread, b_blocks, d, gain),
            };
        } else {
            let cm_mask = (1u32 << b_blocks) - 1;
            fill &= cm_mask;
            if fill == 0 {
                x.fill(0.0);
            } else {
                if let Some(lb) = lowband {
                    for (dst, &src) in x.iter_mut().zip(lb.iter()) {
                        *seed = celt_lcg_rand(*seed);
                        let noise = if (*seed & 0x8000) != 0 {
                            1.0 / 256.0
                        } else {
                            -1.0 / 256.0
                        };
                        *dst = src + noise;
                    }
                    cm = fill;
                } else {
                    for dst in x.iter_mut() {
                        *seed = celt_lcg_rand(*seed);
                        *dst = ((*seed as i32) >> 20) as f32;
                    }
                    cm = cm_mask;
                }
                renormalise_vector(x, gain);
            }
        }
    }

    // Resynthesis post-processing (runs identically in encoder & decoder).
    if stereo {
        let y_ref = y.as_deref_mut().unwrap();
        if n0 != 2 {
            stereo_merge(x, y_ref, mid);
        }
        if inv {
            for v in y_ref.iter_mut() {
                *v = -*v;
            }
        }
    } else if level == 0 {
        if let Some(lo) = lowband_out {
            let scale = (n0 as f32).sqrt();
            for (dst, &src) in lo.iter_mut().zip(x.iter()) {
                *dst = scale * src;
            }
        }
        cm &= (1u32 << b_blocks) - 1;
    }
    cm
}

#[allow(clippy::too_many_arguments)]
fn quant_all_bands(
    x_l: &mut [f32],
    mut x_r: Option<&mut [f32]>,
    band_e: Option<&[f32]>,
    pulses: &[i32; NB_EBANDS],
    spread: usize,
    mut dual_stereo: bool,
    intensity: usize,
    total_bits: i32,
    mut balance: i32,
    ec: &mut EcCtx<'_, '_>,
    coded_bands: usize,
    seed: &mut u32,
) {
    let m = 1usize << LM_20MS;
    let total_bins = m * E_BANDS[NB_EBANDS]; // 800 bins
    let channels = if x_r.is_some() { 2 } else { 1 };
    let mut norm_l = vec![0.0f32; total_bins];
    let mut norm_r = vec![0.0f32; total_bins];
    let mut collapse_masks = [0u8; NB_EBANDS * 2];
    let mut lowband_offset = 0usize;
    let mut update_lowband = true;

    for i in 0..NB_EBANDS {
        let band_start = m * E_BANDS[i];
        let band_end = m * E_BANDS[i + 1];
        let n = band_end - band_start;
        let tell = ec.tell_frac();
        if i != 0 {
            balance -= tell;
        }
        let mut remaining_bits = total_bits - tell - 1;
        let b = if i < coded_bands {
            let curr_balance = balance / 3i32.min((coded_bands - i) as i32);
            (pulses[i] + curr_balance)
                .min(remaining_bits + 1)
                .clamp(0, 16383)
        } else {
            0
        };

        if band_start >= n && (update_lowband || lowband_offset == 0) {
            lowband_offset = i;
        }

        let effective_lowband: Option<usize>;
        let mut x_cm;
        let mut y_cm;
        if lowband_offset != 0 && spread != 3 {
            let eff = (m * E_BANDS[lowband_offset]).saturating_sub(n);
            effective_lowband = Some(eff);
            let mut fold_start = lowband_offset;
            while fold_start > 0 && m * E_BANDS[fold_start - 1] > eff {
                fold_start -= 1;
            }
            if fold_start > 0 {
                fold_start -= 1;
            }
            let mut fold_end = lowband_offset - 1;
            while fold_end + 1 < NB_EBANDS && m * E_BANDS[fold_end + 1] < eff + n {
                fold_end += 1;
            }
            fold_end = (fold_end + 1).min(NB_EBANDS);
            x_cm = 0u32;
            y_cm = 0u32;
            for fi in fold_start..fold_end {
                x_cm |= u32::from(collapse_masks[fi * channels]);
                y_cm |= u32::from(collapse_masks[fi * channels + channels - 1]);
            }
        } else {
            effective_lowband = None;
            x_cm = 1;
            y_cm = 1;
        }

        if dual_stereo && i == intensity {
            dual_stereo = false;
            for j in 0..band_start {
                norm_l[j] = 0.5 * (norm_l[j] + norm_r[j]);
            }
        }

        let lr_e = band_e.map(|be| (be[i], be[NB_EBANDS + i]));
        if dual_stereo {
            let lb_l = effective_lowband.map(|eff| norm_l[eff..eff + n].to_vec());
            let lb_r = effective_lowband.map(|eff| norm_r[eff..eff + n].to_vec());
            x_cm = quant_band(
                i,
                &mut x_l[band_start..band_end],
                None,
                b / 2,
                spread,
                1,
                intensity,
                lb_l.as_deref(),
                ec,
                &mut remaining_bits,
                LM_20MS as i32,
                Some(&mut norm_l[band_start..band_end]),
                None,
                0,
                seed,
                1.0,
                x_cm,
            );
            y_cm = quant_band(
                i,
                &mut x_r.as_deref_mut().unwrap()[band_start..band_end],
                None,
                b / 2,
                spread,
                1,
                intensity,
                lb_r.as_deref(),
                ec,
                &mut remaining_bits,
                LM_20MS as i32,
                Some(&mut norm_r[band_start..band_end]),
                None,
                0,
                seed,
                1.0,
                y_cm,
            );
        } else {
            let lb = effective_lowband.map(|eff| norm_l[eff..eff + n].to_vec());
            let xr_slice = x_r.as_deref_mut().map(|r| &mut r[band_start..band_end]);
            x_cm = quant_band(
                i,
                &mut x_l[band_start..band_end],
                xr_slice,
                b,
                spread,
                1,
                intensity,
                lb.as_deref(),
                ec,
                &mut remaining_bits,
                LM_20MS as i32,
                Some(&mut norm_l[band_start..band_end]),
                lr_e,
                0,
                seed,
                1.0,
                x_cm | y_cm,
            );
            y_cm = x_cm;
        }
        collapse_masks[i * channels] = x_cm as u8;
        collapse_masks[i * channels + channels - 1] = y_cm as u8;
        balance += pulses[i] + tell;
        update_lowband = b > ((n as i32) << BITRES);
    }
}

// ============================================================================
// 6. Fast Mixed-Radix 480-Point FFT & Exact RFC 6716 1920-Point MDCT / IMDCT
// ============================================================================

#[derive(Clone, Copy, Default)]
struct Cpx {
    re: f32,
    im: f32,
}

impl Cpx {
    #[inline]
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    #[inline]
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    #[inline]
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    #[inline]
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

/// Fast exact `480 = 32 * 3 * 5` complex FFT (forward scales by `1/480`, inverse unscaled).
struct Fft480 {
    tw32_fwd: [Cpx; 16],
    tw32_inv: [Cpx; 16],
    tw_3x32_fwd: [[Cpx; 32]; 2],
    tw_3x32_inv: [[Cpx; 32]; 2],
    tw_5x96_fwd: [[Cpx; 96]; 4],
    tw_5x96_inv: [[Cpx; 96]; 4],
    mdct_trig: [f32; 481],
    window: [f32; OVERLAP],
}

impl Fft480 {
    fn new() -> Self {
        let mut tw32_fwd = [Cpx::default(); 16];
        let mut tw32_inv = [Cpx::default(); 16];
        for k in 0..16 {
            let a = 2.0 * PI * (k as f32) / 32.0;
            tw32_fwd[k] = Cpx::new(a.cos(), -a.sin());
            tw32_inv[k] = Cpx::new(a.cos(), a.sin());
        }
        let mut tw_3x32_fwd = [[Cpx::default(); 32]; 2];
        let mut tw_3x32_inv = [[Cpx::default(); 32]; 2];
        for r in 0..2 {
            for k in 0..32 {
                let a = 2.0 * PI * ((r + 1) * k) as f32 / 96.0;
                tw_3x32_fwd[r][k] = Cpx::new(a.cos(), -a.sin());
                tw_3x32_inv[r][k] = Cpx::new(a.cos(), a.sin());
            }
        }
        let mut tw_5x96_fwd = [[Cpx::default(); 96]; 4];
        let mut tw_5x96_inv = [[Cpx::default(); 96]; 4];
        for r in 0..4 {
            for k in 0..96 {
                let a = 2.0 * PI * ((r + 1) * k) as f32 / 480.0;
                tw_5x96_fwd[r][k] = Cpx::new(a.cos(), -a.sin());
                tw_5x96_inv[r][k] = Cpx::new(a.cos(), a.sin());
            }
        }
        let mut mdct_trig = [0.0f32; 481];
        for (i, slot) in mdct_trig.iter_mut().enumerate() {
            *slot = (2.0 * PI * (i as f32) / 1920.0).cos();
        }
        Self {
            tw32_fwd,
            tw32_inv,
            tw_3x32_fwd,
            tw_3x32_inv,
            tw_5x96_fwd,
            tw_5x96_inv,
            mdct_trig,
            window: build_window120(),
        }
    }

    fn fft32(buf: &mut [Cpx; 32], tw: &[Cpx; 16]) {
        // Bit-reversal permutation for N = 32
        for i in 0..32usize {
            let j = (i.reverse_bits()) >> (usize::BITS - 5);
            if i < j {
                buf.swap(i, j);
            }
        }
        let mut half = 1usize;
        let mut step = 16usize;
        while half < 32 {
            let full = half * 2;
            let mut base = 0usize;
            while base < 32 {
                for k in 0..half {
                    let t = buf[base + k + half].mul(tw[k * step]);
                    let u = buf[base + k];
                    buf[base + k] = u.add(t);
                    buf[base + k + half] = u.sub(t);
                }
                base += full;
            }
            half = full;
            step >>= 1;
        }
    }

    fn fft96(&self, inp: &[Cpx], stride: usize, out: &mut [Cpx; 96], inverse: bool) {
        let tw32 = if inverse {
            &self.tw32_inv
        } else {
            &self.tw32_fwd
        };
        let tw3 = if inverse {
            &self.tw_3x32_inv
        } else {
            &self.tw_3x32_fwd
        };
        let mut sub = [[Cpx::default(); 32]; 3];
        for r in 0..3 {
            for k in 0..32 {
                sub[r][k] = inp[(3 * k + r) * stride];
            }
            Self::fft32(&mut sub[r], tw32);
        }
        let sin120 = if inverse {
            0.8660254037844386f32
        } else {
            -0.8660254037844386f32
        };
        for k in 0..32 {
            let x0 = sub[0][k];
            let x1 = sub[1][k].mul(tw3[0][k]);
            let x2 = sub[2][k].mul(tw3[1][k]);
            let t1 = x1.add(x2);
            let t2 = x1.sub(x2);
            out[k] = x0.add(t1);
            let m_re = x0.re - 0.5 * t1.re;
            let m_im = x0.im - 0.5 * t1.im;
            let d_re = -sin120 * t2.im;
            let d_im = sin120 * t2.re;
            out[k + 32] = Cpx::new(m_re + d_re, m_im + d_im);
            out[k + 64] = Cpx::new(m_re - d_re, m_im - d_im);
        }
    }

    fn fft480(&self, inp: &[Cpx; 480], out: &mut [Cpx; 480], inverse: bool) {
        let tw5 = if inverse {
            &self.tw_5x96_inv
        } else {
            &self.tw_5x96_fwd
        };
        let mut sub = [[Cpx::default(); 96]; 5];
        for r in 0..5 {
            self.fft96(&inp[r..], 5, &mut sub[r], inverse);
        }
        let sgn = if inverse { 1.0f32 } else { -1.0f32 };
        let c1 = (2.0 * PI / 5.0).cos();
        let s1 = sgn * (2.0 * PI / 5.0).sin();
        let c2 = (4.0 * PI / 5.0).cos();
        let s2 = sgn * (4.0 * PI / 5.0).sin();
        let scale = if inverse { 1.0f32 } else { 1.0 / 480.0 };

        for k in 0..96 {
            let x0 = sub[0][k];
            let x1 = sub[1][k].mul(tw5[0][k]);
            let x2 = sub[2][k].mul(tw5[1][k]);
            let x3 = sub[3][k].mul(tw5[2][k]);
            let x4 = sub[4][k].mul(tw5[3][k]);

            let t1 = x1.add(x4);
            let t2 = x2.add(x3);
            let t3 = x1.sub(x4);
            let t4 = x2.sub(x3);

            let y0 = x0.add(t1).add(t2);
            let m1_re = x0.re + c1 * t1.re + c2 * t2.re;
            let m1_im = x0.im + c1 * t1.im + c2 * t2.im;
            let m2_re = x0.re + c2 * t1.re + c1 * t2.re;
            let m2_im = x0.im + c2 * t1.im + c1 * t2.im;

            // i * (s1 * t3 + s2 * t4) => (-im, +re)
            let d1_re = -(s1 * t3.im + s2 * t4.im);
            let d1_im = s1 * t3.re + s2 * t4.re;
            let d2_re = -(s2 * t3.im - s1 * t4.im);
            let d2_im = s2 * t3.re - s1 * t4.re;

            out[k] = Cpx::new(y0.re * scale, y0.im * scale);
            out[k + 96] = Cpx::new((m1_re + d1_re) * scale, (m1_im + d1_im) * scale);
            out[k + 384] = Cpx::new((m1_re - d1_re) * scale, (m1_im - d1_im) * scale);
            out[k + 192] = Cpx::new((m2_re + d2_re) * scale, (m2_im + d2_im) * scale);
            out[k + 288] = Cpx::new((m2_re - d2_re) * scale, (m2_im - d2_im) * scale);
        }
    }

    /// Forward RFC 6716 MDCT (`in_1080` = `[overlap(120), frame(960)]` -> `out_960`).
    fn mdct_forward(
        &self,
        inp: &[f32; OPUS_FRAME_SAMPLES + OVERLAP],
        out: &mut [f32; OPUS_FRAME_SAMPLES],
    ) {
        const N: usize = 1920;
        const N2: usize = 960;
        const N4: usize = 480;
        let sine = 2.0 * PI * 0.125 / (N as f32);
        let mut f = [Cpx::default(); N4];

        // Window, shuffle, fold (matching RFC 6716 §4.3.7 exact sign & overlap alignment)
        let mut xp1 = OVERLAP / 2; // 60
        let mut xp2 = N2 - 1 + OVERLAP / 2; // 1019
        let mut wp1 = OVERLAP / 2; // 60
        let mut wp2 = OVERLAP / 2 - 1; // 59
        let mut i = 0usize;
        while i < OVERLAP / 4 {
            f[i].re = self.window[wp2] * inp[xp1 + N2] + self.window[wp1] * inp[xp2];
            f[i].im = self.window[wp1] * inp[xp1] - self.window[wp2] * inp[xp2 - N2];
            xp1 += 2;
            xp2 -= 2;
            wp1 += 2;
            wp2 = wp2.wrapping_sub(2);
            i += 1;
        }
        wp1 = 0;
        wp2 = OVERLAP - 1;
        while i < N4 - OVERLAP / 4 {
            f[i].re = inp[xp2];
            f[i].im = inp[xp1];
            xp1 += 2;
            xp2 -= 2;
            i += 1;
        }
        while i < N4 {
            f[i].re = -self.window[wp1] * inp[xp1 - N2] + self.window[wp2] * inp[xp2];
            f[i].im = self.window[wp2] * inp[xp1] + self.window[wp1] * inp[xp2 + N2];
            xp1 += 2;
            xp2 -= 2;
            wp1 += 2;
            wp2 = wp2.wrapping_sub(2);
            i += 1;
        }

        // Pre-rotation
        for (idx, slot) in f.iter_mut().enumerate() {
            let re = slot.re;
            let im = slot.im;
            let c = self.mdct_trig[idx];
            let s = self.mdct_trig[N4 - idx];
            let yr = -re * c - im * s;
            let yi = -im * c + re * s;
            slot.re = yr + yi * sine;
            slot.im = yi - yr * sine;
        }

        let mut fft_out = [Cpx::default(); N4];
        self.fft480(&f, &mut fft_out, false);

        // Post-rotation
        for idx in 0..N4 {
            let c = self.mdct_trig[idx];
            let s = self.mdct_trig[N4 - idx];
            let yr = fft_out[idx].im * s + fft_out[idx].re * c;
            let yi = fft_out[idx].re * s - fft_out[idx].im * c;
            out[2 * idx] = yr - yi * sine;
            out[N2 - 1 - 2 * idx] = yi + yr * sine;
        }
    }

    /// Inverse RFC 6716 MDCT (`in_960` -> `out_1080` with leading 120-sample overlap add).
    fn mdct_backward(
        &self,
        inp: &[f32; OPUS_FRAME_SAMPLES],
        out: &mut [f32; OPUS_FRAME_SAMPLES + OVERLAP],
    ) {
        const N: usize = 1920;
        const N2: usize = 960;
        const N4: usize = 480;
        let sine = 2.0 * PI * 0.125 / (N as f32);
        let mut f2 = [Cpx::default(); N4];

        for idx in 0..N4 {
            let xp1 = inp[2 * idx];
            let xp2 = inp[N2 - 1 - 2 * idx];
            let c = self.mdct_trig[idx];
            let s = self.mdct_trig[N4 - idx];
            let yr = -xp2 * c + xp1 * s;
            let yi = -xp2 * s - xp1 * c;
            f2[idx] = Cpx::new(yr - yi * sine, yi + yr * sine);
        }

        let mut f = [Cpx::default(); N4];
        self.fft480(&f2, &mut f, true);

        for (idx, slot) in f.iter_mut().enumerate() {
            let re = slot.re;
            let im = slot.im;
            let c = self.mdct_trig[idx];
            let s = self.mdct_trig[N4 - idx];
            let yr = re * c - im * s;
            let yi = im * c + re * s;
            slot.re = yr - yi * sine;
            slot.im = yi + yr * sine;
        }

        // De-shuffle into middle 960 samples
        let mut mid = [0.0f32; N2];
        for idx in 0..N4 {
            mid[2 * idx] = -f[idx].re;
            mid[2 * idx + 1] = f[N4 - 1 - idx].im;
        }

        // Mirror on both sides for TDAC into `out[0..1080]`.
        // Equivalent to `out_ptr = out - (N2 - OVERLAP)/2 = out - 420`.
        // Indices written in `out_ptr`-relative space:
        //   First half: `xp1` goes `959` down to `480` -> in `out`, `539` down to `60`
        //               `yp1` goes `420` up to `479` -> in `out`, `0` up to `59`
        //   Second half: `xp2` goes `960` up to `1439` -> in `out`, `540` up to `1019`
        //                `yp2` goes `1499` down to `1440` -> in `out`, `1079` down to `1020`
        out[..OVERLAP].fill(0.0);
        let flat_half = N4 - OVERLAP / 2; // 420
        for i in 0..flat_half {
            let x1 = mid[N4 - 1 - i];
            out[N2 - 1 - flat_half - i] = x1; // 539 down to 120
        }
        for i in 0..(OVERLAP / 2) {
            let x1 = mid[N4 - 1 - (flat_half + i)];
            let w1 = self.window[i];
            let w2 = self.window[OVERLAP - 1 - i];
            out[i] += -w1 * x1; // 0..60
            out[OVERLAP - 1 - i] += w2 * x1; // 119 down to 60
        }
        for i in 0..flat_half {
            let x2 = mid[N4 + i];
            out[N2 - flat_half + i] = x2; // 540..960
        }
        for i in 0..(OVERLAP / 2) {
            let x2 = mid[N4 + flat_half + i];
            let w1 = self.window[i];
            let w2 = self.window[OVERLAP - 1 - i];
            out[OPUS_FRAME_SAMPLES + OVERLAP - 1 - i] = w1 * x2; // 1079 down to 1020
            out[OPUS_FRAME_SAMPLES + i] = w2 * x2; // 960..1020
        }
    }
}

// ============================================================================
// 7. Public Pure-Rust 48 kHz Stereo Opus CELT Encoder & Decoder
// ============================================================================

/// RFC 6716 §5.3.7 tonality-based spreading decision (`0=None, 1=Light, 2=Normal, 3=Aggressive`).
fn spreading_decision(norm_x: &[[f32; OPUS_FRAME_SAMPLES]; 2]) -> usize {
    let m = 1usize << LM_20MS;
    let mut sum = 0i32;
    let mut nb_bands = 0i32;
    for ch in norm_x {
        for i in 0..NB_EBANDS {
            let s = m * E_BANDS[i];
            let e = m * E_BANDS[i + 1];
            let n = e - s;
            if n <= 8 {
                continue;
            }
            let (mut c0, mut c1, mut c2) = (0usize, 0usize, 0usize);
            let nf = n as f32;
            for &v in &ch[s..e] {
                let x2n = v * v * nf;
                if x2n < 0.25 {
                    c0 += 1;
                }
                if x2n < 0.0625 {
                    c1 += 1;
                }
                if x2n < 0.015625 {
                    c2 += 1;
                }
            }
            let tmp = i32::from(2 * c2 >= n) + i32::from(2 * c1 >= n) + i32::from(2 * c0 >= n);
            sum += tmp * 256;
            nb_bands += 1;
        }
    }
    if nb_bands == 0 {
        return 0;
    }
    let avg = sum / nb_bands;
    if avg < 80 {
        3 // SPREAD_AGGRESSIVE
    } else if avg < 256 {
        2 // SPREAD_NORMAL
    } else if avg < 384 {
        1 // SPREAD_LIGHT
    } else {
        0 // SPREAD_NONE (pure tonal signal)
    }
}

/// RFC 6716 §5.3.4.2 spectral-tilt + stereo-correlation allocation trim (`0..=10`).
fn alloc_trim_analysis(
    norm_x: &[[f32; OPUS_FRAME_SAMPLES]; 2],
    band_log_e: &[f32; NB_EBANDS * 2],
) -> i32 {
    let m = 1usize << LM_20MS;
    let mut trim = 5i32;
    let mut corr_sum = 0.0f32;
    for i in 0..8 {
        let s = m * E_BANDS[i];
        let e = m * E_BANDS[i + 1];
        let mut dot = 0.0f32;
        for j in s..e {
            dot += norm_x[0][j] * norm_x[1][j];
        }
        corr_sum += dot;
    }
    let avg_corr = corr_sum * 0.125;
    if avg_corr > 0.995 {
        trim -= 4;
    } else if avg_corr > 0.92 {
        trim -= 3;
    } else if avg_corr > 0.85 {
        trim -= 2;
    } else if avg_corr > 0.80 {
        trim -= 1;
    }

    let mut diff = 0.0f32;
    for c in 0..2 {
        for i in 0..(NB_EBANDS - 1) {
            diff += band_log_e[c * NB_EBANDS + i] * (2 + 2 * i as i32 - NB_EBANDS as i32) as f32;
        }
    }
    diff *= 0.5;
    let tilt_adj = (diff / 60.0).round().clamp(-2.0, 2.0) as i32;
    (trim - tilt_adj).clamp(0, 10)
}

/// RFC 6716 §5.3.4.1 psychoacoustic masking follower for dynamic band boosts.
fn compute_dynalloc_boosts(
    band_log_e: &[f32; NB_EBANDS * 2],
    cap: &[i32; NB_EBANDS],
    payload_bytes: usize,
) -> [i32; NB_EBANDS] {
    let mut boosts = [0i32; NB_EBANDS];
    if payload_bytes < 50 {
        return boosts;
    }
    // Compute stereo max envelope per band, then smooth with asymmetric masking slopes.
    let mut env = [0.0f32; NB_EBANDS];
    for i in 0..NB_EBANDS {
        env[i] = band_log_e[i].max(band_log_e[NB_EBANDS + i]);
    }
    let mut follower = env;
    follower[0] = env[0];
    for i in 1..NB_EBANDS {
        follower[i] = follower[i].min(follower[i - 1] + 1.5);
    }
    for i in (0..NB_EBANDS - 1).rev() {
        follower[i] = follower[i].min(follower[i + 1] + 2.0);
    }
    let max_total_boost = ((payload_bytes as i32) * 8 * 5 / 8) << BITRES;
    let mut used_boost = 0i32;
    for i in 0..NB_EBANDS {
        let excess = env[i] - follower[i].max(-6.0);
        if excess > 1.25 {
            let width = (2 * ((E_BANDS[i + 1] - E_BANDS[i]) << LM_20MS)) as i32;
            let quanta = (width << BITRES).min((6 << BITRES).max(width));
            let steps = ((excess - 0.25).floor() as i32).clamp(1, 10);
            let want = (steps * quanta)
                .min(cap[i])
                .min(max_total_boost - used_boost);
            let actual = (want / quanta) * quanta;
            if actual > 0 {
                boosts[i] = actual;
                used_boost += actual;
            }
        }
    }
    boosts
}

/// Maximum RFC 6716 Fullband stereo Opus bitrate in kbps (`1275 B / 20 ms = 510 kbps`).
pub const OPUS_STEREO_MAX_BITRATE_KBPS: u32 = 510;

/// Maximum RFC 7845 multistream Opus bitrate in kbps for `channels` (`1..=8`),
/// bounded by the registry's 2,304 kbps physical ceiling.
pub fn opus_max_bitrate_kbps(channels: usize) -> u32 {
    let ch = channels.clamp(1, 8);
    if ch <= 2 {
        OPUS_STEREO_MAX_BITRATE_KBPS
    } else {
        let (streams, _) = opus_multistream_layout(ch);
        (streams as u32)
            .saturating_mul(OPUS_STEREO_MAX_BITRATE_KBPS)
            .min(2_304)
    }
}

/// RFC 7845 §5.1.1 channel mapping family 1 layout `(num_streams, coupled_streams)`
/// for 1..=8 channel layouts (mono, stereo, 2.1, 4.0, 5.1, 7.1).
pub fn opus_multistream_layout(channels: usize) -> (usize, usize) {
    match channels.clamp(1, 8) {
        1 => (1, 0),
        2 => (1, 1),
        3 => (2, 1),
        4 => (2, 2),
        5 => (3, 2),
        6 => (4, 2),
        7 => (4, 3),
        _ => (5, 3),
    }
}

/// RFC 7845 §5.1.1 Vorbis/WebRTC `multiopus` channel mapping table for `channels`.
pub fn opus_multistream_channel_mapping(channels: usize) -> Vec<u8> {
    match channels.clamp(1, 8) {
        1 => vec![0],
        2 => vec![0, 1],
        3 => vec![0, 1, 2],
        4 => vec![0, 1, 2, 3],
        5 => vec![0, 4, 1, 2, 3],
        6 => vec![0, 4, 1, 2, 3, 5],
        7 => vec![0, 4, 1, 2, 3, 5, 6],
        _ => vec![0, 6, 1, 2, 3, 4, 5, 7],
    }
}

/// Pure-Rust RFC 6716 Opus CELT-only Fullband (48 kHz Stereo, 20 ms) encoder.
pub struct OpusCeltEncoder {
    fft: Fft480,
    bitrate_kbps: u32,
    preemph_mem: [f32; 2],
    in_overlap: [[f32; OVERLAP]; 2],
    old_band_e: [f32; NB_EBANDS * 2],
    prev_coded_bands: usize,
    frame_count: u64,
    rng_seed: u32,
    last_final_range: u32,
    pcm_queue: Vec<i16>,
}

impl OpusCeltEncoder {
    /// Create a new 48 kHz stereo 20 ms Opus CELT encoder targeting `bitrate_kbps`
    /// (`32..=510` kbps; 128 kbps = 320-byte payload, 510 kbps = 1275-byte payload).
    pub fn new(bitrate_kbps: u32) -> Self {
        Self {
            fft: Fft480::new(),
            bitrate_kbps: bitrate_kbps.clamp(32, OPUS_STEREO_MAX_BITRATE_KBPS),
            preemph_mem: [0.0; 2],
            in_overlap: [[0.0; OVERLAP]; 2],
            old_band_e: [0.0; NB_EBANDS * 2],
            prev_coded_bands: NB_EBANDS,
            frame_count: 0,
            rng_seed: 0,
            last_final_range: 0,
            pcm_queue: Vec::with_capacity(OPUS_FRAME_SAMPLES * 4),
        }
    }

    pub fn last_final_range(&self) -> u32 {
        self.last_final_range
    }

    pub fn bitrate_kbps(&self) -> u32 {
        self.bitrate_kbps
    }

    pub fn set_bitrate_kbps(&mut self, bitrate_kbps: u32) {
        self.bitrate_kbps = bitrate_kbps.clamp(32, OPUS_STEREO_MAX_BITRATE_KBPS);
    }

    /// Encode one 20 ms 48 kHz interleaved stereo frame (`960 * 2 = 1,920` `i16` samples)
    /// into a complete RFC 6716 Opus packet (`[0xFC, ...payload]`).
    pub fn encode_frame(&mut self, stereo_pcm: &[i16]) -> R<Vec<u8>> {
        if stereo_pcm.len() != OPUS_FRAME_SAMPLES * 2 {
            return Err(format!(
                "Opus CELT 20ms stereo frame requires {} samples, got {}",
                OPUS_FRAME_SAMPLES * 2,
                stereo_pcm.len()
            ));
        }

        // Payload bytes per 20 ms frame (50 frames/sec): bitrate_kbps * 1000 / 8 / 50 = kbps * 2.5
        let payload_bytes =
            (((u64::from(self.bitrate_kbps) * 1_000) / 8) / 50).clamp(40, 1275) as usize;
        let total_bits = (payload_bytes * 8) as i32;

        // 1. Pre-emphasis + overlap buffer -> Forward MDCT for Left and Right.
        let mut freq = [[0.0f32; OPUS_FRAME_SAMPLES]; 2];
        let mut max_abs = 0.0f32;
        for c in 0..2 {
            let mut buf = [0.0f32; OPUS_FRAME_SAMPLES + OVERLAP];
            buf[..OVERLAP].copy_from_slice(&self.in_overlap[c]);
            let mut mem = self.preemph_mem[c];
            for n in 0..OPUS_FRAME_SAMPLES {
                let x = f32::from(stereo_pcm[n * 2 + c]);
                max_abs = max_abs.max(x.abs());
                let y = x + mem;
                mem = -PREEMPH_ALPHA * x;
                buf[OVERLAP + n] = y;
            }
            self.preemph_mem[c] = mem;
            self.in_overlap[c].copy_from_slice(&buf[OPUS_FRAME_SAMPLES..]);
            self.fft.mdct_forward(&buf, &mut freq[c]);
        }

        // 2. Band energies & unit-norm spectral shapes.
        let m = 1usize << LM_20MS;
        let mut band_e = [0.0f32; NB_EBANDS * 2];
        let mut band_log_e = [0.0f32; NB_EBANDS * 2];
        let mut norm_x = [[0.0f32; OPUS_FRAME_SAMPLES]; 2];
        for c in 0..2 {
            for i in 0..NB_EBANDS {
                let s = m * E_BANDS[i];
                let e = m * E_BANDS[i + 1];
                let mut sum = 1e-27f32;
                for &v in &freq[c][s..e] {
                    sum += v * v;
                }
                let amp = sum.sqrt();
                band_e[c * NB_EBANDS + i] = amp;
                band_log_e[c * NB_EBANDS + i] = amp.log2() - E_MEANS[i];
                let inv = 1.0 / (1e-27 + amp);
                for j in s..e {
                    norm_x[c][j] = freq[c][j] * inv;
                }
            }
        }

        let mut enc = RangeEncoder::new(payload_bytes);

        // 3. Silence flag (RFC 6716 Table 56).
        let silence = max_abs < 0.5 && self.frame_count > 0;
        enc.enc_bit_logp(i32::from(silence), 15);
        if silence {
            self.old_band_e.fill(-28.0);
            self.frame_count += 1;
            let mut pkt = Vec::with_capacity(1 + payload_bytes);
            pkt.push(OPUS_TOC_CELT_FB_20MS_STEREO);
            pkt.extend_from_slice(&enc.finish());
            return Ok(pkt);
        }

        // 4. Post-filter off (1 bit), Transient off (long 960-sample MDCT, logp=3).
        if enc.tell() + 16 <= total_bits {
            enc.enc_bit_logp(0, 1);
        }
        if enc.tell() + 3 <= total_bits {
            enc.enc_bit_logp(0, 3);
        }

        // 5. Coarse energy coding: periodic intra refresh every 25 frames (500 ms) for WebRTC UDP loss resilience.
        let use_intra = (self.frame_count % 25) == 0;
        let mut energy_error = [0.0f32; NB_EBANDS * 2];
        quant_coarse_energy(
            &band_log_e,
            &mut self.old_band_e,
            &mut energy_error,
            total_bits,
            &mut enc,
            2,
            use_intra,
            payload_bytes,
        );

        // 6. Time-frequency resolution flags (all 0 = crisp 960-bin long-window resolution).
        let tf_tell = enc.tell();
        let tf_select_rsv = i32::from(tf_tell + 4 + 1 <= total_bits);
        let tf_budget = total_bits - tf_select_rsv;
        let mut logp = 4u32;
        for _ in 0..NB_EBANDS {
            if enc.tell() + logp as i32 <= tf_budget {
                enc.enc_bit_logp(0, logp);
            }
            logp = 5;
        }
        // `tf_changed == 0` -> `TF_SELECT_TABLE[3][0] == TF_SELECT_TABLE[3][2] == 0`, so `tf_select` is NOT coded.

        // 7. Spreading decision (RFC 6716 §5.3.7 tonality histogram).
        let spread = spreading_decision(&norm_x);
        if enc.tell() + 4 <= total_bits {
            enc.enc_icdf(spread, &SPREAD_ICDF, 5);
        }

        // 8. Band caps & RFC 6716 §5.3.4.1 psychoacoustic dynamic allocation boosts.
        let cap = init_caps(2);
        let desired_boosts = compute_dynalloc_boosts(&band_log_e, &cap, payload_bytes);
        let mut offsets = [0i32; NB_EBANDS];
        let mut dynalloc_logp = 6u32;
        let total_bits_frac = total_bits << BITRES;
        let mut dyn_total_bits = total_bits_frac;
        let mut tell_frac = enc.tell_frac();
        for i in 0..NB_EBANDS {
            let width = (2 * ((E_BANDS[i + 1] - E_BANDS[i]) << LM_20MS)) as i32;
            let quanta = (width << BITRES).min((6 << BITRES).max(width));
            let mut loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            while tell_frac + ((loop_logp as i32) << BITRES) < dyn_total_bits && boost < cap[i] {
                let want_more = boost + quanta <= desired_boosts[i]
                    && (dyn_total_bits - quanta) > (tell_frac + (64 << BITRES));
                enc.enc_bit_logp(i32::from(want_more), loop_logp);
                tell_frac = enc.tell_frac();
                if !want_more {
                    break;
                }
                boost += quanta;
                dyn_total_bits -= quanta;
                loop_logp = 1;
            }
            offsets[i] = boost;
            if boost > 0 {
                dynalloc_logp = dynalloc_logp.saturating_sub(1).max(2);
            }
        }

        // 9. Allocation trim (RFC 6716 §5.3.4.2 spectral tilt + stereo correlation).
        let alloc_trim = alloc_trim_analysis(&norm_x, &band_log_e);
        if tell_frac + (6 << BITRES) <= dyn_total_bits {
            enc.enc_icdf(alloc_trim as usize, &TRIM_ICDF, 7);
        }

        // 10. Bit-exact allocation (`compute_allocation`), intensity threshold per Table 66, dual stereo check.
        let mut intensity = match self.bitrate_kbps {
            0..=34 => 8,
            35..=49 => 12,
            50..=67 => 16,
            68..=83 => 18,
            84..=101 => 19,
            102..=130 => 20,
            _ => NB_EBANDS,
        };
        let mut dual_stereo = {
            // RFC 6716 §5.3.5 L1 mid-side vs left-right check over core audible bands (0..17, up to 8 kHz).
            let bins = m * E_BANDS[17];
            let mut l1_ms = 0.0f32;
            let mut l1_lr = 0.0f32;
            for j in 0..bins {
                let l = norm_x[0][j];
                let r = norm_x[1][j];
                l1_lr += l.abs() + r.abs();
                l1_ms += 0.70710678 * ((l + r).abs() + (r - l).abs());
            }
            i32::from((l1_ms / (bins as f32 + 17.0)) >= (l1_lr / bins as f32))
        };

        let bits_for_alloc = total_bits_frac - enc.tell_frac() - 1;
        let mut pulses = [0i32; NB_EBANDS];
        let mut fine_quant = [0i32; NB_EBANDS];
        let mut fine_priority = [0i32; NB_EBANDS];
        let mut balance = 0i32;
        let coded_bands = {
            let mut ec_ctx = EcCtx::Enc(&mut enc);
            compute_allocation(
                &offsets,
                &cap,
                alloc_trim,
                &mut intensity,
                &mut dual_stereo,
                bits_for_alloc,
                &mut balance,
                &mut pulses,
                &mut fine_quant,
                &mut fine_priority,
                2,
                &mut ec_ctx,
                self.prev_coded_bands,
            )
        };
        self.prev_coded_bands = coded_bands;

        // 11. Fine energy coding.
        quant_fine_energy(
            &mut self.old_band_e,
            &mut energy_error,
            &fine_quant,
            &mut enc,
            2,
        );

        // 12. PVQ spectral shape coding across all 21 Bark bands (0–20 kHz).
        {
            let (xl_slice, xr_slice) = norm_x.split_at_mut(1);
            let mut ec_ctx = EcCtx::Enc(&mut enc);
            quant_all_bands(
                &mut xl_slice[0],
                Some(&mut xr_slice[0]),
                Some(&band_e),
                &pulses,
                spread,
                dual_stereo != 0,
                intensity,
                total_bits_frac,
                balance,
                &mut ec_ctx,
                coded_bands,
                &mut self.rng_seed,
            );
        }

        // 13. Final fine-energy refinement using leftover budget.
        let bits_left = total_bits - enc.tell();
        quant_energy_finalise(
            &mut self.old_band_e,
            &energy_error,
            &fine_quant,
            &fine_priority,
            bits_left,
            &mut enc,
            2,
        );

        self.frame_count += 1;
        self.last_final_range = enc.rng;
        let payload = enc.finish();
        let mut packet = Vec::with_capacity(1 + payload.len());
        packet.push(OPUS_TOC_CELT_FB_20MS_STEREO);
        packet.extend_from_slice(&payload);
        Ok(packet)
    }

    /// Streaming helper: feed arbitrary little-endian 48 kHz stereo `i16` PCM bytes
    /// and receive zero or more 20 ms RFC 6716 Opus packets.
    pub fn push_i16_le(&mut self, bytes: &[u8]) -> R<Vec<Vec<u8>>> {
        for chunk in bytes.chunks_exact(2) {
            self.pcm_queue
                .push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        let frame_samples = OPUS_FRAME_SAMPLES * 2;
        let mut packets = Vec::new();
        while self.pcm_queue.len() >= frame_samples {
            let frame: Vec<i16> = self.pcm_queue.drain(..frame_samples).collect();
            packets.push(self.encode_frame(&frame)?);
        }
        Ok(packets)
    }
}

fn encode_opus_self_delimiting_len(out: &mut Vec<u8>, payload_len: usize) -> R<()> {
    if payload_len > 1275 {
        return Err(format!(
            "Opus subpacket payload {payload_len} exceeds 1275-byte RFC 6716 limit"
        ));
    }
    if payload_len < 252 {
        out.push(payload_len as u8);
    } else {
        let b0 = 252 + (payload_len % 4);
        let b1 = (payload_len - b0) / 4;
        out.push(b0 as u8);
        out.push(b1 as u8);
    }
    Ok(())
}

fn decode_opus_self_delimiting_len(data: &[u8]) -> R<(usize, usize)> {
    let &b0 = data
        .first()
        .ok_or("Truncated multistream Opus frame length")?;
    if b0 < 252 {
        Ok((usize::from(b0), 1))
    } else {
        let &b1 = data
            .get(1)
            .ok_or("Truncated 2-byte multistream Opus frame length")?;
        Ok((4 * usize::from(b1) + usize::from(b0), 2))
    }
}

/// Pure-Rust RFC 7845 / WebRTC `multiopus` Multistream Opus CELT encoder
/// supporting 1..=8 channels (mono, stereo, 2.1, 4.0, 5.1, 7.1) at 48 kHz.
pub struct OpusMultistreamEncoder {
    channels: usize,
    coupled_streams: usize,
    mapping: Vec<u8>,
    streams: Vec<OpusCeltEncoder>,
    bitrate_kbps: u32,
    pcm_queue: Vec<i16>,
}

impl OpusMultistreamEncoder {
    pub fn new(channels: usize, bitrate_kbps: u32) -> Self {
        let ch = channels.clamp(1, 8);
        let (num_streams, coupled_streams) = opus_multistream_layout(ch);
        let mapping = opus_multistream_channel_mapping(ch);
        let total_kbps = bitrate_kbps.clamp(32, opus_max_bitrate_kbps(ch));
        // Distribute total bitrate across coupled (weight 2) and uncoupled (weight 1) streams.
        let total_weight = (coupled_streams * 2 + (num_streams - coupled_streams)).max(1) as u32;
        let mut streams = Vec::with_capacity(num_streams);
        for idx in 0..num_streams {
            let weight = if idx < coupled_streams { 2u32 } else { 1u32 };
            let stream_kbps = ((total_kbps.saturating_mul(weight)) / total_weight)
                .clamp(32, OPUS_STEREO_MAX_BITRATE_KBPS);
            streams.push(OpusCeltEncoder::new(stream_kbps));
        }
        Self {
            channels: ch,
            coupled_streams,
            mapping,
            streams,
            bitrate_kbps: total_kbps,
            pcm_queue: Vec::with_capacity(OPUS_FRAME_SAMPLES * ch * 2),
        }
    }

    pub fn channels(&self) -> usize {
        self.channels
    }

    pub fn num_streams(&self) -> usize {
        self.streams.len()
    }

    pub fn coupled_streams(&self) -> usize {
        self.coupled_streams
    }

    pub fn channel_mapping(&self) -> &[u8] {
        &self.mapping
    }

    pub fn bitrate_kbps(&self) -> u32 {
        self.bitrate_kbps
    }

    /// Encode one 20 ms 48 kHz interleaved multichannel frame (`960 * channels` `i16` samples)
    /// into one RFC 7845 multistream Opus packet (standard single-stream packet when `channels <= 2`).
    pub fn encode_frame(&mut self, pcm: &[i16]) -> R<Vec<u8>> {
        let expected = OPUS_FRAME_SAMPLES * self.channels;
        if pcm.len() != expected {
            return Err(format!(
                "Multistream Opus ({}ch) 20ms frame requires {expected} samples, got {}",
                self.channels,
                pcm.len()
            ));
        }
        // Build inverse routing: for each stream output slot `slot`, find the input channel index.
        let stream_slots = self.coupled_streams * 2 + (self.streams.len() - self.coupled_streams);
        let mut slot_to_input = vec![0usize; stream_slots];
        for (in_ch, &slot) in self.mapping.iter().enumerate() {
            let s = usize::from(slot);
            if s < stream_slots {
                slot_to_input[s] = in_ch;
            }
        }
        let mut out = Vec::new();
        let num_streams = self.streams.len();
        let mut stereo_buf = vec![0i16; OPUS_FRAME_SAMPLES * 2];
        for s_idx in 0..num_streams {
            if s_idx < self.coupled_streams {
                let ch_l = slot_to_input[s_idx * 2];
                let ch_r = slot_to_input[s_idx * 2 + 1];
                for n in 0..OPUS_FRAME_SAMPLES {
                    stereo_buf[n * 2] = pcm[n * self.channels + ch_l];
                    stereo_buf[n * 2 + 1] = pcm[n * self.channels + ch_r];
                }
            } else {
                let slot = self.coupled_streams * 2 + (s_idx - self.coupled_streams);
                let ch_m = slot_to_input[slot];
                for n in 0..OPUS_FRAME_SAMPLES {
                    let v = pcm[n * self.channels + ch_m];
                    stereo_buf[n * 2] = v;
                    stereo_buf[n * 2 + 1] = v;
                }
            }
            let subpkt = self.streams[s_idx].encode_frame(&stereo_buf)?;
            if s_idx + 1 < num_streams {
                // RFC 6716 Appendix B self-delimiting single-frame packet:
                // TOC byte + 1-or-2-byte payload length + payload bytes.
                let toc = subpkt[0];
                let payload = &subpkt[1..];
                out.push(toc);
                encode_opus_self_delimiting_len(&mut out, payload.len())?;
                out.extend_from_slice(payload);
            } else {
                // Final elementary stream is non-self-delimiting.
                out.extend_from_slice(&subpkt);
            }
        }
        Ok(out)
    }

    /// Streaming helper: feed arbitrary little-endian 48 kHz `channels`-ch `i16` PCM bytes.
    pub fn push_i16_le(&mut self, bytes: &[u8]) -> R<Vec<Vec<u8>>> {
        for chunk in bytes.chunks_exact(2) {
            self.pcm_queue
                .push(i16::from_le_bytes([chunk[0], chunk[1]]));
        }
        let frame_samples = OPUS_FRAME_SAMPLES * self.channels;
        let mut packets = Vec::new();
        while self.pcm_queue.len() >= frame_samples {
            let frame: Vec<i16> = self.pcm_queue.drain(..frame_samples).collect();
            packets.push(self.encode_frame(&frame)?);
        }
        Ok(packets)
    }
}

/// Pure-Rust RFC 7845 multistream Opus CELT decoder (1..=8 channels).
pub struct OpusMultistreamDecoder {
    channels: usize,
    coupled_streams: usize,
    mapping: Vec<u8>,
    streams: Vec<OpusCeltDecoder>,
}

impl OpusMultistreamDecoder {
    pub fn new(channels: usize) -> Self {
        let ch = channels.clamp(1, 8);
        let (num_streams, coupled_streams) = opus_multistream_layout(ch);
        let mapping = opus_multistream_channel_mapping(ch);
        let streams = (0..num_streams).map(|_| OpusCeltDecoder::new()).collect();
        Self {
            channels: ch,
            coupled_streams,
            mapping,
            streams,
        }
    }

    pub fn decode_frame(&mut self, packet: &[u8]) -> R<Vec<i16>> {
        let num_streams = self.streams.len();
        let stream_slots = self.coupled_streams * 2 + (num_streams - self.coupled_streams);
        let mut slot_pcm = vec![vec![0i16; OPUS_FRAME_SAMPLES]; stream_slots];
        let mut pos = 0usize;
        for s_idx in 0..num_streams {
            if pos >= packet.len() {
                return Err("Truncated multistream Opus packet".into());
            }
            let subpkt: Vec<u8> = if s_idx + 1 < num_streams {
                let toc = packet[pos];
                pos += 1;
                let (len, consumed) = decode_opus_self_delimiting_len(&packet[pos..])?;
                pos += consumed;
                if pos + len > packet.len() {
                    return Err("Multistream Opus subpacket extends past packet end".into());
                }
                let mut buf = Vec::with_capacity(1 + len);
                buf.push(toc);
                buf.extend_from_slice(&packet[pos..pos + len]);
                pos += len;
                buf
            } else {
                let tail = packet[pos..].to_vec();
                pos = packet.len();
                tail
            };
            let decoded = self.streams[s_idx].decode_frame(&subpkt)?;
            if s_idx < self.coupled_streams {
                for n in 0..OPUS_FRAME_SAMPLES {
                    slot_pcm[s_idx * 2][n] = decoded[n * 2];
                    slot_pcm[s_idx * 2 + 1][n] = decoded[n * 2 + 1];
                }
            } else {
                let slot = self.coupled_streams * 2 + (s_idx - self.coupled_streams);
                for n in 0..OPUS_FRAME_SAMPLES {
                    let avg = (i32::from(decoded[n * 2]) + i32::from(decoded[n * 2 + 1])) / 2;
                    slot_pcm[slot][n] = avg as i16;
                }
            }
        }
        let mut out = vec![0i16; OPUS_FRAME_SAMPLES * self.channels];
        for (out_ch, &slot) in self.mapping.iter().enumerate() {
            let s = usize::from(slot);
            if s < stream_slots {
                for n in 0..OPUS_FRAME_SAMPLES {
                    out[n * self.channels + out_ch] = slot_pcm[s][n];
                }
            }
        }
        Ok(out)
    }
}

/// Pure-Rust RFC 6716 Opus CELT-only Fullband (48 kHz, 20 ms) decoder for
/// verifying bit-exact range-coder compliance and end-to-end audio fidelity.
pub struct OpusCeltDecoder {
    fft: Fft480,
    old_band_e: [f32; NB_EBANDS * 2],
    overlap_mem: [[f32; OVERLAP]; 2],
    deemph_mem: [f32; 2],
    rng_seed: u32,
    last_final_range: u32,
}

impl Default for OpusCeltDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OpusCeltDecoder {
    pub fn new() -> Self {
        Self {
            fft: Fft480::new(),
            old_band_e: [0.0; NB_EBANDS * 2],
            overlap_mem: [[0.0; OVERLAP]; 2],
            deemph_mem: [0.0; 2],
            rng_seed: 0,
            last_final_range: 0,
        }
    }

    pub fn last_final_range(&self) -> u32 {
        self.last_final_range
    }

    /// Decode one RFC 6716 CELT-only Fullband 20 ms packet (`TOC = 0xFC` stereo or `0xF8` mono)
    /// into `960 * 2` interleaved 48 kHz stereo `i16` samples.
    pub fn decode_frame(&mut self, packet: &[u8]) -> R<Vec<i16>> {
        if packet.is_empty() {
            return Err("Empty Opus packet".into());
        }
        let toc = packet[0];
        let config = toc >> 3;
        let stereo_flag = (toc >> 2) & 1;
        let code = toc & 3;
        if config != 31 || code != 0 {
            return Err(format!(
                "Unsupported Opus TOC 0x{toc:02X} (expected CELT FB 20ms code-0)"
            ));
        }
        let channels = if stereo_flag != 0 { 2usize } else { 1usize };
        let payload = &packet[1..];
        let total_bits = (payload.len() * 8) as i32;
        let mut dec = RangeDecoder::new(payload);

        let mut tell = dec.tell();
        let silence = if tell >= total_bits {
            true
        } else if tell == 1 {
            dec.dec_bit_logp(15) != 0
        } else {
            false
        };
        if silence {
            dec.nbits_total += total_bits - dec.tell();
            tell = total_bits;
        }

        // Post-filter
        if tell + 16 <= total_bits {
            if dec.dec_bit_logp(1) != 0 {
                let octave = dec.dec_uint(6);
                let _period = dec.dec_bits(4 + octave);
                let _gain = dec.dec_bits(3);
                if dec.tell() + 2 <= total_bits {
                    let _tapset = dec.dec_icdf(&[2, 1, 0], 2);
                }
            }
            tell = dec.tell();
        }

        // Transient
        let is_transient = if tell + 3 <= total_bits {
            let t = dec.dec_bit_logp(3) != 0;
            tell = dec.tell();
            t
        } else {
            false
        };

        // Intra & coarse energy
        let intra = if tell + 3 <= total_bits {
            dec.dec_bit_logp(3) != 0
        } else {
            false
        };
        unquant_coarse_energy(&mut self.old_band_e, intra, &mut dec, channels);

        // TF decode
        let tf_tell = dec.tell();
        let mut tf_logp = if is_transient { 2u32 } else { 4u32 };
        let tf_select_rsv = i32::from(tf_tell + tf_logp as i32 + 1 <= total_bits);
        let tf_budget = total_bits - tf_select_rsv;
        let mut curr = 0i32;
        let mut tf_changed = 0i32;
        for _ in 0..NB_EBANDS {
            if dec.tell() + tf_logp as i32 <= tf_budget {
                curr ^= dec.dec_bit_logp(tf_logp);
                tf_changed |= curr;
            }
            tf_logp = if is_transient { 4 } else { 5 };
        }
        let tr_off = usize::from(is_transient) * 4;
        if tf_select_rsv != 0
            && TF_SELECT_TABLE[LM_20MS][tr_off + tf_changed as usize]
                != TF_SELECT_TABLE[LM_20MS][tr_off + 2 + tf_changed as usize]
        {
            let _ = dec.dec_bit_logp(1);
        }

        // Spreading
        let spread = if dec.tell() + 4 <= total_bits {
            dec.dec_icdf(&SPREAD_ICDF, 5)
        } else {
            2
        };

        // Dynalloc boosts
        let cap = init_caps(channels);
        let mut offsets = [0i32; NB_EBANDS];
        let mut dynalloc_logp = 6u32;
        let mut dyn_total_bits = total_bits << BITRES;
        let mut tell_frac = dec.tell_frac();
        for i in 0..NB_EBANDS {
            let width = (channels * ((E_BANDS[i + 1] - E_BANDS[i]) << LM_20MS)) as i32;
            let quanta = (width << BITRES).min((6 << BITRES).max(width));
            let mut loop_logp = dynalloc_logp;
            let mut boost = 0i32;
            while tell_frac + ((loop_logp as i32) << BITRES) < dyn_total_bits && boost < cap[i] {
                let flag = dec.dec_bit_logp(loop_logp);
                tell_frac = dec.tell_frac();
                if flag == 0 {
                    break;
                }
                boost += quanta;
                dyn_total_bits -= quanta;
                loop_logp = 1;
            }
            offsets[i] = boost;
            if boost > 0 {
                dynalloc_logp = dynalloc_logp.saturating_sub(1).max(2);
            }
        }

        // Allocation trim
        let alloc_trim = if tell_frac + (6 << BITRES) <= dyn_total_bits {
            dec.dec_icdf(&TRIM_ICDF, 7) as i32
        } else {
            5
        };

        // Bit-exact allocation
        let total_bits_frac = total_bits << BITRES;
        let mut bits = total_bits_frac - dec.tell_frac() - 1;
        let anti_collapse_rsv = if is_transient && bits >= ((LM_20MS as i32 + 2) << BITRES) {
            1 << BITRES
        } else {
            0
        };
        bits -= anti_collapse_rsv;

        let mut intensity = 0usize;
        let mut dual_stereo = 0i32;
        let mut pulses = [0i32; NB_EBANDS];
        let mut fine_quant = [0i32; NB_EBANDS];
        let mut fine_priority = [0i32; NB_EBANDS];
        let mut balance = 0i32;
        let coded_bands = {
            let mut ec_ctx = EcCtx::Dec(&mut dec);
            compute_allocation(
                &offsets,
                &cap,
                alloc_trim,
                &mut intensity,
                &mut dual_stereo,
                bits,
                &mut balance,
                &mut pulses,
                &mut fine_quant,
                &mut fine_priority,
                channels,
                &mut ec_ctx,
                0,
            )
        };

        // Fine energy
        unquant_fine_energy(&mut self.old_band_e, &fine_quant, &mut dec, channels);

        // PVQ shape decode
        let mut norm_x = [[0.0f32; OPUS_FRAME_SAMPLES]; 2];
        {
            let (xl_slice, xr_slice) = norm_x.split_at_mut(1);
            let mut ec_ctx = EcCtx::Dec(&mut dec);
            quant_all_bands(
                &mut xl_slice[0],
                (channels == 2).then_some(&mut xr_slice[0]),
                None,
                &pulses,
                spread,
                dual_stereo != 0,
                intensity,
                total_bits_frac - anti_collapse_rsv,
                balance,
                &mut ec_ctx,
                coded_bands,
                &mut self.rng_seed,
            );
        }

        if anti_collapse_rsv > 0 {
            let _ = dec.dec_bits(1);
        }

        unquant_energy_finalise(
            &mut self.old_band_e,
            &fine_quant,
            &fine_priority,
            total_bits - dec.tell(),
            &mut dec,
            channels,
        );
        self.last_final_range = dec.rng;

        // log2Amp + denormalize + IMDCT + overlap-add + de-emphasis
        let m = 1usize << LM_20MS;
        let mut out_ch = [[0.0f32; OPUS_FRAME_SAMPLES]; 2];
        for c in 0..channels {
            let mut freq = [0.0f32; OPUS_FRAME_SAMPLES];
            if !silence {
                for i in 0..NB_EBANDS {
                    let g = (self.old_band_e[c * NB_EBANDS + i] + E_MEANS[i]).exp2();
                    let s = m * E_BANDS[i];
                    let e = m * E_BANDS[i + 1];
                    for j in s..e {
                        freq[j] = norm_x[c][j] * g;
                    }
                }
            } else {
                for i in 0..NB_EBANDS {
                    self.old_band_e[c * NB_EBANDS + i] = -28.0;
                }
            }

            let mut td = [0.0f32; OPUS_FRAME_SAMPLES + OVERLAP];
            self.fft.mdct_backward(&freq, &mut td);
            for j in 0..OVERLAP {
                out_ch[c][j] = td[j] + self.overlap_mem[c][j];
            }
            for j in OVERLAP..OPUS_FRAME_SAMPLES {
                out_ch[c][j] = td[j];
            }
            self.overlap_mem[c].copy_from_slice(&td[OPUS_FRAME_SAMPLES..]);

            // De-emphasis (RFC 6716 §4.3.7.2)
            let mut mem = self.deemph_mem[c];
            for sample in out_ch[c].iter_mut() {
                let tmp = *sample + mem;
                mem = PREEMPH_ALPHA * tmp;
                *sample = tmp;
            }
            self.deemph_mem[c] = mem;
        }
        if channels == 1 {
            out_ch[1] = out_ch[0];
        }

        let mut pcm = Vec::with_capacity(OPUS_FRAME_SAMPLES * 2);
        for n in 0..OPUS_FRAME_SAMPLES {
            pcm.push(out_ch[0][n].round().clamp(-32768.0, 32767.0) as i16);
            pcm.push(out_ch[1][n].round().clamp(-32768.0, 32767.0) as i16);
        }
        Ok(pcm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn range_coder_round_trips_mixed_symbols_and_raw_bits_bit_exact() {
        let mut enc = RangeEncoder::new(64);
        enc.enc_bit_logp(0, 15);
        enc.enc_bit_logp(1, 3);
        enc.enc_icdf(2, &SPREAD_ICDF, 5);
        enc.enc_icdf(5, &TRIM_ICDF, 7);
        enc.enc_uint(12345, 20000);
        enc.enc_bits(0b10110, 5);
        let mut lap = -4;
        ec_laplace_encode(&mut enc, &mut lap, 101 << 7, 73 << 6);
        let enc_tell = enc.tell_frac();
        let enc_rng = enc.rng;
        let bytes = enc.finish();

        let mut dec = RangeDecoder::new(&bytes);
        assert_eq!(dec.dec_bit_logp(15), 0);
        assert_eq!(dec.dec_bit_logp(3), 1);
        assert_eq!(dec.dec_icdf(&SPREAD_ICDF, 5), 2);
        assert_eq!(dec.dec_icdf(&TRIM_ICDF, 7), 5);
        assert_eq!(dec.dec_uint(20000), 12345);
        assert_eq!(dec.dec_bits(5), 0b10110);
        assert_eq!(ec_laplace_decode(&mut dec, 101 << 7, 73 << 6), -4);
        assert_eq!(dec.tell_frac(), enc_tell);
        assert_eq!(
            dec.rng, enc_rng,
            "RFC 6716 §5.1 invariant: final rng must match"
        );
    }

    #[test]
    fn pvq_encode_decode_bijects_exact_vectors() {
        let test_vecs: &[&[i32]] = &[
            &[3, -2, 0, 1, -1, 0, 0, 2],
            &[-1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
            &[0, 5, -3, 2],
        ];
        for &v in test_vecs {
            let k: usize = v.iter().map(|x| x.unsigned_abs() as usize).sum();
            let mut enc = RangeEncoder::new(32);
            encode_pulses(v, k, &mut enc);
            let rng = enc.rng;
            let bytes = enc.finish();

            let mut dec = RangeDecoder::new(&bytes);
            let mut out = vec![0i32; v.len()];
            decode_pulses(&mut out, k, &mut dec);
            assert_eq!(out, v);
            assert_eq!(dec.rng, rng);
        }
    }

    #[test]
    fn mdct_1920_achieves_perfect_tdac_reconstruction() {
        let fft = Fft480::new();
        let mut overlap_in = [0.0f32; OVERLAP];
        let mut overlap_out = [0.0f32; OVERLAP];
        let mut orig = Vec::new();
        let mut recon = Vec::new();

        for frame_idx in 0..4usize {
            let mut in_buf = [0.0f32; OPUS_FRAME_SAMPLES + OVERLAP];
            in_buf[..OVERLAP].copy_from_slice(&overlap_in);
            for n in 0..OPUS_FRAME_SAMPLES {
                let t = (frame_idx * OPUS_FRAME_SAMPLES + n) as f32 / 48_000.0;
                let s = 12_000.0 * (2.0 * PI * 440.0 * t).sin()
                    + 5_000.0 * (2.0 * PI * 3_200.0 * t).cos();
                in_buf[OVERLAP + n] = s;
                orig.push(s);
            }
            overlap_in.copy_from_slice(&in_buf[OPUS_FRAME_SAMPLES..]);

            let mut spec = [0.0f32; OPUS_FRAME_SAMPLES];
            fft.mdct_forward(&in_buf, &mut spec);
            let mut td = [0.0f32; OPUS_FRAME_SAMPLES + OVERLAP];
            fft.mdct_backward(&spec, &mut td);
            for j in 0..OVERLAP {
                recon.push(td[j] + overlap_out[j]);
            }
            for j in OVERLAP..OPUS_FRAME_SAMPLES {
                recon.push(td[j]);
            }
            overlap_out.copy_from_slice(&td[OPUS_FRAME_SAMPLES..]);
        }

        // Compare steady-state frames (accounting for the 120-sample MDCT overlap delay).
        let mut max_err = 0.0f32;
        for i in 1200..3200 {
            let err = (orig[i - OVERLAP] - recon[i]).abs();
            max_err = max_err.max(err);
        }
        assert!(
            max_err < 0.05,
            "MDCT/IMDCT TDAC max error should be negligible, got {max_err}"
        );
    }

    #[test]
    fn opus_celt_48khz_stereo_round_trips_high_snr_music_and_tones() {
        let mut enc = OpusCeltEncoder::new(128);
        let mut dec = OpusCeltDecoder::new();
        let mut src_l = Vec::new();
        let mut src_r = Vec::new();
        let mut dec_l = Vec::new();
        let mut dec_r = Vec::new();

        for frame_idx in 0..12usize {
            let mut pcm = vec![0i16; OPUS_FRAME_SAMPLES * 2];
            for n in 0..OPUS_FRAME_SAMPLES {
                let t = (frame_idx * OPUS_FRAME_SAMPLES + n) as f32 / 48_000.0;
                // Distinct stereo harmonics (Left: 440 Hz + 2.2 kHz; Right: 660 Hz + 5.1 kHz)
                let l = (14_000.0 * (2.0 * PI * 440.0 * t).sin()
                    + 5_000.0 * (2.0 * PI * 2_200.0 * t).sin())
                .round() as i16;
                let r = (13_000.0 * (2.0 * PI * 660.0 * t).sin()
                    + 4_500.0 * (2.0 * PI * 5_100.0 * t).cos())
                .round() as i16;
                pcm[n * 2] = l;
                pcm[n * 2 + 1] = r;
                src_l.push(f64::from(l));
                src_r.push(f64::from(r));
            }
            let pkt = enc.encode_frame(&pcm).expect("encode_frame must succeed");
            assert_eq!(pkt[0], OPUS_TOC_CELT_FB_20MS_STEREO);
            assert_eq!(
                pkt.len(),
                321,
                "128 kbps 20ms frame = 1 TOC + 320 payload bytes"
            );
            let out = dec.decode_frame(&pkt).expect("decode_frame must succeed");
            assert_eq!(
                enc.last_final_range(),
                dec.last_final_range(),
                "frame {frame_idx}: RFC 6716 final range state must match bit-exact"
            );
            assert_eq!(out.len(), OPUS_FRAME_SAMPLES * 2);
            for n in 0..OPUS_FRAME_SAMPLES {
                dec_l.push(f64::from(out[n * 2]));
                dec_r.push(f64::from(out[n * 2 + 1]));
            }
        }

        // Measure steady-state SNR across frames 2..11 (aligned by 120-sample CELT overlap delay).
        let snr = |orig: &[f64], got: &[f64]| -> f64 {
            let mut sig = 0.0f64;
            let mut err = 0.0f64;
            for i in 1920..(11 * OPUS_FRAME_SAMPLES) {
                let o = orig[i - OVERLAP];
                let d = o - got[i];
                sig += o * o;
                err += d * d;
            }
            10.0 * (sig / err.max(1.0)).log10()
        };
        let snr_l = snr(&src_l, &dec_l);
        let snr_r = snr(&src_r, &dec_r);
        eprintln!("[OPUS CELT 128kbps STEREO] SNR L={snr_l:.2} dB, R={snr_r:.2} dB");
        assert!(snr_l > 25.0, "Left channel SNR too low: {snr_l:.2} dB");
        assert!(snr_r > 24.0, "Right channel SNR too low: {snr_r:.2} dB");
    }
}
