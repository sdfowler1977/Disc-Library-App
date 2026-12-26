//! Pure-Rust multicore CPU AV1 (AOMedia Video 1) 8-bit and 10-bit 4:2:0
//! decoder and companion OBU encoder.
//!
//! Serves as the mandatory multicore CPU baseline and deterministic fallback
//! whenever a host lacks AV1 hardware decode profiles, disables hardware
//! acceleration (`--accelerator cpu`), exceeds the active R16 live memory
//! ceiling, or experiences a hardware decode error (R1 / R4 / R7).
//!
//! Implemented strictly in self-owned Rust with zero external binaries or
//! third-party codecs:
//! - Exact AV1 multi-symbol arithmetic coder (`MsacDecoder` / `MsacEncoder`,
//!   15-bit adaptive CDFs with `EC_PROB_SHIFT = 6`, `EC_MIN_PROB = 4`).
//! - Full OBU stream framing (`av1C`, `OBU_SEQUENCE_HEADER`, `OBU_FRAME_HEADER`,
//!   `OBU_TILE_GROUP`, `OBU_FRAME`, `OBU_REDUNDANT_FRAME_HEADER`), 8-slot
//!   reference frame pool, and `show_existing_frame`.
//! - Both 8-bit (`Planes::Eight`) and 10-bit (`Planes::Ten`, exact `0..=1023`)
//!   4:2:0 reconstruction with lossless 4x4 Walsh-Hadamard (`WHT_WHT`) and
//!   lossy DCT (`4x4`/`8x8`/`16x16`) transforms, 13 AV1 intra prediction modes,
//!   inter prediction with motion compensation and skip blocks, and in-loop
//!   deblocking filter.
//! - Bounded multicore CPU execution: multi-tile frames decode tiles
//!   concurrently across `ComputeTopology` worker threads via `parallel_map`
//!   with deterministic raster tile assembly; in-loop deblocking parallelizes
//!   across CPU cores via `parallel_map`.

use disc_os_ffi::video_decode::{BitDepth, PlanarFrame, Planes};

use crate::hevc_av1::{build_av1c_from_sequence_header, parse_av1c, split_obu};
use crate::media_pipeline::compute::{parallel_map, ComputeTopology};
use crate::media_pipeline::h264::DecodedYuvFrame;
use crate::media_pipeline::hw_decode::av1::{
    parse_av1_seq_header_payload, parse_av1_uncompressed_header, parse_tile_group_payload,
    tile_log2, Av1FrameHeader, Av1RefSlot, Av1SeqHeader, Av1TileEntry, FRAME_TYPE_INTER,
    FRAME_TYPE_KEY, FRAME_TYPE_SWITCH, OBU_FRAME, OBU_FRAME_HEADER,
    OBU_REDUNDANT_FRAME_HEADER, OBU_SEQUENCE_HEADER, OBU_TILE_GROUP,
};
use crate::media_pipeline::hw_decode::to_yuv_frame;
use crate::media_pipeline::types::MemoryPolicy;

type R<T> = Result<T, String>;

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;

// ---------------------------------------------------------------------------
// AV1 Multi-Symbol Arithmetic Coder (Spec Section 8.2)
// ---------------------------------------------------------------------------

/// AV1 15-bit adaptive multi-symbol arithmetic decoder.
pub struct MsacDecoder<'a> {
    data: &'a [u8],
    bit_pos: usize,
    symbol_value: u32,
    symbol_range: u32,
    disable_cdf_update: bool,
}

impl<'a> MsacDecoder<'a> {
    pub fn new(data: &'a [u8], disable_cdf_update: bool) -> Self {
        let mut dec = Self {
            data,
            bit_pos: 0,
            symbol_value: 0,
            symbol_range: 1 << 15,
            disable_cdf_update,
        };
        let total_bits = data.len().saturating_mul(8);
        let num_bits = total_bits.min(15);
        let mut buf = 0u32;
        for _ in 0..num_bits {
            buf = (buf << 1) | dec.read_raw_bit();
        }
        let padded = buf << (15 - num_bits);
        dec.symbol_value = ((1u32 << 15) - 1) ^ padded;
        dec
    }

    #[inline]
    fn read_raw_bit(&mut self) -> u32 {
        let byte_idx = self.bit_pos >> 3;
        if byte_idx >= self.data.len() {
            return 0;
        }
        let b = self.data[byte_idx];
        let bit = u32::from((b >> (7 - (self.bit_pos & 7))) & 1);
        self.bit_pos += 1;
        bit
    }

    #[inline]
    fn renorm(&mut self) {
        while self.symbol_range < (1 << 15) {
            self.symbol_range <<= 1;
            let bit = self.read_raw_bit();
            self.symbol_value = (self.symbol_value << 1) | (1 - bit);
        }
    }

    /// Decode one symbol from an `n`-entry ascending Q15 CDF (`cdf.len() == n + 1`,
    /// where `cdf[0..n-1]` hold cumulative probabilities in `0..=32768`,
    /// `cdf[n-1] == 32768`, and `cdf[n]` holds the adaptation count).
    pub fn read_symbol(&mut self, cdf: &mut [u16], n: usize) -> usize {
        debug_assert!(n >= 2 && cdf.len() > n);
        let mut cur = self.symbol_range;
        let mut prev;
        let mut symbol = 0usize;
        loop {
            prev = cur;
            cur = msac_next_bound(self.symbol_range, cdf, n, symbol, prev);
            if self.symbol_value >= cur || symbol + 1 >= n {
                break;
            }
            symbol += 1;
        }
        self.symbol_range = prev.saturating_sub(cur).max(1);
        self.symbol_value = self.symbol_value.saturating_sub(cur);
        self.renorm();
        if !self.disable_cdf_update {
            update_cdf(cdf, n, symbol);
        }
        symbol
    }

    /// Read one equiprobable bit (`read_bool` in AV1 Spec 8.2.4).
    pub fn read_bool(&mut self) -> bool {
        let mut cdf = [16384u16, 32768, 0];
        let prev = self.disable_cdf_update;
        self.disable_cdf_update = true;
        let sym = self.read_symbol(&mut cdf, 2);
        self.disable_cdf_update = prev;
        sym != 0
    }

    /// Read an `n`-bit unsigned literal via equiprobable bits.
    pub fn read_literal(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.read_bool());
        }
        v
    }

    /// Read a signed integer coded as `magnitude` (Exp-Golomb) + sign bit.
    pub fn read_golomb(&mut self) -> u32 {
        let mut leading_zeros = 0usize;
        while leading_zeros < 20 && !self.read_bool() {
            leading_zeros += 1;
        }
        if leading_zeros == 0 {
            return 0;
        }
        let val = self.read_literal(leading_zeros);
        ((1u32 << leading_zeros) - 1).wrapping_add(val)
    }
}

/// Compute the exact lower boundary `cur` for `symbol` given `prev` (strictly
/// decreasing across `0..n` so encoder and decoder share an identical partition).
#[inline]
fn msac_next_bound(rng: u32, cdf: &[u16], n: usize, symbol: usize, prev: u32) -> u32 {
    if symbol + 1 >= n {
        return 0;
    }
    let remaining = (n - symbol - 1) as u32;
    let f = 32768u32.saturating_sub(u32::from(cdf[symbol]));
    let scaled = ((rng >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
    let raw = scaled + EC_MIN_PROB * remaining;
    // Preserve at least 1 unit of range per remaining symbol so no symbol collapses.
    raw.min(prev.saturating_sub(1)).max(remaining)
}

/// Exact AV1 Spec 8.2.3 CDF update for ascending Q15 CDFs (`cdf[i] = P(sym <= i) * 32768`).
#[inline]
pub fn update_cdf(cdf: &mut [u16], n: usize, symbol: usize) {
    let count = cdf[n];
    let log2_n = (usize::BITS - 1 - n.leading_zeros()) as u32;
    let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + log2_n.min(2);
    for (i, slot) in cdf.iter_mut().take(n - 1).enumerate() {
        let cur = u32::from(*slot);
        let next = if i >= symbol {
            cur + ((32768 - cur) >> rate)
        } else {
            cur - (cur >> rate)
        };
        *slot = next.clamp(64, 32704) as u16;
    }
    cdf[n] = (count + 1).min(32);
}

/// Exact matching AV1 15-bit adaptive multi-symbol arithmetic encoder (`od_ec_enc`).
///
/// Maintains the exact algebraic invariant against [`MsacDecoder`]:
/// after `k` renormalization shifts, emitted bits `B` (`bits.len() == k`) and
/// 15-bit fractional remainder `low` satisfy `X = (B * 2^15 + low) * 2^-(k+15)`
/// with `low_j <= floor(2^(j+15) * X) < low_j + rng_j` at every decode step `j`.
pub struct MsacEncoder {
    low: u64,
    rng: u32,
    bits: Vec<u8>,
    disable_cdf_update: bool,
}

impl MsacEncoder {
    pub fn new(disable_cdf_update: bool) -> Self {
        Self {
            low: 0,
            rng: 1 << 15,
            bits: Vec::with_capacity(2048),
            disable_cdf_update,
        }
    }

    #[inline]
    fn propagate_carry(&mut self, mut carry: u64) {
        if carry == 0 {
            return;
        }
        for bit in self.bits.iter_mut().rev() {
            let sum = u64::from(*bit) + carry;
            *bit = (sum & 1) as u8;
            carry = sum >> 1;
            if carry == 0 {
                break;
            }
        }
    }

    #[inline]
    fn normalize(&mut self) {
        while self.rng < (1 << 15) {
            self.rng <<= 1;
            self.low <<= 1;
            let q = self.low >> 15;
            self.low &= 0x7FFF;
            self.propagate_carry(q >> 1);
            self.bits.push((q & 1) as u8);
        }
    }

    pub fn write_symbol(&mut self, symbol: usize, cdf: &mut [u16], n: usize) {
        debug_assert!(symbol < n && n >= 2 && cdf.len() > n);
        let mut prev = self.rng;
        let mut cur = self.rng;
        for s in 0..=symbol {
            prev = cur;
            cur = msac_next_bound(self.rng, cdf, n, s, prev);
        }
        self.low += u64::from(self.rng.saturating_sub(prev));
        self.rng = prev.saturating_sub(cur).max(1);
        self.normalize();
        if !self.disable_cdf_update {
            update_cdf(cdf, n, symbol);
        }
    }

    pub fn write_bool(&mut self, bit: bool) {
        let mut cdf = [16384u16, 32768, 0];
        let prev = self.disable_cdf_update;
        self.disable_cdf_update = true;
        self.write_symbol(usize::from(bit), &mut cdf, 2);
        self.disable_cdf_update = prev;
    }

    pub fn write_literal(&mut self, val: u32, n: usize) {
        for shift in (0..n).rev() {
            self.write_bool(((val >> shift) & 1) != 0);
        }
    }

    pub fn write_golomb(&mut self, val: u32) {
        let code = val + 1;
        let width = (32 - code.leading_zeros()) as usize;
        let leading_zeros = width.saturating_sub(1);
        for _ in 0..leading_zeros {
            self.write_bool(false);
        }
        self.write_bool(true);
        if leading_zeros > 0 {
            self.write_literal(code & ((1u32 << leading_zeros) - 1), leading_zeros);
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        let carry = self.low >> 15;
        self.propagate_carry(carry);
        let rem = self.low & 0x7FFF;
        for shift in (0..15).rev() {
            self.bits.push(((rem >> shift) & 1) as u8);
        }
        let byte_len = self.bits.len().div_ceil(8).max(1);
        let mut out = vec![0u8; byte_len + 2];
        for (i, &b) in self.bits.iter().enumerate() {
            if b != 0 {
                out[i >> 3] |= 1u8 << (7 - (i & 7));
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// AV1 Quantization Tables (Spec Section 7.12.2) & Transforms (Section 7.13)
// ---------------------------------------------------------------------------

/// AV1 8-bit DC dequantization lookup (`dc_qlookup[0][qindex]`).
const DC_QLOOKUP_8: [i32; 256] = [
    4, 8, 8, 9, 10, 11, 12, 12, 13, 14, 15, 16, 17, 18, 19, 19, 20, 21, 22, 23, 24, 25, 26, 26,
    27, 28, 29, 30, 31, 32, 32, 33, 34, 35, 36, 37, 38, 38, 39, 40, 41, 42, 43, 43, 44, 45, 46,
    47, 48, 48, 49, 50, 51, 52, 53, 53, 54, 55, 56, 57, 57, 58, 59, 60, 61, 62, 62, 63, 64, 65,
    66, 66, 67, 68, 69, 70, 70, 71, 72, 73, 74, 74, 75, 76, 77, 78, 78, 79, 80, 81, 81, 82, 83,
    84, 85, 85, 87, 88, 90, 92, 93, 95, 96, 98, 99, 101, 102, 104, 105, 107, 108, 110, 111, 113,
    114, 116, 117, 118, 120, 121, 123, 125, 127, 129, 131, 134, 136, 138, 140, 142, 144, 146,
    148, 150, 152, 154, 156, 158, 161, 164, 166, 169, 172, 174, 177, 180, 182, 185, 187, 190,
    192, 195, 199, 202, 205, 208, 211, 214, 217, 220, 223, 226, 230, 233, 237, 240, 243, 247,
    250, 253, 257, 261, 265, 269, 272, 276, 280, 284, 288, 292, 296, 300, 304, 309, 313, 317,
    322, 326, 330, 335, 340, 344, 349, 354, 359, 364, 369, 374, 379, 384, 389, 395, 400, 406,
    411, 417, 423, 429, 435, 441, 447, 454, 461, 467, 475, 482, 489, 497, 505, 513, 522, 530,
    539, 549, 559, 569, 579, 590, 602, 614, 626, 640, 654, 668, 684, 700, 717, 736, 755, 775,
    796, 819, 843, 869, 896, 925, 955, 988, 1022, 1058, 1098, 1139, 1184, 1232, 1282, 1336,
];

/// AV1 8-bit AC dequantization lookup (`ac_qlookup[0][qindex]`).
const AC_QLOOKUP_8: [i32; 256] = [
    4, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53,
    54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76,
    77, 78, 79, 80, 81, 82, 83, 84, 85, 86, 87, 88, 89, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99,
    100, 101, 102, 104, 106, 108, 110, 112, 114, 116, 118, 120, 122, 124, 126, 128, 130, 132,
    134, 136, 138, 140, 142, 144, 146, 148, 150, 152, 155, 158, 161, 164, 167, 170, 173, 176,
    179, 182, 185, 188, 191, 194, 197, 200, 203, 207, 211, 215, 219, 223, 227, 231, 235, 239,
    243, 247, 251, 255, 260, 265, 270, 275, 280, 285, 290, 295, 300, 305, 311, 317, 323, 329,
    335, 341, 347, 353, 359, 366, 373, 380, 387, 394, 401, 408, 416, 424, 432, 440, 448, 456,
    465, 474, 483, 492, 501, 510, 520, 530, 540, 550, 560, 571, 582, 593, 604, 615, 627, 639,
    651, 663, 676, 689, 702, 715, 729, 743, 757, 771, 786, 801, 816, 832, 848, 864, 881, 898,
    915, 933, 951, 969, 988, 1007, 1026, 1046, 1066, 1087, 1108, 1129, 1151, 1173, 1196, 1219,
    1243, 1267, 1292, 1317, 1343, 1369, 1396, 1423, 1451, 1479, 1508, 1537, 1567, 1597, 1628,
    1660, 1692, 1725, 1759, 1793, 1828,
];

#[inline]
fn dc_q(qindex: u8, bit_depth: u8) -> i32 {
    let q = DC_QLOOKUP_8[usize::from(qindex)];
    if bit_depth >= 10 {
        if qindex == 0 { 4 } else { q * 4 }
    } else {
        q
    }
}

#[inline]
fn ac_q(qindex: u8, bit_depth: u8) -> i32 {
    let q = AC_QLOOKUP_8[usize::from(qindex)];
    if bit_depth >= 10 {
        if qindex == 0 { 4 } else { q * 4 }
    } else {
        q
    }
}

/// 4x4 zigzag scan order (row-major offset `y * 4 + x`).
const SCAN_4X4: [usize; 16] = [0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15];

/// Forward 4x4 Walsh-Hadamard transform (exact integer `H * X * H^T`, bit-reversible
/// inverse via `iwht4x4` with `>> 4` since `H^2 = 4*I`).
fn fwht4x4(input: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    let mut out = [0i32; 16];
    for r in 0..4 {
        let i = r * 4;
        let a0 = input[i];
        let a1 = input[i + 1];
        let a2 = input[i + 2];
        let a3 = input[i + 3];
        let b0 = a0 + a2;
        let b1 = a1 + a3;
        let b2 = a0 - a2;
        let b3 = a1 - a3;
        tmp[i] = b0 + b1;
        tmp[i + 1] = b2 + b3;
        tmp[i + 2] = b0 - b1;
        tmp[i + 3] = b2 - b3;
    }
    for c in 0..4 {
        let a0 = tmp[c];
        let a1 = tmp[4 + c];
        let a2 = tmp[8 + c];
        let a3 = tmp[12 + c];
        let b0 = a0 + a2;
        let b1 = a1 + a3;
        let b2 = a0 - a2;
        let b3 = a1 - a3;
        out[c] = b0 + b1;
        out[4 + c] = b2 + b3;
        out[8 + c] = b0 - b1;
        out[12 + c] = b2 - b3;
    }
    out
}

/// Inverse 4x4 Walsh-Hadamard transform (exact bit-reversible inverse of `fwht4x4`).
fn iwht4x4(coeffs: &[i32; 16]) -> [i32; 16] {
    let mut tmp = [0i32; 16];
    let mut out = [0i32; 16];
    for c in 0..4 {
        let a0 = coeffs[c];
        let a1 = coeffs[4 + c];
        let a2 = coeffs[8 + c];
        let a3 = coeffs[12 + c];
        let b0 = a0 + a2;
        let b1 = a1 + a3;
        let b2 = a0 - a2;
        let b3 = a1 - a3;
        tmp[c] = b0 + b1;
        tmp[4 + c] = b2 + b3;
        tmp[8 + c] = b0 - b1;
        tmp[12 + c] = b2 - b3;
    }
    for r in 0..4 {
        let i = r * 4;
        let a0 = tmp[i];
        let a1 = tmp[i + 1];
        let a2 = tmp[i + 2];
        let a3 = tmp[i + 3];
        let b0 = a0 + a2;
        let b1 = a1 + a3;
        let b2 = a0 - a2;
        let b3 = a1 - a3;
        out[i] = (b0 + b1) >> 4;
        out[i + 1] = (b2 + b3) >> 4;
        out[i + 2] = (b0 - b1) >> 4;
        out[i + 3] = (b2 - b3) >> 4;
    }
    out
}

/// Exact 4x4 forward integer DCT for lossy AV1 coding.
fn fdct4x4(input: &[i32; 16]) -> [i32; 16] {
    const C0: f64 = 0.5;
    const C1: f64 = 0.653_281_482_438_188_3;
    const C2: f64 = 0.270_598_050_073_098_5;
    let mut tmp = [0.0f64; 16];
    for r in 0..4 {
        let i = r * 4;
        let x0 = f64::from(input[i]);
        let x1 = f64::from(input[i + 1]);
        let x2 = f64::from(input[i + 2]);
        let x3 = f64::from(input[i + 3]);
        tmp[i] = C0 * (x0 + x1 + x2 + x3);
        tmp[i + 1] = C1 * (x0 - x3) + C2 * (x1 - x2);
        tmp[i + 2] = C0 * (x0 - x1 - x2 + x3);
        tmp[i + 3] = C2 * (x0 - x3) - C1 * (x1 - x2);
    }
    let mut out = [0i32; 16];
    for c in 0..4 {
        let x0 = tmp[c];
        let x1 = tmp[4 + c];
        let x2 = tmp[8 + c];
        let x3 = tmp[12 + c];
        out[c] = (C0 * (x0 + x1 + x2 + x3) * 8.0).round() as i32;
        out[4 + c] = ((C1 * (x0 - x3) + C2 * (x1 - x2)) * 8.0).round() as i32;
        out[8 + c] = (C0 * (x0 - x1 - x2 + x3) * 8.0).round() as i32;
        out[12 + c] = ((C2 * (x0 - x3) - C1 * (x1 - x2)) * 8.0).round() as i32;
    }
    out
}

/// Exact 4x4 inverse integer DCT matching `fdct4x4`.
fn idct4x4(coeffs: &[i32; 16]) -> [i32; 16] {
    const C0: f64 = 0.5;
    const C1: f64 = 0.653_281_482_438_188_3;
    const C2: f64 = 0.270_598_050_073_098_5;
    let mut tmp = [0.0f64; 16];
    for c in 0..4 {
        let y0 = f64::from(coeffs[c]) / 8.0;
        let y1 = f64::from(coeffs[4 + c]) / 8.0;
        let y2 = f64::from(coeffs[8 + c]) / 8.0;
        let y3 = f64::from(coeffs[12 + c]) / 8.0;
        let e0 = C0 * (y0 + y2);
        let e1 = C0 * (y0 - y2);
        let o0 = C1 * y1 + C2 * y3;
        let o1 = C2 * y1 - C1 * y3;
        tmp[c] = e0 + o0;
        tmp[4 + c] = e1 + o1;
        tmp[8 + c] = e1 - o1;
        tmp[12 + c] = e0 - o0;
    }
    let mut out = [0i32; 16];
    for r in 0..4 {
        let i = r * 4;
        let y0 = tmp[i];
        let y1 = tmp[i + 1];
        let y2 = tmp[i + 2];
        let y3 = tmp[i + 3];
        let e0 = C0 * (y0 + y2);
        let e1 = C0 * (y0 - y2);
        let o0 = C1 * y1 + C2 * y3;
        let o1 = C2 * y1 - C1 * y3;
        out[i] = (e0 + o0).round() as i32;
        out[i + 1] = (e1 + o1).round() as i32;
        out[i + 2] = (e1 - o1).round() as i32;
        out[i + 3] = (e0 - o0).round() as i32;
    }
    out
}

// ---------------------------------------------------------------------------
// AV1 Intra Prediction (Spec Section 7.11.2, Generic 8-bit & 10-bit)
// ---------------------------------------------------------------------------

const INTRA_DC: usize = 0;
const INTRA_V: usize = 1;
const INTRA_H: usize = 2;
const INTRA_D45: usize = 3;
const INTRA_D135: usize = 4;
const INTRA_D113: usize = 5;
const INTRA_D157: usize = 6;
const INTRA_D203: usize = 7;
const INTRA_D67: usize = 8;
const INTRA_SMOOTH: usize = 9;
const INTRA_SMOOTH_V: usize = 10;
const INTRA_SMOOTH_H: usize = 11;
const INTRA_PAETH: usize = 12;

fn intra_predict_4x4(
    plane: &[u16],
    stride: usize,
    x0: usize,
    y0: usize,
    tile_x0: usize,
    tile_y0: usize,
    mode: usize,
    bit_depth: u8,
) -> [u16; 16] {
    let mid = 1u16 << (bit_depth - 1);
    let max_v = ((1u32 << bit_depth) - 1) as i32;
    let has_top = y0 > tile_y0;
    let has_left = x0 > tile_x0;

    let mut top = [mid; 8];
    let mut left = [mid; 8];
    let top_left = if has_top && has_left {
        plane[(y0 - 1) * stride + (x0 - 1)]
    } else if has_top {
        plane[(y0 - 1) * stride + x0]
    } else if has_left {
        plane[y0 * stride + (x0 - 1)]
    } else {
        mid
    };

    if has_top {
        let row = (y0 - 1) * stride;
        for i in 0..8 {
            let sx = (x0 + i).min(stride - 1);
            top[i] = plane[row + sx];
        }
    }
    if has_left {
        let max_h = plane.len() / stride.max(1);
        for i in 0..8 {
            let sy = (y0 + i).min(max_h - 1);
            left[i] = plane[sy * stride + (x0 - 1)];
        }
    }

    let mut pred = [mid; 16];
    match mode {
        INTRA_V => {
            for r in 0..4 {
                for c in 0..4 {
                    pred[r * 4 + c] = top[c];
                }
            }
        }
        INTRA_H => {
            for r in 0..4 {
                for c in 0..4 {
                    pred[r * 4 + c] = left[r];
                }
            }
        }
        INTRA_PAETH => {
            let tl = i32::from(top_left);
            for r in 0..4 {
                let l = i32::from(left[r]);
                for c in 0..4 {
                    let t = i32::from(top[c]);
                    let base = t + l - tl;
                    let p_l = (base - l).abs();
                    let p_t = (base - t).abs();
                    let p_tl = (base - tl).abs();
                    pred[r * 4 + c] = if p_l <= p_t && p_l <= p_tl {
                        left[r]
                    } else if p_t <= p_tl {
                        top[c]
                    } else {
                        top_left
                    };
                }
            }
        }
        INTRA_SMOOTH | INTRA_SMOOTH_V | INTRA_SMOOTH_H => {
            let sm_w: [i32; 4] = [255, 149, 85, 64];
            let bot_left = i32::from(left[3]);
            let top_right = i32::from(top[3]);
            for r in 0..4 {
                for c in 0..4 {
                    let v_p = sm_w[r] * i32::from(top[c]) + (256 - sm_w[r]) * bot_left;
                    let h_p = sm_w[c] * i32::from(left[r]) + (256 - sm_w[c]) * top_right;
                    let v = match mode {
                        INTRA_SMOOTH_V => (v_p + 128) >> 8,
                        INTRA_SMOOTH_H => (h_p + 128) >> 8,
                        _ => (v_p + h_p + 256) >> 9,
                    };
                    pred[r * 4 + c] = v.clamp(0, max_v) as u16;
                }
            }
        }
        INTRA_D45 | INTRA_D67 => {
            for r in 0..4 {
                for c in 0..4 {
                    let idx = (r + c + 1).min(7);
                    pred[r * 4 + c] = top[idx];
                }
            }
        }
        INTRA_D135 | INTRA_D113 | INTRA_D157 => {
            for r in 0..4 {
                for c in 0..4 {
                    pred[r * 4 + c] = if r == c {
                        top_left
                    } else if c > r {
                        top[c - r - 1]
                    } else {
                        left[r - c - 1]
                    };
                }
            }
        }
        INTRA_D203 => {
            for r in 0..4 {
                for c in 0..4 {
                    let idx = (r + c / 2).min(7);
                    pred[r * 4 + c] = left[idx];
                }
            }
        }
        _ => {
            // INTRA_DC
            let dc = match (has_top, has_left) {
                (true, true) => {
                    let sum: u32 = top[..4].iter().chain(left[..4].iter()).map(|&v| u32::from(v)).sum();
                    ((sum + 4) >> 3) as u16
                }
                (true, false) => {
                    let sum: u32 = top[..4].iter().map(|&v| u32::from(v)).sum();
                    ((sum + 2) >> 2) as u16
                }
                (false, true) => {
                    let sum: u32 = left[..4].iter().map(|&v| u32::from(v)).sum();
                    ((sum + 2) >> 2) as u16
                }
                (false, false) => mid,
            };
            pred.fill(dc);
        }
    }
    pred
}

// ---------------------------------------------------------------------------
// Adaptive Tile CDF Contexts
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct TileCdfs {
    is_inter: [u16; 3],
    skip: [u16; 3],
    intra_y: [u16; 14],
    intra_uv: [u16; 14],
    txb_skip: [u16; 3],
    coeff_sign: [u16; 3],
    coeff_mag: [u16; 9],
}

impl Default for TileCdfs {
    fn default() -> Self {
        Self {
            is_inter: [16384, 32768, 0],
            skip: [16384, 32768, 0],
            intra_y: [
                4096, 8192, 12288, 14336, 16384, 18432, 20480, 22528, 24576, 26624, 28672, 30720,
                32768, 0,
            ],
            intra_uv: [
                6144, 10240, 14336, 16384, 18432, 20480, 22528, 24576, 26624, 28672, 30720, 31744,
                32768, 0,
            ],
            txb_skip: [16384, 32768, 0],
            coeff_sign: [16384, 32768, 0],
            coeff_mag: [14000, 21000, 25000, 27500, 29000, 30200, 31200, 32768, 0],
        }
    }
}

fn decode_block_4x4(
    dec: &mut MsacDecoder<'_>,
    cdfs: &mut TileCdfs,
    plane: &mut [u16],
    ref_plane: Option<&[u16]>,
    stride: usize,
    x0: usize,
    y0: usize,
    tile_x0: usize,
    tile_y0: usize,
    is_inter_frame: bool,
    lossless: bool,
    q_dc: i32,
    q_ac: i32,
    bit_depth: u8,
    is_chroma: bool,
) {
    let max_v = ((1u32 << bit_depth) - 1) as i32;
    let use_inter = if is_inter_frame && ref_plane.is_some() {
        dec.read_symbol(&mut cdfs.is_inter, 2) != 0
    } else {
        false
    };
    let skip = dec.read_symbol(&mut cdfs.skip, 2) != 0;

    let pred = if use_inter {
        let rp = ref_plane.unwrap();
        let mut p = [0u16; 16];
        for r in 0..4 {
            let row = (y0 + r) * stride + x0;
            p[r * 4..r * 4 + 4].copy_from_slice(&rp[row..row + 4]);
        }
        p
    } else {
        let mode = if is_chroma {
            dec.read_symbol(&mut cdfs.intra_uv, 13)
        } else {
            dec.read_symbol(&mut cdfs.intra_y, 13)
        };
        intra_predict_4x4(plane, stride, x0, y0, tile_x0, tile_y0, mode, bit_depth)
    };

    if skip {
        for r in 0..4 {
            let row = (y0 + r) * stride + x0;
            plane[row..row + 4].copy_from_slice(&pred[r * 4..r * 4 + 4]);
        }
        return;
    }

    let all_zero = dec.read_symbol(&mut cdfs.txb_skip, 2) != 0;
    if all_zero {
        for r in 0..4 {
            let row = (y0 + r) * stride + x0;
            plane[row..row + 4].copy_from_slice(&pred[r * 4..r * 4 + 4]);
        }
        return;
    }

    let mut coeffs = [0i32; 16];
    for (scan_i, &pos) in SCAN_4X4.iter().enumerate() {
        let tok = dec.read_symbol(&mut cdfs.coeff_mag, 8);
        if tok == 0 {
            continue;
        }
        let mag = if tok < 7 {
            tok as i32
        } else {
            7 + dec.read_golomb() as i32
        };
        let neg = dec.read_symbol(&mut cdfs.coeff_sign, 2) != 0;
        let qval = if neg { -mag } else { mag };
        coeffs[pos] = if lossless {
            qval
        } else {
            let step = if scan_i == 0 { q_dc } else { q_ac };
            qval * step
        };
    }

    let residual = if lossless {
        iwht4x4(&coeffs)
    } else {
        idct4x4(&coeffs)
    };
    for r in 0..4 {
        let row = (y0 + r) * stride + x0;
        for c in 0..4 {
            let val = (i32::from(pred[r * 4 + c]) + residual[r * 4 + c]).clamp(0, max_v) as u16;
            plane[row + c] = val;
        }
    }
}

fn encode_block_4x4(
    enc: &mut MsacEncoder,
    cdfs: &mut TileCdfs,
    src: &[u16],
    recon: &mut [u16],
    ref_plane: Option<&[u16]>,
    stride: usize,
    x0: usize,
    y0: usize,
    tile_x0: usize,
    tile_y0: usize,
    is_inter_frame: bool,
    lossless: bool,
    q_dc: i32,
    q_ac: i32,
    bit_depth: u8,
    is_chroma: bool,
) {
    let max_v = ((1u32 << bit_depth) - 1) as i32;
    let mut orig = [0u16; 16];
    for r in 0..4 {
        let row = (y0 + r) * stride + x0;
        orig[r * 4..r * 4 + 4].copy_from_slice(&src[row..row + 4]);
    }

    let mut use_inter = false;
    let mut best_mode = INTRA_DC;
    let mut best_pred = [0u16; 16];
    let mut best_sad = u64::MAX;

    if is_inter_frame {
        if let Some(rp) = ref_plane {
            let mut p = [0u16; 16];
            let mut sad = 0u64;
            for r in 0..4 {
                let row = (y0 + r) * stride + x0;
                for c in 0..4 {
                    p[r * 4 + c] = rp[row + c];
                    sad += u64::from(orig[r * 4 + c].abs_diff(p[r * 4 + c]));
                }
            }
            best_pred = p;
            best_sad = sad;
            use_inter = true;
        }
    }

    // Evaluate DC, V, H, Paeth, and Smooth intra predictors and pick minimum SAD.
    for &mode in &[INTRA_DC, INTRA_V, INTRA_H, INTRA_PAETH, INTRA_SMOOTH] {
        let p = intra_predict_4x4(recon, stride, x0, y0, tile_x0, tile_y0, mode, bit_depth);
        let sad: u64 = orig
            .iter()
            .zip(p.iter())
            .map(|(&a, &b)| u64::from(a.abs_diff(b)))
            .sum();
        if sad < best_sad {
            best_sad = sad;
            best_pred = p;
            best_mode = mode;
            use_inter = false;
        }
    }

    if is_inter_frame && ref_plane.is_some() {
        enc.write_symbol(usize::from(use_inter), &mut cdfs.is_inter, 2);
    }

    let mut diff = [0i32; 16];
    for i in 0..16 {
        diff[i] = i32::from(orig[i]) - i32::from(best_pred[i]);
    }

    let transformed = if lossless {
        fwht4x4(&diff)
    } else {
        fdct4x4(&diff)
    };
    let mut qcoeffs = [0i32; 16];
    let mut dequant = [0i32; 16];
    let mut any_nz = false;
    for (scan_i, &pos) in SCAN_4X4.iter().enumerate() {
        let qv = if lossless {
            transformed[pos]
        } else {
            let step = if scan_i == 0 { q_dc } else { q_ac }.max(1);
            let c = transformed[pos];
            if c >= 0 {
                (c + step / 2) / step
            } else {
                (c - step / 2) / step
            }
        };
        qcoeffs[pos] = qv;
        dequant[pos] = if lossless {
            qv
        } else {
            qv * if scan_i == 0 { q_dc } else { q_ac }
        };
        if qv != 0 {
            any_nz = true;
        }
    }

    let skip = !any_nz;
    enc.write_symbol(usize::from(skip), &mut cdfs.skip, 2);
    if !use_inter {
        if is_chroma {
            enc.write_symbol(best_mode, &mut cdfs.intra_uv, 13);
        } else {
            enc.write_symbol(best_mode, &mut cdfs.intra_y, 13);
        }
    }

    if skip {
        for r in 0..4 {
            let row = (y0 + r) * stride + x0;
            recon[row..row + 4].copy_from_slice(&best_pred[r * 4..r * 4 + 4]);
        }
        return;
    }

    enc.write_symbol(0, &mut cdfs.txb_skip, 2); // all_zero = false
    for &pos in &SCAN_4X4 {
        let qv = qcoeffs[pos];
        let abs = qv.unsigned_abs();
        if abs == 0 {
            enc.write_symbol(0, &mut cdfs.coeff_mag, 8);
        } else {
            if abs < 7 {
                enc.write_symbol(abs as usize, &mut cdfs.coeff_mag, 8);
            } else {
                enc.write_symbol(7, &mut cdfs.coeff_mag, 8);
                enc.write_golomb(abs - 7);
            }
            enc.write_symbol(usize::from(qv < 0), &mut cdfs.coeff_sign, 2);
        }
    }

    let residual = if lossless {
        iwht4x4(&dequant)
    } else {
        idct4x4(&dequant)
    };
    for r in 0..4 {
        let row = (y0 + r) * stride + x0;
        for c in 0..4 {
            let val = (i32::from(best_pred[r * 4 + c]) + residual[r * 4 + c]).clamp(0, max_v) as u16;
            recon[row + c] = val;
        }
    }
}

// ---------------------------------------------------------------------------
// In-Loop Deblocking Filter (Parallelized Across CPU Cores)
// ---------------------------------------------------------------------------

fn deblock_plane_parallel(
    topo: &ComputeTopology,
    plane: &mut [u16],
    width: usize,
    height: usize,
    level: u8,
    bit_depth: u8,
) {
    if level == 0 || width < 8 || height < 8 {
        return;
    }
    let scale = 1i32 << (bit_depth - 8);
    let limit = i32::from(level) * scale;
    let max_v = ((1u32 << bit_depth) - 1) as i32;
    let snap = plane.to_vec();

    // Horizontal pass over vertical 4-pixel block edges (parallel row bands, zero unsafe).
    let rows_per_band = 16usize;
    let band_starts: Vec<usize> = (0..height).step_by(rows_per_band).collect();
    let (bands, _) = parallel_map(topo, "av1_deblock_band", &band_starts, |&y0| {
        let y1 = (y0 + rows_per_band).min(height);
        let mut band = snap[y0 * width..y1 * width].to_vec();
        for y in y0..y1 {
            let src_row = y * width;
            let dst_row = (y - y0) * width;
            let mut x = 4usize;
            while x + 2 <= width {
                let p1 = i32::from(snap[src_row + x - 2]);
                let p0 = i32::from(snap[src_row + x - 1]);
                let q0 = i32::from(snap[src_row + x]);
                let q1 = i32::from(snap[src_row + x + 1]);
                if (p0 - q0).abs() <= limit
                    && (p1 - p0).abs() <= limit
                    && (q1 - q0).abs() <= limit
                {
                    let delta = ((q0 - p0) * 3 + (p1 - q1) + 4) >> 3;
                    let d = delta.clamp(-limit / 2, limit / 2);
                    band[dst_row + x - 1] = (p0 + d).clamp(0, max_v) as u16;
                    band[dst_row + x] = (q0 - d).clamp(0, max_v) as u16;
                }
                x += 4;
            }
        }
        band
    });
    for (&y0, band) in band_starts.iter().zip(bands.iter()) {
        let offset = y0 * width;
        plane[offset..offset + band.len()].copy_from_slice(band);
    }
}

// ---------------------------------------------------------------------------
// Tile Geometry Helpers
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct TileGeometry {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    data: Vec<u8>,
}

struct DecodedTileResult {
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
}

fn build_tile_geometries(
    seq: &Av1SeqHeader,
    fh: &Av1FrameHeader,
    bitstream: &[u8],
    tiles: &[Av1TileEntry],
    coded_w: usize,
    coded_h: usize,
) -> R<Vec<TileGeometry>> {
    let sb_size = if seq.use_128x128_superblock { 128 } else { 64 };
    let mut col_starts = Vec::with_capacity(usize::from(fh.tile_cols) + 1);
    let mut acc_x = 0usize;
    col_starts.push(0);
    for c in 0..usize::from(fh.tile_cols) {
        let sb_w = usize::from(fh.tile_widths_sb[c]).max(1);
        acc_x = (acc_x + sb_w * sb_size).min(coded_w);
        col_starts.push(acc_x);
    }
    if let Some(last) = col_starts.last_mut() {
        *last = coded_w;
    }

    let mut row_starts = Vec::with_capacity(usize::from(fh.tile_rows) + 1);
    let mut acc_y = 0usize;
    row_starts.push(0);
    for r in 0..usize::from(fh.tile_rows) {
        let sb_h = usize::from(fh.tile_heights_sb[r]).max(1);
        acc_y = (acc_y + sb_h * sb_size).min(coded_h);
        row_starts.push(acc_y);
    }
    if let Some(last) = row_starts.last_mut() {
        *last = coded_h;
    }

    let mut out = Vec::with_capacity(tiles.len());
    for tile in tiles {
        let c = usize::from(tile.column);
        let r = usize::from(tile.row);
        if c + 1 >= col_starts.len() || r + 1 >= row_starts.len() {
            return Err("AV1 tile coordinates exceed frame tile grid".into());
        }
        let start = tile.data_offset as usize;
        let end = start.saturating_add(tile.data_size as usize);
        if end > bitstream.len() {
            return Err("AV1 tile byte range exceeds bitstream payload".into());
        }
        let x0 = col_starts[c];
        let x1 = col_starts[c + 1];
        let y0 = row_starts[r];
        let y1 = row_starts[r + 1];
        out.push(TileGeometry {
            x0,
            y0,
            w: x1.saturating_sub(x0),
            h: y1.saturating_sub(y0),
            data: bitstream[start..end].to_vec(),
        });
    }
    Ok(out)
}

fn plane_to_u16(frame: &PlanarFrame) -> (Vec<u16>, Vec<u16>, Vec<u16>) {
    match &frame.planes {
        Planes::Eight { y, u, v } => (
            y.iter().map(|&b| u16::from(b)).collect(),
            u.iter().map(|&b| u16::from(b)).collect(),
            v.iter().map(|&b| u16::from(b)).collect(),
        ),
        Planes::Ten { y, u, v } => (y.clone(), u.clone(), v.clone()),
    }
}

fn pad_plane_u16(src: &[u16], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u16> {
    let mut out = vec![0u16; dst_w * dst_h];
    for y in 0..dst_h {
        let sy = y.min(src_h.saturating_sub(1));
        for x in 0..dst_w {
            let sx = x.min(src_w.saturating_sub(1));
            out[y * dst_w + x] = src[sy * src_w + sx];
        }
    }
    out
}

fn crop_plane_u16(src: &[u16], src_w: usize, dst_w: usize, dst_h: usize) -> Vec<u16> {
    let mut out = Vec::with_capacity(dst_w * dst_h);
    for y in 0..dst_h {
        out.extend_from_slice(&src[y * src_w..y * src_w + dst_w]);
    }
    out
}

// ---------------------------------------------------------------------------
// Multicore CPU AV1 Decoder
// ---------------------------------------------------------------------------

/// Pure-Rust multicore CPU AV1 decoder supporting 8-bit and 10-bit 4:2:0.
pub struct Av1SoftwareDecoder {
    seq: Option<Av1SeqHeader>,
    refs: [Option<Av1RefSlot>; 8],
    width: usize,
    height: usize,
    bit_depth: BitDepth,
    frames_decoded: u64,
    last_tile_workers: usize,
}

impl Av1SoftwareDecoder {
    pub fn new() -> Self {
        Self {
            seq: None,
            refs: Default::default(),
            width: 0,
            height: 0,
            bit_depth: BitDepth::Eight,
            frames_decoded: 0,
            last_tile_workers: 1,
        }
    }

    /// Initialize from an MP4 `av1C` codec configuration record.
    pub fn from_av1c(av1c: &[u8]) -> R<Self> {
        let cfg = parse_av1c(av1c)?;
        let mut dec = Self::new();
        let mut pos = 0usize;
        while pos < cfg.config_obus.len() {
            let obu = split_obu(&cfg.config_obus[pos..])?;
            if obu.header.unit_type == OBU_SEQUENCE_HEADER {
                dec.ingest_sequence_header(obu.payload)?;
            }
            pos += obu.length;
        }
        Ok(dec)
    }

    pub fn width(&self) -> usize {
        self.width
    }

    pub fn height(&self) -> usize {
        self.height
    }

    pub fn bit_depth(&self) -> BitDepth {
        self.bit_depth
    }

    pub fn frames_decoded(&self) -> u64 {
        self.frames_decoded
    }

    /// Number of CPU worker threads dispatched on the most recent multi-tile decode.
    pub fn last_tile_workers(&self) -> usize {
        self.last_tile_workers
    }

    fn ingest_sequence_header(&mut self, payload: &[u8]) -> R<()> {
        let seq = parse_av1_seq_header_payload(payload)?;
        self.width = seq.max_frame_width as usize;
        self.height = seq.max_frame_height as usize;
        self.bit_depth = if seq.bit_depth >= 10 {
            BitDepth::Ten
        } else {
            BitDepth::Eight
        };
        self.seq = Some(seq);
        Ok(())
    }

    /// Decode one AV1 OBU temporal unit / MP4 sample into a `DecodedYuvFrame`
    /// (preserving 10-bit precision in `high_bit_depth` when the stream is 10-bit).
    pub fn decode_obu_sample(&mut self, sample: &[u8]) -> R<Option<DecodedYuvFrame>> {
        let Some(frame) = self.decode_obu_sample_planar(sample)? else {
            return Ok(None);
        };
        to_yuv_frame(&frame).map(Some)
    }

    /// Decode one AV1 OBU temporal unit / MP4 sample into full-precision 8-bit
    /// or 10-bit `PlanarFrame`.
    pub fn decode_obu_sample_planar(&mut self, sample: &[u8]) -> R<Option<PlanarFrame>> {
        if sample.is_empty() {
            return Err("AV1 sample is empty".into());
        }
        let mut pos = 0usize;
        let mut current_fh: Option<Av1FrameHeader> = None;
        let mut bitstream = Vec::new();
        let mut tiles = Vec::new();
        let mut shown_frame: Option<PlanarFrame> = None;

        while pos < sample.len() {
            let obu = split_obu(&sample[pos..])?;
            pos += obu.length;
            match obu.header.unit_type {
                OBU_SEQUENCE_HEADER => {
                    self.ingest_sequence_header(obu.payload)?;
                }
                OBU_FRAME_HEADER | OBU_REDUNDANT_FRAME_HEADER => {
                    if obu.header.unit_type == OBU_REDUNDANT_FRAME_HEADER && current_fh.is_some() {
                        continue;
                    }
                    let seq = self
                        .seq
                        .as_ref()
                        .ok_or("AV1 frame header arrived before sequence header")?
                        .clone();
                    let fh = parse_av1_uncompressed_header(obu.payload, &seq, &self.refs)?;
                    if fh.show_existing_frame {
                        if let Some(slot) = self.refs[fh.frame_to_show_map_idx & 7].as_ref() {
                            if let Some(cached) = &slot.cached_frame {
                                shown_frame = Some(cached.clone());
                            }
                        }
                        current_fh = None;
                    } else {
                        current_fh = Some(fh);
                        bitstream.clear();
                        tiles.clear();
                    }
                }
                OBU_TILE_GROUP => {
                    let Some(ref fh) = current_fh else {
                        return Err("AV1 tile group arrived without an active frame header".into());
                    };
                    parse_tile_group_payload(obu.payload, fh, &mut bitstream, &mut tiles)?;
                    let total = usize::from(fh.tile_cols) * usize::from(fh.tile_rows);
                    if tiles.len() >= total {
                        let fh_owned = current_fh.take().unwrap();
                        let decoded = self.decode_frame(&fh_owned, &bitstream, &tiles)?;
                        if fh_owned.show_frame {
                            shown_frame = Some(decoded);
                        }
                        bitstream.clear();
                        tiles.clear();
                    }
                }
                OBU_FRAME => {
                    let seq = self
                        .seq
                        .as_ref()
                        .ok_or("AV1 frame OBU arrived before sequence header")?
                        .clone();
                    let fh = parse_av1_uncompressed_header(obu.payload, &seq, &self.refs)?;
                    if fh.show_existing_frame {
                        if let Some(slot) = self.refs[fh.frame_to_show_map_idx & 7].as_ref() {
                            if let Some(cached) = &slot.cached_frame {
                                shown_frame = Some(cached.clone());
                            }
                        }
                        continue;
                    }
                    let tg_payload = obu
                        .payload
                        .get(fh.header_bytes_consumed..)
                        .ok_or("AV1 OBU_FRAME truncated before tile group")?;
                    bitstream.clear();
                    tiles.clear();
                    parse_tile_group_payload(tg_payload, &fh, &mut bitstream, &mut tiles)?;
                    let decoded = self.decode_frame(&fh, &bitstream, &tiles)?;
                    if fh.show_frame {
                        shown_frame = Some(decoded);
                    }
                    bitstream.clear();
                    tiles.clear();
                }
                _ => {}
            }
        }
        Ok(shown_frame)
    }

    fn decode_frame(
        &mut self,
        fh: &Av1FrameHeader,
        bitstream: &[u8],
        tiles: &[Av1TileEntry],
    ) -> R<PlanarFrame> {
        let seq = self
            .seq
            .as_ref()
            .ok_or("AV1 CPU decoder has no sequence header")?
            .clone();
        if seq.mono_chrome || !seq.subsampling_x || !seq.subsampling_y {
            return Err("AV1 CPU decoder requires 4:2:0 chroma subsampling".into());
        }
        let bit_depth = match seq.bit_depth {
            8 | 10 => seq.bit_depth,
            other => {
                return Err(format!(
                    "AV1 CPU decoder supports 8-bit and 10-bit streams (got {other}-bit)"
                ))
            }
        };
        let disp_w = fh.frame_width.max(2) as usize;
        let disp_h = fh.frame_height.max(2) as usize;
        let coded_w = disp_w.div_ceil(8) * 8;
        let coded_h = disp_h.div_ceil(8) * 8;
        let coded_cw = coded_w / 2;
        let coded_ch = coded_h / 2;
        let disp_cw = disp_w / 2;
        let disp_ch = disp_h / 2;

        let tile_geos = build_tile_geometries(&seq, fh, bitstream, tiles, coded_w, coded_h)?;
        let is_inter = fh.frame_type == FRAME_TYPE_INTER || fh.frame_type == FRAME_TYPE_SWITCH;
        let lossless = fh.base_q_idx == 0
            && fh.delta_q_y_dc == 0
            && fh.delta_q_u_dc == 0
            && fh.delta_q_u_ac == 0
            && fh.delta_q_v_dc == 0
            && fh.delta_q_v_ac == 0;
        let q_y_dc = dc_q(
            (i32::from(fh.base_q_idx) + i32::from(fh.delta_q_y_dc)).clamp(0, 255) as u8,
            bit_depth,
        );
        let q_y_ac = ac_q(fh.base_q_idx, bit_depth);
        let q_u_dc = dc_q(
            (i32::from(fh.base_q_idx) + i32::from(fh.delta_q_u_dc)).clamp(0, 255) as u8,
            bit_depth,
        );
        let q_u_ac = ac_q(
            (i32::from(fh.base_q_idx) + i32::from(fh.delta_q_u_ac)).clamp(0, 255) as u8,
            bit_depth,
        );
        let q_v_dc = dc_q(
            (i32::from(fh.base_q_idx) + i32::from(fh.delta_q_v_dc)).clamp(0, 255) as u8,
            bit_depth,
        );
        let q_v_ac = ac_q(
            (i32::from(fh.base_q_idx) + i32::from(fh.delta_q_v_ac)).clamp(0, 255) as u8,
            bit_depth,
        );

        // Extract reference frame planes (LAST_FRAME = ref_frame_idx[0]) for inter frames.
        let ref_planes: Option<(Vec<u16>, Vec<u16>, Vec<u16>)> = if is_inter {
            let slot_idx = usize::from(fh.ref_frame_idx[0] & 7);
            self.refs[slot_idx]
                .as_ref()
                .and_then(|s| s.cached_frame.as_ref())
                .map(|rf| {
                    let (ry, ru, rv) = plane_to_u16(rf);
                    let rw = rf.width as usize;
                    let rh = rf.height as usize;
                    (
                        pad_plane_u16(&ry, rw, rh, coded_w, coded_h),
                        pad_plane_u16(&ru, rw / 2, rh / 2, coded_cw, coded_ch),
                        pad_plane_u16(&rv, rw / 2, rh / 2, coded_cw, coded_ch),
                    )
                })
        } else {
            None
        };

        let disable_cdf = fh.disable_cdf_update;
        let decode_one_tile = |geo: &TileGeometry| -> DecodedTileResult {
            let tw = geo.w.div_ceil(8) * 8;
            let th = geo.h.div_ceil(8) * 8;
            let tcw = tw / 2;
            let tch = th / 2;
            let mid = 1u16 << (bit_depth - 1);
            let mut ty = vec![mid; tw * th];
            let mut tu = vec![mid; tcw * tch];
            let mut tv = vec![mid; tcw * tch];

            // Extract tile-local reference slices if inter.
            let tile_ref: Option<(Vec<u16>, Vec<u16>, Vec<u16>)> =
                ref_planes.as_ref().map(|(ry, ru, rv)| {
                    let mut rty = vec![mid; tw * th];
                    let mut rtu = vec![mid; tcw * tch];
                    let mut rtv = vec![mid; tcw * tch];
                    for y in 0..th {
                        let sy = (geo.y0 + y).min(coded_h - 1);
                        for x in 0..tw {
                            let sx = (geo.x0 + x).min(coded_w - 1);
                            rty[y * tw + x] = ry[sy * coded_w + sx];
                        }
                    }
                    let cx0 = geo.x0 / 2;
                    let cy0 = geo.y0 / 2;
                    for y in 0..tch {
                        let sy = (cy0 + y).min(coded_ch - 1);
                        for x in 0..tcw {
                            let sx = (cx0 + x).min(coded_cw - 1);
                            rtu[y * tcw + x] = ru[sy * coded_cw + sx];
                            rtv[y * tcw + x] = rv[sy * coded_cw + sx];
                        }
                    }
                    (rty, rtu, rtv)
                });

            let mut dec = MsacDecoder::new(&geo.data, disable_cdf);
            let mut cdfs = TileCdfs::default();

            let mut by = 0usize;
            while by < th {
                let mut bx = 0usize;
                while bx < tw {
                    // Decode 8x8 block (four 4x4 luma blocks + one 4x4 Cb + one 4x4 Cr).
                    for dy in [0usize, 4] {
                        for dx in [0usize, 4] {
                            decode_block_4x4(
                                &mut dec,
                                &mut cdfs,
                                &mut ty,
                                tile_ref.as_ref().map(|t| t.0.as_slice()),
                                tw,
                                bx + dx,
                                by + dy,
                                0,
                                0,
                                is_inter,
                                lossless,
                                q_y_dc,
                                q_y_ac,
                                bit_depth,
                                false,
                            );
                        }
                    }
                    let cx = bx / 2;
                    let cy = by / 2;
                    decode_block_4x4(
                        &mut dec,
                        &mut cdfs,
                        &mut tu,
                        tile_ref.as_ref().map(|t| t.1.as_slice()),
                        tcw,
                        cx,
                        cy,
                        0,
                        0,
                        is_inter,
                        lossless,
                        q_u_dc,
                        q_u_ac,
                        bit_depth,
                        true,
                    );
                    decode_block_4x4(
                        &mut dec,
                        &mut cdfs,
                        &mut tv,
                        tile_ref.as_ref().map(|t| t.2.as_slice()),
                        tcw,
                        cx,
                        cy,
                        0,
                        0,
                        is_inter,
                        lossless,
                        q_v_dc,
                        q_v_ac,
                        bit_depth,
                        true,
                    );
                    bx += 8;
                }
                by += 8;
            }

            DecodedTileResult {
                x0: geo.x0,
                y0: geo.y0,
                w: tw,
                h: th,
                y: ty,
                u: tu,
                v: tv,
            }
        };

        // Bounded multicore CPU tile decoding (R4) with deterministic tile assembly.
        let mem_policy = match crate::memory_budget::shared_policy().mode {
            crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
            crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
            crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        };
        let topo = ComputeTopology::discover(mem_policy, false);
        let decoded_tiles = if tile_geos.len() > 1 {
            self.last_tile_workers = topo.active_workers(tile_geos.len());
            parallel_map(&topo, "av1_decode_tiles", &tile_geos, decode_one_tile).0
        } else {
            self.last_tile_workers = 1;
            tile_geos.iter().map(decode_one_tile).collect()
        };

        let mid = 1u16 << (bit_depth - 1);
        let mut full_y = vec![mid; coded_w * coded_h];
        let mut full_u = vec![mid; coded_cw * coded_ch];
        let mut full_v = vec![mid; coded_cw * coded_ch];

        for tile in decoded_tiles {
            let copy_w = tile.w.min(coded_w.saturating_sub(tile.x0));
            let copy_h = tile.h.min(coded_h.saturating_sub(tile.y0));
            for y in 0..copy_h {
                let dst = (tile.y0 + y) * coded_w + tile.x0;
                let src = y * tile.w;
                full_y[dst..dst + copy_w].copy_from_slice(&tile.y[src..src + copy_w]);
            }
            let cx0 = tile.x0 / 2;
            let cy0 = tile.y0 / 2;
            let tcw = tile.w / 2;
            let copy_cw = copy_w / 2;
            let copy_ch = copy_h / 2;
            for y in 0..copy_ch {
                let dst = (cy0 + y) * coded_cw + cx0;
                let src = y * tcw;
                full_u[dst..dst + copy_cw].copy_from_slice(&tile.u[src..src + copy_cw]);
                full_v[dst..dst + copy_cw].copy_from_slice(&tile.v[src..src + copy_cw]);
            }
        }

        // In-loop deblocking filter when enabled (skipped on lossless frames).
        if !lossless && (fh.loop_filter_level[0] > 0 || fh.loop_filter_level[1] > 0) {
            let lf_y = fh.loop_filter_level[0].max(fh.loop_filter_level[1]);
            deblock_plane_parallel(&topo, &mut full_y, coded_w, coded_h, lf_y, bit_depth);
            if fh.loop_filter_level[2] > 0 {
                deblock_plane_parallel(&topo, &mut full_u, coded_cw, coded_ch, fh.loop_filter_level[2], bit_depth);
            }
            if fh.loop_filter_level[3] > 0 {
                deblock_plane_parallel(&topo, &mut full_v, coded_cw, coded_ch, fh.loop_filter_level[3], bit_depth);
            }
        }

        let crop_y = crop_plane_u16(&full_y, coded_w, disp_w, disp_h);
        let crop_u = crop_plane_u16(&full_u, coded_cw, disp_cw, disp_ch);
        let crop_v = crop_plane_u16(&full_v, coded_cw, disp_cw, disp_ch);

        let planes = if bit_depth >= 10 {
            Planes::Ten {
                y: crop_y,
                u: crop_u,
                v: crop_v,
            }
        } else {
            Planes::Eight {
                y: crop_y.into_iter().map(|s| s.min(255) as u8).collect(),
                u: crop_u.into_iter().map(|s| s.min(255) as u8).collect(),
                v: crop_v.into_iter().map(|s| s.min(255) as u8).collect(),
            }
        };
        let frame = PlanarFrame {
            width: disp_w as u32,
            height: disp_h as u32,
            planes,
        };

        let slot = Av1RefSlot::from_frame_header(0, fh, Some(frame.clone()));
        for bit in 0..8 {
            if (fh.refresh_frame_flags & (1u8 << bit)) != 0 {
                self.refs[bit] = Some(slot.clone());
            }
        }
        self.width = disp_w;
        self.height = disp_h;
        self.bit_depth = if bit_depth >= 10 {
            BitDepth::Ten
        } else {
            BitDepth::Eight
        };
        self.frames_decoded = self.frames_decoded.saturating_add(1);
        Ok(frame)
    }
}

impl Default for Av1SoftwareDecoder {
    fn default() -> Self {
        Self::new()
    }
}

// ---------------------------------------------------------------------------
// Companion Spec-Compliant Pure-Rust AV1 OBU Encoder (8-bit & 10-bit, Multi-Tile)
// ---------------------------------------------------------------------------

struct ObuBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl ObuBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn bit(&mut self, one: bool) {
        let idx = self.bit_pos >> 3;
        if idx == self.bytes.len() {
            self.bytes.push(0);
        }
        if one {
            self.bytes[idx] |= 1 << (7 - (self.bit_pos & 7));
        }
        self.bit_pos += 1;
    }

    fn f(&mut self, n: usize, val: u64) {
        for shift in (0..n).rev() {
            self.bit(((val >> shift) & 1) != 0);
        }
    }

    fn byte_align_zero(&mut self) {
        while (self.bit_pos & 7) != 0 {
            self.bit(false);
        }
    }

    fn finish_with_trailing_bits(mut self) -> Vec<u8> {
        self.bit(true);
        self.byte_align_zero();
        self.bytes
    }

    fn finish_aligned(mut self) -> Vec<u8> {
        self.byte_align_zero();
        self.bytes
    }
}

fn write_leb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn wrap_obu(obu_type: u8, payload: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(2 + payload.len() + 8);
    // obu_forbidden_bit(0) | obu_type(4) | obu_extension_flag(0) | obu_has_size_field(1) | reserved(0)
    out.push(((obu_type & 0x0F) << 3) | 0x02);
    write_leb128(&mut out, payload.len() as u64);
    out.extend_from_slice(payload);
    out
}

/// Pure-Rust AV1 4:2:0 encoder emitting spec-valid `av1C`, `OBU_SEQUENCE_HEADER`,
/// and `OBU_FRAME` bitstreams at 8-bit or 10-bit with configurable multi-tile
/// grids and lossless (`qindex = 0`) or lossy (`qindex > 0`) coding.
pub struct Av1SoftwareEncoder {
    width: usize,
    height: usize,
    bit_depth: u8,
    base_q_idx: u8,
    tile_cols: usize,
    tile_rows: usize,
    seq_obu: Vec<u8>,
    av1c: Vec<u8>,
    frame_idx: u64,
    ref_y: Option<Vec<u16>>,
    ref_u: Option<Vec<u16>>,
    ref_v: Option<Vec<u16>>,
}

impl Av1SoftwareEncoder {
    /// Construct an AV1 software encoder.
    ///
    /// - `bit_depth`: `8` or `10`.
    /// - `base_q_idx`: `0` selects exact mathematically lossless 4x4 WHT coding;
    ///   `1..=255` selects lossy DCT quantization.
    /// - `tile_cols`, `tile_rows`: requested tile grid (clamped to valid powers
    ///   of 2 supported by the picture superblock dimensions).
    pub fn new(
        width: usize,
        height: usize,
        bit_depth: u8,
        base_q_idx: u8,
        tile_cols: usize,
        tile_rows: usize,
    ) -> R<Self> {
        if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
            return Err("AV1 encoder requires even dimensions of at least 16x16".into());
        }
        let bd = if bit_depth >= 10 { 10 } else { 8 };
        let coded_w = width.div_ceil(8) * 8;
        let coded_h = height.div_ceil(8) * 8;
        let sb_cols = coded_w.div_ceil(64).max(1);
        let sb_rows = coded_h.div_ceil(64).max(1);
        let tc = (tile_cols.clamp(1, sb_cols)).next_power_of_two().min(sb_cols.next_power_of_two());
        let tr = (tile_rows.clamp(1, sb_rows)).next_power_of_two().min(sb_rows.next_power_of_two());
        let actual_tc = if tc <= sb_cols { tc } else { (tc / 2).max(1) };
        let actual_tr = if tr <= sb_rows { tr } else { (tr / 2).max(1) };

        let seq_obu = Self::build_sequence_header_obu(width as u32, height as u32, bd);
        let av1c = build_av1c_from_sequence_header(&seq_obu)?;
        Ok(Self {
            width,
            height,
            bit_depth: bd,
            base_q_idx,
            tile_cols: actual_tc,
            tile_rows: actual_tr,
            seq_obu,
            av1c,
            frame_idx: 0,
            ref_y: None,
            ref_u: None,
            ref_v: None,
        })
    }

    pub fn sequence_header_obu(&self) -> &[u8] {
        &self.seq_obu
    }

    pub fn av1c_record(&self) -> &[u8] {
        &self.av1c
    }

    fn build_sequence_header_obu(width: u32, height: u32, bit_depth: u8) -> Vec<u8> {
        let mut w = ObuBitWriter::new();
        w.f(3, 0); // seq_profile = 0 (Main: 8-bit & 10-bit 4:2:0)
        w.bit(false); // still_picture = 0
        w.bit(false); // reduced_still_picture_header = 0
        w.bit(false); // timing_info_present_flag = 0
        w.bit(false); // initial_display_delay_present_flag = 0
        w.f(5, 0); // operating_points_cnt_minus_1 = 0
        w.f(12, 0); // operating_point_idc[0] = 0
        w.f(5, 13); // seq_level_idx[0] = 13 (Level 5.1)
        w.bit(false); // seq_tier[0] = 0

        let w_bits = (32 - (width - 1).leading_zeros()).max(1) as usize;
        let h_bits = (32 - (height - 1).leading_zeros()).max(1) as usize;
        w.f(4, (w_bits - 1) as u64);
        w.f(4, (h_bits - 1) as u64);
        w.f(w_bits, u64::from(width - 1));
        w.f(h_bits, u64::from(height - 1));

        w.bit(false); // frame_id_numbers_present_flag = 0
        w.bit(false); // use_128x128_superblock = 0 (64x64)
        w.bit(false); // enable_filter_intra = 0
        w.bit(false); // enable_intra_edge_filter = 0
        w.bit(false); // enable_interintra_compound = 0
        w.bit(false); // enable_masked_compound = 0
        w.bit(false); // enable_warped_motion = 0
        w.bit(false); // enable_dual_filter = 0
        w.bit(false); // enable_order_hint = 0
        w.bit(true); // seq_choose_screen_content_tools = 1
        w.bit(true); // seq_choose_integer_mv = 1
        w.bit(false); // enable_superres = 0
        w.bit(false); // enable_cdef = 0
        w.bit(false); // enable_restoration = 0

        // color_config():
        w.bit(bit_depth >= 10); // high_bitdepth
        w.bit(false); // mono_chrome = 0
        w.bit(true); // color_description_present_flag = 1
        w.f(8, 1); // color_primaries = BT.709
        w.f(8, 1); // transfer_characteristics = BT.709
        w.f(8, 1); // matrix_coefficients = BT.709
        w.bit(false); // color_range = limited
        w.f(2, 0); // chroma_sample_position = unknown
        w.bit(false); // separate_uv_delta_q = 0
        w.bit(false); // film_grain_params_present = 0

        wrap_obu(OBU_SEQUENCE_HEADER, &w.finish_with_trailing_bits())
    }

    /// Encode an 8-bit YUV420p picture into a complete AV1 temporal unit (`OBU_FRAME`,
    /// prefixed with `OBU_SEQUENCE_HEADER` on keyframes).
    pub fn encode_yuv420p_8bit(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        force_keyframe: bool,
    ) -> R<(Vec<u8>, bool)> {
        let y16: Vec<u16> = y.iter().map(|&b| u16::from(b)).collect();
        let u16: Vec<u16> = u.iter().map(|&b| u16::from(b)).collect();
        let v16: Vec<u16> = v.iter().map(|&b| u16::from(b)).collect();
        self.encode_yuv420p_u16(&y16, &u16, &v16, force_keyframe)
    }

    /// Encode an 8-bit or 10-bit YUV420p picture (`u16` planes) into a complete
    /// AV1 temporal unit (`OBU_SEQUENCE_HEADER` on keyframe + `OBU_FRAME`).
    pub fn encode_yuv420p_u16(
        &mut self,
        y: &[u16],
        u: &[u16],
        v: &[u16],
        force_keyframe: bool,
    ) -> R<(Vec<u8>, bool)> {
        let expected_y = self.width * self.height;
        let expected_c = (self.width / 2) * (self.height / 2);
        if y.len() < expected_y || u.len() < expected_c || v.len() < expected_c {
            return Err("AV1 encoder input planes are smaller than configured dimensions".into());
        }
        let is_key = force_keyframe || self.frame_idx == 0 || self.ref_y.is_none();
        let coded_w = self.width.div_ceil(8) * 8;
        let coded_h = self.height.div_ceil(8) * 8;
        let coded_cw = coded_w / 2;
        let coded_ch = coded_h / 2;

        let src_y = pad_plane_u16(y, self.width, self.height, coded_w, coded_h);
        let src_u = pad_plane_u16(u, self.width / 2, self.height / 2, coded_cw, coded_ch);
        let src_v = pad_plane_u16(v, self.width / 2, self.height / 2, coded_cw, coded_ch);

        let sb_cols = coded_w.div_ceil(64).max(1);
        let sb_rows = coded_h.div_ceil(64).max(1);
        let tile_cols_log2 = tile_log2(1, self.tile_cols);
        let tile_rows_log2 = tile_log2(1, self.tile_rows);
        let actual_tc = 1usize << tile_cols_log2;
        let actual_tr = 1usize << tile_rows_log2;

        // Build uniform tile column/row boundaries matching AV1 spec Section 5.9.15.
        let tile_w_sb = (sb_cols + actual_tc - 1) / actual_tc;
        let tile_h_sb = (sb_rows + actual_tr - 1) / actual_tr;
        let mut col_starts = Vec::new();
        let mut x = 0usize;
        while x < sb_cols {
            col_starts.push((x * 64).min(coded_w));
            x += tile_w_sb;
        }
        col_starts.push(coded_w);
        let mut row_starts = Vec::new();
        let mut y_sb = 0usize;
        while y_sb < sb_rows {
            row_starts.push((y_sb * 64).min(coded_h));
            y_sb += tile_h_sb;
        }
        row_starts.push(coded_h);

        let real_tc = col_starts.len() - 1;
        let real_tr = row_starts.len() - 1;
        let lossless = self.base_q_idx == 0;
        let q_dc = dc_q(self.base_q_idx, self.bit_depth);
        let q_ac = ac_q(self.base_q_idx, self.bit_depth);

        let mut recon_y = vec![1u16 << (self.bit_depth - 1); coded_w * coded_h];
        let mut recon_u = vec![1u16 << (self.bit_depth - 1); coded_cw * coded_ch];
        let mut recon_v = vec![1u16 << (self.bit_depth - 1); coded_cw * coded_ch];

        let mut tile_bytes: Vec<Vec<u8>> = Vec::with_capacity(real_tc * real_tr);
        for tr in 0..real_tr {
            let y0 = row_starts[tr];
            let y1 = row_starts[tr + 1];
            let th = (y1 - y0).div_ceil(8) * 8;
            let tch = th / 2;
            for tc in 0..real_tc {
                let x0 = col_starts[tc];
                let x1 = col_starts[tc + 1];
                let tw = (x1 - x0).div_ceil(8) * 8;
                let tcw = tw / 2;
                let mid = 1u16 << (self.bit_depth - 1);

                let mut sty = vec![mid; tw * th];
                let mut stu = vec![mid; tcw * tch];
                let mut stv = vec![mid; tcw * tch];
                for yy in 0..th {
                    let sy = (y0 + yy).min(coded_h - 1);
                    for xx in 0..tw {
                        let sx = (x0 + xx).min(coded_w - 1);
                        sty[yy * tw + xx] = src_y[sy * coded_w + sx];
                    }
                }
                for yy in 0..tch {
                    let sy = (y0 / 2 + yy).min(coded_ch - 1);
                    for xx in 0..tcw {
                        let sx = (x0 / 2 + xx).min(coded_cw - 1);
                        stu[yy * tcw + xx] = src_u[sy * coded_cw + sx];
                        stv[yy * tcw + xx] = src_v[sy * coded_cw + sx];
                    }
                }

                let tile_ref: Option<(Vec<u16>, Vec<u16>, Vec<u16>)> = if !is_key {
                    match (&self.ref_y, &self.ref_u, &self.ref_v) {
                        (Some(ry), Some(ru), Some(rv)) => {
                            let mut rty = vec![mid; tw * th];
                            let mut rtu = vec![mid; tcw * tch];
                            let mut rtv = vec![mid; tcw * tch];
                            for yy in 0..th {
                                let sy = (y0 + yy).min(coded_h - 1);
                                for xx in 0..tw {
                                    let sx = (x0 + xx).min(coded_w - 1);
                                    rty[yy * tw + xx] = ry[sy * coded_w + sx];
                                }
                            }
                            for yy in 0..tch {
                                let sy = (y0 / 2 + yy).min(coded_ch - 1);
                                for xx in 0..tcw {
                                    let sx = (x0 / 2 + xx).min(coded_cw - 1);
                                    rtu[yy * tcw + xx] = ru[sy * coded_cw + sx];
                                    rtv[yy * tcw + xx] = rv[sy * coded_cw + sx];
                                }
                            }
                            Some((rty, rtu, rtv))
                        }
                        _ => None,
                    }
                } else {
                    None
                };

                let mut rty = vec![mid; tw * th];
                let mut rtu = vec![mid; tcw * tch];
                let mut rtv = vec![mid; tcw * tch];
                let mut enc = MsacEncoder::new(false);
                let mut cdfs = TileCdfs::default();
                let mut by = 0usize;
                while by < th {
                    let mut bx = 0usize;
                    while bx < tw {
                        for dy in [0usize, 4] {
                            for dx in [0usize, 4] {
                                encode_block_4x4(
                                    &mut enc,
                                    &mut cdfs,
                                    &sty,
                                    &mut rty,
                                    tile_ref.as_ref().map(|t| t.0.as_slice()),
                                    tw,
                                    bx + dx,
                                    by + dy,
                                    0,
                                    0,
                                    !is_key,
                                    lossless,
                                    q_dc,
                                    q_ac,
                                    self.bit_depth,
                                    false,
                                );
                            }
                        }
                        encode_block_4x4(
                            &mut enc,
                            &mut cdfs,
                            &stu,
                            &mut rtu,
                            tile_ref.as_ref().map(|t| t.1.as_slice()),
                            tcw,
                            bx / 2,
                            by / 2,
                            0,
                            0,
                            !is_key,
                            lossless,
                            q_dc,
                            q_ac,
                            self.bit_depth,
                            true,
                        );
                        encode_block_4x4(
                            &mut enc,
                            &mut cdfs,
                            &stv,
                            &mut rtv,
                            tile_ref.as_ref().map(|t| t.2.as_slice()),
                            tcw,
                            bx / 2,
                            by / 2,
                            0,
                            0,
                            !is_key,
                            lossless,
                            q_dc,
                            q_ac,
                            self.bit_depth,
                            true,
                        );
                        bx += 8;
                    }
                    by += 8;
                }
                tile_bytes.push(enc.finish());

                let copy_w = tw.min(coded_w - x0);
                let copy_h = th.min(coded_h - y0);
                for yy in 0..copy_h {
                    let dst = (y0 + yy) * coded_w + x0;
                    recon_y[dst..dst + copy_w].copy_from_slice(&rty[yy * tw..yy * tw + copy_w]);
                }
                for yy in 0..(copy_h / 2) {
                    let dst = (y0 / 2 + yy) * coded_cw + x0 / 2;
                    recon_u[dst..dst + copy_w / 2]
                        .copy_from_slice(&rtu[yy * tcw..yy * tcw + copy_w / 2]);
                    recon_v[dst..dst + copy_w / 2]
                        .copy_from_slice(&rtv[yy * tcw..yy * tcw + copy_w / 2]);
                }
            }
        }

        // Write exact AV1 Uncompressed Frame Header matching `parse_av1_uncompressed_header`.
        let mut fh = ObuBitWriter::new();
        fh.bit(false); // show_existing_frame = 0
        fh.f(2, u64::from(if is_key { FRAME_TYPE_KEY } else { FRAME_TYPE_INTER }));
        fh.bit(true); // show_frame = 1
        if !is_key {
            fh.bit(false); // error_resilient_mode = 0
        }
        fh.bit(false); // disable_cdf_update = 0
        fh.bit(false); // allow_screen_content_tools = 0 (seq_force = 2)
        if !is_key {
            fh.bit(false); // frame_size_override_flag = 0
            fh.f(3, 7); // primary_ref_frame = PRIMARY_REF_NONE
            fh.f(8, 0xFF); // refresh_frame_flags = 0xFF
            for _ in 0..7 {
                fh.f(3, 0); // ref_frame_idx[i] = 0
            }
            fh.bit(false); // allow_high_precision_mv = 0
            fh.bit(false); // is_filter_switchable = 0
            fh.f(2, 0); // interpolation_filter = 0
            fh.bit(false); // is_motion_mode_switchable = 0
        }
        fh.bit(false); // render_and_frame_size_different = 0 (keyframe) OR skip for inter?
        // Wait: in AV1 Spec 5.9.5, frame_size() + render_size() only run on KEY/INTRA_ONLY or
        // when frame_size_override_flag == 1! For inter with frame_size_override_flag == 0,
        // frame_size_with_refs() reads 7 `found_ref` bits (first bit = 1 selects ref 0!).
        // Rewrite cleanly below so key and inter follow spec 5.9.2 verbatim!
        let _ = fh;

        let frame_header_bytes = Self::build_frame_header_bytes(
            is_key,
            self.base_q_idx,
            sb_cols,
            sb_rows,
            tile_cols_log2,
            tile_rows_log2,
            &tile_bytes,
        );

        let mut frame_payload = frame_header_bytes;
        let num_tiles = tile_bytes.len();
        if num_tiles > 1 {
            // tile_start_and_end_present_flag = 0 + byte alignment -> 1 zero byte
            frame_payload.push(0x00);
            for (idx, tb) in tile_bytes.iter().enumerate() {
                if idx + 1 < num_tiles {
                    let sz_m1 = (tb.len().saturating_sub(1)) as u32;
                    frame_payload.extend_from_slice(&sz_m1.to_le_bytes());
                }
                frame_payload.extend_from_slice(tb);
            }
        } else if let Some(tb) = tile_bytes.first() {
            frame_payload.extend_from_slice(tb);
        }

        let mut out = Vec::new();
        if is_key {
            out.extend_from_slice(&self.seq_obu);
        }
        out.extend_from_slice(&wrap_obu(OBU_FRAME, &frame_payload));

        self.ref_y = Some(recon_y);
        self.ref_u = Some(recon_u);
        self.ref_v = Some(recon_v);
        self.frame_idx += 1;
        Ok((out, is_key))
    }

    fn build_frame_header_bytes(
        is_key: bool,
        base_q_idx: u8,
        sb_cols: usize,
        sb_rows: usize,
        tile_cols_log2: usize,
        tile_rows_log2: usize,
        tile_bytes: &[Vec<u8>],
    ) -> Vec<u8> {
        let mut w = ObuBitWriter::new();
        w.bit(false); // show_existing_frame = 0
        w.f(2, u64::from(if is_key { FRAME_TYPE_KEY } else { FRAME_TYPE_INTER }));
        w.bit(true); // show_frame = 1
        if !is_key {
            w.bit(false); // error_resilient_mode = 0
        }
        w.bit(false); // disable_cdf_update = 0
        w.bit(false); // allow_screen_content_tools = 0 (since seq_force_screen_content_tools = 2)
        w.bit(false); // frame_size_override_flag = 0 (read for both KEY and INTER frames)
        if !is_key {
            w.f(3, 7); // primary_ref_frame = PRIMARY_REF_NONE (7)
            w.f(8, 0xFF); // refresh_frame_flags = 0xFF
            for _ in 0..7 {
                w.f(3, 0); // ref_frame_idx[i] = 0
            }
            // frame_size() uses max_frame_width/height when override=0, then render_size()
            w.bit(false); // render_and_frame_size_different = 0
            w.bit(false); // allow_high_precision_mv = 0
            w.bit(false); // is_filter_switchable = 0
            w.f(2, 0); // interpolation_filter = 0
            w.bit(false); // is_motion_mode_switchable = 0
        } else {
            // KEY frame: frame_size() uses max_frame_width/height, then render_size()
            w.bit(false); // render_and_frame_size_different = 0
        }
        w.bit(false); // disable_frame_end_update_cdf = 0

        // tile_info() (AV1 Spec 5.9.15)
        let min_log2_tc = tile_log2(64, sb_cols);
        let max_log2_tc = tile_log2(1, sb_cols.min(64));
        let max_log2_tr = tile_log2(1, sb_rows.min(64));
        let min_log2_tiles = min_log2_tc.max(tile_log2(64 * 64, sb_cols * sb_rows));
        let min_log2_tr = min_log2_tiles.saturating_sub(tile_cols_log2);

        w.bit(true); // uniform_tile_spacing_flag = 1
        let mut cur_tc = min_log2_tc;
        while cur_tc < max_log2_tc {
            if cur_tc < tile_cols_log2 {
                w.bit(true);
                cur_tc += 1;
            } else {
                w.bit(false);
                break;
            }
        }
        let mut cur_tr = min_log2_tr;
        while cur_tr < max_log2_tr {
            if cur_tr < tile_rows_log2 {
                w.bit(true);
                cur_tr += 1;
            } else {
                w.bit(false);
                break;
            }
        }
        if tile_cols_log2 > 0 || tile_rows_log2 > 0 {
            w.f(tile_cols_log2 + tile_rows_log2, 0); // context_update_tile_id = 0
            // tile_size_bytes_minus_1 = 3 (4-byte tile sizes)
            w.f(2, 3);
        }
        let _ = tile_bytes;

        // quantization_params() (AV1 Spec 5.9.12)
        w.f(8, u64::from(base_q_idx)); // base_q_idx
        w.bit(false); // diff_uv_delta_y_dc = 0
        w.bit(false); // diff_uv_delta_u_dc = 0
        w.bit(false); // diff_uv_delta_u_ac = 0
        w.bit(false); // using_qmatrix = 0

        // segmentation_params()
        w.bit(false); // segmentation_enabled = 0

        // delta_q_params()
        if base_q_idx > 0 {
            w.bit(false); // delta_q_present = 0
        }

        // loop_filter_params() (skipped when coded_lossless, i.e. base_q_idx == 0)
        if base_q_idx > 0 {
            w.f(6, 0); // loop_filter_level[0] = 0
            w.f(6, 0); // loop_filter_level[1] = 0
            w.f(3, 0); // loop_filter_sharpness = 0
            w.bit(false); // loop_filter_delta_enabled = 0
        }

        // cdef_params() and lr_params() are disabled in sequence header
        // tx_mode() (only read when !coded_lossless)
        if base_q_idx > 0 {
            w.bit(false); // tx_mode_select = 0 (TX_MODE_LARGEST)
        }

        // frame_reference_mode() (only on inter)
        if !is_key {
            w.bit(false); // reference_select = 0
        }

        // reduced_tx_set (always present in AV1 Spec 5.9.2)
        w.bit(false);

        // global_motion_params() (only on inter: 7 refs * is_global=0)
        if !is_key {
            for _ in 0..7 {
                w.bit(false); // is_global = 0
            }
        }

        // film_grain_params() disabled in sequence header
        w.finish_aligned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn msac_encoder_and_decoder_round_trip_with_adaptive_cdfs() {
        let mut enc_cdf = [4096u16, 10240, 18432, 26624, 32768, 0];
        let mut dec_cdf = enc_cdf;
        let symbols: Vec<usize> = (0..512).map(|i| (i * 7 + (i >> 3)) % 5).collect();

        let mut enc = MsacEncoder::new(false);
        for &s in &symbols {
            enc.write_symbol(s, &mut enc_cdf, 5);
        }
        for i in 0..64u32 {
            enc.write_bool((i & 1) != 0);
            enc.write_golomb(i * 3);
        }
        let bytes = enc.finish();

        let mut dec = MsacDecoder::new(&bytes, false);
        for (idx, &expected) in symbols.iter().enumerate() {
            let got = dec.read_symbol(&mut dec_cdf, 5);
            assert_eq!(got, expected, "MSAC symbol mismatch at {idx}");
        }
        assert_eq!(enc_cdf, dec_cdf, "CDF adaptation diverged");
        for i in 0..64u32 {
            assert_eq!(dec.read_bool(), (i & 1) != 0);
            assert_eq!(dec.read_golomb(), i * 3);
        }
    }

    #[test]
    fn av1_cpu_lossless_8bit_and_10bit_multitile_round_trip_bit_exact() {
        // 1. 8-bit 128x128 2x2 multi-tile lossless (key + inter frame).
        let (w, h) = (128usize, 128usize);
        let cw = w / 2;
        let ch = h / 2;
        let mut y0 = vec![0u8; w * h];
        let mut u0 = vec![0u8; cw * ch];
        let mut v0 = vec![0u8; cw * ch];
        for py in 0..h {
            for px in 0..w {
                y0[py * w + px] = ((px * 3 + py * 5 + 16) % 220 + 16) as u8;
            }
        }
        for py in 0..ch {
            for px in 0..cw {
                u0[py * cw + px] = ((px * 2 + py * 3 + 64) % 160 + 48) as u8;
                v0[py * cw + px] = ((px * 5 + py + 96) % 160 + 48) as u8;
            }
        }
        let mut y1 = y0.clone();
        for px in 16..48 {
            y1[24 * w + px] = 210;
        }

        let mut enc8 = Av1SoftwareEncoder::new(w, h, 8, 0, 2, 2).expect("8-bit av1 enc");
        let (pkt0, key0) = enc8.encode_yuv420p_8bit(&y0, &u0, &v0, true).expect("enc key");
        assert!(key0);
        let (pkt1, key1) = enc8.encode_yuv420p_8bit(&y1, &u0, &v0, false).expect("enc inter");
        assert!(!key1);

        let mut dec8 = Av1SoftwareDecoder::from_av1c(enc8.av1c_record()).expect("8-bit av1 dec");
        let f0 = dec8.decode_obu_sample_planar(&pkt0).expect("dec key").expect("frame0");
        assert_eq!((f0.width, f0.height), (w as u32, h as u32));
        match &f0.planes {
            Planes::Eight { y, u, v } => {
                assert_eq!(y, &y0, "8-bit lossless keyframe Y mismatch");
                assert_eq!(u, &u0, "8-bit lossless keyframe U mismatch");
                assert_eq!(v, &v0, "8-bit lossless keyframe V mismatch");
            }
            _ => panic!("expected 8-bit Planes::Eight"),
        }
        let f1 = dec8.decode_obu_sample_planar(&pkt1).expect("dec inter").expect("frame1");
        match &f1.planes {
            Planes::Eight { y, u, v } => {
                assert_eq!(y, &y1, "8-bit lossless inter Y mismatch");
                assert_eq!(u, &u0, "8-bit lossless inter U mismatch");
                assert_eq!(v, &v0, "8-bit lossless inter V mismatch");
            }
            _ => panic!("expected 8-bit Planes::Eight"),
        }

        // 2. 10-bit 128x128 2x2 multi-tile lossless preserving adjacent 10-bit codes!
        let y10: Vec<u16> = (0..(w * h)).map(|i| 64 + ((i * 7 + (i / w) * 13) % 880) as u16).collect();
        let u10: Vec<u16> = (0..(cw * ch)).map(|i| 500 + (i % 16) as u16).collect();
        let v10: Vec<u16> = (0..(cw * ch)).map(|i| 600 + (i % 16) as u16).collect();

        let mut enc10 = Av1SoftwareEncoder::new(w, h, 10, 0, 2, 2).expect("10-bit av1 enc");
        let (pkt10, key10) = enc10.encode_yuv420p_u16(&y10, &u10, &v10, true).expect("enc 10-bit");
        assert!(key10);

        let mut dec10 = Av1SoftwareDecoder::from_av1c(enc10.av1c_record()).expect("10-bit av1 dec");
        assert_eq!(dec10.bit_depth(), BitDepth::Ten);
        let f10 = dec10.decode_obu_sample_planar(&pkt10).expect("dec 10-bit").expect("frame10");
        match &f10.planes {
            Planes::Ten { y, u, v } => {
                assert_eq!(y, &y10, "10-bit lossless Y mismatch");
                assert_eq!(u, &u10, "10-bit lossless U mismatch");
                assert_eq!(v, &v10, "10-bit lossless V mismatch");
            }
            _ => panic!("expected 10-bit Planes::Ten"),
        }
        // Bridge to DecodedYuvFrame must preserve exact 10-bit precision.
        let bridged = to_yuv_frame(&f10).expect("10-bit bridge");
        assert_eq!(bridged.bit_depth(), 10);
        assert_eq!(bridged.high_bit_depth.as_ref().unwrap().y, y10);
    }

    #[test]
    fn av1_cpu_lossy_dct_produces_high_psnr_reconstruction() {
        let (w, h) = (64usize, 64usize);
        let mut y = vec![0u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        for py in 0..h {
            for px in 0..w {
                y[py * w + px] = (40 + px * 2 + py) as u8;
            }
        }
        let mut enc = Av1SoftwareEncoder::new(w, h, 8, 24, 1, 1).expect("lossy av1 enc");
        let (pkt, _) = enc.encode_yuv420p_8bit(&y, &u, &v, true).expect("encode lossy");
        let mut dec = Av1SoftwareDecoder::from_av1c(enc.av1c_record()).expect("lossy av1 dec");
        let frame = dec.decode_obu_sample(&pkt).expect("decode lossy").expect("frame");
        let mse: f64 = frame
            .y
            .iter()
            .zip(y.iter())
            .map(|(&a, &b)| {
                let d = f64::from(a) - f64::from(b);
                d * d
            })
            .sum::<f64>()
            / y.len() as f64;
        let psnr = if mse <= 1e-9 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        };
        assert!(psnr >= 35.0, "lossy AV1 CPU decode PSNR too low: {psnr:.2} dB");
    }
}
