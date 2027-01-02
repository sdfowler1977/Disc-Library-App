//! Pure-Rust multicore AV1 Main Profile (8-bit / 10-bit 4:2:0) decoder and
//! conforming test/probe stream encoder.
//!
//! Uses the shared `disc_os_ffi::vulkan_video::av1` OBU, sequence header, frame
//! header, and tile group parser, implements the AV1 §8.2 multi-symbol range
//! coder with normative §10 default CDF tables, full §5.11 partition & block
//! syntax (including extended partitions `HORZ_A`..`VERT_4`, `TX_MODE_SELECT`,
//! `delta_q`/`delta_lf`, filter intra, directional intra with intra-edge
//! filtering, CfL, palette, IntraBC, segmentation, and single/compound inter),
//! spec-exact §7.12-§7.17 integer transforms, deblocking, CDEF, and loop
//! restoration, decodes independent AV1 tiles concurrently across CPU cores via
//! `ComputeTopology` and `parallel_map`, and maintains the full 8-slot AV1
//! reference picture & CDF pool including `show_existing_frame` output.

use super::av1_cdf::*;
use super::av1_dsp::*;
use super::compute::{parallel_map, ComputeTopology};
use super::h264::{DecodedYuvFrame, H264FieldOrder, YuvChromaFormat};
use disc_os_ffi::h264_annexb::{finish_av1_obu_bits, write_obu_leb128, RbspWriter};
use disc_os_ffi::vulkan_video::av1::{
    av1_sequence_header_with_profile, estimate_av1_frame_working_bytes_with_subsampling,
    parse_av1_sequence_header_for_decode, parse_av1c_sequence_header, Av1CodedFrame,
    Av1DecodeParser, Av1DecodeSequence, Av1ParsedFrame, StdVideoAV1SequenceHeaderFlags,
    StdVideoDecodeAV1PictureInfoFlags, OBU_FRAME, OBU_FRAME_HEADER,
    STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE, STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ,
    STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER, STD_VIDEO_AV1_FRAME_TYPE_INTER,
    STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY, STD_VIDEO_AV1_FRAME_TYPE_KEY,
    STD_VIDEO_AV1_INTERPOLATION_FILTER_BILINEAR, STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
    STD_VIDEO_AV1_INTERPOLATION_FILTER_SWITCHABLE, STD_VIDEO_AV1_NUM_REF_FRAMES,
    STD_VIDEO_AV1_PRIMARY_REF_NONE, STD_VIDEO_AV1_PROFILE_HIGH, STD_VIDEO_AV1_PROFILE_MAIN,
    STD_VIDEO_AV1_PROFILE_PROFESSIONAL, STD_VIDEO_AV1_TX_MODE_LARGEST,
    STD_VIDEO_AV1_TX_MODE_ONLY_4X4, STD_VIDEO_AV1_TX_MODE_SELECT,
};
use std::sync::Arc;

#[path = "av1_preview_codec.rs"]
mod av1_preview_codec;
pub use self::av1_preview_codec::*;

// ---------------------------------------------------------------------------
// AV1 §8.2 Multi-Symbol Range Coder (Decoder & Exact Inverse Encoder)
// ---------------------------------------------------------------------------

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;
const CDF_PROB_TOP: u32 = 32_768;

/// Update an AV1 CDF table in place per AV1 Specification §8.2.5.
#[inline]
pub fn update_av1_cdf(cdf: &mut [u16], symbol: usize) {
    let n = cdf.len().saturating_sub(1);
    if n < 2 {
        return;
    }
    let count = cdf[n];
    let n_floor_log2 = (31u32.saturating_sub((n as u32).leading_zeros())).min(2);
    let rate = 3 + u32::from(count > 15) + u32::from(count > 31) + n_floor_log2;
    let mut tmp = 0u32;
    for i in 0..(n - 1) {
        if i == symbol {
            tmp = CDF_PROB_TOP;
        }
        let cur = u32::from(cdf[i]);
        let next = if tmp < cur {
            cur - ((cur - tmp) >> rate)
        } else {
            cur + ((tmp - cur) >> rate)
        };
        cdf[i] = next as u16;
    }
    if count < 32 {
        cdf[n] = count + 1;
    }
}

/// AV1 §8.2 multi-symbol range decoder.
pub struct Av1SymbolDecoder<'a> {
    data: &'a [u8],
    bit_pos: usize,
    symbol_value: u32,
    symbol_range: u32,
    symbol_max_bits: i32,
    disable_cdf_update: bool,
}

impl<'a> Av1SymbolDecoder<'a> {
    /// Initialize the range decoder over one compressed AV1 tile (`init_symbol`, §8.2.1).
    pub fn new(data: &'a [u8], disable_cdf_update: bool) -> Self {
        let mut dec = Self {
            data,
            bit_pos: 0,
            symbol_value: 0,
            symbol_range: CDF_PROB_TOP,
            symbol_max_bits: (data.len() as i32) * 8 - 15,
            disable_cdf_update,
        };
        let num_bits = (data.len() * 8).min(15);
        let buf = dec.read_raw_bits(num_bits);
        let padded = buf << (15 - num_bits);
        dec.symbol_value = ((1u32 << 15) - 1) ^ padded;
        dec
    }

    #[inline]
    fn read_raw_bits(&mut self, count: usize) -> u32 {
        let mut out = 0u32;
        for _ in 0..count {
            let bit = if self.bit_pos < self.data.len() * 8 {
                let b = self.data[self.bit_pos >> 3];
                let shift = 7 - (self.bit_pos & 7);
                self.bit_pos += 1;
                u32::from((b >> shift) & 1)
            } else {
                0
            };
            out = (out << 1) | bit;
        }
        out
    }

    #[inline]
    fn renormalize(&mut self) {
        let bits = (self.symbol_range.leading_zeros() as usize).saturating_sub(16);
        self.symbol_range <<= bits;
        let avail = self.symbol_max_bits.max(0) as usize;
        let num_bits = bits.min(avail);
        let new_data = self.read_raw_bits(num_bits);
        let padded = new_data << (bits - num_bits);
        self.symbol_value = padded ^ (((self.symbol_value + 1) << bits) - 1);
        self.symbol_max_bits -= bits as i32;
    }

    /// Decode one multi-symbol value using `cdf` (`read_symbol`, §8.2.5).
    pub fn read_symbol(&mut self, cdf: &mut [u16]) -> usize {
        let n = cdf.len().saturating_sub(1);
        debug_assert!(n >= 2);
        let mut cur = self.symbol_range;
        let mut prev;
        let mut symbol = 0usize;
        loop {
            prev = cur;
            let f = CDF_PROB_TOP.saturating_sub(u32::from(cdf[symbol]));
            cur = ((self.symbol_range >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT);
            cur += EC_MIN_PROB * ((n - symbol - 1) as u32);
            if self.symbol_value >= cur || symbol + 1 >= n {
                break;
            }
            symbol += 1;
        }
        self.symbol_range = prev.saturating_sub(cur).max(1);
        self.symbol_value = self.symbol_value.saturating_sub(cur);
        self.renormalize();
        if !self.disable_cdf_update {
            update_av1_cdf(cdf, symbol);
        }
        symbol
    }

    /// Decode one equiprobable boolean (`read_bool`, §8.2.6).
    #[inline]
    pub fn read_bool(&mut self) -> bool {
        let mut cdf = [16_384u16, 32_768u16, 0u16];
        let prev_disable = self.disable_cdf_update;
        self.disable_cdf_update = true;
        let sym = self.read_symbol(&mut cdf);
        self.disable_cdf_update = prev_disable;
        sym != 0
    }

    /// Decode an `n`-bit equiprobable literal (`read_literal`, §8.2.7).
    pub fn read_literal(&mut self, n: usize) -> u32 {
        let mut out = 0u32;
        for _ in 0..n {
            out = (out << 1) | u32::from(self.read_bool());
        }
        out
    }

    /// Decode an AV1 §8.2.8 non-symmetric unsigned integer `NS(n)`.
    pub fn read_ns(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let w = (32 - n.leading_zeros()) as usize;
        let m = (1u32 << w) - n;
        let v = self.read_literal(w - 1);
        if v < m {
            return v;
        }
        let extra = u32::from(self.read_bool());
        (v << 1) - m + extra
    }

    /// Decode an AV1 §5.11.46 `decode_subexp_bool(numSyms, k)`.
    fn read_subexp_bool(&mut self, num_syms: u32, k: u32) -> u32 {
        let mut i = 0u32;
        let mut mk = 0u32;
        loop {
            let b2 = if i != 0 { k + i - 1 } else { k };
            let a = 1u32 << b2;
            if num_syms <= mk + 3 * a {
                return self.read_ns(num_syms - mk) + mk;
            }
            if self.read_bool() {
                i += 1;
                mk += a;
            } else {
                return self.read_literal(b2 as usize) + mk;
            }
        }
    }

    /// Decode an AV1 §5.11.46 `decode_signed_subexp_with_ref_bool`.
    fn read_signed_subexp_with_ref_bool(&mut self, low: i32, high: i32, k: u32, r: i32) -> i32 {
        let mx = (high - low) as u32;
        let ru = (r - low).clamp(0, mx.saturating_sub(1) as i32) as u32;
        let v = self.read_subexp_bool(mx, k);
        let inv_recenter = |r0: u32, v0: u32| -> u32 {
            if v0 > 2 * r0 {
                v0
            } else if (v0 & 1) != 0 {
                r0 - ((v0 + 1) >> 1)
            } else {
                r0 + (v0 >> 1)
            }
        };
        let x = if (ru << 1) <= mx {
            inv_recenter(ru, v)
        } else {
            mx - 1 - inv_recenter(mx - 1 - ru, v)
        };
        x as i32 + low
    }

    /// Decode an AV1 §5.11.39 Exp-Golomb coefficient tail (`read_golomb`).
    pub fn read_golomb(&mut self) -> u32 {
        let mut length = 0usize;
        while length < 20 && !self.read_bool() {
            length += 1;
        }
        let mut x = 1u32;
        for _ in 0..length {
            x = (x << 1) | u32::from(self.read_bool());
        }
        x - 1
    }
}

/// Exact inverse AV1 §8.2 multi-symbol range encoder (carry-propagating).
pub struct Av1SymbolEncoder {
    low: u64,
    rng: u32,
    cnt: i32,
    precarry: Vec<u16>,
    disable_cdf_update: bool,
}

impl Av1SymbolEncoder {
    pub fn new(disable_cdf_update: bool) -> Self {
        Self {
            low: 0,
            rng: CDF_PROB_TOP,
            cnt: -9,
            precarry: Vec::with_capacity(256),
            disable_cdf_update,
        }
    }

    #[inline]
    fn normalize(&mut self) {
        let d = (self.rng.leading_zeros() as i32) - 16;
        self.rng <<= d;
        self.low <<= d;
        self.cnt += d;
        while self.cnt >= 0 {
            let shift = (self.cnt + 16) as u32;
            let byte = (self.low >> shift) as u16;
            self.precarry.push(byte);
            self.low &= (1u64 << shift) - 1;
            self.cnt -= 8;
        }
    }

    /// Encode `symbol` using `cdf`, matching `Av1SymbolDecoder::read_symbol` bit for bit.
    pub fn write_symbol(&mut self, symbol: usize, cdf: &mut [u16]) {
        let n = cdf.len().saturating_sub(1);
        debug_assert!(symbol < n && n >= 2);
        let u = if symbol == 0 {
            self.rng
        } else {
            let f = CDF_PROB_TOP.saturating_sub(u32::from(cdf[symbol - 1]));
            (((self.rng >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((n - symbol) as u32)
        };
        let v = if symbol + 1 == n {
            0
        } else {
            let f = CDF_PROB_TOP.saturating_sub(u32::from(cdf[symbol]));
            (((self.rng >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((n - symbol - 1) as u32)
        };
        self.low += u64::from(self.rng - u);
        self.rng = u - v;
        self.normalize();
        if !self.disable_cdf_update {
            update_av1_cdf(cdf, symbol);
        }
    }

    /// Encode one equiprobable boolean (`write_bool`).
    #[inline]
    pub fn write_bool(&mut self, bit: bool) {
        let mut cdf = [16_384u16, 32_768u16, 0u16];
        let prev_disable = self.disable_cdf_update;
        self.disable_cdf_update = true;
        self.write_symbol(usize::from(bit), &mut cdf);
        self.disable_cdf_update = prev_disable;
    }

    /// Encode an `n`-bit equiprobable literal.
    pub fn write_literal(&mut self, val: u32, n: usize) {
        for i in (0..n).rev() {
            self.write_bool(((val >> i) & 1) != 0);
        }
    }

    /// Encode an AV1 §5.11.39 Exp-Golomb coefficient tail.
    pub fn write_golomb(&mut self, val: u32) {
        let x = val + 1;
        let bits = (32 - x.leading_zeros()) as usize;
        let leading_zeros = bits - 1;
        for _ in 0..leading_zeros {
            self.write_bool(false);
        }
        self.write_bool(true);
        for i in (0..leading_zeros).rev() {
            self.write_bool(((x >> i) & 1) != 0);
        }
    }

    /// Finalize the arithmetic stream and propagate carries into AV1 tile bytes.
    pub fn finish(mut self) -> Vec<u8> {
        let mut end = (self.low + 0x7FFF) & !0x7FFF;
        let mut s = self.cnt + 24;
        while s > 0 {
            if s >= 8 {
                s -= 8;
                let byte = (end >> (s as u32)) as u16;
                self.precarry.push(byte);
                end &= (1u64 << (s as u32)) - 1;
            } else {
                let byte = (end << ((8 - s) as u32)) as u16;
                self.precarry.push(byte);
                break;
            }
        }
        let mut carry = 0u16;
        let mut out = vec![0u8; self.precarry.len()];
        for i in (0..self.precarry.len()).rev() {
            let sum = self.precarry[i] + carry;
            out[i] = (sum & 0xFF) as u8;
            carry = sum >> 8;
        }
        if out.is_empty() {
            out.push(0);
        }
        out
    }
}

// ---------------------------------------------------------------------------
// Partition, Quantizer & Context Helpers
// ---------------------------------------------------------------------------

// Partition symbols (AV1 §6.10.4)
const PARTITION_NONE: usize = 0;
const PARTITION_HORZ: usize = 1;
const PARTITION_VERT: usize = 2;
const PARTITION_SPLIT: usize = 3;
const PARTITION_HORZ_A: usize = 4;
const PARTITION_HORZ_B: usize = 5;
const PARTITION_VERT_A: usize = 6;
const PARTITION_VERT_B: usize = 7;
const PARTITION_HORZ_4: usize = 8;
const PARTITION_VERT_4: usize = 9;

// Reference frame names (AV1 §6.10.24)
const INTRA_FRAME: i8 = 0;
const LAST_FRAME: i8 = 1;
const LAST2_FRAME: i8 = 2;
const LAST3_FRAME: i8 = 3;
const GOLDEN_FRAME: i8 = 4;
const BWDREF_FRAME: i8 = 5;
const ALTREF2_FRAME: i8 = 6;
const ALTREF_FRAME: i8 = 7;
const NONE_FRAME: i8 = -1;

// Compound types
const COMPOUND_AVERAGE: u8 = 0;
const COMPOUND_WEDGE: u8 = 1;
const COMPOUND_DIFFWTD: u8 = 2;
const COMPOUND_DISTANCE: u8 = 3;
const COMPOUND_INTRA: u8 = 4;

// Motion modes
const MOTION_SIMPLE: u8 = 0;
const MOTION_OBMC: u8 = 1;
const MOTION_LOCALWARP: u8 = 2;

const WEDGE_BITS: [u8; 22] = [
    0, 0, 0, 4, 4, 4, 4, 4, 4, 4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
];

const PALETTE_COLOR_CONTEXT: [usize; 9] = [0, 0, 0, 0, 0, 4, 3, 2, 1];
const PALETTE_COLOR_HASH_MULT: [usize; 3] = [1, 2, 2];

const WIENER_TAPS_MIN: [i32; 3] = [-5, -23, -17];
const WIENER_TAPS_MAX: [i32; 3] = [10, 8, 46];
const WIENER_TAPS_K: [u32; 3] = [1, 2, 3];
const WIENER_TAPS_MID: [i32; 3] = [3, -7, 15];
const SGRPROJ_XQD_MIN: [i32; 2] = [-96, -32];
const SGRPROJ_XQD_MAX: [i32; 2] = [31, 95];
const SGRPROJ_XQD_MID: [i32; 2] = [-32, 31];

const COMPOUND_MODE_CTX_MAP: [[usize; 5]; 3] = [
    [0, 1, 1, 1, 1],
    [1, 2, 3, 4, 4],
    [4, 4, 5, 6, 7],
];

/// Map `(partition, square_bsize)` to `(sub_size, split_size)` per AV1 §6.10.4.
#[inline]
fn partition_subsize(part: usize, bsize: usize) -> (usize, usize) {
    let split = match bsize {
        BLOCK_128X128 => BLOCK_64X64,
        BLOCK_64X64 => BLOCK_32X32,
        BLOCK_32X32 => BLOCK_16X16,
        BLOCK_16X16 => BLOCK_8X8,
        _ => BLOCK_4X4,
    };
    let sub = match part {
        PARTITION_NONE => bsize,
        PARTITION_HORZ | PARTITION_HORZ_A | PARTITION_HORZ_B => match bsize {
            BLOCK_128X128 => BLOCK_128X64,
            BLOCK_64X64 => BLOCK_64X32,
            BLOCK_32X32 => BLOCK_32X16,
            BLOCK_16X16 => BLOCK_16X8,
            _ => BLOCK_8X4,
        },
        PARTITION_VERT | PARTITION_VERT_A | PARTITION_VERT_B => match bsize {
            BLOCK_128X128 => BLOCK_64X128,
            BLOCK_64X64 => BLOCK_32X64,
            BLOCK_32X32 => BLOCK_16X32,
            BLOCK_16X16 => BLOCK_8X16,
            _ => BLOCK_4X8,
        },
        PARTITION_SPLIT => split,
        PARTITION_HORZ_4 => match bsize {
            BLOCK_64X64 => BLOCK_64X16,
            BLOCK_32X32 => BLOCK_32X8,
            _ => BLOCK_16X4,
        },
        PARTITION_VERT_4 => match bsize {
            BLOCK_64X64 => BLOCK_16X64,
            BLOCK_32X32 => BLOCK_8X32,
            _ => BLOCK_4X16,
        },
        _ => bsize,
    };
    (sub, split)
}

/// AV1 §5.11.39 quantizer context index (`0..4`).
fn q_ctx_from_base_q(base_q_idx: u8) -> usize {
    if base_q_idx <= 20 {
        0
    } else if base_q_idx <= 60 {
        1
    } else if base_q_idx <= 120 {
        2
    } else {
        3
    }
}

/// AV1 §7.12.2 luma/chroma DC & AC quantizer step size.
fn get_dq_dc_ac(bit_depth: u8, q_idx: u8, dc_delta: i8, ac_delta: i8) -> (i32, i32) {
    let bd_idx = match bit_depth {
        10 => 1,
        12 => 2,
        _ => 0,
    };
    let dc_q = (i32::from(q_idx) + i32::from(dc_delta)).clamp(0, 255) as usize;
    let ac_q = (i32::from(q_idx) + i32::from(ac_delta)).clamp(0, 255) as usize;
    (
        i32::from(DC_QLOOKUP[bd_idx][dc_q]),
        i32::from(AC_QLOOKUP[bd_idx][ac_q]),
    )
}

/// Matching forward 2D DCT (used by `RealAv1Encoder` to generate spec-conforming AV1 bitstreams).
fn forward_dct_2d(residual: &[i32], w: usize, h: usize, coeffs: &mut [i32]) {
    let pi = std::f64::consts::PI;
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    let scale_x = (2.0 / (w as f64)).sqrt();
    let scale_y = (2.0 / (h as f64)).sqrt();
    let mut tmp = vec![0.0f64; w * h];
    for r in 0..h {
        for k in 0..w {
            let ck = if k == 0 { inv_sqrt2 } else { 1.0 };
            let mut sum = 0.0f64;
            for x in 0..w {
                let angle = pi * (2 * x + 1) as f64 * (k as f64) / (2 * w) as f64;
                sum += f64::from(residual[r * w + x]) * angle.cos();
            }
            tmp[r * w + k] = sum * ck * scale_x;
        }
    }
    for c in 0..w {
        for k in 0..h {
            let ck = if k == 0 { inv_sqrt2 } else { 1.0 };
            let mut sum = 0.0f64;
            for y in 0..h {
                let angle = pi * (2 * y + 1) as f64 * (k as f64) / (2 * h) as f64;
                sum += tmp[y * w + c] * angle.cos();
            }
            // Scale by 8 to match AV1 §7.13.3 exact 2D inverse DCT scaling.
            coeffs[k * w + c] = (sum * ck * scale_y * 8.0).round() as i32;
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Tile Adaptive CDF Context State (AV1 §5.11.2 & §10.2)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct MvCdfSet {
    mv_joint: [u16; 5],
    mv_class: [[u16; 12]; 2],
    mv_class0_bit: [[u16; 3]; 2],
    mv_class0_fr: [[[u16; 5]; 2]; 2],
    mv_class0_hp: [[u16; 3]; 2],
    mv_fr: [[u16; 5]; 2],
    mv_hp: [[u16; 3]; 2],
    mv_sign: [[u16; 3]; 2],
    mv_bit: [[[u16; 3]; 10]; 2],
}

impl MvCdfSet {
    fn default_cdfs() -> Self {
        Self {
            mv_joint: DEFAULT_MV_JOINT_CDF,
            mv_class: DEFAULT_MV_CLASS_CDF,
            mv_class0_bit: [DEFAULT_MV_CLASS0_BIT_CDF; 2],
            mv_class0_fr: DEFAULT_MV_CLASS0_FR_CDF,
            mv_class0_hp: [DEFAULT_MV_CLASS0_HP_CDF; 2],
            mv_fr: DEFAULT_MV_FR_CDF,
            mv_hp: [DEFAULT_MV_HP_CDF; 2],
            mv_sign: [DEFAULT_MV_SIGN_CDF; 2],
            mv_bit: [DEFAULT_MV_BIT_CDF; 2],
        }
    }
}

#[derive(Clone)]
struct TileCdfs {
    kf_y_mode: [[[u16; 14]; 5]; 5],
    y_mode: [[u16; 14]; 4],
    uv_mode_no_cfl: [[u16; 14]; 13],
    uv_mode_cfl: [[u16; 15]; 13],
    angle_delta: [[u16; 8]; 8],
    intrabc: [u16; 3],
    partition_w8: [[u16; 5]; 4],
    partition_w16: [[u16; 11]; 4],
    partition_w32: [[u16; 11]; 4],
    partition_w64: [[u16; 11]; 4],
    partition_w128: [[u16; 9]; 4],
    tx_8x8: [[u16; 3]; 3],
    tx_16x16: [[u16; 4]; 3],
    tx_32x32: [[u16; 4]; 3],
    tx_64x64: [[u16; 4]; 3],
    txfm_split: [[u16; 3]; 21],
    filter_intra_mode: [u16; 6],
    filter_intra: [[u16; 3]; 22],
    segment_id: [[u16; 9]; 3],
    segment_id_predicted: [[u16; 3]; 3],
    skip: [[u16; 3]; 3],
    skip_mode: [[u16; 3]; 3],
    is_inter: [[u16; 3]; 4],
    comp_mode: [[u16; 3]; 5],
    comp_ref_type: [[u16; 3]; 5],
    uni_comp_ref: [[[u16; 3]; 3]; 3],
    comp_ref: [[[u16; 3]; 3]; 3],
    comp_bwd_ref: [[[u16; 3]; 2]; 3],
    single_ref: [[[u16; 3]; 6]; 3],
    compound_mode: [[u16; 9]; 8],
    new_mv: [[u16; 3]; 6],
    zero_mv: [[u16; 3]; 2],
    ref_mv: [[u16; 3]; 6],
    drl_mode: [[u16; 3]; 3],
    interp_filter: [[u16; 4]; 16],
    motion_mode: [[u16; 4]; 22],
    use_obmc: [[u16; 3]; 22],
    inter_intra: [[u16; 3]; 3],
    inter_intra_mode: [[u16; 5]; 3],
    wedge_inter_intra: [[u16; 3]; 22],
    wedge_index: [[u16; 17]; 22],
    comp_group_idx: [[u16; 3]; 6],
    compound_idx: [[u16; 3]; 6],
    compound_type: [[u16; 3]; 22],
    mv_ctx: [MvCdfSet; 2], // 0 = inter, 1 = intrabc
    cfl_sign: [u16; 9],
    cfl_alpha: [[u16; 17]; 6],
    delta_q: [u16; 5],
    delta_lf: [u16; 5],
    delta_lf_multi: [[u16; 5]; 4],
    use_wiener: [u16; 3],
    use_sgrproj: [u16; 3],
    restoration_type: [u16; 4],
    palette_y_mode: [[[u16; 3]; 3]; 7],
    palette_uv_mode: [[u16; 3]; 2],
    palette_y_size: [[u16; 8]; 7],
    palette_uv_size: [[u16; 8]; 7],
    palette_y_color_2: [[u16; 3]; 5],
    palette_y_color_3: [[u16; 4]; 5],
    palette_y_color_4: [[u16; 5]; 5],
    palette_y_color_5: [[u16; 6]; 5],
    palette_y_color_6: [[u16; 7]; 5],
    palette_y_color_7: [[u16; 8]; 5],
    palette_y_color_8: [[u16; 9]; 5],
    palette_uv_color_2: [[u16; 3]; 5],
    palette_uv_color_3: [[u16; 4]; 5],
    palette_uv_color_4: [[u16; 5]; 5],
    palette_uv_color_5: [[u16; 6]; 5],
    palette_uv_color_6: [[u16; 7]; 5],
    palette_uv_color_7: [[u16; 8]; 5],
    palette_uv_color_8: [[u16; 9]; 5],
    intra_tx_type_set1: [[[u16; 8]; 13]; 2],
    intra_tx_type_set2: [[[u16; 6]; 13]; 3],
    inter_tx_type_set1: [[u16; 17]; 2],
    inter_tx_type_set2: [u16; 13],
    inter_tx_type_set3: [[u16; 3]; 4],
    txb_skip: [[[u16; 3]; 13]; 5],
    eob_pt_16: [[[u16; 6]; 2]; 2],
    eob_pt_32: [[[u16; 7]; 2]; 2],
    eob_pt_64: [[[u16; 8]; 2]; 2],
    eob_pt_128: [[[u16; 9]; 2]; 2],
    eob_pt_256: [[[u16; 10]; 2]; 2],
    eob_pt_512: [[u16; 11]; 2],
    eob_pt_1024: [[u16; 12]; 2],
    eob_extra: [[[[u16; 3]; 9]; 2]; 5],
    dc_sign: [[[u16; 3]; 3]; 2],
    coeff_base_eob: [[[[u16; 4]; 4]; 2]; 5],
    coeff_base: [[[[u16; 5]; 42]; 2]; 5],
    coeff_br: [[[[u16; 5]; 21]; 2]; 5],
}

impl TileCdfs {
    fn default_for_q(base_q_idx: u8) -> Self {
        let q = q_ctx_from_base_q(base_q_idx);
        Self {
            kf_y_mode: DEFAULT_KF_Y_MODE_CDF,
            y_mode: DEFAULT_Y_MODE_CDF,
            uv_mode_no_cfl: DEFAULT_UV_MODE_CFL_NOT_ALLOWED_CDF,
            uv_mode_cfl: DEFAULT_UV_MODE_CFL_ALLOWED_CDF,
            angle_delta: DEFAULT_ANGLE_DELTA_CDF,
            intrabc: DEFAULT_INTRABC_CDF,
            partition_w8: DEFAULT_PARTITION_W8_CDF,
            partition_w16: DEFAULT_PARTITION_W16_CDF,
            partition_w32: DEFAULT_PARTITION_W32_CDF,
            partition_w64: DEFAULT_PARTITION_W64_CDF,
            partition_w128: DEFAULT_PARTITION_W128_CDF,
            tx_8x8: DEFAULT_TX_8X8_CDF,
            tx_16x16: DEFAULT_TX_16X16_CDF,
            tx_32x32: DEFAULT_TX_32X32_CDF,
            tx_64x64: DEFAULT_TX_64X64_CDF,
            txfm_split: DEFAULT_TXFM_SPLIT_CDF,
            filter_intra_mode: DEFAULT_FILTER_INTRA_MODE_CDF,
            filter_intra: DEFAULT_FILTER_INTRA_CDF,
            segment_id: DEFAULT_SEGMENT_ID_CDF,
            segment_id_predicted: DEFAULT_SEGMENT_ID_PREDICTED_CDF,
            skip: DEFAULT_SKIP_CDF,
            skip_mode: DEFAULT_SKIP_MODE_CDF,
            is_inter: DEFAULT_IS_INTER_CDF,
            comp_mode: DEFAULT_COMP_MODE_CDF,
            comp_ref_type: DEFAULT_COMP_REF_TYPE_CDF,
            uni_comp_ref: DEFAULT_UNI_COMP_REF_CDF,
            comp_ref: DEFAULT_COMP_REF_CDF,
            comp_bwd_ref: DEFAULT_COMP_BWD_REF_CDF,
            single_ref: DEFAULT_SINGLE_REF_CDF,
            compound_mode: DEFAULT_COMPOUND_MODE_CDF,
            new_mv: DEFAULT_NEW_MV_CDF,
            zero_mv: DEFAULT_ZERO_MV_CDF,
            ref_mv: DEFAULT_REF_MV_CDF,
            drl_mode: DEFAULT_DRL_MODE_CDF,
            interp_filter: DEFAULT_INTERP_FILTER_CDF,
            motion_mode: DEFAULT_MOTION_MODE_CDF,
            use_obmc: DEFAULT_USE_OBMC_CDF,
            inter_intra: DEFAULT_INTER_INTRA_CDF,
            inter_intra_mode: DEFAULT_INTER_INTRA_MODE_CDF,
            wedge_inter_intra: DEFAULT_WEDGE_INTER_INTRA_CDF,
            wedge_index: DEFAULT_WEDGE_INDEX_CDF,
            comp_group_idx: DEFAULT_COMP_GROUP_IDX_CDF,
            compound_idx: DEFAULT_COMPOUND_IDX_CDF,
            compound_type: DEFAULT_COMPOUND_TYPE_CDF,
            mv_ctx: [MvCdfSet::default_cdfs(), MvCdfSet::default_cdfs()],
            cfl_sign: DEFAULT_CFL_SIGN_CDF,
            cfl_alpha: DEFAULT_CFL_ALPHA_CDF,
            delta_q: DEFAULT_DELTA_Q_CDF,
            delta_lf: DEFAULT_DELTA_LF_CDF,
            delta_lf_multi: [DEFAULT_DELTA_LF_CDF; 4],
            use_wiener: DEFAULT_USE_WIENER_CDF,
            use_sgrproj: DEFAULT_USE_SGRPROJ_CDF,
            restoration_type: DEFAULT_RESTORATION_TYPE_CDF,
            palette_y_mode: DEFAULT_PALETTE_Y_MODE_CDF,
            palette_uv_mode: DEFAULT_PALETTE_UV_MODE_CDF,
            palette_y_size: DEFAULT_PALETTE_Y_SIZE_CDF,
            palette_uv_size: DEFAULT_PALETTE_UV_SIZE_CDF,
            palette_y_color_2: DEFAULT_PALETTE_SIZE_2_Y_COLOR_CDF,
            palette_y_color_3: DEFAULT_PALETTE_SIZE_3_Y_COLOR_CDF,
            palette_y_color_4: DEFAULT_PALETTE_SIZE_4_Y_COLOR_CDF,
            palette_y_color_5: DEFAULT_PALETTE_SIZE_5_Y_COLOR_CDF,
            palette_y_color_6: DEFAULT_PALETTE_SIZE_6_Y_COLOR_CDF,
            palette_y_color_7: DEFAULT_PALETTE_SIZE_7_Y_COLOR_CDF,
            palette_y_color_8: DEFAULT_PALETTE_SIZE_8_Y_COLOR_CDF,
            palette_uv_color_2: DEFAULT_PALETTE_SIZE_2_UV_COLOR_CDF,
            palette_uv_color_3: DEFAULT_PALETTE_SIZE_3_UV_COLOR_CDF,
            palette_uv_color_4: DEFAULT_PALETTE_SIZE_4_UV_COLOR_CDF,
            palette_uv_color_5: DEFAULT_PALETTE_SIZE_5_UV_COLOR_CDF,
            palette_uv_color_6: DEFAULT_PALETTE_SIZE_6_UV_COLOR_CDF,
            palette_uv_color_7: DEFAULT_PALETTE_SIZE_7_UV_COLOR_CDF,
            palette_uv_color_8: DEFAULT_PALETTE_SIZE_8_UV_COLOR_CDF,
            intra_tx_type_set1: DEFAULT_INTRA_TX_TYPE_SET1_CDF,
            intra_tx_type_set2: DEFAULT_INTRA_TX_TYPE_SET2_CDF,
            inter_tx_type_set1: DEFAULT_INTER_TX_TYPE_SET1_CDF,
            inter_tx_type_set2: DEFAULT_INTER_TX_TYPE_SET2_CDF,
            inter_tx_type_set3: DEFAULT_INTER_TX_TYPE_SET3_CDF,
            txb_skip: DEFAULT_TXB_SKIP_CDF[q],
            eob_pt_16: DEFAULT_EOB_PT_16_CDF[q],
            eob_pt_32: DEFAULT_EOB_PT_32_CDF[q],
            eob_pt_64: DEFAULT_EOB_PT_64_CDF[q],
            eob_pt_128: DEFAULT_EOB_PT_128_CDF[q],
            eob_pt_256: DEFAULT_EOB_PT_256_CDF[q],
            eob_pt_512: DEFAULT_EOB_PT_512_CDF[q],
            eob_pt_1024: DEFAULT_EOB_PT_1024_CDF[q],
            eob_extra: DEFAULT_EOB_EXTRA_CDF[q],
            dc_sign: DEFAULT_DC_SIGN_CDF[q],
            coeff_base_eob: DEFAULT_COEFF_BASE_EOB_CDF[q],
            coeff_base: DEFAULT_COEFF_BASE_CDF[q],
            coeff_br: DEFAULT_COEFF_BR_CDF[q],
        }
    }

    /// Reset all adaptation counters to 0 before saving as frame-end CDFs (AV1 §7.20).
    fn reset_counts(&mut self) {
        fn z<const N: usize>(a: &mut [u16; N]) {
            a[N - 1] = 0;
        }
        for a in &mut self.kf_y_mode {
            for b in a {
                z(b);
            }
        }
        for a in &mut self.y_mode { z(a); }
        for a in &mut self.uv_mode_no_cfl { z(a); }
        for a in &mut self.uv_mode_cfl { z(a); }
        for a in &mut self.angle_delta { z(a); }
        z(&mut self.intrabc);
        for a in &mut self.partition_w8 { z(a); }
        for a in &mut self.partition_w16 { z(a); }
        for a in &mut self.partition_w32 { z(a); }
        for a in &mut self.partition_w64 { z(a); }
        for a in &mut self.partition_w128 { z(a); }
        for a in &mut self.tx_8x8 { z(a); }
        for a in &mut self.tx_16x16 { z(a); }
        for a in &mut self.tx_32x32 { z(a); }
        for a in &mut self.tx_64x64 { z(a); }
        for a in &mut self.txfm_split { z(a); }
        z(&mut self.filter_intra_mode);
        for a in &mut self.filter_intra { z(a); }
        for a in &mut self.segment_id { z(a); }
        for a in &mut self.segment_id_predicted { z(a); }
        for a in &mut self.skip { z(a); }
        for a in &mut self.skip_mode { z(a); }
        for a in &mut self.is_inter { z(a); }
        for a in &mut self.comp_mode { z(a); }
        for a in &mut self.comp_ref_type { z(a); }
        for a in &mut self.uni_comp_ref { for b in a { z(b); } }
        for a in &mut self.comp_ref { for b in a { z(b); } }
        for a in &mut self.comp_bwd_ref { for b in a { z(b); } }
        for a in &mut self.single_ref { for b in a { z(b); } }
        for a in &mut self.compound_mode { z(a); }
        for a in &mut self.new_mv { z(a); }
        for a in &mut self.zero_mv { z(a); }
        for a in &mut self.ref_mv { z(a); }
        for a in &mut self.drl_mode { z(a); }
        for a in &mut self.interp_filter { z(a); }
        for a in &mut self.motion_mode { z(a); }
        for a in &mut self.use_obmc { z(a); }
        for a in &mut self.inter_intra { z(a); }
        for a in &mut self.inter_intra_mode { z(a); }
        for a in &mut self.wedge_inter_intra { z(a); }
        for a in &mut self.wedge_index { z(a); }
        for a in &mut self.comp_group_idx { z(a); }
        for a in &mut self.compound_idx { z(a); }
        for a in &mut self.compound_type { z(a); }
        for m in &mut self.mv_ctx {
            z(&mut m.mv_joint);
            for a in &mut m.mv_class { z(a); }
            for a in &mut m.mv_class0_bit { z(a); }
            for a in &mut m.mv_class0_fr { for b in a { z(b); } }
            for a in &mut m.mv_class0_hp { z(a); }
            for a in &mut m.mv_fr { z(a); }
            for a in &mut m.mv_hp { z(a); }
            for a in &mut m.mv_sign { z(a); }
            for a in &mut m.mv_bit { for b in a { z(b); } }
        }
        z(&mut self.cfl_sign);
        for a in &mut self.cfl_alpha { z(a); }
        z(&mut self.delta_q);
        z(&mut self.delta_lf);
        for a in &mut self.delta_lf_multi { z(a); }
        z(&mut self.use_wiener);
        z(&mut self.use_sgrproj);
        z(&mut self.restoration_type);
        for a in &mut self.palette_y_mode { for b in a { z(b); } }
        for a in &mut self.palette_uv_mode { z(a); }
        for a in &mut self.palette_y_size { z(a); }
        for a in &mut self.palette_uv_size { z(a); }
        for a in &mut self.palette_y_color_2 { z(a); }
        for a in &mut self.palette_y_color_3 { z(a); }
        for a in &mut self.palette_y_color_4 { z(a); }
        for a in &mut self.palette_y_color_5 { z(a); }
        for a in &mut self.palette_y_color_6 { z(a); }
        for a in &mut self.palette_y_color_7 { z(a); }
        for a in &mut self.palette_y_color_8 { z(a); }
        for a in &mut self.palette_uv_color_2 { z(a); }
        for a in &mut self.palette_uv_color_3 { z(a); }
        for a in &mut self.palette_uv_color_4 { z(a); }
        for a in &mut self.palette_uv_color_5 { z(a); }
        for a in &mut self.palette_uv_color_6 { z(a); }
        for a in &mut self.palette_uv_color_7 { z(a); }
        for a in &mut self.palette_uv_color_8 { z(a); }
        for a in &mut self.intra_tx_type_set1 { for b in a { z(b); } }
        for a in &mut self.intra_tx_type_set2 { for b in a { z(b); } }
        for a in &mut self.inter_tx_type_set1 { z(a); }
        z(&mut self.inter_tx_type_set2);
        for a in &mut self.inter_tx_type_set3 { z(a); }
        for a in &mut self.txb_skip { for b in a { z(b); } }
        for a in &mut self.eob_pt_16 { for b in a { z(b); } }
        for a in &mut self.eob_pt_32 { for b in a { z(b); } }
        for a in &mut self.eob_pt_64 { for b in a { z(b); } }
        for a in &mut self.eob_pt_128 { for b in a { z(b); } }
        for a in &mut self.eob_pt_256 { for b in a { z(b); } }
        for a in &mut self.eob_pt_512 { z(a); }
        for a in &mut self.eob_pt_1024 { z(a); }
        for a in &mut self.eob_extra { for b in a { for c in b { z(c); } } }
        for a in &mut self.dc_sign { for b in a { z(b); } }
        for a in &mut self.coeff_base_eob { for b in a { for c in b { z(c); } } }
        for a in &mut self.coeff_base { for b in a { for c in b { z(c); } } }
        for a in &mut self.coeff_br { for b in a { for c in b { z(c); } } }
    }
}

/// AV1 §5.11.8 `Intra_Mode_Context[mode]` (`0..5`).
fn intra_mode_ctx(mode: u8) -> usize {
    const TABLE: [usize; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];
    TABLE[usize::from(mode).min(12)]
}

/// AV1 §9.3 `Size_Group[BLOCK_SIZES]` (`0..=3`).
const SIZE_GROUP: [usize; 22] = [
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 0, 0, 1, 1, 2, 2,
];

/// AV1 §8.3.2 exact `get_coeff_base_ctx` for all 19 transform sizes & 3 tx classes.
fn av1_coeff_base_ctx(
    quant: &[i32],
    tx_sz: usize,
    tx_class: usize,
    row: usize,
    col: usize,
    cw: usize,
    ch: usize,
) -> usize {
    let mut mag = 0usize;
    for off in &SIG_REF_DIFF_OFFSET[tx_class] {
        let rr = row as i32 + off[0];
        let rc = col as i32 + off[1];
        if rr >= 0 && rc >= 0 && (rr as usize) < ch && (rc as usize) < cw {
            mag += (quant[(rr as usize) * cw + (rc as usize)].unsigned_abs() as usize).min(3);
        }
    }
    let ctx = ((mag + 1) >> 1).min(4);
    if tx_class == TX_CLASS_2D {
        if row == 0 && col == 0 {
            return 0;
        }
        (ctx + coeff_base_ctx_offset(tx_sz, row, col)).min(41)
    } else {
        let idx = if tx_class == TX_CLASS_VERT { row } else { col };
        (ctx + 26 + idx.min(2) * 5).min(41)
    }
}

/// AV1 §8.3.2 exact `coeff_br` context for all 3 tx classes.
fn av1_coeff_br_ctx(
    quant: &[i32],
    tx_class: usize,
    row: usize,
    col: usize,
    cw: usize,
    ch: usize,
) -> usize {
    let mut mag = 0usize;
    for off in &MAG_REF_OFFSET_WITH_TX_CLASS[tx_class] {
        let rr = row as i32 + off[0];
        let rc = col as i32 + off[1];
        if rr >= 0 && rc >= 0 && (rr as usize) < ch && (rc as usize) < cw {
            mag += (quant[(rr as usize) * cw + (rc as usize)].unsigned_abs() as usize).min(15);
        }
    }
    let base = ((mag + 1) >> 1).min(6);
    let offset = if row == 0 && col == 0 {
        0
    } else if tx_class == TX_CLASS_2D {
        if row < 2 && col < 2 { 7 } else { 14 }
    } else if tx_class == TX_CLASS_HORIZ {
        if col == 0 { 7 } else { 14 }
    } else if row == 0 {
        7
    } else {
        14
    };
    (base + offset).min(20)
}

/// AV1 §5.11.24 `ref_count_ctx(counts0, counts1)` (`0..=2`).
#[inline]
fn ref_count_ctx(counts0: usize, counts1: usize) -> usize {
    if counts0 < counts1 {
        0
    } else if counts0 == counts1 {
        1
    } else {
        2
    }
}

/// AV1 §5.11.6 `is_inter` neighbor context (`0..=3`).
#[inline]
fn is_inter_neighbor_ctx(avail_u: bool, above_intra: bool, avail_l: bool, left_intra: bool) -> usize {
    if avail_u && avail_l {
        if left_intra && above_intra {
            3
        } else {
            usize::from(left_intra || above_intra)
        }
    } else if avail_u || avail_l {
        2 * usize::from(if avail_u { above_intra } else { left_intra })
    } else {
        0
    }
}

#[inline]
fn check_backward(r: i8) -> bool {
    (BWDREF_FRAME..=ALTREF_FRAME).contains(&r)
}

#[inline]
fn is_samedir_ref_pair(r0: i8, r1: i8) -> bool {
    (r0 >= BWDREF_FRAME) == (r1 >= BWDREF_FRAME)
}

/// AV1 §5.11.10 `neg_deinterleave` for segment_id decoding.
fn neg_deinterleave(diff: usize, ref_id: usize, max: usize) -> usize {
    if ref_id == 0 {
        return diff;
    }
    if ref_id >= max.saturating_sub(1) {
        return max.saturating_sub(diff + 1);
    }
    if 2 * ref_id < max {
        if diff <= 2 * ref_id {
            if (diff & 1) != 0 {
                ref_id + ((diff + 1) >> 1)
            } else {
                ref_id - (diff >> 1)
            }
        } else {
            diff
        }
    } else if diff <= 2 * (max - ref_id - 1) {
        if (diff & 1) != 0 {
            ref_id + ((diff + 1) >> 1)
        } else {
            ref_id - (diff >> 1)
        }
    } else {
        max - (diff + 1)
    }
}

/// AV1 §5.11.4 derived 2-symbol non-updating CDF for `split_or_horz` / `split_or_vert`
/// at frame right/bottom edges (`symbol 0 = HORZ/VERT`, `symbol 1 = SPLIT`).
fn partition_edge_cdf(part_cdf: &[u16], split_or_horz: bool, bsize: usize) -> [u16; 3] {
    let prob = |sym: usize| -> u32 {
        if sym >= part_cdf.len().saturating_sub(1) {
            return 0;
        }
        let hi = u32::from(part_cdf[sym]);
        let lo = if sym == 0 { 0 } else { u32::from(part_cdf[sym - 1]) };
        hi.saturating_sub(lo)
    };
    let psum: u32 = if split_or_horz {
        let mut s = prob(PARTITION_VERT)
            + prob(PARTITION_SPLIT)
            + prob(PARTITION_HORZ_A)
            + prob(PARTITION_VERT_A)
            + prob(PARTITION_VERT_B);
        if bsize != BLOCK_128X128 && part_cdf.len() > 10 {
            s += prob(PARTITION_VERT_4);
        }
        s
    } else {
        let mut s = prob(PARTITION_HORZ)
            + prob(PARTITION_SPLIT)
            + prob(PARTITION_HORZ_A)
            + prob(PARTITION_HORZ_B)
            + prob(PARTITION_VERT_A);
        if bsize != BLOCK_128X128 && part_cdf.len() > 10 {
            s += prob(PARTITION_HORZ_4);
        }
        s
    };
    let p0 = CDF_PROB_TOP.saturating_sub(psum).clamp(1, CDF_PROB_TOP - 1) as u16;
    [p0, CDF_PROB_TOP as u16, 0]
}

/// Read one signed MV component in 1/8-pel units per AV1 §5.11.31 (`read_mv_component`).
fn read_mv_component_8(
    dec: &mut Av1SymbolDecoder<'_>,
    mv_cdfs: &mut MvCdfSet,
    comp: usize,
    allow_hp: bool,
    force_int: bool,
) -> i32 {
    let sign = dec.read_symbol(&mut mv_cdfs.mv_sign[comp]);
    let mv_class = dec.read_symbol(&mut mv_cdfs.mv_class[comp]);
    let mag: i32 = if mv_class == 0 {
        let d = dec.read_symbol(&mut mv_cdfs.mv_class0_bit[comp]);
        let fr = if force_int {
            3
        } else {
            dec.read_symbol(&mut mv_cdfs.mv_class0_fr[comp][d])
        };
        let hp = if allow_hp && !force_int {
            dec.read_symbol(&mut mv_cdfs.mv_class0_hp[comp])
        } else {
            1
        };
        ((d << 3) | (fr << 1) | hp) as i32 + 1
    } else {
        let mut d = 0usize;
        for i in 0..mv_class.min(10) {
            let bit = dec.read_symbol(&mut mv_cdfs.mv_bit[comp][i]);
            d |= bit << i;
        }
        let fr = if force_int {
            3
        } else {
            dec.read_symbol(&mut mv_cdfs.mv_fr[comp])
        };
        let hp = if allow_hp && !force_int {
            dec.read_symbol(&mut mv_cdfs.mv_hp[comp])
        } else {
            1
        };
        ((((1usize << mv_class) | d) << 3) | (fr << 1) | hp) as i32 + 1
    };
    if sign != 0 { -mag } else { mag }
}

/// Convenience wrapper for unit tests (1/16-pel units = 2 * 1/8-pel).
#[cfg(test)]
fn read_mv_component(
    dec: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut TileCdfs,
    comp: usize,
    allow_hp: bool,
    force_int: bool,
) -> i32 {
    read_mv_component_8(dec, &mut cdfs.mv_ctx[0], comp, allow_hp, force_int) * 2
}

/// Write one signed MV component (`mv_16` in 1/16-pel, even) matching `read_mv_component`.
#[cfg(test)]
fn write_mv_component(
    enc: &mut Av1SymbolEncoder,
    cdfs: &mut TileCdfs,
    comp: usize,
    mv_16: i32,
    allow_hp: bool,
    force_int: bool,
) {
    let signed_8 = mv_16 / 2;
    let sign = usize::from(signed_8 < 0);
    let mag = signed_8.unsigned_abs() as usize;
    debug_assert!(mag >= 1);
    let m = mag - 1;
    let d_full = m >> 3;
    let fr = (m >> 1) & 3;
    let hp = m & 1;

    let mv = &mut cdfs.mv_ctx[0];
    enc.write_symbol(sign, &mut mv.mv_sign[comp]);
    if d_full < 2 {
        enc.write_symbol(0, &mut mv.mv_class[comp]);
        enc.write_symbol(d_full, &mut mv.mv_class0_bit[comp]);
        if !force_int {
            enc.write_symbol(fr, &mut mv.mv_class0_fr[comp][d_full]);
            if allow_hp {
                enc.write_symbol(hp, &mut mv.mv_class0_hp[comp]);
            }
        }
    } else {
        let mv_class = (usize::BITS - 1 - d_full.leading_zeros()) as usize;
        enc.write_symbol(mv_class.min(10), &mut mv.mv_class[comp]);
        let d_rem = d_full & ((1usize << mv_class) - 1);
        for i in 0..mv_class.min(10) {
            enc.write_symbol((d_rem >> i) & 1, &mut mv.mv_bit[comp][i]);
        }
        if !force_int {
            enc.write_symbol(fr, &mut mv.mv_fr[comp]);
            if allow_hp {
                enc.write_symbol(hp, &mut mv.mv_hp[comp]);
            }
        }
    }
}

/// Matching AV1 §5.11.39 coefficient encoder (for `RealAv1Encoder`).
#[allow(clippy::too_many_arguments)]
fn encode_tx_block_coeffs(
    enc: &mut Av1SymbolEncoder,
    cdfs: &mut TileCdfs,
    tx_sz: usize,
    plane_type: usize,
    txb_skip_ctx: usize,
    dc_sign_ctx: usize,
    is_inter: bool,
    y_mode: u8,
    reduced_tx_set: bool,
    coded_lossless: bool,
    dq_dc: i32,
    dq_ac: i32,
    raw_coeffs: &[i32],
    out_quant: &mut [i32],
) -> (u8, i8) {
    let w = TX_WIDTH[tx_sz];
    let h = TX_HEIGHT[tx_sz];
    let cw = w.min(32);
    let ch = h.min(32);
    let tx_sz_ctx = (TX_SIZE_SQR[tx_sz] + TX_SIZE_SQR_UP[tx_sz] + 1) >> 1;
    let dq_denom = tx_dq_denom(tx_sz);
    out_quant[..cw * ch].fill(0);
    let scan = av1_scan_order(tx_sz, DCT_DCT);
    let mut qlevels = vec![0i32; cw * ch];
    let mut eob = 0usize;
    let mut cul_level = 0u32;
    for (c, &pos) in scan.iter().enumerate() {
        let row = pos / cw;
        let col = pos % cw;
        let dq = if pos == 0 { dq_dc } else { dq_ac }.max(1);
        let eff_dq = (dq / dq_denom).max(1);
        let coeff = raw_coeffs[row * w + col];
        let q = if coeff >= 0 {
            (coeff + eff_dq / 2) / eff_dq
        } else {
            -((-coeff + eff_dq / 2) / eff_dq)
        };
        if q != 0 {
            qlevels[pos] = q;
            out_quant[pos] = q;
            cul_level += q.unsigned_abs();
            eob = c + 1;
        }
    }

    if eob == 0 {
        enc.write_symbol(1, &mut cdfs.txb_skip[tx_sz_ctx][txb_skip_ctx.min(12)]);
        return (0, 0);
    }
    enc.write_symbol(0, &mut cdfs.txb_skip[tx_sz_ctx][txb_skip_ctx.min(12)]);

    if plane_type == 0 && !coded_lossless {
        let set = get_tx_set(tx_sz, is_inter, reduced_tx_set);
        let sqr = TX_SIZE_SQR[tx_sz];
        if set > TX_SET_DCTONLY {
            if is_inter {
                match set {
                    TX_SET_INTER_1 => enc.write_symbol(7, &mut cdfs.inter_tx_type_set1[sqr]),
                    TX_SET_INTER_2 => enc.write_symbol(3, &mut cdfs.inter_tx_type_set2),
                    _ => enc.write_symbol(1, &mut cdfs.inter_tx_type_set3[sqr]),
                }
            } else {
                let dir = usize::from(y_mode.min(12));
                if set == TX_SET_INTRA_1 {
                    enc.write_symbol(1, &mut cdfs.intra_tx_type_set1[sqr][dir]);
                } else {
                    enc.write_symbol(1, &mut cdfs.intra_tx_type_set2[sqr][dir]);
                }
            }
        }
    }

    let eob_pt = if eob <= 2 {
        eob
    } else {
        (usize::BITS - (eob - 1).leading_zeros()) as usize + 1
    };
    let eob_multi = TX_WIDTH_LOG2[tx_sz].min(5) + TX_HEIGHT_LOG2[tx_sz].min(5) - 4;
    match eob_multi {
        0 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_16[plane_type][0]),
        1 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_32[plane_type][0]),
        2 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_64[plane_type][0]),
        3 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_128[plane_type][0]),
        4 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_256[plane_type][0]),
        5 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_512[plane_type]),
        _ => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_1024[plane_type]),
    }
    if eob_pt >= 3 {
        let base = (1usize << (eob_pt - 2)) + 1;
        let rem = eob - base;
        let top_bit = (rem >> (eob_pt - 3)) & 1;
        enc.write_symbol(
            top_bit,
            &mut cdfs.eob_extra[tx_sz_ctx][plane_type][(eob_pt - 3).min(8)],
        );
        for k in (0..(eob_pt - 3)).rev() {
            enc.write_bool(((rem >> k) & 1) != 0);
        }
    }

    let mut written_levels = vec![0i32; cw * ch];
    for c in (0..eob).rev() {
        let pos = scan[c];
        let row = pos / cw;
        let col = pos % cw;
        let mag = qlevels[pos].unsigned_abs() as i32;
        if c + 1 == eob {
            let eob_ctx = if c == 0 {
                0
            } else if c <= (cw * ch) / 8 {
                1
            } else if c <= (cw * ch) / 4 {
                2
            } else {
                3
            };
            enc.write_symbol(
                (mag.min(3) - 1) as usize,
                &mut cdfs.coeff_base_eob[tx_sz_ctx][plane_type][eob_ctx],
            );
        } else {
            let ctx = av1_coeff_base_ctx(&written_levels, tx_sz, TX_CLASS_2D, row, col, cw, ch);
            enc.write_symbol(
                mag.min(3) as usize,
                &mut cdfs.coeff_base[tx_sz_ctx][plane_type][ctx],
            );
        }
        if mag > 2 {
            let mut rem = mag - 3;
            let br_ctx = av1_coeff_br_ctx(&written_levels, TX_CLASS_2D, row, col, cw, ch);
            let br_tx = tx_sz_ctx.min(TX_32X32);
            for _ in 0..4 {
                let sym = rem.min(3);
                enc.write_symbol(sym as usize, &mut cdfs.coeff_br[br_tx][plane_type][br_ctx]);
                if sym < 3 {
                    break;
                }
                rem -= 3;
            }
        }
        written_levels[pos] = mag.min(15);
    }

    let mut dc_sign_out = 0i8;
    for c in 0..eob {
        let pos = scan[c];
        let q = qlevels[pos];
        if q == 0 {
            continue;
        }
        let sign = q < 0;
        let mag = q.unsigned_abs();
        if c == 0 && pos == 0 {
            enc.write_symbol(
                usize::from(sign),
                &mut cdfs.dc_sign[plane_type][dc_sign_ctx.min(2)],
            );
            dc_sign_out = if sign { -1 } else { 1 };
        } else {
            enc.write_bool(sign);
        }
        if mag > 14 {
            enc.write_golomb(mag - 15);
        }
    }
    (cul_level.min(63) as u8, dc_sign_out)
}

// ---------------------------------------------------------------------------
// Internal High-Precision Reference Picture (u16 at native bit depth)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct InternalAv1Frame {
    width: usize,
    height: usize,
    mi_cols: usize,
    mi_rows: usize,
    bit_depth: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    mono_chrome: bool,
    frame_type: u32,
    saved_order_hints: [u8; STD_VIDEO_AV1_NUM_REF_FRAMES],
    saved_ref_frames: Vec<i8>,
    saved_mvs: Vec<[i32; 2]>,
    planes: [Vec<u16>; 3], // coded size: (mi_cols*4) x (mi_rows*4) for Y, subsampled for UV
    segment_ids: Vec<u8>,
}

impl InternalAv1Frame {
    fn to_decoded_yuv(&self) -> Result<DecodedYuvFrame, String> {
        let w = self.width;
        let h = self.height;
        let chroma_format = YuvChromaFormat::from_subsampling(
            self.mono_chrome,
            self.subsampling_x,
            self.subsampling_y,
        );
        let (cw, ch) = chroma_format.chroma_dimensions(w, h);
        let coded_w = self.mi_cols * 4;
        let sx = usize::from(self.subsampling_x);
        let coded_cw = if self.mono_chrome {
            0
        } else {
            (self.mi_cols * 4) >> sx
        };
        let shift = u32::from(self.bit_depth.saturating_sub(8));
        let max_sample = if self.bit_depth >= 16 {
            u16::MAX
        } else {
            (1u16 << self.bit_depth) - 1
        };
        let conv = |v: u16| -> u8 {
            if shift == 0 {
                v.min(255) as u8
            } else {
                (((u32::from(v)) + (1 << (shift - 1))) >> shift).min(255) as u8
            }
        };
        let luma_len = checked_mul_usize(w, h, "AV1 output luma")?;
        let chroma_len = checked_mul_usize(cw, ch, "AV1 output chroma")?;
        let mut y = try_vec_filled(0u8, luma_len, "AV1 output Y plane")?;
        let mut y16 = if self.bit_depth > 8 {
            try_vec_filled(0u16, luma_len, "AV1 output native Y16 plane")?
        } else {
            Vec::new()
        };
        for r in 0..h {
            for c in 0..w {
                let sample = self.planes[0][r * coded_w + c].min(max_sample);
                y[r * w + c] = conv(sample);
                if self.bit_depth > 8 {
                    y16[r * w + c] = sample;
                }
            }
        }
        let (u, v, u16_plane, v16_plane) = if self.mono_chrome {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        } else {
            let mut u = try_vec_filled(128u8, chroma_len, "AV1 output U plane")?;
            let mut v = try_vec_filled(128u8, chroma_len, "AV1 output V plane")?;
            let (mut u16p, mut v16p) = if self.bit_depth > 8 {
                let mid = 1u16 << (u32::from(self.bit_depth) - 1);
                (
                    try_vec_filled(mid, chroma_len, "AV1 output native U16 plane")?,
                    try_vec_filled(mid, chroma_len, "AV1 output native V16 plane")?,
                )
            } else {
                (Vec::new(), Vec::new())
            };
            for r in 0..ch {
                for c in 0..cw {
                    let su = self.planes[1][r * coded_cw + c].min(max_sample);
                    let sv = self.planes[2][r * coded_cw + c].min(max_sample);
                    u[r * cw + c] = conv(su);
                    v[r * cw + c] = conv(sv);
                    if self.bit_depth > 8 {
                        u16p[r * cw + c] = su;
                        v16p[r * cw + c] = sv;
                    }
                }
            }
            (u, v, u16p, v16p)
        };
        Ok(DecodedYuvFrame {
            width: w,
            height: h,
            bit_depth: self.bit_depth,
            chroma_format,
            y,
            u,
            v,
            y16,
            u16_plane,
            v16_plane,
            field_order: H264FieldOrder::Progressive,
            high_bit_depth: None,
        })
    }
}

// ---------------------------------------------------------------------------
// Tile Decoder (Independent per tile -> Multicore parallel_map)
// ---------------------------------------------------------------------------

struct DecodedTileRect {
    tile_idx: usize,
    mi_c0: usize,
    mi_r0: usize,
    mi_w: usize,
    mi_h: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
    mi_sizes: Vec<u8>,
    skips: Vec<bool>,
    ref_frames_0: Vec<u8>,
    saved_ref_frames: Vec<i8>,
    saved_mvs: Vec<[i32; 2]>,
    y_modes: Vec<u8>,
    segment_ids: Vec<u8>,
    delta_lfs: Vec<[i8; 4]>,
    lf_tx_sizes: [Vec<u8>; 3],
    cdef_idx: Vec<i8>,
    cdef_cols: usize,
    lr_units: Vec<(usize, usize, usize, LrUnitInfo)>,
    end_cdfs: Option<Box<TileCdfs>>,
}

struct TileContext<'a> {
    frame: &'a Av1CodedFrame,
    bit_depth: u8,
    subsampling_x: bool,
    subsampling_y: bool,
    mono_chrome: bool,
    use_128x128: bool,
    enable_cdef: bool,
    enable_filter_intra: bool,
    enable_intra_edge_filter: bool,
    enable_interintra: bool,
    enable_masked_compound: bool,
    enable_dual_filter: bool,
    enable_jnt_comp: bool,
    enable_order_hint: bool,
    order_hint_bits: u8,
    mf_mvs: &'a [[i32; 2]], // [ref(0..8) * h8 * w8 + y8 * w8 + x8]
    mf_w8: usize,
    mf_h8: usize,
    refs: &'a [Option<Arc<InternalAv1Frame>>; STD_VIDEO_AV1_NUM_REF_FRAMES],
    prev_seg_ids: Option<&'a [u8]>,
    frame_mi_cols: usize,
    frame_mi_rows: usize,
    mi_c0: usize,
    mi_r0: usize,
    mi_w: usize,
    mi_h: usize,
    tw: usize, // mi_w * 4
    th: usize, // mi_h * 4
    y_buf: Vec<u16>,
    u_buf: Vec<u16>,
    v_buf: Vec<u16>,
    // Per-MI metadata (mi_h * mi_w)
    mi_sizes: Vec<u8>,
    y_modes: Vec<u8>,
    uv_modes: Vec<u8>,
    skips: Vec<bool>,
    skip_modes: Vec<bool>,
    is_inters: Vec<bool>,
    ref_frames: Vec<[i8; 2]>, // [0]: 0=INTRA, 1..=7=LAST..ALTREF; [1]: -1=NONE, 0=INTRA, 1..=7
    mvs: Vec<[[i32; 2]; 2]>,  // [list][0=row(y), 1=col(x)] in 1/8-pel units
    comp_group_idxs: Vec<u8>,
    compound_idxs: Vec<u8>,
    interp_filters: Vec<[u8; 2]>,
    inter_tx_sizes: Vec<u8>,
    lf_tx_sizes: [Vec<u8>; 3],
    tx_types: Vec<u8>,
    segment_ids: Vec<u8>,
    above_seg_pred: Vec<u8>,
    left_seg_pred: Vec<u8>,
    delta_lfs: Vec<[i8; 4]>,
    // Palette state
    palette_sizes: [Vec<u8>; 2],
    palette_colors: [Vec<[u16; 8]>; 2],
    // Per-plane 4x4 above/left culLevel and DC-sign (`0=zero, 1=neg, 2=pos`) context arrays
    above_level: [Vec<u8>; 3],
    left_level: [Vec<u8>; 3],
    above_dc: [Vec<u8>; 3],
    left_dc: [Vec<u8>; 3],
    // Per-SB BlockDecoded flags (indexed (y+1)*stride_x + (x+1))
    block_decoded: [Vec<bool>; 3],
    sb_stride_y: usize,
    sb_stride_uv_x: usize,
    sb_stride_uv_y: usize,
    // CDEF unit grid (tile-local 64x64 units)
    cdef_idx: Vec<i8>,
    cdef_cols: usize,
    // Current tile running state
    current_q_index: u8,
    current_delta_lf: [i8; 4],
    read_deltas: bool,
    seg_id_pre_skip: bool,
    last_active_seg_id: usize,
    lossless_array: [bool; 8],
    // Loop restoration running refs & decoded units
    ref_lr_wiener: [[[i32; 3]; 2]; 3],
    ref_sgr_xqd: [[i32; 2]; 3],
    lr_units: Vec<(usize, usize, usize, LrUnitInfo)>,
    lr_unit_size: [usize; 3],
    lr_unit_rows: [usize; 3],
    lr_unit_cols: [usize; 3],
}

impl<'a> TileContext<'a> {
    #[inline]
    fn relative_dist(&self, a: u8, b: u8) -> i32 {
        if !self.enable_order_hint || self.order_hint_bits == 0 {
            return 0;
        }
        let mut diff = i32::from(a) - i32::from(b);
        let m = 1i32 << (self.order_hint_bits - 1);
        diff = (diff & (m - 1)) - (diff & m);
        diff
    }

    fn seg_feature_active(&self, seg_id: usize, feature: usize) -> bool {
        self.frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_ENABLED)
            && (self.frame.segmentation.feature_enabled[seg_id] & (1u8 << feature)) != 0
    }

    fn get_qindex(&self, ignore_delta_q: bool, seg_id: usize) -> u8 {
        let base = if !ignore_delta_q
            && self
                .frame
                .flags
                .get(StdVideoDecodeAV1PictureInfoFlags::DELTA_Q_PRESENT)
        {
            i32::from(self.current_q_index)
        } else {
            i32::from(self.frame.quantization.base_q_idx)
        };
        if self.seg_feature_active(seg_id, 0) {
            (base + i32::from(self.frame.segmentation.feature_data[seg_id][0])).clamp(0, 255) as u8
        } else {
            base.clamp(0, 255) as u8
        }
    }

    #[inline]
    fn plane_sub(&self, plane: usize) -> (usize, usize) {
        if plane == 0 {
            (0, 0)
        } else {
            (usize::from(self.subsampling_x), usize::from(self.subsampling_y))
        }
    }

    fn clear_block_decoded_flags(&mut self, sr: usize, sc: usize, sb_mi: usize) {
        let sb_w4_y = self.mi_w.saturating_sub(sc);
        let sb_h4_y = self.mi_h.saturating_sub(sr);
        let num_planes = if self.mono_chrome { 1 } else { 3 };
        for plane in 0..num_planes {
            let (sx, sy) = self.plane_sub(plane);
            let sz_x = sb_mi >> sx;
            let sz_y = sb_mi >> sy;
            let stride_x = sz_x + 2;
            let sb_w4 = sb_w4_y >> sx;
            let sb_h4 = sb_h4_y >> sy;
            let buf = &mut self.block_decoded[plane];
            buf.fill(false);
            for y in 0..=sz_y + 1 {
                let ly = y as isize - 1;
                for x in 0..=sz_x + 1 {
                    let lx = x as isize - 1;
                    let v = if ly < 0 && (lx as usize) < sb_w4 {
                        true
                    } else if lx < 0 && (ly as usize) < sb_h4 {
                        true
                    } else {
                        false
                    };
                    buf[y * stride_x + x] = v;
                }
            }
            buf[(sz_y + 1) * stride_x] = false; // [sz_y][-1] = 0
        }
    }

    #[inline]
    fn get_block_decoded(&self, plane: usize, y: isize, x: isize) -> bool {
        let (stride_x, stride_y) = if plane == 0 {
            (self.sb_stride_y, self.sb_stride_y)
        } else {
            (self.sb_stride_uv_x, self.sb_stride_uv_y)
        };
        let yi = y + 1;
        let xi = x + 1;
        if yi < 0 || xi < 0 || (yi as usize) >= stride_y || (xi as usize) >= stride_x {
            return false;
        }
        self.block_decoded[plane][(yi as usize) * stride_x + (xi as usize)]
    }

    #[inline]
    fn set_block_decoded(&mut self, plane: usize, y: usize, x: usize) {
        let (stride_x, stride_y) = if plane == 0 {
            (self.sb_stride_y, self.sb_stride_y)
        } else {
            (self.sb_stride_uv_x, self.sb_stride_uv_y)
        };
        let yi = y + 1;
        let xi = x + 1;
        if yi < stride_y && xi < stride_x {
            self.block_decoded[plane][yi * stride_x + xi] = true;
        }
    }

    fn read_lr(&mut self, dec: &mut Av1SymbolDecoder<'_>, cdfs: &mut TileCdfs, sr: usize, sc: usize, sb_mi: usize) {
        if self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_INTRABC)
            || !self
                .frame
                .flags
                .get(StdVideoDecodeAV1PictureInfoFlags::USES_LR)
        {
            return;
        }
        let gr = self.mi_r0 + sr;
        let gc = self.mi_c0 + sc;
        let num_planes = if self.mono_chrome { 1 } else { 3 };
        for plane in 0..num_planes {
            let frame_lr_type = self.frame.loop_restoration.frame_restoration_type[plane];
            if frame_lr_type == STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE {
                continue;
            }
            let (sx, sy) = self.plane_sub(plane);
            let unit_size = self.lr_unit_size[plane];
            let unit_rows = self.lr_unit_rows[plane];
            let unit_cols = self.lr_unit_cols[plane];
            let mi_step_y = 4usize >> sy;
            let mi_step_x = 4usize >> sx;
            let ur_start = (gr * mi_step_y + unit_size - 1) / unit_size;
            let ur_end = unit_rows.min(((gr + sb_mi) * mi_step_y + unit_size - 1) / unit_size);
            let uc_start = (gc * mi_step_x + unit_size - 1) / unit_size;
            let uc_end = unit_cols.min(((gc + sb_mi) * mi_step_x + unit_size - 1) / unit_size);
            for ur in ur_start..ur_end {
                for uc in uc_start..uc_end {
                    let rtype = if frame_lr_type == STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER {
                        if dec.read_symbol(&mut cdfs.use_wiener) != 0 {
                            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER
                        } else {
                            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE
                        }
                    } else if frame_lr_type == STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ {
                        if dec.read_symbol(&mut cdfs.use_sgrproj) != 0 {
                            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ
                        } else {
                            STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE
                        }
                    } else {
                        match dec.read_symbol(&mut cdfs.restoration_type) {
                            1 => STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER,
                            2 => STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ,
                            _ => STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_NONE,
                        }
                    };
                    let mut info = LrUnitInfo {
                        rtype,
                        ..LrUnitInfo::default()
                    };
                    if rtype == STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_WIENER {
                        for pass in 0..2 {
                            let first = usize::from(plane > 0);
                            if plane > 0 {
                                info.wiener[pass][0] = 0;
                            }
                            for j in first..3 {
                                let v = dec.read_signed_subexp_with_ref_bool(
                                    WIENER_TAPS_MIN[j],
                                    WIENER_TAPS_MAX[j] + 1,
                                    WIENER_TAPS_K[j],
                                    self.ref_lr_wiener[plane][pass][j],
                                );
                                info.wiener[pass][j] = v;
                                self.ref_lr_wiener[plane][pass][j] = v;
                            }
                        }
                    } else if rtype == STD_VIDEO_AV1_FRAME_RESTORATION_TYPE_SGRPROJ {
                        let set = dec.read_literal(4) as usize;
                        info.sgr_set = set;
                        for i in 0..2 {
                            let radius = SGR_PARAMS[set][i * 2];
                            let v = if radius != 0 {
                                dec.read_signed_subexp_with_ref_bool(
                                    SGRPROJ_XQD_MIN[i],
                                    SGRPROJ_XQD_MAX[i] + 1,
                                    4,
                                    self.ref_sgr_xqd[plane][i],
                                )
                            } else if i == 1 {
                                ((1 << 7) - self.ref_sgr_xqd[plane][0])
                                    .clamp(SGRPROJ_XQD_MIN[1], SGRPROJ_XQD_MAX[1])
                            } else {
                                0
                            };
                            info.sgr_xqd[i] = v;
                            self.ref_sgr_xqd[plane][i] = v;
                        }
                    }
                    self.lr_units.push((plane, ur, uc, info));
                }
            }
        }
    }

    fn read_segment_id(
        &self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        mi_r: usize,
        mi_c: usize,
        skip: bool,
    ) -> usize {
        let avail_u = mi_r > 0;
        let avail_l = mi_c > 0;
        let prev_ul: i32 = if avail_u && avail_l {
            i32::from(self.segment_ids[(mi_r - 1) * self.mi_w + (mi_c - 1)])
        } else {
            -1
        };
        let prev_u: i32 = if avail_u {
            i32::from(self.segment_ids[(mi_r - 1) * self.mi_w + mi_c])
        } else {
            -1
        };
        let prev_l: i32 = if avail_l {
            i32::from(self.segment_ids[mi_r * self.mi_w + (mi_c - 1)])
        } else {
            -1
        };
        let pred = if prev_u == -1 {
            if prev_l == -1 { 0 } else { prev_l as usize }
        } else if prev_l == -1 {
            prev_u as usize
        } else if prev_ul == prev_u {
            prev_u as usize
        } else {
            prev_l as usize
        };
        if skip {
            return pred;
        }
        let ctx = if prev_ul < 0 {
            0
        } else if prev_ul == prev_u && prev_ul == prev_l {
            2
        } else if prev_ul == prev_u || prev_ul == prev_l || prev_u == prev_l {
            1
        } else {
            0
        };
        let sym = dec.read_symbol(&mut cdfs.segment_id[ctx]);
        neg_deinterleave(sym, pred, self.last_active_seg_id + 1)
    }

    fn get_temporal_segment_id(&self, mi_r: usize, mi_c: usize, bw4: usize, bh4: usize) -> usize {
        let Some(prev) = self.prev_seg_ids else {
            return 0;
        };
        let gr = self.mi_r0 + mi_r;
        let gc = self.mi_c0 + mi_c;
        let x_mis = bw4.min(self.frame_mi_cols.saturating_sub(gc));
        let y_mis = bh4.min(self.frame_mi_rows.saturating_sub(gr));
        let mut seg = 7usize;
        for y in 0..y_mis {
            for x in 0..x_mis {
                seg = seg.min(usize::from(prev[(gr + y) * self.frame_mi_cols + (gc + x)]));
            }
        }
        seg
    }

    fn read_delta_q_and_lf(
        &mut self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        bsize: usize,
        skip: bool,
    ) {
        let sb_bsize = if self.use_128x128 {
            BLOCK_128X128
        } else {
            BLOCK_64X64
        };
        if bsize == sb_bsize && skip {
            return;
        }
        if !self.read_deltas {
            return;
        }
        // read_delta_qindex (§5.11.17)
        let mut dq_abs = dec.read_symbol(&mut cdfs.delta_q) as i32;
        if dq_abs == 3 {
            let rem_bits = dec.read_literal(3) as usize + 1;
            let abs_bits = dec.read_literal(rem_bits) as i32;
            dq_abs = abs_bits + (1 << rem_bits) + 1;
        }
        if dq_abs != 0 {
            let sign = dec.read_bool();
            let reduced = if sign { -dq_abs } else { dq_abs };
            self.current_q_index = (i32::from(self.current_q_index)
                + (reduced << self.frame.delta_q_res))
                .clamp(1, 255) as u8;
        }
        // read_delta_lf (§5.11.18)
        if self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::DELTA_LF_PRESENT)
        {
            let multi = self
                .frame
                .flags
                .get(StdVideoDecodeAV1PictureInfoFlags::DELTA_LF_MULTI);
            let count = if multi {
                if self.mono_chrome { 2usize } else { 4usize }
            } else {
                1usize
            };
            for i in 0..count {
                let cdf = if multi {
                    &mut cdfs.delta_lf_multi[i]
                } else {
                    &mut cdfs.delta_lf
                };
                let mut dlf_abs = dec.read_symbol(cdf) as i32;
                if dlf_abs == 3 {
                    let rem_bits = dec.read_literal(3) as usize + 1;
                    let abs_bits = dec.read_literal(rem_bits) as i32;
                    dlf_abs = abs_bits + (1 << rem_bits) + 1;
                }
                if dlf_abs != 0 {
                    let sign = dec.read_bool();
                    let reduced = if sign { -dlf_abs } else { dlf_abs };
                    self.current_delta_lf[i] = (i32::from(self.current_delta_lf[i])
                        + (reduced << self.frame.delta_lf_res))
                        .clamp(-63, 63) as i8;
                }
            }
        }
    }

    fn get_above_tx_width(&self, mi_r: usize, row: usize, col: usize) -> usize {
        if row == mi_r {
            if mi_r == 0 {
                return 64;
            }
            let idx = (row - 1) * self.mi_w + col;
            if self.skips[idx] && self.is_inters[idx] {
                return BLOCK_WIDTH[usize::from(self.mi_sizes[idx])];
            }
        }
        TX_WIDTH[usize::from(self.inter_tx_sizes[(row - 1) * self.mi_w + col])]
    }

    fn get_left_tx_height(&self, mi_c: usize, row: usize, col: usize) -> usize {
        if col == mi_c {
            if mi_c == 0 {
                return 64;
            }
            let idx = row * self.mi_w + (col - 1);
            if self.skips[idx] && self.is_inters[idx] {
                return BLOCK_HEIGHT[usize::from(self.mi_sizes[idx])];
            }
        }
        TX_HEIGHT[usize::from(self.inter_tx_sizes[row * self.mi_w + (col - 1)])]
    }

    fn read_var_tx_size(
        &mut self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        mi_r: usize,
        mi_c: usize,
        bsize: usize,
        row: usize,
        col: usize,
        tx_sz: usize,
        depth: usize,
    ) -> usize {
        if row >= self.mi_h || col >= self.mi_w {
            return tx_sz;
        }
        let txfm_split = if tx_sz == TX_4X4 || depth == 2 {
            0
        } else {
            let above = usize::from(self.get_above_tx_width(mi_r, row, col) < TX_WIDTH[tx_sz]);
            let left = usize::from(self.get_left_tx_height(mi_c, row, col) < TX_HEIGHT[tx_sz]);
            let size = BLOCK_WIDTH[bsize].max(BLOCK_HEIGHT[bsize]).min(64);
            let max_tx_sz = find_tx_size(size, size);
            let sqr_up = TX_SIZE_SQR_UP[tx_sz];
            let ctx = (usize::from(sqr_up != max_tx_sz) * 3
                + (5 - 1 - max_tx_sz) * 6
                + above
                + left)
                .min(20);
            dec.read_symbol(&mut cdfs.txfm_split[ctx])
        };
        let w4 = TX_WIDTH[tx_sz] >> 2;
        let h4 = TX_HEIGHT[tx_sz] >> 2;
        if txfm_split != 0 {
            let sub_tx = SPLIT_TX_SIZE[tx_sz];
            let step_w = TX_WIDTH[sub_tx] >> 2;
            let step_h = TX_HEIGHT[sub_tx] >> 2;
            let mut last = sub_tx;
            for i in (0..h4).step_by(step_h) {
                for j in (0..w4).step_by(step_w) {
                    last = self.read_var_tx_size(
                        dec,
                        cdfs,
                        mi_r,
                        mi_c,
                        bsize,
                        row + i,
                        col + j,
                        sub_tx,
                        depth + 1,
                    );
                }
            }
            last
        } else {
            for i in 0..h4 {
                if row + i >= self.mi_h {
                    break;
                }
                for j in 0..w4 {
                    if col + j >= self.mi_w {
                        break;
                    }
                    self.inter_tx_sizes[(row + i) * self.mi_w + (col + j)] = tx_sz as u8;
                }
            }
            tx_sz
        }
    }

    fn dc_sign_ctx(&self, plane: usize, x4: usize, y4: usize, w4: usize, h4: usize) -> usize {
        let mut s = 0i32;
        let max_x4 = self.above_dc[plane].len();
        let max_y4 = self.left_dc[plane].len();
        for k in 0..w4 {
            if x4 + k < max_x4 {
                match self.above_dc[plane][x4 + k] {
                    1 => s -= 1,
                    2 => s += 1,
                    _ => {}
                }
            }
        }
        for k in 0..h4 {
            if y4 + k < max_y4 {
                match self.left_dc[plane][y4 + k] {
                    1 => s -= 1,
                    2 => s += 1,
                    _ => {}
                }
            }
        }
        if s < 0 { 1 } else if s > 0 { 2 } else { 0 }
    }

    fn txb_skip_ctx(
        &self,
        plane: usize,
        bsize: usize,
        tx_sz: usize,
        x4: usize,
        y4: usize,
    ) -> usize {
        let w = TX_WIDTH[tx_sz];
        let h = TX_HEIGHT[tx_sz];
        let w4 = w >> 2;
        let h4 = h >> 2;
        let (sx, sy) = self.plane_sub(plane);
        let plane_bsize = if plane == 0 {
            bsize
        } else {
            subsampled_size(bsize, sx, sy)
        };
        let bw = BLOCK_WIDTH[plane_bsize];
        let bh = BLOCK_HEIGHT[plane_bsize];
        let max_x4 = self.above_level[plane].len();
        let max_y4 = self.left_level[plane].len();

        if plane == 0 {
            if bw == w && bh == h {
                return 0;
            }
            let mut top = 0u8;
            for k in 0..w4 {
                if x4 + k < max_x4 {
                    top = top.max(self.above_level[0][x4 + k]);
                }
            }
            let mut left = 0u8;
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    left = left.max(self.left_level[0][y4 + k]);
                }
            }
            if top == 0 && left == 0 {
                1
            } else if top == 0 || left == 0 {
                2 + usize::from(top.max(left) > 3)
            } else if top.max(left) <= 3 {
                4
            } else if top.min(left) <= 3 {
                5
            } else {
                6
            }
        } else {
            let mut above = 0u8;
            for k in 0..w4 {
                if x4 + k < max_x4 {
                    above |= self.above_level[plane][x4 + k] | self.above_dc[plane][x4 + k];
                }
            }
            let mut left = 0u8;
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    left |= self.left_level[plane][y4 + k] | self.left_dc[plane][y4 + k];
                }
            }
            let mut ctx = usize::from(above != 0) + usize::from(left != 0) + 7;
            if bw * bh > w * h {
                ctx += 3;
            }
            ctx
        }
    }

    fn reset_block_context(&mut self, mi_r: usize, mi_c: usize, bw4: usize, bh4: usize, has_chroma: bool) {
        let num_planes = if has_chroma { 3 } else { 1 };
        for plane in 0..num_planes {
            let (sx, sy) = self.plane_sub(plane);
            let x_start = mi_c >> sx;
            let x_end = ((mi_c + bw4) >> sx).min(self.above_level[plane].len());
            for i in x_start..x_end {
                self.above_level[plane][i] = 0;
                self.above_dc[plane][i] = 0;
            }
            let y_start = mi_r >> sy;
            let y_end = ((mi_r + bh4) >> sy).min(self.left_level[plane].len());
            for i in y_start..y_end {
                self.left_level[plane][i] = 0;
                self.left_dc[plane][i] = 0;
            }
        }
    }

    fn intra_filter_type(&self, mi_r: usize, mi_c: usize, plane: usize, avail_u: bool, avail_l: bool) -> bool {
        let is_smooth_at = |r: usize, c: usize| -> bool {
            let idx = r * self.mi_w + c;
            if plane == 0 {
                is_smooth_mode(self.y_modes[idx])
            } else {
                if self.ref_frames[idx][0] > INTRA_FRAME {
                    return false;
                }
                is_smooth_mode(self.uv_modes[idx])
            }
        };
        let above_smooth = if avail_u {
            let mut r = mi_r.saturating_sub(1);
            let mut c = mi_c;
            if plane > 0 {
                if self.subsampling_x && (mi_c & 1) == 0 && c + 1 < self.mi_w {
                    c += 1;
                }
                if self.subsampling_y && (mi_r & 1) != 0 && r > 0 {
                    r -= 1;
                }
            }
            is_smooth_at(r, c)
        } else {
            false
        };
        let left_smooth = if avail_l {
            let mut r = mi_r;
            let mut c = mi_c.saturating_sub(1);
            if plane > 0 {
                if self.subsampling_x && (mi_c & 1) != 0 && c > 0 {
                    c -= 1;
                }
                if self.subsampling_y && (mi_r & 1) == 0 && r + 1 < self.mi_h {
                    r += 1;
                }
            }
            is_smooth_at(r, c)
        } else {
            false
        };
        above_smooth || left_smooth
    }

    fn get_palette_cache(&self, mi_r: usize, mi_c: usize, plane: usize) -> Vec<u16> {
        let above_n = if ((self.mi_r0 + mi_r) * 4) % 64 != 0 && mi_r > 0 {
            usize::from(self.palette_sizes[plane][(mi_r - 1) * self.mi_w + mi_c])
        } else {
            0
        };
        let left_n = if mi_c > 0 {
            usize::from(self.palette_sizes[plane][mi_r * self.mi_w + (mi_c - 1)])
        } else {
            0
        };
        let mut cache = Vec::with_capacity(above_n + left_n);
        let mut ai = 0usize;
        let mut li = 0usize;
        while ai < above_n && li < left_n {
            let ac = self.palette_colors[plane][(mi_r - 1) * self.mi_w + mi_c][ai];
            let lc = self.palette_colors[plane][mi_r * self.mi_w + (mi_c - 1)][li];
            let v = if lc < ac {
                li += 1;
                lc
            } else {
                ai += 1;
                ac
            };
            if cache.last().copied() != Some(v) {
                cache.push(v);
            }
        }
        while ai < above_n {
            let ac = self.palette_colors[plane][(mi_r - 1) * self.mi_w + mi_c][ai];
            ai += 1;
            if cache.last().copied() != Some(ac) {
                cache.push(ac);
            }
        }
        while li < left_n {
            let lc = self.palette_colors[plane][mi_r * self.mi_w + (mi_c - 1)][li];
            li += 1;
            if cache.last().copied() != Some(lc) {
                cache.push(lc);
            }
        }
        cache
    }

    fn read_palette_info(
        &self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        mi_r: usize,
        mi_c: usize,
        bsize: usize,
        y_mode: u8,
        uv_mode: u8,
        has_chroma: bool,
    ) -> (usize, [u16; 8], usize, [u16; 8], [u16; 8]) {
        let bsize_ctx = (MI_WIDTH_LOG2[bsize] + MI_HEIGHT_LOG2[bsize]).saturating_sub(2).min(6);
        let bd = usize::from(self.bit_depth);
        let max_val = 1i32 << bd;
        let ceil_log2 = |x: i32| -> usize {
            if x <= 1 {
                0
            } else {
                (32 - ((x - 1) as u32).leading_zeros()) as usize
            }
        };

        let mut pal_size_y = 0usize;
        let mut pal_y = [0u16; 8];
        if y_mode == DC_PRED {
            let mut ctx = 0usize;
            if mi_r > 0 && self.palette_sizes[0][(mi_r - 1) * self.mi_w + mi_c] > 0 {
                ctx += 1;
            }
            if mi_c > 0 && self.palette_sizes[0][mi_r * self.mi_w + (mi_c - 1)] > 0 {
                ctx += 1;
            }
            if dec.read_symbol(&mut cdfs.palette_y_mode[bsize_ctx][ctx]) != 0 {
                pal_size_y = dec.read_symbol(&mut cdfs.palette_y_size[bsize_ctx]) + 2;
                let cache = self.get_palette_cache(mi_r, mi_c, 0);
                let mut idx = 0usize;
                for &c in &cache {
                    if idx >= pal_size_y {
                        break;
                    }
                    if dec.read_bool() {
                        pal_y[idx] = c;
                        idx += 1;
                    }
                }
                if idx < pal_size_y {
                    pal_y[idx] = dec.read_literal(bd) as u16;
                    idx += 1;
                }
                if idx < pal_size_y {
                    let mut pbits = (bd - 3) + dec.read_literal(2) as usize;
                    while idx < pal_size_y {
                        let delta = dec.read_literal(pbits) as i32 + 1;
                        pal_y[idx] = clip1(i32::from(pal_y[idx - 1]) + delta, self.bit_depth);
                        let range = max_val - i32::from(pal_y[idx]) - 1;
                        pbits = pbits.min(ceil_log2(range));
                        idx += 1;
                    }
                }
                pal_y[..pal_size_y].sort_unstable();
            }
        }

        let mut pal_size_uv = 0usize;
        let mut pal_u = [0u16; 8];
        let mut pal_v = [0u16; 8];
        if has_chroma && uv_mode == DC_PRED {
            let ctx = usize::from(pal_size_y > 0);
            if dec.read_symbol(&mut cdfs.palette_uv_mode[ctx]) != 0 {
                pal_size_uv = dec.read_symbol(&mut cdfs.palette_uv_size[bsize_ctx]) + 2;
                let cache = self.get_palette_cache(mi_r, mi_c, 1);
                let mut idx = 0usize;
                for &c in &cache {
                    if idx >= pal_size_uv {
                        break;
                    }
                    if dec.read_bool() {
                        pal_u[idx] = c;
                        idx += 1;
                    }
                }
                if idx < pal_size_uv {
                    pal_u[idx] = dec.read_literal(bd) as u16;
                    idx += 1;
                }
                if idx < pal_size_uv {
                    let mut pbits = (bd - 3) + dec.read_literal(2) as usize;
                    while idx < pal_size_uv {
                        let delta = dec.read_literal(pbits) as i32;
                        pal_u[idx] = clip1(i32::from(pal_u[idx - 1]) + delta, self.bit_depth);
                        let range = max_val - i32::from(pal_u[idx]);
                        pbits = pbits.min(ceil_log2(range));
                        idx += 1;
                    }
                }
                pal_u[..pal_size_uv].sort_unstable();
                if dec.read_bool() {
                    let pbits = (bd - 4) + dec.read_literal(2) as usize;
                    pal_v[0] = dec.read_literal(bd) as u16;
                    for idx in 1..pal_size_uv {
                        let mut delta = dec.read_literal(pbits) as i32;
                        if delta != 0 && dec.read_bool() {
                            delta = -delta;
                        }
                        let mut val = i32::from(pal_v[idx - 1]) + delta;
                        if val < 0 {
                            val += max_val;
                        }
                        if val >= max_val {
                            val -= max_val;
                        }
                        pal_v[idx] = clip1(val, self.bit_depth);
                    }
                } else {
                    for idx in 0..pal_size_uv {
                        pal_v[idx] = dec.read_literal(bd) as u16;
                    }
                }
            }
        }
        (pal_size_y, pal_y, pal_size_uv, pal_u, pal_v)
    }

    fn read_palette_map(
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        is_uv: bool,
        pal_size: usize,
        bw: usize,
        bh: usize,
        on_w: usize,
        on_h: usize,
    ) -> Vec<u8> {
        let mut map = vec![0u8; bw * bh];
        map[0] = dec.read_ns(pal_size as u32) as u8;
        for i in 1..(on_h + on_w - 1) {
            let j_hi = i.min(on_w - 1);
            let j_lo = i.saturating_sub(on_h - 1);
            for j in (j_lo..=j_hi).rev() {
                let r = i - j;
                let c = j;
                let mut scores = [0usize; 8];
                let mut order = [0usize, 1, 2, 3, 4, 5, 6, 7];
                if c > 0 {
                    scores[usize::from(map[r * bw + (c - 1)])] += 2;
                }
                if r > 0 && c > 0 {
                    scores[usize::from(map[(r - 1) * bw + (c - 1)])] += 1;
                }
                if r > 0 {
                    scores[usize::from(map[(r - 1) * bw + c])] += 2;
                }
                for a in 0..3 {
                    let mut max_s = scores[a];
                    let mut max_i = a;
                    for b in (a + 1)..pal_size {
                        if scores[b] > max_s {
                            max_s = scores[b];
                            max_i = b;
                        }
                    }
                    if max_i != a {
                        let ms = scores[max_i];
                        let mo = order[max_i];
                        for k in (a + 1..=max_i).rev() {
                            scores[k] = scores[k - 1];
                            order[k] = order[k - 1];
                        }
                        scores[a] = ms;
                        order[a] = mo;
                    }
                }
                let hash = (scores[0] * PALETTE_COLOR_HASH_MULT[0]
                    + scores[1] * PALETTE_COLOR_HASH_MULT[1]
                    + scores[2] * PALETTE_COLOR_HASH_MULT[2])
                    .min(8);
                let ctx = PALETTE_COLOR_CONTEXT[hash];
                let sym = if !is_uv {
                    match pal_size {
                        2 => dec.read_symbol(&mut cdfs.palette_y_color_2[ctx]),
                        3 => dec.read_symbol(&mut cdfs.palette_y_color_3[ctx]),
                        4 => dec.read_symbol(&mut cdfs.palette_y_color_4[ctx]),
                        5 => dec.read_symbol(&mut cdfs.palette_y_color_5[ctx]),
                        6 => dec.read_symbol(&mut cdfs.palette_y_color_6[ctx]),
                        7 => dec.read_symbol(&mut cdfs.palette_y_color_7[ctx]),
                        _ => dec.read_symbol(&mut cdfs.palette_y_color_8[ctx]),
                    }
                } else {
                    match pal_size {
                        2 => dec.read_symbol(&mut cdfs.palette_uv_color_2[ctx]),
                        3 => dec.read_symbol(&mut cdfs.palette_uv_color_3[ctx]),
                        4 => dec.read_symbol(&mut cdfs.palette_uv_color_4[ctx]),
                        5 => dec.read_symbol(&mut cdfs.palette_uv_color_5[ctx]),
                        6 => dec.read_symbol(&mut cdfs.palette_uv_color_6[ctx]),
                        7 => dec.read_symbol(&mut cdfs.palette_uv_color_7[ctx]),
                        _ => dec.read_symbol(&mut cdfs.palette_uv_color_8[ctx]),
                    }
                };
                map[r * bw + c] = order[sym] as u8;
            }
        }
        for r in 0..on_h {
            let last = map[r * bw + on_w - 1];
            for c in on_w..bw {
                map[r * bw + c] = last;
            }
        }
        for r in on_h..bh {
            for c in 0..bw {
                map[r * bw + c] = map[(on_h - 1) * bw + c];
            }
        }
        map
    }

    fn clamp_mv_row(&self, mv_r: i32, mi_r: usize, bh4: usize, border: i32) -> i32 {
        let gr = (self.mi_r0 + mi_r) as i32;
        let mb_top = -(gr * 32);
        let mb_bot = (self.frame_mi_rows as i32 - bh4 as i32 - gr) * 32;
        mv_r.clamp(mb_top - border, mb_bot + border)
    }

    fn clamp_mv_col(&self, mv_c: i32, mi_c: usize, bw4: usize, border: i32) -> i32 {
        let gc = (self.mi_c0 + mi_c) as i32;
        let mb_left = -(gc * 32);
        let mb_right = (self.frame_mi_cols as i32 - bw4 as i32 - gc) * 32;
        mv_c.clamp(mb_left - border, mb_right + border)
    }

    fn lower_mv_precision(&self, mv: &mut [i32; 2]) {
        if self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_HIGH_PRECISION_MV)
        {
            return;
        }
        let force_int = self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::FORCE_INTEGER_MV);
        for c in mv.iter_mut() {
            if force_int {
                let a = c.abs();
                let a_int = (a + 3) >> 3;
                *c = if *c > 0 { a_int << 3 } else { -(a_int << 3) };
            } else if (*c & 1) != 0 {
                if *c > 0 {
                    *c -= 1;
                } else {
                    *c += 1;
                }
            }
        }
    }

    fn setup_global_mv(&self, ref_frame: i8, mi_r: usize, mi_c: usize, bsize: usize) -> [i32; 2] {
        let mut mv = [0i32; 2];
        if ref_frame <= INTRA_FRAME {
            return mv;
        }
        let ri = ref_frame as usize;
        let typ = self.frame.global_motion.gm_type[ri];
        let params = &self.frame.global_motion.gm_params[ri];
        if typ == 0 {
            return mv;
        } else if typ == 1 {
            mv[0] = params[0] >> 13;
            mv[1] = params[1] >> 13;
        } else {
            let x = ((self.mi_c0 + mi_c) * 4 + BLOCK_WIDTH[bsize] / 2 - 1) as i64;
            let y = ((self.mi_r0 + mi_r) * 4 + BLOCK_HEIGHT[bsize] / 2 - 1) as i64;
            let xc = (i64::from(params[2]) - (1 << 16)) * x
                + i64::from(params[3]) * y
                + i64::from(params[0]);
            let yc = i64::from(params[4]) * x
                + (i64::from(params[5]) - (1 << 16)) * y
                + i64::from(params[1]);
            if self
                .frame
                .flags
                .get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_HIGH_PRECISION_MV)
            {
                mv[0] = round2_signed(yc as i32, 13);
                mv[1] = round2_signed(xc as i32, 13);
            } else {
                mv[0] = round2_signed(yc as i32, 14) * 2;
                mv[1] = round2_signed(xc as i32, 14) * 2;
            }
        }
        self.lower_mv_precision(&mut mv);
        mv
    }

    /// AV1 §7.10.2 spatial MV stack derivation (supports single, compound, and IntraBC).
    fn find_mv_stack(
        &self,
        mi_r: usize,
        mi_c: usize,
        bsize: usize,
        ref_frame: [i8; 2],
        is_compound: bool,
    ) -> ([[[i32; 2]; 2]; 8], [usize; 8], usize, usize, usize, usize, [[i32; 2]; 2]) {
        let bw4 = NUM_4X4_WIDE[bsize];
        let bh4 = NUM_4X4_HIGH[bsize];
        let mut stack = [[[0i32; 2]; 2]; 8];
        let mut weights = [0usize; 8];
        let mut num_found = 0usize;
        let mut new_mv_cnt = 0usize;
        let mut global_mvs = [[0i32; 2]; 2];
        global_mvs[0] = self.setup_global_mv(ref_frame[0], mi_r, mi_c, bsize);
        if is_compound {
            global_mvs[1] = self.setup_global_mv(ref_frame[1], mi_r, mi_c, bsize);
        }

        let has_newmv = |m: u8| {
            matches!(
                m,
                NEWMV | NEW_NEWMV | NEAR_NEWMV | NEW_NEARMV | NEAREST_NEWMV | NEW_NEARESTMV
            )
        };

        let add_cand = |r: usize,
                        c: usize,
                        weight: usize,
                        stack: &mut [[[i32; 2]; 2]; 8],
                        weights: &mut [usize; 8],
                        num_found: &mut usize,
                        new_mv_cnt: &mut usize,
                        found_match: &mut bool| {
            let idx = r * self.mi_w + c;
            if !self.is_inters[idx] {
                return;
            }
            let cand_refs = self.ref_frames[idx];
            if !is_compound {
                for cl in 0..2 {
                    if cand_refs[cl] == ref_frame[0] {
                        let mut mv = self.mvs[idx][cl];
                        let cmode = self.y_modes[idx];
                        if (cmode == GLOBALMV || cmode == GLOBAL_GLOBALMV)
                            && ref_frame[0] > INTRA_FRAME
                            && self.frame.global_motion.gm_type[ref_frame[0] as usize] > 1
                        {
                            mv = global_mvs[0];
                        }
                        self.lower_mv_precision(&mut mv);
                        if has_newmv(cmode) {
                            *new_mv_cnt += 1;
                        }
                        *found_match = true;
                        let mut hit = false;
                        for i in 0..*num_found {
                            if stack[i][0] == mv {
                                weights[i] += weight;
                                hit = true;
                                break;
                            }
                        }
                        if !hit && *num_found < 8 {
                            stack[*num_found][0] = mv;
                            weights[*num_found] = weight;
                            *num_found += 1;
                        }
                    }
                }
            } else if cand_refs[0] == ref_frame[0] && cand_refs[1] == ref_frame[1] {
                let mut mvs = self.mvs[idx];
                let cmode = self.y_modes[idx];
                if cmode == GLOBAL_GLOBALMV {
                    for rl in 0..2 {
                        if ref_frame[rl] > INTRA_FRAME
                            && self.frame.global_motion.gm_type[ref_frame[rl] as usize] > 1
                        {
                            mvs[rl] = global_mvs[rl];
                        }
                    }
                }
                self.lower_mv_precision(&mut mvs[0]);
                self.lower_mv_precision(&mut mvs[1]);
                *found_match = true;
                let mut hit = false;
                for i in 0..*num_found {
                    if stack[i][0] == mvs[0] && stack[i][1] == mvs[1] {
                        weights[i] += weight;
                        hit = true;
                        break;
                    }
                }
                if !hit && *num_found < 8 {
                    stack[*num_found] = mvs;
                    weights[*num_found] = weight;
                    *num_found += 1;
                }
                if has_newmv(cmode) {
                    *new_mv_cnt += 1;
                }
            }
        };

        let scan_row = |delta_row: isize,
                        stack: &mut [[[i32; 2]; 2]; 8],
                        weights: &mut [usize; 8],
                        num_found: &mut usize,
                        new_mv_cnt: &mut usize|
         -> bool {
            let mut found = false;
            let end4 = bw4.min(self.mi_w - mi_c).min(16);
            let mut dr = delta_row;
            let mut dc = 0isize;
            if dr.abs() > 1 {
                dr += (mi_r & 1) as isize;
                dc = 1 - (mi_c & 1) as isize;
            }
            let rr = mi_r as isize + dr;
            if rr < 0 || (rr as usize) >= self.mi_h {
                return false;
            }
            let use_step16 = bw4 >= 16;
            let mut i = 0usize;
            while i < end4 {
                let cc = mi_c as isize + dc + i as isize;
                if cc < 0 || (cc as usize) >= self.mi_w {
                    break;
                }
                let r = rr as usize;
                let c = cc as usize;
                let mut len = bw4.min(NUM_4X4_WIDE[usize::from(self.mi_sizes[r * self.mi_w + c])]);
                if delta_row.abs() > 1 {
                    len = len.max(2);
                }
                if use_step16 {
                    len = len.max(4);
                }
                add_cand(r, c, len * 2, stack, weights, num_found, new_mv_cnt, &mut found);
                i += len;
            }
            found
        };

        let scan_col = |delta_col: isize,
                        stack: &mut [[[i32; 2]; 2]; 8],
                        weights: &mut [usize; 8],
                        num_found: &mut usize,
                        new_mv_cnt: &mut usize|
         -> bool {
            let mut found = false;
            let end4 = bh4.min(self.mi_h - mi_r).min(16);
            let mut dr = 0isize;
            let mut dc = delta_col;
            if dc.abs() > 1 {
                dc += (mi_c & 1) as isize;
                dr = 1 - (mi_r & 1) as isize;
            }
            let cc = mi_c as isize + dc;
            if cc < 0 || (cc as usize) >= self.mi_w {
                return false;
            }
            let use_step16 = bh4 >= 16;
            let mut i = 0usize;
            while i < end4 {
                let rr = mi_r as isize + dr + i as isize;
                if rr < 0 || (rr as usize) >= self.mi_h {
                    break;
                }
                let r = rr as usize;
                let c = cc as usize;
                let mut len = bh4.min(NUM_4X4_HIGH[usize::from(self.mi_sizes[r * self.mi_w + c])]);
                if delta_col.abs() > 1 {
                    len = len.max(2);
                }
                if use_step16 {
                    len = len.max(4);
                }
                add_cand(r, c, len * 2, stack, weights, num_found, new_mv_cnt, &mut found);
                i += len;
            }
            found
        };

        let scan_point = |dr: isize,
                          dc: isize,
                          stack: &mut [[[i32; 2]; 2]; 8],
                          weights: &mut [usize; 8],
                          num_found: &mut usize,
                          new_mv_cnt: &mut usize|
         -> bool {
            let rr = mi_r as isize + dr;
            let cc = mi_c as isize + dc;
            if rr < 0 || cc < 0 || (rr as usize) >= self.mi_h || (cc as usize) >= self.mi_w {
                return false;
            }
            let mut found = false;
            add_cand(
                rr as usize,
                cc as usize,
                4,
                stack,
                weights,
                num_found,
                new_mv_cnt,
                &mut found,
            );
            found
        };

        let mut found_above = scan_row(-1, &mut stack, &mut weights, &mut num_found, &mut new_mv_cnt);
        let mut found_left = scan_col(-1, &mut stack, &mut weights, &mut num_found, &mut new_mv_cnt);
        if bw4.max(bh4) <= 16
            && scan_point(-1, bw4 as isize, &mut stack, &mut weights, &mut num_found, &mut new_mv_cnt)
        {
            found_above = true;
        }
        let close_matches = usize::from(found_above) + usize::from(found_left);
        let num_nearest = num_found;
        let num_new = new_mv_cnt;
        for w in weights.iter_mut().take(num_nearest) {
            *w += 640;
        }
        let mut zero_mv_ctx = 0usize;
        if self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::USE_REF_FRAME_MVS)
            && !self.mf_mvs.is_empty()
        {
            let step_w4 = if bw4 >= 16 { 4usize } else { 2usize };
            let step_h4 = if bh4 >= 16 { 4usize } else { 2usize };
            let mut add_tpl = |dr: isize, dc: isize, stack: &mut [[[i32; 2]; 2]; 8], weights: &mut [usize; 8], num_found: &mut usize| {
                let g_r = (self.mi_r0 + mi_r) as isize + dr;
                let g_c = (self.mi_c0 + mi_c) as isize + dc;
                if g_r < 0 || g_c < 0 {
                    return;
                }
                let mv_r = (g_r as usize) | 1;
                let mv_c = (g_c as usize) | 1;
                if mv_r < self.mi_r0
                    || mv_r >= self.mi_r0 + self.mi_h
                    || mv_c < self.mi_c0
                    || mv_c >= self.mi_c0 + self.mi_w
                {
                    return;
                }
                let x8 = mv_c >> 1;
                let y8 = mv_r >> 1;
                if x8 >= self.mf_w8 || y8 >= self.mf_h8 {
                    return;
                }
                if dr == 0 && dc == 0 {
                    zero_mv_ctx = 1;
                }
                let stride_ref = self.mf_w8 * self.mf_h8;
                if !is_compound {
                    let r0 = ref_frame[0] as usize;
                    if r0 >= 8 {
                        return;
                    }
                    let mut cand = self.mf_mvs[r0 * stride_ref + y8 * self.mf_w8 + x8];
                    if cand[0] == -32768 {
                        return;
                    }
                    self.lower_mv_precision(&mut cand);
                    if dr == 0 && dc == 0 {
                        zero_mv_ctx = usize::from(
                            (cand[0] - global_mvs[0][0]).abs() >= 16
                                || (cand[1] - global_mvs[0][1]).abs() >= 16,
                        );
                    }
                    if let Some(pos) = (0..*num_found).find(|&i| stack[i][0] == cand) {
                        weights[pos] += 2;
                    } else if *num_found < 8 {
                        stack[*num_found][0] = cand;
                        weights[*num_found] = 2;
                        *num_found += 1;
                    }
                } else {
                    let r0 = ref_frame[0] as usize;
                    let r1 = ref_frame[1] as usize;
                    if r0 >= 8 || r1 >= 8 {
                        return;
                    }
                    let mut c0 = self.mf_mvs[r0 * stride_ref + y8 * self.mf_w8 + x8];
                    if c0[0] == -32768 {
                        return;
                    }
                    let mut c1 = self.mf_mvs[r1 * stride_ref + y8 * self.mf_w8 + x8];
                    if c1[0] == -32768 {
                        return;
                    }
                    self.lower_mv_precision(&mut c0);
                    self.lower_mv_precision(&mut c1);
                    if dr == 0 && dc == 0 {
                        zero_mv_ctx = usize::from(
                            (c0[0] - global_mvs[0][0]).abs() >= 16
                                || (c0[1] - global_mvs[0][1]).abs() >= 16
                                || (c1[0] - global_mvs[1][0]).abs() >= 16
                                || (c1[1] - global_mvs[1][1]).abs() >= 16,
                        );
                    }
                    if let Some(pos) = (0..*num_found).find(|&i| stack[i][0] == c0 && stack[i][1] == c1) {
                        weights[pos] += 2;
                    } else if *num_found < 8 {
                        stack[*num_found][0] = c0;
                        stack[*num_found][1] = c1;
                        weights[*num_found] = 2;
                        *num_found += 1;
                    }
                }
            };
            for dr in (0..bh4.min(16)).step_by(step_h4) {
                for dc in (0..bw4.min(16)).step_by(step_w4) {
                    add_tpl(dr as isize, dc as isize, &mut stack, &mut weights, &mut num_found);
                }
            }
            if (2..16).contains(&bh4) && (2..16).contains(&bw4) {
                let tpl_pos = [
                    (bh4 as isize, -2isize),
                    (bh4 as isize, bw4 as isize),
                    (bh4 as isize - 2, bw4 as isize),
                ];
                let gr_sb = ((self.mi_r0 + mi_r) & 15) as isize;
                let gc_sb = ((self.mi_c0 + mi_c) & 15) as isize;
                for (dr, dc) in tpl_pos {
                    let r_sb = gr_sb + dr;
                    let c_sb = gc_sb + dc;
                    if (0..16).contains(&r_sb) && (0..16).contains(&c_sb) {
                        add_tpl(dr, dc, &mut stack, &mut weights, &mut num_found);
                    }
                }
            }
        }
        if scan_point(-1, -1, &mut stack, &mut weights, &mut num_found, &mut new_mv_cnt) {
            found_above = true;
        }
        if scan_row(-3, &mut stack, &mut weights, &mut num_found, &mut new_mv_cnt) {
            found_above = true;
        }
        if scan_col(-3, &mut stack, &mut weights, &mut num_found, &mut new_mv_cnt) {
            found_left = true;
        }
        if bh4 > 1 && scan_row(-5, &mut stack, &mut weights, &mut num_found, &mut new_mv_cnt) {
            found_above = true;
        }
        if bw4 > 1 && scan_col(-5, &mut stack, &mut weights, &mut num_found, &mut new_mv_cnt) {
            found_left = true;
        }
        let total_matches = usize::from(found_above) + usize::from(found_left);

        let sort_range = |start: usize,
                          mut end: usize,
                          stack: &mut [[[i32; 2]; 2]; 8],
                          weights: &mut [usize; 8]| {
            while end > start {
                let mut new_end = start;
                for idx in (start + 1)..end {
                    if weights[idx - 1] < weights[idx] {
                        weights.swap(idx - 1, idx);
                        stack.swap(idx - 1, idx);
                        new_end = idx;
                    }
                }
                end = new_end;
            }
        };
        sort_range(0, num_nearest, &mut stack, &mut weights);
        sort_range(num_nearest, num_found, &mut stack, &mut weights);

        // Extra search (§7.10.2.12)
        if num_found < 2 {
            let w4 = bw4.min(16).min(self.mi_w - mi_c);
            let h4 = bh4.min(16).min(self.mi_h - mi_r);
            let num4x4 = w4.min(h4);
            let mut ref_id_mvs = [[[0i32; 2]; 2]; 2];
            let mut ref_id_cnt = [0usize; 2];
            let mut ref_diff_mvs = [[[0i32; 2]; 2]; 2];
            let mut ref_diff_cnt = [0usize; 2];
            let sign_bias = |rf: i8| -> bool {
                rf > INTRA_FRAME && (self.frame.ref_frame_sign_bias & (1u8 << (rf as u32))) != 0
            };

            for pass in 0..2 {
                let mut idx = 0usize;
                while idx < num4x4 && num_found < 2 {
                    let (rr, cc) = if pass == 0 {
                        if mi_r == 0 { break; }
                        (mi_r - 1, mi_c + idx)
                    } else {
                        if mi_c == 0 { break; }
                        (mi_r + idx, mi_c - 1)
                    };
                    if rr >= self.mi_h || cc >= self.mi_w {
                        break;
                    }
                    let mi = rr * self.mi_w + cc;
                    for cl in 0..2 {
                        let cr = self.ref_frames[mi][cl];
                        if cr > INTRA_FRAME {
                            if is_compound {
                                for list in 0..2 {
                                    let mut cmv = self.mvs[mi][cl];
                                    if cr == ref_frame[list] && ref_id_cnt[list] < 2 {
                                        ref_id_mvs[list][ref_id_cnt[list]] = cmv;
                                        ref_id_cnt[list] += 1;
                                    } else if ref_diff_cnt[list] < 2 {
                                        if sign_bias(cr) != sign_bias(ref_frame[list]) {
                                            cmv[0] = -cmv[0];
                                            cmv[1] = -cmv[1];
                                        }
                                        ref_diff_mvs[list][ref_diff_cnt[list]] = cmv;
                                        ref_diff_cnt[list] += 1;
                                    }
                                }
                            } else {
                                let mut cmv = self.mvs[mi][cl];
                                if sign_bias(cr) != sign_bias(ref_frame[0]) {
                                    cmv[0] = -cmv[0];
                                    cmv[1] = -cmv[1];
                                }
                                if !(0..num_found).any(|i| stack[i][0] == cmv) && num_found < 8 {
                                    stack[num_found][0] = cmv;
                                    weights[num_found] = 2;
                                    num_found += 1;
                                }
                            }
                        }
                    }
                    let sz = usize::from(self.mi_sizes[mi]);
                    idx += if pass == 0 { NUM_4X4_WIDE[sz] } else { NUM_4X4_HIGH[sz] };
                }
            }
            if is_compound {
                let mut combined = [[[0i32; 2]; 2]; 2];
                for list in 0..2 {
                    let mut cc = 0usize;
                    for i in 0..ref_id_cnt[list] {
                        combined[cc][list] = ref_id_mvs[list][i];
                        cc += 1;
                    }
                    for i in 0..ref_diff_cnt[list] {
                        if cc < 2 {
                            combined[cc][list] = ref_diff_mvs[list][i];
                            cc += 1;
                        }
                    }
                    while cc < 2 {
                        combined[cc][list] = global_mvs[list];
                        cc += 1;
                    }
                }
                if num_found == 1 {
                    let pick = usize::from(
                        combined[0][0] == stack[0][0] && combined[0][1] == stack[0][1],
                    );
                    stack[1] = combined[pick];
                    weights[1] = 2;
                    num_found = 2;
                } else if num_found == 0 {
                    stack[0] = combined[0];
                    stack[1] = combined[1];
                    weights[0] = 2;
                    weights[1] = 2;
                    num_found = 2;
                }
            } else {
                for i in num_found..2 {
                    stack[i][0] = global_mvs[0];
                }
            }
        }

        // DRL ctx & MV clamping (§7.10.2.14)
        let mut drl_ctx = [0usize; 8];
        for idx in 0..num_found {
            let mut z = 0usize;
            if idx + 1 < num_found {
                if weights[idx] >= 640 {
                    if weights[idx + 1] < 640 {
                        z = 1;
                    }
                } else {
                    z = 2;
                }
            }
            drl_ctx[idx] = z;
        }
        let bw = BLOCK_WIDTH[bsize] as i32;
        let bh = BLOCK_HEIGHT[bsize] as i32;
        let num_lists = 1 + usize::from(is_compound);
        for list in 0..num_lists {
            for idx in 0..num_found {
                stack[idx][list][0] = self.clamp_mv_row(stack[idx][list][0], mi_r, bh4, 128 + bh * 8);
                stack[idx][list][1] = self.clamp_mv_col(stack[idx][list][1], mi_c, bw4, 128 + bw * 8);
            }
        }
        let (new_mv_ctx, ref_mv_ctx) = if close_matches == 0 {
            (total_matches.min(1), total_matches)
        } else if close_matches == 1 {
            (3 - num_new.min(1), 2 + total_matches)
        } else {
            (5 - num_new.min(1), 5)
        };
        (stack, drl_ctx, num_found, new_mv_ctx, ref_mv_ctx, zero_mv_ctx, global_mvs)
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_transform_block(
        &mut self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        plane: usize,
        mi_r: usize,
        mi_c: usize,
        bsize: usize,
        base_x: usize,
        base_y: usize,
        tx_sz: usize,
        x_blk: usize,
        y_blk: usize,
        avail_l_blk: bool,
        avail_u_blk: bool,
        is_inter: bool,
        skip: bool,
        lossless: bool,
        seg_id: usize,
        y_mode: u8,
        uv_mode: u8,
        angle_delta_y: i32,
        angle_delta_uv: i32,
        use_filter_intra: bool,
        filter_intra_mode: usize,
        cfl_alpha_u: i32,
        cfl_alpha_v: i32,
        pal_size_y: usize,
        pal_y: &[u16; 8],
        pal_map_y: &[u8],
        pal_size_uv: usize,
        pal_u: &[u16; 8],
        pal_v: &[u16; 8],
        pal_map_uv: &[u8],
        max_luma_w: &mut usize,
        max_luma_h: &mut usize,
    ) {
        let start_x = base_x + 4 * x_blk;
        let start_y = base_y + 4 * y_blk;
        let (sx, sy) = self.plane_sub(plane);
        let max_x = self.tw >> sx;
        let max_y = self.th >> sy;
        if start_x >= max_x || start_y >= max_y {
            return;
        }
        let row = (start_y << sy) >> 2;
        let col = (start_x << sx) >> 2;
        let sb_mask = if self.use_128x128 { 31usize } else { 15usize };
        let sb_mi_r = row & sb_mask;
        let sb_mi_c = col & sb_mask;
        let step_x = TX_WIDTH[tx_sz] >> 2;
        let step_y = TX_HEIGHT[tx_sz] >> 2;

        if !is_inter {
            if (plane == 0 && pal_size_y > 0) || (plane > 0 && pal_size_uv > 0) {
                let plane_bsize = if plane == 0 {
                    bsize
                } else {
                    subsampled_size(bsize, sx, sy)
                };
                let pbw = BLOCK_WIDTH[plane_bsize];
                let stride = self.tw >> sx;
                let ph = self.th >> sy;
                let buf = match plane {
                    0 => &mut self.y_buf,
                    1 => &mut self.u_buf,
                    _ => &mut self.v_buf,
                };
                let colors = match plane {
                    0 => pal_y,
                    1 => pal_u,
                    _ => pal_v,
                };
                let map = if plane == 0 { pal_map_y } else { pal_map_uv };
                for i in 0..TX_HEIGHT[tx_sz] {
                    let dy = start_y + i;
                    if dy >= ph {
                        break;
                    }
                    for j in 0..TX_WIDTH[tx_sz] {
                        let dx = start_x + j;
                        if dx >= stride {
                            break;
                        }
                        let ci = usize::from(map[(4 * y_blk + i) * pbw + (4 * x_blk + j)]);
                        buf[dy * stride + dx] = colors[ci];
                    }
                }
            } else {
                let is_cfl = plane > 0 && uv_mode == UV_CFL_PRED;
                let mode = if plane == 0 {
                    y_mode
                } else if is_cfl {
                    DC_PRED
                } else {
                    uv_mode
                };
                let have_left = avail_l_blk || x_blk > 0;
                let have_above = avail_u_blk || y_blk > 0;
                let have_above_right = self.get_block_decoded(
                    plane,
                    (sb_mi_r >> sy) as isize - 1,
                    ((sb_mi_c >> sx) + step_x) as isize,
                );
                let have_below_left = self.get_block_decoded(
                    plane,
                    ((sb_mi_r >> sy) + step_y) as isize,
                    (sb_mi_c >> sx) as isize - 1,
                );
                let filter_type = self.intra_filter_type(mi_r, mi_c, plane, avail_u_blk, avail_l_blk);
                let angle_delta = if plane == 0 {
                    angle_delta_y
                } else {
                    angle_delta_uv
                };
                let stride = self.tw >> sx;
                let buf = match plane {
                    0 => &mut self.y_buf,
                    1 => &mut self.u_buf,
                    _ => &mut self.v_buf,
                };
                predict_intra_plane(
                    buf,
                    stride,
                    max_x - 1,
                    max_y - 1,
                    start_x,
                    start_y,
                    TX_WIDTH_LOG2[tx_sz],
                    TX_HEIGHT_LOG2[tx_sz],
                    have_left,
                    have_above,
                    have_above_right,
                    have_below_left,
                    mode,
                    angle_delta,
                    plane == 0 && use_filter_intra,
                    filter_intra_mode,
                    self.enable_intra_edge_filter,
                    filter_type,
                    self.bit_depth,
                );
                if is_cfl {
                    let alpha = if plane == 1 { cfl_alpha_u } else { cfl_alpha_v };
                    let c_buf = if plane == 1 {
                        &mut self.u_buf
                    } else {
                        &mut self.v_buf
                    };
                    predict_chroma_from_luma(
                        &self.y_buf,
                        self.tw,
                        c_buf,
                        self.tw >> sx,
                        start_x,
                        start_y,
                        tx_sz,
                        *max_luma_w,
                        *max_luma_h,
                        alpha,
                        sx,
                        sy,
                        self.bit_depth,
                    );
                }
            }
            if plane == 0 {
                *max_luma_w = start_x + step_x * 4;
                *max_luma_h = start_y + step_y * 4;
            }
        }

        if !skip {
            let x4 = start_x >> 2;
            let y4 = start_y >> 2;
            let w4 = step_x;
            let h4 = step_y;
            let tx_sz_ctx = (TX_SIZE_SQR[tx_sz] + TX_SIZE_SQR_UP[tx_sz] + 1) >> 1;
            let ptype = usize::from(plane > 0);
            let skip_ctx = self.txb_skip_ctx(plane, bsize, tx_sz, x4, y4);
            let all_zero = dec.read_symbol(&mut cdfs.txb_skip[tx_sz_ctx][skip_ctx.min(12)]);
            let mut cul_level = 0u32;
            let mut dc_cat = 0u8;

            if all_zero != 0 {
                if plane == 0 {
                    for j in 0..h4 {
                        if y4 + j >= self.mi_h { break; }
                        for i in 0..w4 {
                            if x4 + i >= self.mi_w { break; }
                            self.tx_types[(y4 + j) * self.mi_w + (x4 + i)] = DCT_DCT;
                        }
                    }
                }
            } else {
                let reduced_tx_set = self
                    .frame
                    .flags
                    .get(StdVideoDecodeAV1PictureInfoFlags::REDUCED_TX_SET);
                let set = get_tx_set(tx_sz, is_inter, reduced_tx_set);
                if plane == 0 {
                    let q_no_delta = self.get_qindex(true, seg_id);
                    let tx_type = if set > TX_SET_DCTONLY && q_no_delta > 0 {
                        let sqr = TX_SIZE_SQR[tx_sz];
                        if is_inter {
                            match set {
                                TX_SET_INTER_1 => {
                                    let sym = dec.read_symbol(&mut cdfs.inter_tx_type_set1[sqr]);
                                    TX_TYPE_INTER_INV_SET1[sym]
                                }
                                TX_SET_INTER_2 => {
                                    let sym = dec.read_symbol(&mut cdfs.inter_tx_type_set2);
                                    TX_TYPE_INTER_INV_SET2[sym]
                                }
                                _ => {
                                    let sym = dec.read_symbol(&mut cdfs.inter_tx_type_set3[sqr]);
                                    TX_TYPE_INTER_INV_SET3[sym]
                                }
                            }
                        } else {
                            let intra_dir = if use_filter_intra {
                                FILTER_INTRA_MODE_TO_INTRA_DIR[filter_intra_mode.min(4)]
                            } else {
                                y_mode
                            };
                            let d = usize::from(intra_dir.min(12));
                            if set == TX_SET_INTRA_1 {
                                let sym = dec.read_symbol(&mut cdfs.intra_tx_type_set1[sqr][d]);
                                TX_TYPE_INTRA_INV_SET1[sym]
                            } else {
                                let sym = dec.read_symbol(&mut cdfs.intra_tx_type_set2[sqr][d]);
                                TX_TYPE_INTRA_INV_SET2[sym]
                            }
                        }
                    } else {
                        DCT_DCT
                    };
                    for j in 0..h4 {
                        if y4 + j >= self.mi_h { break; }
                        for i in 0..w4 {
                            if x4 + i >= self.mi_w { break; }
                            self.tx_types[(y4 + j) * self.mi_w + (x4 + i)] = tx_type;
                        }
                    }
                }

                // compute_tx_type (§5.11.39)
                let plane_tx_type = if lossless || TX_SIZE_SQR_UP[tx_sz] > TX_32X32 {
                    DCT_DCT
                } else if plane == 0 {
                    self.tx_types[y4 * self.mi_w + x4]
                } else if is_inter {
                    let lx4 = mi_c.max(x4 << 1).min(self.mi_w - 1);
                    let ly4 = mi_r.max(y4 << 1).min(self.mi_h - 1);
                    let t = self.tx_types[ly4 * self.mi_w + lx4];
                    if TX_TYPE_IN_SET_INTER[set][usize::from(t)] { t } else { DCT_DCT }
                } else {
                    let t = MODE_TO_TXFM[usize::from(uv_mode.min(13))];
                    if TX_TYPE_IN_SET_INTRA[set][usize::from(t)] { t } else { DCT_DCT }
                };

                let tx_class = get_tx_class(plane_tx_type);
                let eob_class_ctx = usize::from(tx_class != TX_CLASS_2D);
                let eob_multi = TX_WIDTH_LOG2[tx_sz].min(5) + TX_HEIGHT_LOG2[tx_sz].min(5) - 4;
                let eob_pt = match eob_multi {
                    0 => dec.read_symbol(&mut cdfs.eob_pt_16[ptype][eob_class_ctx]) + 1,
                    1 => dec.read_symbol(&mut cdfs.eob_pt_32[ptype][eob_class_ctx]) + 1,
                    2 => dec.read_symbol(&mut cdfs.eob_pt_64[ptype][eob_class_ctx]) + 1,
                    3 => dec.read_symbol(&mut cdfs.eob_pt_128[ptype][eob_class_ctx]) + 1,
                    4 => dec.read_symbol(&mut cdfs.eob_pt_256[ptype][eob_class_ctx]) + 1,
                    5 => dec.read_symbol(&mut cdfs.eob_pt_512[ptype]) + 1,
                    _ => dec.read_symbol(&mut cdfs.eob_pt_1024[ptype]) + 1,
                };
                let adj = ADJUSTED_TX_SIZE[tx_sz];
                let cw = TX_WIDTH[adj];
                let ch = TX_HEIGHT[adj];
                let seg_eob = cw * ch;
                let mut eob = if eob_pt < 2 {
                    eob_pt
                } else {
                    (1usize << (eob_pt - 2)) + 1
                };
                if eob_pt >= 3 {
                    let eob_shift = eob_pt - 3;
                    if dec.read_symbol(&mut cdfs.eob_extra[tx_sz_ctx][ptype][eob_shift.min(8)]) != 0 {
                        eob += 1usize << eob_shift;
                    }
                    for k in (0..eob_shift).rev() {
                        if dec.read_bool() {
                            eob += 1usize << k;
                        }
                    }
                }
                eob = eob.min(seg_eob);

                let scan = av1_scan_order(tx_sz, plane_tx_type);
                let mut quant = vec![0i32; seg_eob];
                let br_tx = tx_sz_ctx.min(TX_32X32);

                for c in (0..eob).rev() {
                    let pos = scan[c];
                    let r = pos / cw;
                    let col_p = pos % cw;
                    let mut level = if c + 1 == eob {
                        let eob_ctx = if c == 0 {
                            0
                        } else if c <= seg_eob / 8 {
                            1
                        } else if c <= seg_eob / 4 {
                            2
                        } else {
                            3
                        };
                        (dec.read_symbol(&mut cdfs.coeff_base_eob[tx_sz_ctx][ptype][eob_ctx]) + 1)
                            as i32
                    } else {
                        let ctx = av1_coeff_base_ctx(&quant, tx_sz, tx_class, r, col_p, cw, ch);
                        dec.read_symbol(&mut cdfs.coeff_base[tx_sz_ctx][ptype][ctx]) as i32
                    };
                    if level > 2 {
                        let br_ctx = av1_coeff_br_ctx(&quant, tx_class, r, col_p, cw, ch);
                        for _ in 0..4 {
                            let br = dec.read_symbol(&mut cdfs.coeff_br[br_tx][ptype][br_ctx]) as i32;
                            level += br;
                            if br < 3 {
                                break;
                            }
                        }
                    }
                    quant[pos] = level;
                }

                let dc_ctx = self.dc_sign_ctx(plane, x4, y4, w4, h4);
                for c in 0..eob {
                    let pos = scan[c];
                    let mut mag = quant[pos];
                    if mag == 0 {
                        continue;
                    }
                    let sign = if c == 0 {
                        dec.read_symbol(&mut cdfs.dc_sign[ptype][dc_ctx.min(2)]) != 0
                    } else {
                        dec.read_bool()
                    };
                    if mag > 14 {
                        mag = (dec.read_golomb() as i32) + 15;
                    }
                    mag &= 0xF_FFFF;
                    if pos == 0 && mag > 0 {
                        dc_cat = if sign { 1 } else { 2 };
                    }
                    cul_level += mag as u32;
                    quant[pos] = if sign { -mag } else { mag };
                }
                cul_level = cul_level.min(63);

                if eob > 0 {
                    let q_idx = self.get_qindex(false, seg_id);
                    let (dq_dc, dq_ac) = match plane {
                        0 => get_dq_dc_ac(self.bit_depth, q_idx, self.frame.quantization.delta_qy_dc, 0),
                        1 => get_dq_dc_ac(
                            self.bit_depth,
                            q_idx,
                            self.frame.quantization.delta_qu_dc,
                            self.frame.quantization.delta_qu_ac,
                        ),
                        _ => get_dq_dc_ac(
                            self.bit_depth,
                            q_idx,
                            self.frame.quantization.delta_qv_dc,
                            self.frame.quantization.delta_qv_ac,
                        ),
                    };
                    let stride = self.tw >> sx;
                    let ph = self.th >> sy;
                    let buf = match plane {
                        0 => &mut self.y_buf,
                        1 => &mut self.u_buf,
                        _ => &mut self.v_buf,
                    };
                    reconstruct_tx_block(
                        buf,
                        stride,
                        ph,
                        start_x,
                        start_y,
                        tx_sz,
                        plane_tx_type,
                        lossless,
                        self.bit_depth,
                        dq_dc,
                        dq_ac,
                        &quant,
                    );
                }
            }

            let max_x4 = self.above_level[plane].len();
            let max_y4 = self.left_level[plane].len();
            for i in 0..w4 {
                if x4 + i < max_x4 {
                    self.above_level[plane][x4 + i] = cul_level as u8;
                    self.above_dc[plane][x4 + i] = dc_cat;
                }
            }
            for i in 0..h4 {
                if y4 + i < max_y4 {
                    self.left_level[plane][y4 + i] = cul_level as u8;
                    self.left_dc[plane][y4 + i] = dc_cat;
                }
            }
        }

        // Update LoopfilterTxSizes & BlockDecoded
        let lf_cols = self.mi_w >> sx;
        let lf_rows = self.mi_h >> sy;
        for i in 0..step_y {
            let rr = (row >> sy) + i;
            for j in 0..step_x {
                let cc = (col >> sx) + j;
                if rr < lf_rows && cc < lf_cols {
                    self.lf_tx_sizes[plane][rr * lf_cols + cc] = tx_sz as u8;
                }
                self.set_block_decoded(plane, (sb_mi_r >> sy) + i, (sb_mi_c >> sx) + j);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_transform_tree(
        &mut self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        mi_r: usize,
        mi_c: usize,
        bsize: usize,
        start_x: usize,
        start_y: usize,
        w: usize,
        h: usize,
        avail_l: bool,
        avail_u: bool,
        skip: bool,
        lossless: bool,
        seg_id: usize,
        y_mode: u8,
        uv_mode: u8,
        max_luma_w: &mut usize,
        max_luma_h: &mut usize,
    ) {
        if start_x >= self.tw || start_y >= self.th {
            return;
        }
        let row = start_y >> 2;
        let col = start_x >> 2;
        let luma_tx = usize::from(self.inter_tx_sizes[row * self.mi_w + col]);
        let lw = TX_WIDTH[luma_tx];
        let lh = TX_HEIGHT[luma_tx];
        if w <= lw && h <= lh {
            let tx_sz = find_tx_size(w, h);
            let dummy = [0u16; 8];
            self.decode_transform_block(
                dec,
                cdfs,
                0,
                mi_r,
                mi_c,
                bsize,
                start_x,
                start_y,
                tx_sz,
                0,
                0,
                avail_l,
                avail_u,
                true,
                skip,
                lossless,
                seg_id,
                y_mode,
                uv_mode,
                0,
                0,
                false,
                0,
                0,
                0,
                0,
                &dummy,
                &[],
                0,
                &dummy,
                &dummy,
                &[],
                max_luma_w,
                max_luma_h,
            );
        } else if w > h {
            self.decode_transform_tree(dec, cdfs, mi_r, mi_c, bsize, start_x, start_y, w / 2, h, avail_l, avail_u, skip, lossless, seg_id, y_mode, uv_mode, max_luma_w, max_luma_h);
            self.decode_transform_tree(dec, cdfs, mi_r, mi_c, bsize, start_x + w / 2, start_y, w / 2, h, avail_l, avail_u, skip, lossless, seg_id, y_mode, uv_mode, max_luma_w, max_luma_h);
        } else if w < h {
            self.decode_transform_tree(dec, cdfs, mi_r, mi_c, bsize, start_x, start_y, w, h / 2, avail_l, avail_u, skip, lossless, seg_id, y_mode, uv_mode, max_luma_w, max_luma_h);
            self.decode_transform_tree(dec, cdfs, mi_r, mi_c, bsize, start_x, start_y + h / 2, w, h / 2, avail_l, avail_u, skip, lossless, seg_id, y_mode, uv_mode, max_luma_w, max_luma_h);
        } else {
            self.decode_transform_tree(dec, cdfs, mi_r, mi_c, bsize, start_x, start_y, w / 2, h / 2, avail_l, avail_u, skip, lossless, seg_id, y_mode, uv_mode, max_luma_w, max_luma_h);
            self.decode_transform_tree(dec, cdfs, mi_r, mi_c, bsize, start_x + w / 2, start_y, w / 2, h / 2, avail_l, avail_u, skip, lossless, seg_id, y_mode, uv_mode, max_luma_w, max_luma_h);
            self.decode_transform_tree(dec, cdfs, mi_r, mi_c, bsize, start_x, start_y + h / 2, w / 2, h / 2, avail_l, avail_u, skip, lossless, seg_id, y_mode, uv_mode, max_luma_w, max_luma_h);
            self.decode_transform_tree(dec, cdfs, mi_r, mi_c, bsize, start_x + w / 2, start_y + h / 2, w / 2, h / 2, avail_l, avail_u, skip, lossless, seg_id, y_mode, uv_mode, max_luma_w, max_luma_h);
        }
    }

    fn decode_block(
        &mut self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        mi_r: usize,
        mi_c: usize,
        bsize: usize,
    ) -> Result<(), String> {
        if mi_r >= self.mi_h || mi_c >= self.mi_w {
            return Ok(());
        }
        let bw4 = NUM_4X4_WIDE[bsize];
        let bh4 = NUM_4X4_HIGH[bsize];
        let bw = BLOCK_WIDTH[bsize];
        let bh = BLOCK_HEIGHT[bsize];

        let has_chroma = !self.mono_chrome
            && !((self.subsampling_y && bh4 == 1 && (mi_r & 1) == 0)
                || (self.subsampling_x && bw4 == 1 && (mi_c & 1) == 0));
        let avail_u = mi_r > 0;
        let avail_l = mi_c > 0;
        let avail_u_chroma = if has_chroma {
            if self.subsampling_y && bh4 == 1 {
                mi_r >= 2
            } else {
                avail_u
            }
        } else {
            false
        };
        let avail_l_chroma = if has_chroma {
            if self.subsampling_x && bw4 == 1 {
                mi_c >= 2
            } else {
                avail_l
            }
        } else {
            false
        };

        let seg_enabled = self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_ENABLED);
        let seg_update_map = self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_UPDATE_MAP);
        let seg_temporal = self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_TEMPORAL_UPDATE);
        let allow_intrabc = self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_INTRABC);
        let allow_sct = self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_SCREEN_CONTENT_TOOLS);

        let mut seg_id = 0usize;
        let skip: bool;
        let mut skip_mode = false;
        let mut is_inter = false;
        let mut use_intrabc = false;
        let mut ref_frame = [INTRA_FRAME, NONE_FRAME];
        let y_mode: u8;
        let mut uv_mode = DC_PRED;
        let mut angle_delta_y = 0i32;
        let mut angle_delta_uv = 0i32;
        let mut cfl_alpha_u = 0i32;
        let mut cfl_alpha_v = 0i32;
        let mut use_filter_intra = false;
        let mut filter_intra_mode = 0usize;
        let mut pal_size_y = 0usize;
        let mut pal_y = [0u16; 8];
        let mut pal_size_uv = 0usize;
        let mut pal_u = [0u16; 8];
        let mut pal_v = [0u16; 8];
        let mut mvs = [[0i32; 2]; 2];
        let mut motion_mode = MOTION_SIMPLE;
        let mut compound_type = COMPOUND_AVERAGE;
        let mut diffwtd_mask_type = false;
        let mut _wedge_index = 0usize;
        let mut _wedge_sign = false;
        let mut comp_group_idx = 0u8;
        let mut compound_idx = 1u8;
        let mut interp_filter = [STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP as u8; 2];
        let mut interintra_mode = 0u8;

        let read_cdef_here = |this: &mut Self, dec: &mut Av1SymbolDecoder<'_>, skip_blk: bool| {
            if skip_blk || this.frame.coded_lossless || !this.enable_cdef || allow_intrabc {
                return;
            }
            let ur = mi_r / 16;
            let uc = mi_c / 16;
            let base = ur * this.cdef_cols + uc;
            if base < this.cdef_idx.len() && this.cdef_idx[base] == -1 {
                let v = if this.frame.cdef.cdef_bits > 0 {
                    dec.read_literal(usize::from(this.frame.cdef.cdef_bits)) as i8
                } else {
                    0
                };
                let r_end = (mi_r + bh4 + 15) / 16;
                let c_end = (mi_c + bw4 + 15) / 16;
                for rr in ur..r_end {
                    for cc in uc..c_end {
                        let idx = rr * this.cdef_cols + cc;
                        if idx < this.cdef_idx.len() {
                            this.cdef_idx[idx] = v;
                        }
                    }
                }
            }
        };

        if self.frame.is_intra() {
            if self.seg_id_pre_skip && seg_enabled {
                seg_id = self.read_segment_id(dec, cdfs, mi_r, mi_c, false);
            }
            skip = if self.seg_id_pre_skip && self.seg_feature_active(seg_id, 6) {
                true
            } else {
                let ctx = usize::from(avail_u && self.skips[(mi_r - 1) * self.mi_w + mi_c])
                    + usize::from(avail_l && self.skips[mi_r * self.mi_w + (mi_c - 1)]);
                dec.read_symbol(&mut cdfs.skip[ctx]) != 0
            };
            if !self.seg_id_pre_skip && seg_enabled {
                seg_id = self.read_segment_id(dec, cdfs, mi_r, mi_c, skip);
            }
            read_cdef_here(self, dec, skip);
            self.read_delta_q_and_lf(dec, cdfs, bsize, skip);
            self.read_deltas = false;

            if allow_intrabc {
                use_intrabc = dec.read_symbol(&mut cdfs.intrabc) != 0;
            }
            if use_intrabc {
                is_inter = true;
                y_mode = DC_PRED;
                uv_mode = DC_PRED;
                interp_filter = [STD_VIDEO_AV1_INTERPOLATION_FILTER_BILINEAR as u8; 2];
                let (stack, _, _, _, _, _, _) =
                    self.find_mv_stack(mi_r, mi_c, bsize, ref_frame, false);
                let mut pred_mv = stack[0][0];
                if pred_mv == [0, 0] {
                    pred_mv = stack[1][0];
                }
                if pred_mv == [0, 0] {
                    let sb_mi = if self.use_128x128 { 32usize } else { 16usize };
                    if mi_r < sb_mi {
                        pred_mv = [0, -((sb_mi * 4 + 64) as i32) * 8];
                    } else {
                        pred_mv = [-((sb_mi * 4) as i32) * 8, 0];
                    }
                }
                let joint = dec.read_symbol(&mut cdfs.mv_ctx[1].mv_joint);
                let dy = if joint == 2 || joint == 3 {
                    read_mv_component_8(dec, &mut cdfs.mv_ctx[1], 0, false, true)
                } else {
                    0
                };
                let dx = if joint == 1 || joint == 3 {
                    read_mv_component_8(dec, &mut cdfs.mv_ctx[1], 1, false, true)
                } else {
                    0
                };
                mvs[0] = [pred_mv[0] + dy, pred_mv[1] + dx];
            } else {
                let above_mode = if avail_u {
                    self.y_modes[(mi_r - 1) * self.mi_w + mi_c]
                } else {
                    DC_PRED
                };
                let left_mode = if avail_l {
                    self.y_modes[mi_r * self.mi_w + (mi_c - 1)]
                } else {
                    DC_PRED
                };
                y_mode = dec.read_symbol(
                    &mut cdfs.kf_y_mode[intra_mode_ctx(above_mode)][intra_mode_ctx(left_mode)],
                ) as u8;
                if bsize >= BLOCK_8X8 && is_directional_mode(y_mode) {
                    angle_delta_y = dec.read_symbol(
                        &mut cdfs.angle_delta[usize::from(y_mode - V_PRED)],
                    ) as i32
                        - 3;
                }
                if has_chroma {
                    let cfl_allowed = bw <= 32 && bh <= 32;
                    uv_mode = if cfl_allowed {
                        dec.read_symbol(&mut cdfs.uv_mode_cfl[usize::from(y_mode.min(12))]) as u8
                    } else {
                        dec.read_symbol(&mut cdfs.uv_mode_no_cfl[usize::from(y_mode.min(12))]) as u8
                    };
                    if uv_mode == UV_CFL_PRED {
                        let signs = dec.read_symbol(&mut cdfs.cfl_sign);
                        let sign_u = (signs + 1) / 3;
                        let sign_v = (signs + 1) % 3;
                        if sign_u != 0 {
                            let ctx = (sign_u - 1) * 3 + sign_v;
                            let mag = (dec.read_symbol(&mut cdfs.cfl_alpha[ctx]) + 1) as i32;
                            cfl_alpha_u = if sign_u == 1 { -mag } else { mag };
                        }
                        if sign_v != 0 {
                            let ctx = (sign_v - 1) * 3 + sign_u;
                            let mag = (dec.read_symbol(&mut cdfs.cfl_alpha[ctx]) + 1) as i32;
                            cfl_alpha_v = if sign_v == 1 { -mag } else { mag };
                        }
                    }
                    if bsize >= BLOCK_8X8 && is_directional_mode(uv_mode) {
                        angle_delta_uv = dec.read_symbol(
                            &mut cdfs.angle_delta[usize::from(uv_mode - V_PRED)],
                        ) as i32
                            - 3;
                    }
                }
                if allow_sct && bsize >= BLOCK_8X8 && bw <= 64 && bh <= 64 {
                    let (psy, py, psuv, pu, pv) = self.read_palette_info(
                        dec, cdfs, mi_r, mi_c, bsize, y_mode, uv_mode, has_chroma,
                    );
                    pal_size_y = psy;
                    pal_y = py;
                    pal_size_uv = psuv;
                    pal_u = pu;
                    pal_v = pv;
                }
                if self.enable_filter_intra && y_mode == DC_PRED && pal_size_y == 0 && bw.max(bh) <= 32 {
                    use_filter_intra = dec.read_symbol(&mut cdfs.filter_intra[bsize]) != 0;
                    if use_filter_intra {
                        filter_intra_mode = dec.read_symbol(&mut cdfs.filter_intra_mode);
                    }
                }
            }
        } else {
            // Inter frame mode info (AV1 §5.11.6)
            let left_ref = if avail_l {
                self.ref_frames[mi_r * self.mi_w + (mi_c - 1)]
            } else {
                [INTRA_FRAME, NONE_FRAME]
            };
            let above_ref = if avail_u {
                self.ref_frames[(mi_r - 1) * self.mi_w + mi_c]
            } else {
                [INTRA_FRAME, NONE_FRAME]
            };
            let left_intra = left_ref[0] <= INTRA_FRAME;
            let above_intra = above_ref[0] <= INTRA_FRAME;
            let left_single = left_ref[1] <= INTRA_FRAME;
            let above_single = above_ref[1] <= INTRA_FRAME;

            // inter_segment_id(preSkip=1)
            let inter_seg = |this: &mut Self,
                             dec: &mut Av1SymbolDecoder<'_>,
                             cdfs: &mut TileCdfs,
                             pre_skip: bool,
                             skip_now: bool|
             -> usize {
                if !seg_enabled {
                    return 0;
                }
                let pred_seg = this.get_temporal_segment_id(mi_r, mi_c, bw4, bh4);
                if !seg_update_map {
                    return pred_seg;
                }
                if pre_skip && !this.seg_id_pre_skip {
                    return 0;
                }
                if !pre_skip && skip_now {
                    for i in 0..bw4 {
                        if mi_c + i < this.mi_w {
                            this.above_seg_pred[mi_c + i] = 0;
                        }
                    }
                    for i in 0..bh4 {
                        if mi_r + i < this.mi_h {
                            this.left_seg_pred[mi_r + i] = 0;
                        }
                    }
                    return this.read_segment_id(dec, cdfs, mi_r, mi_c, true);
                }
                if seg_temporal {
                    let ctx = usize::from(this.left_seg_pred[mi_r])
                        + usize::from(this.above_seg_pred[mi_c]);
                    let pred_flag = dec.read_symbol(&mut cdfs.segment_id_predicted[ctx.min(2)]);
                    for i in 0..bw4 {
                        if mi_c + i < this.mi_w {
                            this.above_seg_pred[mi_c + i] = pred_flag as u8;
                        }
                    }
                    for i in 0..bh4 {
                        if mi_r + i < this.mi_h {
                            this.left_seg_pred[mi_r + i] = pred_flag as u8;
                        }
                    }
                    if pred_flag != 0 {
                        pred_seg
                    } else {
                        this.read_segment_id(dec, cdfs, mi_r, mi_c, false)
                    }
                } else {
                    this.read_segment_id(dec, cdfs, mi_r, mi_c, false)
                }
            };
            seg_id = inter_seg(self, dec, cdfs, true, false);

            // read_skip_mode
            let skip_mode_present = self
                .frame
                .flags
                .get(StdVideoDecodeAV1PictureInfoFlags::SKIP_MODE_PRESENT);
            if skip_mode_present
                && bw >= 8
                && bh >= 8
                && !self.seg_feature_active(seg_id, 6)
                && !self.seg_feature_active(seg_id, 5)
                && !self.seg_feature_active(seg_id, 7)
            {
                let ctx = usize::from(avail_u && self.skip_modes[(mi_r - 1) * self.mi_w + mi_c])
                    + usize::from(avail_l && self.skip_modes[mi_r * self.mi_w + (mi_c - 1)]);
                skip_mode = dec.read_symbol(&mut cdfs.skip_mode[ctx]) != 0;
            }
            if skip_mode {
                skip = true;
            } else if self.seg_id_pre_skip && self.seg_feature_active(seg_id, 6) {
                skip = true;
            } else {
                let ctx = usize::from(avail_u && self.skips[(mi_r - 1) * self.mi_w + mi_c])
                    + usize::from(avail_l && self.skips[mi_r * self.mi_w + (mi_c - 1)]);
                skip = dec.read_symbol(&mut cdfs.skip[ctx]) != 0;
            }
            if !self.seg_id_pre_skip {
                seg_id = inter_seg(self, dec, cdfs, false, skip);
            }
            read_cdef_here(self, dec, skip);
            self.read_delta_q_and_lf(dec, cdfs, bsize, skip);
            self.read_deltas = false;

            // read_is_inter
            is_inter = if skip_mode || self.seg_feature_active(seg_id, 7) {
                true
            } else if self.seg_feature_active(seg_id, 5) {
                self.frame.segmentation.feature_data[seg_id][5] != 0
            } else {
                let ctx = is_inter_neighbor_ctx(avail_u, above_intra, avail_l, left_intra);
                dec.read_symbol(&mut cdfs.is_inter[ctx]) != 0
            };

            if !is_inter {
                // intra_block_mode_info
                let sg = SIZE_GROUP[bsize];
                y_mode = dec.read_symbol(&mut cdfs.y_mode[sg]) as u8;
                if bsize >= BLOCK_8X8 && is_directional_mode(y_mode) {
                    angle_delta_y = dec.read_symbol(
                        &mut cdfs.angle_delta[usize::from(y_mode - V_PRED)],
                    ) as i32
                        - 3;
                }
                if has_chroma {
                    let cfl_allowed = bw <= 32 && bh <= 32;
                    uv_mode = if cfl_allowed {
                        dec.read_symbol(&mut cdfs.uv_mode_cfl[usize::from(y_mode.min(12))]) as u8
                    } else {
                        dec.read_symbol(&mut cdfs.uv_mode_no_cfl[usize::from(y_mode.min(12))]) as u8
                    };
                    if uv_mode == UV_CFL_PRED {
                        let signs = dec.read_symbol(&mut cdfs.cfl_sign);
                        let sign_u = (signs + 1) / 3;
                        let sign_v = (signs + 1) % 3;
                        if sign_u != 0 {
                            let ctx = (sign_u - 1) * 3 + sign_v;
                            let mag = (dec.read_symbol(&mut cdfs.cfl_alpha[ctx]) + 1) as i32;
                            cfl_alpha_u = if sign_u == 1 { -mag } else { mag };
                        }
                        if sign_v != 0 {
                            let ctx = (sign_v - 1) * 3 + sign_u;
                            let mag = (dec.read_symbol(&mut cdfs.cfl_alpha[ctx]) + 1) as i32;
                            cfl_alpha_v = if sign_v == 1 { -mag } else { mag };
                        }
                    }
                    if bsize >= BLOCK_8X8 && is_directional_mode(uv_mode) {
                        angle_delta_uv = dec.read_symbol(
                            &mut cdfs.angle_delta[usize::from(uv_mode - V_PRED)],
                        ) as i32
                            - 3;
                    }
                }
                if allow_sct && bsize >= BLOCK_8X8 && bw <= 64 && bh <= 64 {
                    let (psy, py, psuv, pu, pv) = self.read_palette_info(
                        dec, cdfs, mi_r, mi_c, bsize, y_mode, uv_mode, has_chroma,
                    );
                    pal_size_y = psy;
                    pal_y = py;
                    pal_size_uv = psuv;
                    pal_u = pu;
                    pal_v = pv;
                }
                if self.enable_filter_intra && y_mode == DC_PRED && pal_size_y == 0 && bw.max(bh) <= 32 {
                    use_filter_intra = dec.read_symbol(&mut cdfs.filter_intra[bsize]) != 0;
                    if use_filter_intra {
                        filter_intra_mode = dec.read_symbol(&mut cdfs.filter_intra_mode);
                    }
                }
            } else {
                // inter_block_mode_info
                let count_refs = |target: i8| -> usize {
                    let mut cnt = 0usize;
                    if avail_u {
                        if above_ref[0] == target { cnt += 1; }
                        if above_ref[1] == target { cnt += 1; }
                    }
                    if avail_l {
                        if left_ref[0] == target { cnt += 1; }
                        if left_ref[1] == target { cnt += 1; }
                    }
                    cnt
                };

                if skip_mode {
                    ref_frame[0] = self.frame.skip_mode_frame[0] as i8;
                    ref_frame[1] = self.frame.skip_mode_frame[1] as i8;
                } else if self.seg_feature_active(seg_id, 5) {
                    ref_frame[0] = self.frame.segmentation.feature_data[seg_id][5] as i8;
                    ref_frame[1] = NONE_FRAME;
                } else if self.seg_feature_active(seg_id, 6) || self.seg_feature_active(seg_id, 7) {
                    ref_frame[0] = LAST_FRAME;
                    ref_frame[1] = NONE_FRAME;
                } else {
                    let ref_sel = self
                        .frame
                        .flags
                        .get(StdVideoDecodeAV1PictureInfoFlags::REFERENCE_SELECT);
                    let comp_mode = if ref_sel && bw4.min(bh4) >= 2 {
                        let ctx = if avail_u && avail_l {
                            if above_single && left_single {
                                usize::from(check_backward(above_ref[0]) ^ check_backward(left_ref[0]))
                            } else if above_single {
                                2 + usize::from(check_backward(above_ref[0]) || above_intra)
                            } else if left_single {
                                2 + usize::from(check_backward(left_ref[0]) || left_intra)
                            } else {
                                4
                            }
                        } else if avail_u {
                            if above_single { usize::from(check_backward(above_ref[0])) } else { 3 }
                        } else if avail_l {
                            if left_single { usize::from(check_backward(left_ref[0])) } else { 3 }
                        } else {
                            1
                        };
                        dec.read_symbol(&mut cdfs.comp_mode[ctx])
                    } else {
                        0
                    };

                    if comp_mode != 0 {
                        // Compound reference
                        let above_comp = avail_u && !above_intra && !above_single;
                        let left_comp = avail_l && !left_intra && !left_single;
                        let above_uni = above_comp && is_samedir_ref_pair(above_ref[0], above_ref[1]);
                        let left_uni = left_comp && is_samedir_ref_pair(left_ref[0], left_ref[1]);
                        let crt_ctx = if avail_u && !above_intra && avail_l && !left_intra {
                            let samedir = is_samedir_ref_pair(above_ref[0], left_ref[0]);
                            if !above_comp && !left_comp {
                                1 + 2 * usize::from(samedir)
                            } else if !above_comp {
                                if !left_uni { 1 } else { 3 + usize::from(samedir) }
                            } else if !left_comp {
                                if !above_uni { 1 } else { 3 + usize::from(samedir) }
                            } else if !above_uni && !left_uni {
                                0
                            } else if !above_uni || !left_uni {
                                2
                            } else {
                                3 + usize::from(
                                    (above_ref[0] == BWDREF_FRAME) == (left_ref[0] == BWDREF_FRAME),
                                )
                            }
                        } else if avail_u && avail_l {
                            if above_comp {
                                1 + 2 * usize::from(above_uni)
                            } else if left_comp {
                                1 + 2 * usize::from(left_uni)
                            } else {
                                2
                            }
                        } else if above_comp {
                            4 * usize::from(above_uni)
                        } else if left_comp {
                            4 * usize::from(left_uni)
                        } else {
                            2
                        };
                        let comp_ref_type = dec.read_symbol(&mut cdfs.comp_ref_type[crt_ctx]);
                        if comp_ref_type == 0 {
                            // UNIDIR
                            let fwd = count_refs(LAST_FRAME) + count_refs(LAST2_FRAME)
                                + count_refs(LAST3_FRAME) + count_refs(GOLDEN_FRAME);
                            let bwd = count_refs(BWDREF_FRAME) + count_refs(ALTREF2_FRAME)
                                + count_refs(ALTREF_FRAME);
                            if dec.read_symbol(&mut cdfs.uni_comp_ref[ref_count_ctx(fwd, bwd)][0]) != 0 {
                                ref_frame = [BWDREF_FRAME, ALTREF_FRAME];
                            } else {
                                let p1_ctx = ref_count_ctx(
                                    count_refs(LAST2_FRAME),
                                    count_refs(LAST3_FRAME) + count_refs(GOLDEN_FRAME),
                                );
                                if dec.read_symbol(&mut cdfs.uni_comp_ref[p1_ctx][1]) != 0 {
                                    let p2_ctx = ref_count_ctx(
                                        count_refs(LAST3_FRAME),
                                        count_refs(GOLDEN_FRAME),
                                    );
                                    if dec.read_symbol(&mut cdfs.uni_comp_ref[p2_ctx][2]) != 0 {
                                        ref_frame = [LAST_FRAME, GOLDEN_FRAME];
                                    } else {
                                        ref_frame = [LAST_FRAME, LAST3_FRAME];
                                    }
                                } else {
                                    ref_frame = [LAST_FRAME, LAST2_FRAME];
                                }
                            }
                        } else {
                            // BIDIR
                            let c0 = ref_count_ctx(
                                count_refs(LAST_FRAME) + count_refs(LAST2_FRAME),
                                count_refs(LAST3_FRAME) + count_refs(GOLDEN_FRAME),
                            );
                            if dec.read_symbol(&mut cdfs.comp_ref[c0][0]) == 0 {
                                let c1 = ref_count_ctx(count_refs(LAST_FRAME), count_refs(LAST2_FRAME));
                                ref_frame[0] = if dec.read_symbol(&mut cdfs.comp_ref[c1][1]) != 0 {
                                    LAST2_FRAME
                                } else {
                                    LAST_FRAME
                                };
                            } else {
                                let c2 = ref_count_ctx(count_refs(LAST3_FRAME), count_refs(GOLDEN_FRAME));
                                ref_frame[0] = if dec.read_symbol(&mut cdfs.comp_ref[c2][2]) != 0 {
                                    GOLDEN_FRAME
                                } else {
                                    LAST3_FRAME
                                };
                            }
                            let b0 = ref_count_ctx(
                                count_refs(BWDREF_FRAME) + count_refs(ALTREF2_FRAME),
                                count_refs(ALTREF_FRAME),
                            );
                            if dec.read_symbol(&mut cdfs.comp_bwd_ref[b0][0]) == 0 {
                                let b1 = ref_count_ctx(count_refs(BWDREF_FRAME), count_refs(ALTREF2_FRAME));
                                ref_frame[1] = if dec.read_symbol(&mut cdfs.comp_bwd_ref[b1][1]) != 0 {
                                    ALTREF2_FRAME
                                } else {
                                    BWDREF_FRAME
                                };
                            } else {
                                ref_frame[1] = ALTREF_FRAME;
                            }
                        }
                    } else {
                        // Single reference
                        let fwd = count_refs(LAST_FRAME) + count_refs(LAST2_FRAME)
                            + count_refs(LAST3_FRAME) + count_refs(GOLDEN_FRAME);
                        let bwd = count_refs(BWDREF_FRAME) + count_refs(ALTREF2_FRAME)
                            + count_refs(ALTREF_FRAME);
                        let p1 = dec.read_symbol(&mut cdfs.single_ref[ref_count_ctx(fwd, bwd)][0]);
                        ref_frame[0] = if p1 != 0 {
                            let p2_ctx = ref_count_ctx(
                                count_refs(BWDREF_FRAME) + count_refs(ALTREF2_FRAME),
                                count_refs(ALTREF_FRAME),
                            );
                            if dec.read_symbol(&mut cdfs.single_ref[p2_ctx][1]) == 0 {
                                let p6_ctx = ref_count_ctx(count_refs(BWDREF_FRAME), count_refs(ALTREF2_FRAME));
                                if dec.read_symbol(&mut cdfs.single_ref[p6_ctx][5]) != 0 {
                                    ALTREF2_FRAME
                                } else {
                                    BWDREF_FRAME
                                }
                            } else {
                                ALTREF_FRAME
                            }
                        } else {
                            let p3_ctx = ref_count_ctx(
                                count_refs(LAST_FRAME) + count_refs(LAST2_FRAME),
                                count_refs(LAST3_FRAME) + count_refs(GOLDEN_FRAME),
                            );
                            if dec.read_symbol(&mut cdfs.single_ref[p3_ctx][2]) != 0 {
                                let p5_ctx = ref_count_ctx(count_refs(LAST3_FRAME), count_refs(GOLDEN_FRAME));
                                if dec.read_symbol(&mut cdfs.single_ref[p5_ctx][4]) != 0 {
                                    GOLDEN_FRAME
                                } else {
                                    LAST3_FRAME
                                }
                            } else {
                                let p4_ctx = ref_count_ctx(count_refs(LAST_FRAME), count_refs(LAST2_FRAME));
                                if dec.read_symbol(&mut cdfs.single_ref[p4_ctx][3]) != 0 {
                                    LAST2_FRAME
                                } else {
                                    LAST_FRAME
                                }
                            }
                        };
                        ref_frame[1] = NONE_FRAME;
                    }
                }

                let is_compound = ref_frame[1] > INTRA_FRAME;
                let (stack, drl_ctx, num_mv_found, new_mv_ctx, ref_mv_ctx, zero_mv_ctx, global_mvs) =
                    self.find_mv_stack(mi_r, mi_c, bsize, ref_frame, is_compound);

                if skip_mode {
                    y_mode = NEAREST_NEARESTMV;
                } else if self.seg_feature_active(seg_id, 6) || self.seg_feature_active(seg_id, 7) {
                    y_mode = GLOBALMV;
                } else if is_compound {
                    let c_ctx = COMPOUND_MODE_CTX_MAP[(ref_mv_ctx >> 1).min(2)][new_mv_ctx.min(4)];
                    y_mode = NEAREST_NEARESTMV + dec.read_symbol(&mut cdfs.compound_mode[c_ctx]) as u8;
                } else if dec.read_symbol(&mut cdfs.new_mv[new_mv_ctx]) == 0 {
                    y_mode = NEWMV;
                } else if dec.read_symbol(&mut cdfs.zero_mv[zero_mv_ctx]) == 0 {
                    y_mode = GLOBALMV;
                } else if dec.read_symbol(&mut cdfs.ref_mv[ref_mv_ctx]) == 0 {
                    y_mode = NEARESTMV;
                } else {
                    y_mode = NEARMV;
                }

                let mut ref_mv_idx = 0usize;
                if y_mode == NEWMV || y_mode == NEW_NEWMV {
                    for idx in 0..2 {
                        if num_mv_found > idx + 1 {
                            if dec.read_symbol(&mut cdfs.drl_mode[drl_ctx[idx]]) == 0 {
                                ref_mv_idx = idx;
                                break;
                            }
                            ref_mv_idx = idx + 1;
                        }
                    }
                } else if matches!(y_mode, NEARMV | NEAR_NEARMV | NEAR_NEWMV | NEW_NEARMV) {
                    ref_mv_idx = 1;
                    for idx in 1..3 {
                        if num_mv_found > idx + 1 {
                            if dec.read_symbol(&mut cdfs.drl_mode[drl_ctx[idx]]) == 0 {
                                ref_mv_idx = idx;
                                break;
                            }
                            ref_mv_idx = idx + 1;
                        }
                    }
                }

                // assign_mv
                let allow_hp = self
                    .frame
                    .flags
                    .get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_HIGH_PRECISION_MV);
                let force_int = self
                    .frame
                    .flags
                    .get(StdVideoDecodeAV1PictureInfoFlags::FORCE_INTEGER_MV);
                for list in 0..(1 + usize::from(is_compound)) {
                    let comp_mode = if list == 0 {
                        match y_mode {
                            NEW_NEWMV | NEW_NEARESTMV | NEW_NEARMV => NEWMV,
                            NEAREST_NEARESTMV | NEAREST_NEWMV => NEARESTMV,
                            NEAR_NEARMV | NEAR_NEWMV => NEARMV,
                            GLOBAL_GLOBALMV => GLOBALMV,
                            _ => y_mode,
                        }
                    } else {
                        match y_mode {
                            NEW_NEWMV | NEAREST_NEWMV | NEAR_NEWMV => NEWMV,
                            NEAREST_NEARESTMV | NEW_NEARESTMV => NEARESTMV,
                            NEAR_NEARMV | NEW_NEARMV => NEARMV,
                            _ => GLOBALMV,
                        }
                    };
                    let pred_mv = if comp_mode == GLOBALMV {
                        global_mvs[list]
                    } else {
                        let pos = if comp_mode == NEARESTMV || (comp_mode == NEWMV && num_mv_found <= 1) {
                            0
                        } else {
                            ref_mv_idx
                        };
                        stack[pos.min(7)][list]
                    };
                    if comp_mode == NEWMV {
                        let joint = dec.read_symbol(&mut cdfs.mv_ctx[0].mv_joint);
                        let dy = if joint == 2 || joint == 3 {
                            read_mv_component_8(dec, &mut cdfs.mv_ctx[0], 0, allow_hp, force_int)
                        } else {
                            0
                        };
                        let dx = if joint == 1 || joint == 3 {
                            read_mv_component_8(dec, &mut cdfs.mv_ctx[0], 1, allow_hp, force_int)
                        } else {
                            0
                        };
                        mvs[list] = [pred_mv[0] + dy, pred_mv[1] + dx];
                    } else {
                        mvs[list] = pred_mv;
                    }
                }

                // read_interintra_mode
                let mut interintra = false;
                let mut wedge_interintra = false;
                if !skip_mode
                    && self.enable_interintra
                    && !is_compound
                    && (BLOCK_8X8..=BLOCK_32X32).contains(&bsize)
                {
                    let sg = SIZE_GROUP[bsize] - 1;
                    interintra = dec.read_symbol(&mut cdfs.inter_intra[sg]) != 0;
                    if interintra {
                        interintra_mode = dec.read_symbol(&mut cdfs.inter_intra_mode[sg]) as u8;
                        ref_frame[1] = INTRA_FRAME;
                        wedge_interintra = dec.read_symbol(&mut cdfs.wedge_inter_intra[bsize]) != 0;
                        if wedge_interintra {
                            _wedge_index = dec.read_symbol(&mut cdfs.wedge_index[bsize]);
                        }
                    }
                }

                // read_motion_mode
                if !skip_mode
                    && self
                        .frame
                        .flags
                        .get(StdVideoDecodeAV1PictureInfoFlags::IS_MOTION_MODE_SWITCHABLE)
                    && bw.min(bh) >= 8
                    && !is_compound
                    && ref_frame[1] != INTRA_FRAME
                {
                    let skip_gm = !force_int
                        && (y_mode == GLOBALMV || y_mode == GLOBAL_GLOBALMV)
                        && self.frame.global_motion.gm_type[ref_frame[0] as usize] > 1;
                    if !skip_gm {
                        let has_ov_u = mi_r > 0
                            && (0..bw4.min(self.mi_w - mi_c)).step_by(2).any(|dx| {
                                let c = ((mi_c + dx) | 1).min(self.mi_w - 1);
                                self.ref_frames[(mi_r - 1) * self.mi_w + c][0] > INTRA_FRAME
                            });
                        let has_ov_l = mi_c > 0
                            && (0..bh4.min(self.mi_h - mi_r)).step_by(2).any(|dy| {
                                let r = ((mi_r + dy) | 1).min(self.mi_h - 1);
                                self.ref_frames[r * self.mi_w + mi_c - 1][0] > INTRA_FRAME
                            });
                        if has_ov_u || has_ov_l {
                            let allow_warp = self
                                .frame
                                .flags
                                .get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_WARPED_MOTION);
                            let mut num_samples = 0usize;
                            let mut num_scanned = 0usize;
                            if allow_warp && !force_int {
                                let mut add_sample = |dr: isize, dc: isize| {
                                    if num_scanned >= 8 {
                                        return;
                                    }
                                    let mr = mi_r as isize + dr;
                                    let mc = mi_c as isize + dc;
                                    if mr < 0 || mc < 0 || (mr as usize) >= self.mi_h || (mc as usize) >= self.mi_w {
                                        return;
                                    }
                                    let idx = (mr as usize) * self.mi_w + (mc as usize);
                                    if !self.is_inters[idx] {
                                        return;
                                    }
                                    if self.ref_frames[idx][0] != ref_frame[0]
                                        || self.ref_frames[idx][1] != NONE_FRAME
                                    {
                                        return;
                                    }
                                    let csz = usize::from(self.mi_sizes[idx]);
                                    let cw4 = NUM_4X4_WIDE[csz];
                                    let ch4 = NUM_4X4_HIGH[csz];
                                    let cr = (mr as usize) & !(ch4 - 1);
                                    let cc = (mc as usize) & !(cw4 - 1);
                                    let cmv = self.mvs[cr * self.mi_w + cc][0];
                                    let thresh = (bw.max(bh) as i32).clamp(16, 112);
                                    let valid = (cmv[0] - mvs[0][0]).abs() + (cmv[1] - mvs[0][1]).abs() <= thresh;
                                    num_scanned += 1;
                                    if valid {
                                        num_samples += 1;
                                    }
                                };
                                let mut do_tl = true;
                                let mut do_tr = true;
                                if avail_u {
                                    let s0 = usize::from(self.mi_sizes[(mi_r - 1) * self.mi_w + mi_c]);
                                    let sw0 = NUM_4X4_WIDE[s0];
                                    if bw4 <= sw0 {
                                        let col_off = -((mi_c & (sw0 - 1)) as isize);
                                        if col_off < 0 {
                                            do_tl = false;
                                        }
                                        if col_off + sw0 as isize > bw4 as isize {
                                            do_tr = false;
                                        }
                                        add_sample(-1, 0);
                                    } else {
                                        let mut i = 0usize;
                                        let lim = bw4.min(self.mi_w - mi_c);
                                        while i < lim {
                                            let s = usize::from(self.mi_sizes[(mi_r - 1) * self.mi_w + mi_c + i]);
                                            let step = bw4.min(NUM_4X4_WIDE[s]);
                                            add_sample(-1, i as isize);
                                            i += step;
                                        }
                                    }
                                }
                                if avail_l {
                                    let s0 = usize::from(self.mi_sizes[mi_r * self.mi_w + (mi_c - 1)]);
                                    let sh0 = NUM_4X4_HIGH[s0];
                                    if bh4 <= sh0 {
                                        let row_off = -((mi_r & (sh0 - 1)) as isize);
                                        if row_off < 0 {
                                            do_tl = false;
                                        }
                                        add_sample(0, -1);
                                    } else {
                                        let mut i = 0usize;
                                        let lim = bh4.min(self.mi_h - mi_r);
                                        while i < lim {
                                            let s = usize::from(self.mi_sizes[(mi_r + i) * self.mi_w + (mi_c - 1)]);
                                            let step = bh4.min(NUM_4X4_HIGH[s]);
                                            add_sample(i as isize, -1);
                                            i += step;
                                        }
                                    }
                                }
                                if do_tl {
                                    add_sample(-1, -1);
                                }
                                if do_tr && bw4.max(bh4) <= 16 {
                                    add_sample(-1, bw4 as isize);
                                }
                                if num_samples == 0 && num_scanned > 0 {
                                    num_samples = 1;
                                }
                            }
                            if force_int || !allow_warp || num_samples == 0 {
                                if dec.read_symbol(&mut cdfs.use_obmc[bsize]) != 0 {
                                    motion_mode = MOTION_OBMC;
                                }
                            } else {
                                motion_mode = dec.read_symbol(&mut cdfs.motion_mode[bsize]) as u8;
                            }
                        }
                    }
                }

                // read_compound_type
                if !skip_mode {
                    if is_compound {
                        if self.enable_masked_compound {
                            let mut cg_ctx = 0usize;
                            if avail_u {
                                if !above_single {
                                    cg_ctx += usize::from(self.comp_group_idxs[(mi_r - 1) * self.mi_w + mi_c]);
                                } else if above_ref[0] == ALTREF_FRAME {
                                    cg_ctx += 3;
                                }
                            }
                            if avail_l {
                                if !left_single {
                                    cg_ctx += usize::from(self.comp_group_idxs[mi_r * self.mi_w + (mi_c - 1)]);
                                } else if left_ref[0] == ALTREF_FRAME {
                                    cg_ctx += 3;
                                }
                            }
                            comp_group_idx = dec.read_symbol(&mut cdfs.comp_group_idx[cg_ctx.min(5)]) as u8;
                        }
                        if comp_group_idx == 0 {
                            if self.enable_jnt_comp {
                                let fwd = self
                                    .relative_dist(
                                        self.frame.order_hints[ref_frame[0] as usize],
                                        self.frame.order_hint,
                                    )
                                    .abs();
                                let bck = self
                                    .relative_dist(
                                        self.frame.order_hints[ref_frame[1] as usize],
                                        self.frame.order_hint,
                                    )
                                    .abs();
                                let mut ci_ctx = if fwd == bck { 3usize } else { 0usize };
                                if avail_u {
                                    if !above_single {
                                        ci_ctx += usize::from(self.compound_idxs[(mi_r - 1) * self.mi_w + mi_c]);
                                    } else if above_ref[0] == ALTREF_FRAME {
                                        ci_ctx += 1;
                                    }
                                }
                                if avail_l {
                                    if !left_single {
                                        ci_ctx += usize::from(self.compound_idxs[mi_r * self.mi_w + (mi_c - 1)]);
                                    } else if left_ref[0] == ALTREF_FRAME {
                                        ci_ctx += 1;
                                    }
                                }
                                compound_idx = dec.read_symbol(&mut cdfs.compound_idx[ci_ctx.min(5)]) as u8;
                                compound_type = if compound_idx != 0 {
                                    COMPOUND_AVERAGE
                                } else {
                                    COMPOUND_DISTANCE
                                };
                            } else {
                                compound_type = COMPOUND_AVERAGE;
                            }
                        } else if WEDGE_BITS[bsize] == 0 {
                            compound_type = COMPOUND_DIFFWTD;
                        } else {
                            compound_type = if dec.read_symbol(&mut cdfs.compound_type[bsize]) == 0 {
                                COMPOUND_WEDGE
                            } else {
                                COMPOUND_DIFFWTD
                            };
                        }
                        if compound_type == COMPOUND_WEDGE {
                            _wedge_index = dec.read_symbol(&mut cdfs.wedge_index[bsize]);
                            _wedge_sign = dec.read_bool();
                        } else if compound_type == COMPOUND_DIFFWTD {
                            diffwtd_mask_type = dec.read_bool();
                        }
                    } else if interintra {
                        compound_type = if wedge_interintra {
                            COMPOUND_WEDGE
                        } else {
                            COMPOUND_INTRA
                        };
                    }
                }

                // interp_filter
                if self.frame.interpolation_filter == STD_VIDEO_AV1_INTERPOLATION_FILTER_SWITCHABLE {
                    let large = bw.min(bh) >= 8;
                    let needs_filt = !(skip_mode
                        || motion_mode == MOTION_LOCALWARP
                        || (large
                            && y_mode == GLOBALMV
                            && self.frame.global_motion.gm_type[ref_frame[0] as usize] != 1)
                        || (large
                            && y_mode == GLOBAL_GLOBALMV
                            && self.frame.global_motion.gm_type[ref_frame[0] as usize] != 1
                            && self.frame.global_motion.gm_type[ref_frame[1] as usize] != 1));
                    let dirs = if self.enable_dual_filter { 2 } else { 1 };
                    for dir in 0..dirs {
                        if needs_filt {
                            let mut ctx = ((dir & 1) * 2 + usize::from(is_compound)) * 4;
                            let mut left_t = 3usize;
                            let mut above_t = 3usize;
                            if avail_l
                                && (left_ref[0] == ref_frame[0] || left_ref[1] == ref_frame[0])
                            {
                                left_t = usize::from(self.interp_filters[mi_r * self.mi_w + mi_c - 1][dir]);
                            }
                            if avail_u
                                && (above_ref[0] == ref_frame[0] || above_ref[1] == ref_frame[0])
                            {
                                above_t = usize::from(self.interp_filters[(mi_r - 1) * self.mi_w + mi_c][dir]);
                            }
                            ctx += if left_t == above_t {
                                left_t
                            } else if left_t == 3 {
                                above_t
                            } else if above_t == 3 {
                                left_t
                            } else {
                                3
                            };
                            interp_filter[dir] = dec.read_symbol(&mut cdfs.interp_filter[ctx]) as u8;
                        } else {
                            interp_filter[dir] = STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP as u8;
                        }
                    }
                    if !self.enable_dual_filter {
                        interp_filter[1] = interp_filter[0];
                    }
                } else {
                    interp_filter = [self.frame.interpolation_filter as u8; 2];
                }
            }
        }

        // palette_tokens()
        let on_w = bw.min((self.mi_w - mi_c) * 4);
        let on_h = bh.min((self.mi_h - mi_r) * 4);
        let pal_map_y = if pal_size_y > 0 {
            Self::read_palette_map(dec, cdfs, false, pal_size_y, bw, bh, on_w, on_h)
        } else {
            Vec::new()
        };
        let pal_map_uv = if pal_size_uv > 0 {
            let uv_sx = usize::from(self.subsampling_x);
            let uv_sy = usize::from(self.subsampling_y);
            let pb = subsampled_size(bsize, uv_sx, uv_sy);
            let cbw = BLOCK_WIDTH[pb];
            let cbh = BLOCK_HEIGHT[pb];
            let con_w = (on_w >> uv_sx).max(4);
            let con_h = (on_h >> uv_sy).max(4);
            Self::read_palette_map(dec, cdfs, true, pal_size_uv, cbw, cbh, con_w, con_h)
        } else {
            Vec::new()
        };

        let lossless = self.lossless_array[seg_id];

        // read_block_tx_size() (§5.11.19)
        let block_tx_sz = if self.frame.tx_mode == STD_VIDEO_AV1_TX_MODE_SELECT
            && bsize > BLOCK_4X4
            && is_inter
            && !skip
            && !lossless
        {
            let max_tx = MAX_TX_SIZE_RECT[bsize];
            let tw4 = TX_WIDTH[max_tx] >> 2;
            let th4 = TX_HEIGHT[max_tx] >> 2;
            let mut last = max_tx;
            for r in (mi_r..mi_r + bh4).step_by(th4) {
                for c in (mi_c..mi_c + bw4).step_by(tw4) {
                    last = self.read_var_tx_size(dec, cdfs, mi_r, mi_c, bsize, r, c, max_tx, 0);
                }
            }
            last
        } else {
            let tx_sz = if lossless || self.frame.tx_mode == STD_VIDEO_AV1_TX_MODE_ONLY_4X4 {
                TX_4X4
            } else {
                let max_rect = MAX_TX_SIZE_RECT[bsize];
                let max_depth = MAX_TX_DEPTH[bsize];
                let mut t = max_rect;
                if bsize > BLOCK_4X4
                    && (!skip || !is_inter)
                    && self.frame.tx_mode == STD_VIDEO_AV1_TX_MODE_SELECT
                {
                    let max_tw = TX_WIDTH[max_rect];
                    let max_th = TX_HEIGHT[max_rect];
                    let above_w = if avail_u && self.is_inters[(mi_r - 1) * self.mi_w + mi_c] {
                        BLOCK_WIDTH[usize::from(self.mi_sizes[(mi_r - 1) * self.mi_w + mi_c])]
                    } else if avail_u {
                        self.get_above_tx_width(mi_r, mi_r, mi_c)
                    } else {
                        0
                    };
                    let left_h = if avail_l && self.is_inters[mi_r * self.mi_w + (mi_c - 1)] {
                        BLOCK_HEIGHT[usize::from(self.mi_sizes[mi_r * self.mi_w + (mi_c - 1)])]
                    } else if avail_l {
                        self.get_left_tx_height(mi_c, mi_r, mi_c)
                    } else {
                        0
                    };
                    let ctx = usize::from(above_w >= max_tw) + usize::from(left_h >= max_th);
                    let depth = match max_depth {
                        4 => dec.read_symbol(&mut cdfs.tx_64x64[ctx]),
                        3 => dec.read_symbol(&mut cdfs.tx_32x32[ctx]),
                        2 => dec.read_symbol(&mut cdfs.tx_16x16[ctx]),
                        _ => dec.read_symbol(&mut cdfs.tx_8x8[ctx]),
                    };
                    for _ in 0..depth {
                        t = SPLIT_TX_SIZE[t];
                    }
                }
                t
            };
            for r in mi_r..(mi_r + bh4).min(self.mi_h) {
                for c in mi_c..(mi_c + bw4).min(self.mi_w) {
                    self.inter_tx_sizes[r * self.mi_w + c] = tx_sz as u8;
                }
            }
            tx_sz
        };

        if skip {
            self.reset_block_context(mi_r, mi_c, bw4, bh4, has_chroma);
        }

        // Persist pre-prediction per-MI metadata
        let is_compound = ref_frame[1] > INTRA_FRAME;
        for r in mi_r..(mi_r + bh4).min(self.mi_h) {
            for c in mi_c..(mi_c + bw4).min(self.mi_w) {
                let idx = r * self.mi_w + c;
                self.y_modes[idx] = y_mode;
                if ref_frame[0] == INTRA_FRAME && has_chroma {
                    self.uv_modes[idx] = uv_mode;
                }
                self.ref_frames[idx] = ref_frame;
                if is_inter {
                    if !use_intrabc {
                        self.comp_group_idxs[idx] = comp_group_idx;
                        self.compound_idxs[idx] = compound_idx;
                    }
                    self.interp_filters[idx] = interp_filter;
                    self.mvs[idx][0] = mvs[0];
                    if is_compound {
                        self.mvs[idx][1] = mvs[1];
                    }
                }
            }
        }

        // Inter / IntraBC prediction (§5.11.33 compute_prediction)
        if is_inter {
            const II_WEIGHTS_1D: [i32; 32] = [
                60, 58, 56, 54, 52, 50, 48, 47, 45, 44, 42, 41, 39, 38, 37, 35, 34, 33, 32, 31,
                30, 29, 28, 27, 26, 25, 24, 23, 22, 22, 21, 20,
            ];
            let obmc_mask = |len: usize| -> &'static [i32] {
                match len {
                    2 => &[45, 64],
                    4 => &[39, 50, 59, 64],
                    8 => &[36, 42, 48, 53, 57, 61, 64, 64],
                    16 => &[
                        34, 37, 40, 43, 46, 49, 52, 54, 56, 58, 60, 61, 64, 64, 64, 64,
                    ],
                    _ => &[
                        33, 35, 36, 38, 40, 41, 43, 44, 45, 47, 48, 50, 51, 52, 53, 55, 56, 57,
                        58, 59, 60, 60, 61, 62, 64, 64, 64, 64, 64, 64, 64, 64,
                    ],
                }
            };
            let num_planes = if has_chroma { 3 } else { 1 };
            let is_interintra = ref_frame[1] == INTRA_FRAME;
            let inter_post_round = if self.bit_depth == 12 { 2u32 } else { 4u32 };
            let mut luma_diffwtd_mask: Vec<u8> = Vec::new();
            for plane in 0..num_planes {
                let (psx, psy) = self.plane_sub(plane);
                let plane_bsize = if plane == 0 {
                    bsize
                } else {
                    subsampled_size(bsize, psx, psy)
                };
                let pw = BLOCK_WIDTH[plane_bsize];
                let ph = BLOCK_HEIGHT[plane_bsize];
                let base_x = (mi_c >> psx) * 4;
                let base_y = (mi_r >> psy) * 4;
                let stride = self.tw >> psx;
                let buf_h = self.th >> psy;

                let mut intra_pred = Vec::new();
                if is_interintra {
                    let ii_mode = match interintra_mode {
                        0 => DC_PRED,
                        1 => V_PRED,
                        2 => H_PRED,
                        _ => SMOOTH_PRED,
                    };
                    let sb_mask = if self.use_128x128 { 31usize } else { 15usize };
                    let sb_r = (mi_r & sb_mask) >> psy;
                    let sb_c = (mi_c & sb_mask) >> psx;
                    let har = self.get_block_decoded(plane, sb_r as isize - 1, (sb_c + (pw >> 2)) as isize);
                    let hbl = self.get_block_decoded(plane, (sb_r + (ph >> 2)) as isize, sb_c as isize - 1);
                    let ft = self.intra_filter_type(
                        mi_r,
                        mi_c,
                        plane,
                        if plane == 0 { avail_u } else { avail_u_chroma },
                        if plane == 0 { avail_l } else { avail_l_chroma },
                    );
                    let buf = match plane {
                        0 => &mut self.y_buf,
                        1 => &mut self.u_buf,
                        _ => &mut self.v_buf,
                    };
                    predict_intra_plane(
                        buf,
                        stride,
                        stride - 1,
                        buf_h - 1,
                        base_x,
                        base_y,
                        (pw.trailing_zeros()) as usize,
                        (ph.trailing_zeros()) as usize,
                        if plane == 0 { avail_l } else { avail_l_chroma },
                        if plane == 0 { avail_u } else { avail_u_chroma },
                        har,
                        hbl,
                        ii_mode,
                        0,
                        false,
                        0,
                        self.enable_intra_edge_filter,
                        ft,
                        self.bit_depth,
                    );
                    intra_pred = vec![0i32; pw * ph];
                    for r in 0..ph {
                        if base_y + r >= buf_h { break; }
                        for c in 0..pw {
                            if base_x + c >= stride { break; }
                            intra_pred[r * pw + c] = i32::from(buf[(base_y + r) * stride + (base_x + c)]);
                        }
                    }
                }

                // AV1 §5.11.33 compute_prediction (handles sub-8x8 subsampled chroma & COMPOUND_DISTANCE)
                let mut pred_w = (bw >> psx).max(1);
                let mut pred_h = (bh >> psy).max(1);
                let mut cand_r0 = (mi_r >> psy) << psy;
                let mut cand_c0 = (mi_c >> psx) << psx;
                if plane > 0 && ((psx != 0 && bw < 8) || (psy != 0 && bh < 8)) {
                    let n4w_luma = (pw >> 2) << psx;
                    let n4h_luma = (ph >> 2) << psy;
                    let mut some_intra = false;
                    for rr in 0..n4h_luma {
                        for cc in 0..n4w_luma {
                            let r_idx = (cand_r0 + rr).min(self.mi_h - 1);
                            let c_idx = (cand_c0 + cc).min(self.mi_w - 1);
                            if self.ref_frames[r_idx * self.mi_w + c_idx][0] == INTRA_FRAME {
                                some_intra = true;
                            }
                        }
                    }
                    if some_intra {
                        pred_w = pw;
                        pred_h = ph;
                        cand_r0 = mi_r;
                        cand_c0 = mi_c;
                    }
                } else {
                    pred_w = pw;
                    pred_h = ph;
                }

                let mut sub_y_idx = 0usize;
                for sy in (0..ph).step_by(pred_h) {
                    let mut sub_x_idx = 0usize;
                    for sx in (0..pw).step_by(pred_w) {
                        let cr = (cand_r0 + sub_y_idx).min(self.mi_h - 1);
                        let cc = (cand_c0 + sub_x_idx).min(self.mi_w - 1);
                        let cidx = cr * self.mi_w + cc;
                        let c_refs = if plane > 0 && (pred_w < pw || pred_h < ph) {
                            self.ref_frames[cidx]
                        } else {
                            ref_frame
                        };
                        let c_mvs = if plane > 0 && (pred_w < pw || pred_h < ph) {
                            self.mvs[cidx]
                        } else {
                            mvs
                        };
                        let c_filt = if plane > 0 && (pred_w < pw || pred_h < ph) {
                            self.interp_filters[cidx]
                        } else {
                            interp_filter
                        };
                        let c_comp = c_refs[1] > INTRA_FRAME;
                        let mut preds = [vec![0i32; pred_w * pred_h], vec![0i32; pred_w * pred_h]];
                        let num_lists = 1 + usize::from(c_comp);
                        for list in 0..num_lists {
                            let mv_y_16 = (c_mvs[list][0] * 2) >> psy;
                            let mv_x_16 = (c_mvs[list][1] * 2) >> psx;
                            if use_intrabc {
                                let src_buf = match plane {
                                    0 => &self.y_buf,
                                    1 => &self.u_buf,
                                    _ => &self.v_buf,
                                };
                                inter_predict_block_u16(
                                    src_buf,
                                    stride,
                                    stride,
                                    buf_h,
                                    base_x + sx,
                                    base_y + sy,
                                    pred_w,
                                    pred_h,
                                    mv_x_16,
                                    mv_y_16,
                                    u32::from(c_filt[1]),
                                    u32::from(c_filt[0]),
                                    false,
                                    self.bit_depth,
                                    &mut preds[0],
                                );
                            } else {
                                let ref_name = (c_refs[list] - LAST_FRAME) as usize;
                                let ref_slot = usize::from(self.frame.ref_frame_idx[ref_name.min(6)]);
                                let ref_pic = self.refs[ref_slot].as_ref().ok_or_else(|| {
                                    format!("AV1 inter block references uninitialized reference buffer {ref_slot}")
                                })?;
                                let ref_stride = (ref_pic.mi_cols * 4) >> psx;
                                let ref_w = (ref_pic.width + psx) >> psx;
                                let ref_h = (ref_pic.height + psy) >> psy;
                                let gx = ((self.mi_c0 * 4) >> psx) + base_x + sx;
                                let gy = ((self.mi_r0 * 4) >> psy) + base_y + sy;
                                inter_predict_block_u16(
                                    &ref_pic.planes[plane],
                                    ref_stride,
                                    ref_w,
                                    ref_h,
                                    gx,
                                    gy,
                                    pred_w,
                                    pred_h,
                                    mv_x_16,
                                    mv_y_16,
                                    u32::from(c_filt[1]),
                                    u32::from(c_filt[0]),
                                    c_comp,
                                    self.bit_depth,
                                    &mut preds[list],
                                );
                            }
                        }

                        // Compute distance weights when COMPOUND_DISTANCE (§7.11.3.15)
                        let (fwd_w, bck_w) = if c_comp && compound_type == COMPOUND_DISTANCE {
                            const QDW: [[i32; 2]; 4] = [[2, 3], [2, 5], [2, 7], [1, 31]];
                            const QDL: [[i32; 2]; 4] = [[9, 7], [11, 5], [12, 4], [13, 3]];
                            let d1 = self
                                .relative_dist(
                                    self.frame.order_hints[c_refs[0] as usize],
                                    self.frame.order_hint,
                                )
                                .abs()
                                .clamp(0, 31);
                            let d0 = self
                                .relative_dist(
                                    self.frame.order_hints[c_refs[1] as usize],
                                    self.frame.order_hint,
                                )
                                .abs()
                                .clamp(0, 31);
                            let ord = usize::from(d0 <= d1);
                            if d0 == 0 || d1 == 0 {
                                (QDL[3][ord], QDL[3][1 - ord])
                            } else {
                                let mut idx = 3usize;
                                for i in 0..3 {
                                    let c0 = QDW[i][ord];
                                    let c1 = QDW[i][1 - ord];
                                    if (ord != 0 && d0 * c0 > d1 * c1) || (ord == 0 && d0 * c0 < d1 * c1) {
                                        idx = i;
                                        break;
                                    }
                                }
                                (QDL[idx][ord], QDL[idx][1 - ord])
                            }
                        } else {
                            (8, 8)
                        };

                        // Build luma difference-weighted mask for COMPOUND_DIFFWTD (§7.11.3.14)
                        if plane == 0 && c_comp && compound_type == COMPOUND_DIFFWTD {
                            luma_diffwtd_mask.resize(bw * bh, 32);
                            let diff_shift = u32::from(self.bit_depth - 8) + inter_post_round;
                            for r in 0..pred_h {
                                for c in 0..pred_w {
                                    let diff = (preds[0][r * pred_w + c] - preds[1][r * pred_w + c]).abs();
                                    let d = round2(diff, diff_shift);
                                    let m = (38 + d / 16).clamp(0, 64) as u8;
                                    luma_diffwtd_mask[(sy + r) * bw + (sx + c)] =
                                        if diffwtd_mask_type { 64 - m } else { m };
                                }
                            }
                        }

                        let ii_size_scale = 32 / bw.max(bh).max(1);
                        let ii_smooth_luma = |ly: usize, lx: usize| -> i32 {
                            match interintra_mode {
                                0 => 32,
                                1 => II_WEIGHTS_1D[(ly * ii_size_scale).min(31)],
                                2 => II_WEIGHTS_1D[(lx * ii_size_scale).min(31)],
                                _ => II_WEIGHTS_1D[(ly.min(lx) * ii_size_scale).min(31)],
                            }
                        };

                        let dst_buf = match plane {
                            0 => &mut self.y_buf,
                            1 => &mut self.u_buf,
                            _ => &mut self.v_buf,
                        };
                        for r in 0..pred_h {
                            if base_y + sy + r >= buf_h { break; }
                            for c in 0..pred_w {
                                if base_x + sx + c >= stride { break; }
                                let p0 = preds[0][r * pred_w + c];
                                let v = if c_comp {
                                    let p1 = preds[1][r * pred_w + c];
                                    if compound_type == COMPOUND_DIFFWTD && !luma_diffwtd_mask.is_empty() {
                                        let m = match (psx, psy) {
                                            (0, 0) => i32::from(luma_diffwtd_mask[(sy + r) * bw + (sx + c)]),
                                            (1, 0) => {
                                                let ly = (sy + r).min(bh - 1);
                                                let lx = ((sx + c) * 2).min(bw.saturating_sub(2));
                                                (i32::from(luma_diffwtd_mask[ly * bw + lx])
                                                    + i32::from(luma_diffwtd_mask[ly * bw + lx + 1])
                                                    + 1)
                                                    >> 1
                                            }
                                            _ => {
                                                let ly = ((sy + r) * 2).min(bh.saturating_sub(2));
                                                let lx = ((sx + c) * 2).min(bw.saturating_sub(2));
                                                let m00 = i32::from(luma_diffwtd_mask[ly * bw + lx]);
                                                let m01 = i32::from(luma_diffwtd_mask[ly * bw + lx + 1]);
                                                let m10 = i32::from(luma_diffwtd_mask[(ly + 1) * bw + lx]);
                                                let m11 = i32::from(luma_diffwtd_mask[(ly + 1) * bw + lx + 1]);
                                                (m00 + m01 + m10 + m11 + 2) >> 2
                                            }
                                        };
                                        clip1(
                                            round2(m * p0 + (64 - m) * p1, 6 + inter_post_round),
                                            self.bit_depth,
                                        )
                                    } else if fwd_w == 8 && bck_w == 8 {
                                        clip1(round2(p0 + p1, 1 + inter_post_round), self.bit_depth)
                                    } else {
                                        clip1(
                                            round2(fwd_w * p0 + bck_w * p1, 4 + inter_post_round),
                                            self.bit_depth,
                                        )
                                    }
                                } else if is_interintra {
                                    let m = match (psx, psy) {
                                        (0, 0) => ii_smooth_luma(sy + r, sx + c),
                                        (1, 0) => {
                                            let ly = sy + r;
                                            let lx = (sx + c) * 2;
                                            (ii_smooth_luma(ly, lx) + ii_smooth_luma(ly, lx + 1) + 1) >> 1
                                        }
                                        _ => {
                                            let ly = (sy + r) * 2;
                                            let lx = (sx + c) * 2;
                                            let m00 = ii_smooth_luma(ly, lx);
                                            let m01 = ii_smooth_luma(ly, lx + 1);
                                            let m10 = ii_smooth_luma(ly + 1, lx);
                                            let m11 = ii_smooth_luma(ly + 1, lx + 1);
                                            (m00 + m01 + m10 + m11 + 2) >> 2
                                        }
                                    };
                                    let intra_v = intra_pred[(sy + r) * pw + (sx + c)];
                                    clip1(((64 - m) * p0 + m * intra_v + 32) >> 6, self.bit_depth)
                                } else {
                                    clip1(p0, self.bit_depth)
                                };
                                dst_buf[(base_y + sy + r) * stride + (base_x + sx + c)] = v;
                            }
                        }
                        sub_x_idx += 1;
                    }
                    sub_y_idx += 1;
                }

                // AV1 §7.11.3.9 Overlapped Block Motion Compensation (MOTION_OBMC)
                if motion_mode == MOTION_OBMC && !is_compound && !is_interintra && !use_intrabc {
                    // Above overlap pass
                    let ov_h = (ph >> 1).min(32 >> psy);
                    if mi_r > 0 && ov_h >= 2 {
                        let mask = obmc_mask(ov_h);
                        let max_nb = (bw4 >> 1).clamp(1, 4);
                        let lim_c = bw4.min(self.mi_w - mi_c);
                        let mut dx = 0usize;
                        let mut nb_used = 0usize;
                        while dx < lim_c && nb_used < max_nb {
                            let col = mi_c + dx;
                            let base_sz = usize::from(self.mi_sizes[(mi_r - 1) * self.mi_w + col]);
                            let nb_bw4 = NUM_4X4_WIDE[base_sz];
                            let nb_col = if nb_bw4 == 1 {
                                (col | 1).min(self.mi_w - 1)
                            } else {
                                col
                            };
                            let nb_idx = (mi_r - 1) * self.mi_w + nb_col;
                            let step = nb_bw4.clamp(2, 16).min(bw4);
                            let nb_ref = self.ref_frames[nb_idx][0];
                            if nb_ref > INTRA_FRAME {
                                nb_used += 1;
                                let ref_name = (nb_ref - LAST_FRAME) as usize;
                                let ref_slot = usize::from(self.frame.ref_frame_idx[ref_name.min(6)]);
                                if let Some(ref_pic) = self.refs[ref_slot].as_ref() {
                                    let patch_w = ((step.min(lim_c - dx)) * 4) >> psx;
                                    if patch_w > 0 {
                                        let nb_mv = [
                                            self.clamp_mv_row(self.mvs[nb_idx][0][0], mi_r, bh4, 128),
                                            self.clamp_mv_col(self.mvs[nb_idx][0][1], mi_c, bw4, 128),
                                        ];
                                        let mv_y_16 = (nb_mv[0] * 2) >> psy;
                                        let mv_x_16 = (nb_mv[1] * 2) >> psx;
                                        let ref_stride = (ref_pic.mi_cols * 4) >> psx;
                                        let ref_w = (ref_pic.width + psx) >> psx;
                                        let ref_h = (ref_pic.height + psy) >> psy;
                                        let px_off = (dx * 4) >> psx;
                                        let gx = ((self.mi_c0 * 4) >> psx) + base_x + px_off;
                                        let gy = ((self.mi_r0 * 4) >> psy) + base_y;
                                        let mut ov_pred = vec![0i32; patch_w * ov_h];
                                        inter_predict_block_u16(
                                            &ref_pic.planes[plane],
                                            ref_stride,
                                            ref_w,
                                            ref_h,
                                            gx,
                                            gy,
                                            patch_w,
                                            ov_h,
                                            mv_x_16,
                                            mv_y_16,
                                            STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
                                            STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
                                            false,
                                            self.bit_depth,
                                            &mut ov_pred,
                                        );
                                        let dst_buf = match plane {
                                            0 => &mut self.y_buf,
                                            1 => &mut self.u_buf,
                                            _ => &mut self.v_buf,
                                        };
                                        for r in 0..ov_h {
                                            if base_y + r >= buf_h {
                                                break;
                                            }
                                            let m = mask[r];
                                            for c in 0..patch_w {
                                                if base_x + px_off + c >= stride {
                                                    break;
                                                }
                                                let pos = (base_y + r) * stride + (base_x + px_off + c);
                                                let cur = i32::from(dst_buf[pos]);
                                                let ov = ov_pred[r * patch_w + c];
                                                dst_buf[pos] = clip1(
                                                    (m * cur + (64 - m) * ov + 32) >> 6,
                                                    self.bit_depth,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            dx += step;
                        }
                    }

                    // Left overlap pass
                    let ov_w = (pw >> 1).min(32 >> psx);
                    if mi_c > 0 && ov_w >= 2 {
                        let mask = obmc_mask(ov_w);
                        let max_nb = (bh4 >> 1).clamp(1, 4);
                        let lim_r = bh4.min(self.mi_h - mi_r);
                        let mut dy = 0usize;
                        let mut nb_used = 0usize;
                        while dy < lim_r && nb_used < max_nb {
                            let row = mi_r + dy;
                            let base_sz = usize::from(self.mi_sizes[row * self.mi_w + (mi_c - 1)]);
                            let nb_bh4 = NUM_4X4_HIGH[base_sz];
                            let nb_row = if nb_bh4 == 1 {
                                (row | 1).min(self.mi_h - 1)
                            } else {
                                row
                            };
                            let nb_idx = nb_row * self.mi_w + (mi_c - 1);
                            let step = nb_bh4.clamp(2, 16).min(bh4);
                            let nb_ref = self.ref_frames[nb_idx][0];
                            if nb_ref > INTRA_FRAME {
                                nb_used += 1;
                                let ref_name = (nb_ref - LAST_FRAME) as usize;
                                let ref_slot = usize::from(self.frame.ref_frame_idx[ref_name.min(6)]);
                                if let Some(ref_pic) = self.refs[ref_slot].as_ref() {
                                    let patch_h = ((step.min(lim_r - dy)) * 4) >> psy;
                                    if patch_h > 0 {
                                        let nb_mv = [
                                            self.clamp_mv_row(self.mvs[nb_idx][0][0], mi_r, bh4, 128),
                                            self.clamp_mv_col(self.mvs[nb_idx][0][1], mi_c, bw4, 128),
                                        ];
                                        let mv_y_16 = (nb_mv[0] * 2) >> psy;
                                        let mv_x_16 = (nb_mv[1] * 2) >> psx;
                                        let ref_stride = (ref_pic.mi_cols * 4) >> psx;
                                        let ref_w = (ref_pic.width + psx) >> psx;
                                        let ref_h = (ref_pic.height + psy) >> psy;
                                        let py_off = (dy * 4) >> psy;
                                        let gx = ((self.mi_c0 * 4) >> psx) + base_x;
                                        let gy = ((self.mi_r0 * 4) >> psy) + base_y + py_off;
                                        let mut ov_pred = vec![0i32; ov_w * patch_h];
                                        inter_predict_block_u16(
                                            &ref_pic.planes[plane],
                                            ref_stride,
                                            ref_w,
                                            ref_h,
                                            gx,
                                            gy,
                                            ov_w,
                                            patch_h,
                                            mv_x_16,
                                            mv_y_16,
                                            STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
                                            STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
                                            false,
                                            self.bit_depth,
                                            &mut ov_pred,
                                        );
                                        let dst_buf = match plane {
                                            0 => &mut self.y_buf,
                                            1 => &mut self.u_buf,
                                            _ => &mut self.v_buf,
                                        };
                                        for r in 0..patch_h {
                                            if base_y + py_off + r >= buf_h {
                                                break;
                                            }
                                            for c in 0..ov_w {
                                                if base_x + c >= stride {
                                                    break;
                                                }
                                                let m = mask[c];
                                                let pos = (base_y + py_off + r) * stride + (base_x + c);
                                                let cur = i32::from(dst_buf[pos]);
                                                let ov = ov_pred[r * ov_w + c];
                                                dst_buf[pos] = clip1(
                                                    (m * cur + (64 - m) * ov + 32) >> 6,
                                                    self.bit_depth,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                            dy += step;
                        }
                    }
                }
            }
        }

        // Residual decoding (§5.11.34)
        let w_chunks = (bw >> 6).max(1);
        let h_chunks = (bh >> 6).max(1);
        let chunk_bsize = if w_chunks > 1 || h_chunks > 1 {
            BLOCK_64X64
        } else {
            bsize
        };
        let mut max_luma_w = 0usize;
        let mut max_luma_h = 0usize;
        let num_planes = if has_chroma { 3 } else { 1 };

        for cy in 0..h_chunks {
            for cx in 0..w_chunks {
                let r_chunk = mi_r + (cy << 4);
                let c_chunk = mi_c + (cx << 4);
                for plane in 0..num_planes {
                    let (psx, psy) = self.plane_sub(plane);
                    let tx_sz = if lossless {
                        TX_4X4
                    } else {
                        get_plane_tx_size(bsize, plane, block_tx_sz, psx, psy)
                    };
                    let step_x = TX_WIDTH[tx_sz] >> 2;
                    let step_y = TX_HEIGHT[tx_sz] >> 2;
                    let plane_sz = if plane == 0 {
                        chunk_bsize
                    } else {
                        subsampled_size(chunk_bsize, psx, psy)
                    };
                    let n4w = NUM_4X4_WIDE[plane_sz];
                    let n4h = NUM_4X4_HIGH[plane_sz];
                    let base_x_chunk = (c_chunk >> psx) * 4;
                    let base_y_chunk = (r_chunk >> psy) * 4;
                    if is_inter && !lossless && plane == 0 {
                        self.decode_transform_tree(
                            dec,
                            cdfs,
                            mi_r,
                            mi_c,
                            bsize,
                            base_x_chunk,
                            base_y_chunk,
                            n4w * 4,
                            n4h * 4,
                            avail_l,
                            avail_u,
                            skip,
                            lossless,
                            seg_id,
                            y_mode,
                            uv_mode,
                            &mut max_luma_w,
                            &mut max_luma_h,
                        );
                    } else {
                        let base_x_blk = (mi_c >> psx) * 4;
                        let base_y_blk = (mi_r >> psy) * 4;
                        let avail_l_p = if plane == 0 { avail_l } else { avail_l_chroma };
                        let avail_u_p = if plane == 0 { avail_u } else { avail_u_chroma };
                        for y in (0..n4h).step_by(step_y) {
                            for x in (0..n4w).step_by(step_x) {
                                self.decode_transform_block(
                                    dec,
                                    cdfs,
                                    plane,
                                    mi_r,
                                    mi_c,
                                    bsize,
                                    base_x_blk,
                                    base_y_blk,
                                    tx_sz,
                                    x + ((cx << 4) >> psx),
                                    y + ((cy << 4) >> psy),
                                    avail_l_p,
                                    avail_u_p,
                                    is_inter,
                                    skip,
                                    lossless,
                                    seg_id,
                                    y_mode,
                                    uv_mode,
                                    angle_delta_y,
                                    angle_delta_uv,
                                    use_filter_intra,
                                    filter_intra_mode,
                                    cfl_alpha_u,
                                    cfl_alpha_v,
                                    pal_size_y,
                                    &pal_y,
                                    &pal_map_y,
                                    pal_size_uv,
                                    &pal_u,
                                    &pal_v,
                                    &pal_map_uv,
                                    &mut max_luma_w,
                                    &mut max_luma_h,
                                );
                            }
                        }
                    }
                }
            }
        }

        // Persist post-residual per-MI metadata
        for r in mi_r..(mi_r + bh4).min(self.mi_h) {
            for c in mi_c..(mi_c + bw4).min(self.mi_w) {
                let idx = r * self.mi_w + c;
                self.is_inters[idx] = is_inter;
                self.skip_modes[idx] = skip_mode;
                self.skips[idx] = skip;
                self.mi_sizes[idx] = bsize as u8;
                self.segment_ids[idx] = seg_id as u8;
                self.palette_sizes[0][idx] = pal_size_y as u8;
                self.palette_sizes[1][idx] = pal_size_uv as u8;
                if pal_size_y > 0 {
                    self.palette_colors[0][idx] = pal_y;
                }
                if pal_size_uv > 0 {
                    self.palette_colors[1][idx] = pal_u;
                }
                self.delta_lfs[idx] = self.current_delta_lf;
            }
        }
        Ok(())
    }

    /// Full AV1 §5.11.4 partition tree decoding (including `BLOCK_8X8` and all
    /// extended partitions `HORZ_A`, `HORZ_B`, `VERT_A`, `VERT_B`, `HORZ_4`, `VERT_4`).
    fn decode_partition(
        &mut self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        mi_r: usize,
        mi_c: usize,
        bsize: usize,
    ) -> Result<(), String> {
        if mi_r >= self.mi_h || mi_c >= self.mi_w {
            return Ok(());
        }
        if bsize == BLOCK_4X4 {
            return self.decode_block(dec, cdfs, mi_r, mi_c, BLOCK_4X4);
        }
        let num4x4 = NUM_4X4_WIDE[bsize];
        let half = num4x4 >> 1;
        let quarter = half >> 1;
        let has_rows = mi_r + half < self.mi_h;
        let has_cols = mi_c + half < self.mi_w;

        let bsl = MI_WIDTH_LOG2[bsize];
        let above = mi_r > 0 && MI_WIDTH_LOG2[usize::from(self.mi_sizes[(mi_r - 1) * self.mi_w + mi_c])] < bsl;
        let left = mi_c > 0 && MI_HEIGHT_LOG2[usize::from(self.mi_sizes[mi_r * self.mi_w + (mi_c - 1)])] < bsl;
        let pctx = usize::from(left) * 2 + usize::from(above);

        let part = if has_rows && has_cols {
            let cdf: &mut [u16] = match bsize {
                BLOCK_128X128 => &mut cdfs.partition_w128[pctx],
                BLOCK_64X64 => &mut cdfs.partition_w64[pctx],
                BLOCK_32X32 => &mut cdfs.partition_w32[pctx],
                BLOCK_16X16 => &mut cdfs.partition_w16[pctx],
                _ => &mut cdfs.partition_w8[pctx],
            };
            dec.read_symbol(cdf)
        } else if has_cols {
            let base_cdf: &[u16] = match bsize {
                BLOCK_128X128 => &cdfs.partition_w128[pctx],
                BLOCK_64X64 => &cdfs.partition_w64[pctx],
                BLOCK_32X32 => &cdfs.partition_w32[pctx],
                BLOCK_16X16 => &cdfs.partition_w16[pctx],
                _ => &cdfs.partition_w8[pctx],
            };
            let mut edge = partition_edge_cdf(base_cdf, true, bsize);
            let prev = dec.disable_cdf_update;
            dec.disable_cdf_update = true;
            let sym = dec.read_symbol(&mut edge);
            dec.disable_cdf_update = prev;
            if sym == 0 { PARTITION_HORZ } else { PARTITION_SPLIT }
        } else if has_rows {
            let base_cdf: &[u16] = match bsize {
                BLOCK_128X128 => &cdfs.partition_w128[pctx],
                BLOCK_64X64 => &cdfs.partition_w64[pctx],
                BLOCK_32X32 => &cdfs.partition_w32[pctx],
                BLOCK_16X16 => &cdfs.partition_w16[pctx],
                _ => &cdfs.partition_w8[pctx],
            };
            let mut edge = partition_edge_cdf(base_cdf, false, bsize);
            let prev = dec.disable_cdf_update;
            dec.disable_cdf_update = true;
            let sym = dec.read_symbol(&mut edge);
            dec.disable_cdf_update = prev;
            if sym == 0 { PARTITION_VERT } else { PARTITION_SPLIT }
        } else {
            PARTITION_SPLIT
        };

        let (sub_size, split_size) = partition_subsize(part, bsize);
        #[cfg(test)]
        if part < 10 {
            TEST_PART_COUNTS[part].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        match part {
            PARTITION_NONE => self.decode_block(dec, cdfs, mi_r, mi_c, sub_size),
            PARTITION_HORZ => {
                self.decode_block(dec, cdfs, mi_r, mi_c, sub_size)?;
                if has_rows {
                    self.decode_block(dec, cdfs, mi_r + half, mi_c, sub_size)?;
                }
                Ok(())
            }
            PARTITION_VERT => {
                self.decode_block(dec, cdfs, mi_r, mi_c, sub_size)?;
                if has_cols {
                    self.decode_block(dec, cdfs, mi_r, mi_c + half, sub_size)?;
                }
                Ok(())
            }
            PARTITION_SPLIT => {
                self.decode_partition(dec, cdfs, mi_r, mi_c, sub_size)?;
                self.decode_partition(dec, cdfs, mi_r, mi_c + half, sub_size)?;
                self.decode_partition(dec, cdfs, mi_r + half, mi_c, sub_size)?;
                self.decode_partition(dec, cdfs, mi_r + half, mi_c + half, sub_size)
            }
            PARTITION_HORZ_A => {
                self.decode_block(dec, cdfs, mi_r, mi_c, split_size)?;
                self.decode_block(dec, cdfs, mi_r, mi_c + half, split_size)?;
                self.decode_block(dec, cdfs, mi_r + half, mi_c, sub_size)
            }
            PARTITION_HORZ_B => {
                self.decode_block(dec, cdfs, mi_r, mi_c, sub_size)?;
                self.decode_block(dec, cdfs, mi_r + half, mi_c, split_size)?;
                self.decode_block(dec, cdfs, mi_r + half, mi_c + half, split_size)
            }
            PARTITION_VERT_A => {
                self.decode_block(dec, cdfs, mi_r, mi_c, split_size)?;
                self.decode_block(dec, cdfs, mi_r + half, mi_c, split_size)?;
                self.decode_block(dec, cdfs, mi_r, mi_c + half, sub_size)
            }
            PARTITION_VERT_B => {
                self.decode_block(dec, cdfs, mi_r, mi_c, sub_size)?;
                self.decode_block(dec, cdfs, mi_r, mi_c + half, split_size)?;
                self.decode_block(dec, cdfs, mi_r + half, mi_c + half, split_size)
            }
            PARTITION_HORZ_4 => {
                self.decode_block(dec, cdfs, mi_r, mi_c, sub_size)?;
                self.decode_block(dec, cdfs, mi_r + quarter, mi_c, sub_size)?;
                self.decode_block(dec, cdfs, mi_r + quarter * 2, mi_c, sub_size)?;
                if mi_r + quarter * 3 < self.mi_h {
                    self.decode_block(dec, cdfs, mi_r + quarter * 3, mi_c, sub_size)?;
                }
                Ok(())
            }
            PARTITION_VERT_4 => {
                self.decode_block(dec, cdfs, mi_r, mi_c, sub_size)?;
                self.decode_block(dec, cdfs, mi_r, mi_c + quarter, sub_size)?;
                self.decode_block(dec, cdfs, mi_r, mi_c + quarter * 2, sub_size)?;
                if mi_c + quarter * 3 < self.mi_w {
                    self.decode_block(dec, cdfs, mi_r, mi_c + quarter * 3, sub_size)?;
                }
                Ok(())
            }
            _ => Err(format!("Invalid AV1 partition symbol {part}")),
        }
    }
}

// ---------------------------------------------------------------------------
// Public Pure-Rust Multicore Software AV1 Decoder
// ---------------------------------------------------------------------------

#[cfg(test)]
static TEST_PART_COUNTS: [std::sync::atomic::AtomicUsize; 10] = [
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
    std::sync::atomic::AtomicUsize::new(0),
];

/// Pure-Rust multicore CPU AV1 decoder supporting Main Profile 8-bit/10-bit
/// 4:2:0 streams, multi-tile parallel decoding via `ComputeTopology`, 8-slot
/// reference buffer & CDF management, and `show_existing_frame`.
pub struct SoftwareAv1Decoder {
    parser: Av1DecodeParser,
    refs: [Option<Arc<InternalAv1Frame>>; STD_VIDEO_AV1_NUM_REF_FRAMES],
    refs_cdfs: [Option<Arc<TileCdfs>>; STD_VIDEO_AV1_NUM_REF_FRAMES],
    topology: ComputeTopology,
    last_tile_workers: usize,
    last_tile_count: usize,
}

impl SoftwareAv1Decoder {
    /// Open from an ISO/IEC 14496-15 `av1C` configuration record.
    pub fn from_av1c(av1c: &[u8]) -> Result<Self, String> {
        let seq = parse_av1c_sequence_header(av1c)?;
        Self::from_sequence(seq)
    }

    /// Open from an AV1 OBU byte stream carrying `OBU_SEQUENCE_HEADER`.
    pub fn from_sequence_obu(obu: &[u8]) -> Result<Self, String> {
        let seq = parse_av1_sequence_header_for_decode(obu)?;
        Self::from_sequence(seq)
    }

    /// Open from an already-parsed [`Av1DecodeSequence`] using the active
    /// runtime `MemoryPolicy` (Standard / Performance / uncapped YOLO).
    pub fn from_sequence(seq: Av1DecodeSequence) -> Result<Self, String> {
        let shared = disc_library::memory_budget::effective_config()
            .to_policy(disc_library::memory_budget::measure_cached());
        let policy = match shared.mode {
            disc_library::memory_budget::ResourceMode::Standard => super::types::MemoryPolicy::Standard,
            disc_library::memory_budget::ResourceMode::Performance => super::types::MemoryPolicy::Performance,
            disc_library::memory_budget::ResourceMode::Yolo => super::types::MemoryPolicy::Yolo,
        };
        let ceiling_override = if policy == super::types::MemoryPolicy::Yolo {
            None
        } else {
            Some(shared.system_ceiling())
        };
        let mut topology = ComputeTopology::discover_with_memory(
            shared.capacity.system_total,
            ceiling_override,
            policy,
            false,
        );
        topology.memory.unified_memory = shared.capacity.unified;
        Self::from_sequence_with_topology(seq, topology)
    }

    /// Open from an already-parsed [`Av1DecodeSequence`] with an explicit
    /// `ComputeTopology` / `MemoryPolicy` budget.
    pub fn from_sequence_with_topology(
        seq: Av1DecodeSequence,
        topology: ComputeTopology,
    ) -> Result<Self, String> {
        if seq.header.sequence_header.seq_profile > STD_VIDEO_AV1_PROFILE_PROFESSIONAL {
            return Err(format!(
                "Pure-Rust AV1 decoder does not support AV1 profile {}",
                seq.header.sequence_header.seq_profile
            ));
        }
        if !matches!(seq.bit_depth, 8 | 10 | 12) {
            return Err(format!(
                "Pure-Rust AV1 decoder supports 8/10/12-bit streams (got {}-bit)",
                seq.bit_depth
            ));
        }
        if !seq.mono_chrome && !seq.subsampling_x && seq.subsampling_y {
            return Err("AV1 does not define 4:4:0 chroma subsampling".into());
        }
        let working_bytes = seq.estimated_decode_working_bytes()?;
        if !topology.memory.allows(working_bytes) {
            return Err(format!(
                "AV1 sequence {}x{} requires ~{} MiB working memory, exceeding active {:?} memory budget ({} MiB); raise the memory budget or switch to Performance/YOLO mode",
                seq.width,
                seq.height,
                working_bytes / (1024 * 1024),
                topology.memory.policy,
                topology.memory.resident_ceiling_bytes / (1024 * 1024),
            ));
        }
        Ok(Self {
            parser: Av1DecodeParser::new(seq),
            refs: std::array::from_fn(|_| None),
            refs_cdfs: std::array::from_fn(|_| None),
            topology,
            last_tile_workers: 1,
            last_tile_count: 0,
        })
    }

    pub fn sequence(&self) -> &Av1DecodeSequence {
        self.parser.sequence()
    }

    pub fn width(&self) -> usize {
        self.parser.sequence().width as usize
    }

    pub fn height(&self) -> usize {
        self.parser.sequence().height as usize
    }

    /// Worker count used for tile-parallel CPU decode on the most recent frame.
    pub fn last_tile_workers(&self) -> usize {
        self.last_tile_workers
    }

    /// Tile count decoded on the most recent coded frame.
    pub fn last_tile_count(&self) -> usize {
        self.last_tile_count
    }

    /// Decode one AV1 temporal unit and return every displayed frame in order.
    pub fn decode_temporal_unit(
        &mut self,
        temporal_unit: &[u8],
    ) -> Result<Vec<DecodedYuvFrame>, String> {
        let parsed_frames = self.parser.parse_temporal_unit(temporal_unit)?;
        let mut out = Vec::new();
        for parsed in parsed_frames {
            match parsed {
                Av1ParsedFrame::ShowExisting {
                    frame_to_show_map_idx,
                    refresh_key_frame,
                } => {
                    let ref_arc = self.refs[frame_to_show_map_idx]
                        .as_ref()
                        .ok_or_else(|| {
                            format!(
                                "AV1 show_existing_frame references empty slot {frame_to_show_map_idx}"
                            )
                        })?
                        .clone();
                    if refresh_key_frame {
                        // AV1 §5.9.2 / §7.20: displaying a KEY_FRAME via show_existing_frame
                        // refreshes all eight reference buffers and saved CDFs from that slot.
                        let ref_cdf = self.refs_cdfs[frame_to_show_map_idx].clone();
                        for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
                            self.refs[r] = Some(Arc::clone(&ref_arc));
                            self.refs_cdfs[r] = ref_cdf.clone();
                        }
                    }
                    out.push(ref_arc.to_decoded_yuv()?);
                }
                Av1ParsedFrame::Coded(coded) => {
                    let (internal, end_cdfs) = self.decode_coded_frame(&coded)?;
                    let internal_arc = Arc::new(internal);
                    let end_cdfs_arc = end_cdfs.map(|c| Arc::new(*c));
                    if coded.refresh_frame_flags != 0 {
                        for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
                            if (coded.refresh_frame_flags & (1u8 << r)) != 0 {
                                self.refs[r] = Some(Arc::clone(&internal_arc));
                                if let Some(ref c) = end_cdfs_arc {
                                    self.refs_cdfs[r] = Some(Arc::clone(c));
                                }
                            }
                        }
                    }
                    if coded.show_frame {
                        out.push(internal_arc.to_decoded_yuv()?);
                    }
                }
            }
        }
        Ok(out)
    }

    fn decode_coded_frame(
        &mut self,
        coded: &Av1CodedFrame,
    ) -> Result<(InternalAv1Frame, Option<Box<TileCdfs>>), String> {
        if coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::USE_SUPERRES)
        {
            return Err("Pure-Rust AV1 decoder does not support super-resolution frames".into());
        }
        if coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::APPLY_GRAIN)
        {
            return Err("Pure-Rust AV1 decoder does not support CPU film-grain synthesis".into());
        }

        let seq = self.parser.sequence();
        let working_bytes = estimate_av1_frame_working_bytes_with_subsampling(
            coded.frame_width,
            coded.frame_height,
            seq.mono_chrome,
            seq.subsampling_x,
            seq.subsampling_y,
        )?;
        if !self.topology.memory.allows(working_bytes) {
            return Err(format!(
                "AV1 frame {}x{} requires ~{} MiB working memory, exceeding active {:?} memory budget ({} MiB)",
                coded.frame_width,
                coded.frame_height,
                working_bytes / (1024 * 1024),
                self.topology.memory.policy,
                self.topology.memory.resident_ceiling_bytes / (1024 * 1024),
            ));
        }
        let seq_flags = seq.header.sequence_header.flags;
        let w = coded.frame_width as usize;
        let h = coded.frame_height as usize;
        let mi_cols = coded.mi_cols as usize;
        let mi_rows = coded.mi_rows as usize;
        let tile_cols = usize::from(coded.tile_info.tile_cols);
        let tile_rows = usize::from(coded.tile_info.tile_rows);
        let num_tiles = tile_cols * tile_rows;
        if coded.tile_offsets.len() != num_tiles || coded.tile_sizes.len() != num_tiles {
            return Err("AV1 frame tile offset/size metadata mismatch".into());
        }

        let bit_depth = seq.bit_depth;
        let subsampling_x = seq.subsampling_x;
        let subsampling_y = seq.subsampling_y;
        let mono_chrome = seq.mono_chrome;
        let sx = usize::from(subsampling_x);
        let sy = usize::from(subsampling_y);
        let use_128x128 = seq.use_128x128_superblock();
        let enable_order_hint = seq.enable_order_hint();
        let order_hint_bits = if enable_order_hint {
            seq.header.sequence_header.order_hint_bits_minus_1 + 1
        } else {
            0
        };
        let sb_bsize = if use_128x128 { BLOCK_128X128 } else { BLOCK_64X64 };
        let sb_mi = if use_128x128 { 32usize } else { 16usize };
        let disable_cdf = coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::DISABLE_CDF_UPDATE);
        let disable_frame_end_cdf = coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::DISABLE_FRAME_END_UPDATE_CDF);
        let ctx_update_tile_id = usize::from(coded.tile_info.context_update_tile_id);

        // Initial tile CDFs from primary_ref_frame or normative defaults (AV1 §5.11.2)
        let init_cdfs: Box<TileCdfs> = if coded.primary_ref_frame != STD_VIDEO_AV1_PRIMARY_REF_NONE {
            let slot = usize::from(coded.ref_frame_idx[usize::from(coded.primary_ref_frame).min(6)]);
            self.refs_cdfs[slot]
                .as_deref()
                .cloned()
                .map(Box::new)
                .unwrap_or_else(|| Box::new(TileCdfs::default_for_q(coded.quantization.base_q_idx)))
        } else {
            Box::new(TileCdfs::default_for_q(coded.quantization.base_q_idx))
        };

        // Segmentation pre-computed tables
        let seg_enabled = coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_ENABLED);
        let mut seg_id_pre_skip = false;
        let mut last_active_seg_id = 0usize;
        let mut lossless_array = [false; 8];
        for i in 0..8 {
            if seg_enabled {
                for j in 0..8 {
                    if (coded.segmentation.feature_enabled[i] & (1u8 << j)) != 0 {
                        last_active_seg_id = i;
                        if j >= 5 {
                            seg_id_pre_skip = true;
                        }
                    }
                }
            }
            let mut q = i32::from(coded.quantization.base_q_idx);
            if seg_enabled && (coded.segmentation.feature_enabled[i] & 1) != 0 {
                q = (q + i32::from(coded.segmentation.feature_data[i][0])).clamp(0, 255);
            }
            lossless_array[i] = q == 0
                && coded.quantization.delta_qy_dc == 0
                && coded.quantization.delta_qu_dc == 0
                && coded.quantization.delta_qu_ac == 0
                && coded.quantization.delta_qv_dc == 0
                && coded.quantization.delta_qv_ac == 0;
        }
        let prev_seg_ids: Option<&[u8]> = if coded.primary_ref_frame != STD_VIDEO_AV1_PRIMARY_REF_NONE {
            let slot = usize::from(coded.ref_frame_idx[usize::from(coded.primary_ref_frame).min(6)]);
            self.refs[slot].as_ref().map(|r| r.segment_ids.as_slice())
        } else {
            None
        };

        let mut lr_state = FrameLrState::try_new(
            &coded.loop_restoration,
            w,
            h,
            subsampling_x,
            subsampling_y,
            mono_chrome,
        )?;

        // AV1 §7.9 motion_field_estimation() when use_ref_frame_mvs == 1
        let mf_w8 = mi_cols >> 1;
        let mf_h8 = mi_rows >> 1;
        let mut mf_mvs: Vec<[i32; 2]> = Vec::new();
        if coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::USE_REF_FRAME_MVS)
            && !coded.is_intra()
            && mf_w8 > 0
            && mf_h8 > 0
        {
            const DIV_MULT: [i32; 32] = [
                0, 16384, 8192, 5461, 4096, 3276, 2730, 2340, 2048, 1820, 1638, 1489, 1365, 1260,
                1170, 1092, 1024, 963, 910, 862, 819, 780, 744, 712, 682, 655, 630, 606, 585, 564,
                546, 528,
            ];
            let rel_dist = |a: u8, b: u8| -> i32 {
                if !enable_order_hint || order_hint_bits == 0 {
                    return 0;
                }
                let mut d = i32::from(a) - i32::from(b);
                let m = 1i32 << (order_hint_bits - 1);
                d = (d & (m - 1)) - (d & m);
                d
            };
            let stride_ref = checked_mul_usize(mf_w8, mf_h8, "AV1 motion field grid")?;
            let mf_total = checked_mul_usize(8, stride_ref, "AV1 motion field refs")?;
            mf_mvs = try_vec_filled([-32768i32, -32768i32], mf_total, "AV1 motion field MVs")?;

            let mut project_ref = |src: usize, dst_sign: i32| -> bool {
                let src_slot = usize::from(coded.ref_frame_idx[src - 1]);
                let Some(src_pic) = self.refs[src_slot].as_ref() else {
                    return false;
                };
                if src_pic.mi_rows != mi_rows
                    || src_pic.mi_cols != mi_cols
                    || src_pic.frame_type == STD_VIDEO_AV1_FRAME_TYPE_KEY
                    || src_pic.frame_type == STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY
                {
                    return false;
                }
                let get_mv_proj = |mv: [i32; 2], num: i32, den: i32| -> [i32; 2] {
                    let cd = den.clamp(0, 31) as usize;
                    let cn = num.clamp(-31, 31);
                    let mut out = [0i32; 2];
                    for k in 0..2 {
                        let sc = round2_signed(mv[k] * cn * DIV_MULT[cd], 14);
                        out[k] = sc.clamp(-(1 << 14) + 1, (1 << 14) - 1);
                    }
                    out
                };
                let project_coord = |v8: i32, delta: i32, max8: i32, max_off8: i32| -> Option<usize> {
                    let base8 = (v8 >> 3) << 3;
                    let off8 = if delta >= 0 {
                        delta >> 6
                    } else {
                        -((-delta) >> 6)
                    };
                    let nv = v8 + dst_sign * off8;
                    if nv < 0 || nv >= max8 || nv < base8 - max_off8 || nv >= base8 + 8 + max_off8 {
                        None
                    } else {
                        Some(nv as usize)
                    }
                };
                let ref_to_cur = rel_dist(coded.order_hints[src], coded.order_hint);
                for y8 in 0..mf_h8 {
                    for x8 in 0..mf_w8 {
                        let row = 2 * y8 + 1;
                        let col = 2 * x8 + 1;
                        let idx = row * mi_cols + col;
                        let src_ref = src_pic.saved_ref_frames[idx];
                        if src_ref > INTRA_FRAME {
                            let ref_off = rel_dist(
                                coded.order_hints[src],
                                src_pic.saved_order_hints[src_ref as usize],
                            );
                            if ref_to_cur.abs() <= 31 && ref_off.abs() <= 31 && ref_off > 0 {
                                let mv = src_pic.saved_mvs[idx];
                                let pmv = get_mv_proj(mv, ref_to_cur * dst_sign, ref_off);
                                if let (Some(py8), Some(px8)) = (
                                    project_coord(y8 as i32, pmv[0], mf_h8 as i32, 0),
                                    project_coord(x8 as i32, pmv[1], mf_w8 as i32, 8),
                                ) {
                                    for dst in 1usize..=7usize {
                                        let ref_to_dst =
                                            rel_dist(coded.order_hint, coded.order_hints[dst]);
                                        let dmv = get_mv_proj(mv, ref_to_dst, ref_off);
                                        mf_mvs[dst * stride_ref + py8 * mf_w8 + px8] = dmv;
                                    }
                                }
                            }
                        }
                    }
                }
                true
            };

            let last_slot = usize::from(coded.ref_frame_idx[0]);
            let cur_gold_oh = coded.order_hints[GOLDEN_FRAME as usize];
            let last_alt_oh = self.refs[last_slot]
                .as_ref()
                .map(|r| r.saved_order_hints[ALTREF_FRAME as usize])
                .unwrap_or(0);
            if last_alt_oh != cur_gold_oh {
                let _ = project_ref(LAST_FRAME as usize, -1);
            }
            let mut ref_stamp = 1i32; // MFMV_STACK_SIZE - 2
            if rel_dist(coded.order_hints[BWDREF_FRAME as usize], coded.order_hint) > 0
                && project_ref(BWDREF_FRAME as usize, 1)
            {
                ref_stamp -= 1;
            }
            if rel_dist(coded.order_hints[ALTREF2_FRAME as usize], coded.order_hint) > 0
                && project_ref(ALTREF2_FRAME as usize, 1)
            {
                ref_stamp -= 1;
            }
            if rel_dist(coded.order_hints[ALTREF_FRAME as usize], coded.order_hint) > 0
                && ref_stamp >= 0
                && project_ref(ALTREF_FRAME as usize, 1)
            {
                ref_stamp -= 1;
            }
            if ref_stamp >= 0 {
                let _ = project_ref(LAST2_FRAME as usize, -1);
            }
        }
        let mf_mvs_slice = mf_mvs.as_slice();

        self.last_tile_count = num_tiles;
        let tile_indices: Vec<usize> = (0..num_tiles).collect();
        let refs_ref = &self.refs;
        let (tile_results, receipt): (Vec<Result<DecodedTileRect, String>>, _) = parallel_map(
            &self.topology,
            "av1_decode_tiles",
            &tile_indices,
            |&tile_idx| {
                let tr = tile_idx / tile_cols;
                let tc = tile_idx % tile_cols;
                let mi_c0 = usize::from(coded.tile_info.mi_col_starts[tc]);
                let mi_c1 = usize::from(coded.tile_info.mi_col_starts[tc + 1]);
                let mi_r0 = usize::from(coded.tile_info.mi_row_starts[tr]);
                let mi_r1 = usize::from(coded.tile_info.mi_row_starts[tr + 1]);
                let mi_w = mi_c1
                    .checked_sub(mi_c0)
                    .ok_or_else(|| format!("AV1 tile {tile_idx} inverted column range"))?;
                let mi_h = mi_r1
                    .checked_sub(mi_r0)
                    .ok_or_else(|| format!("AV1 tile {tile_idx} inverted row range"))?;
                let tw = checked_mul_usize(mi_w, 4, "AV1 tile width")?;
                let th = checked_mul_usize(mi_h, 4, "AV1 tile height")?;
                let cmi_w = if mono_chrome { 0 } else { mi_w >> sx };
                let cmi_h = if mono_chrome { 0 } else { mi_h >> sy };
                let cdef_cols = (mi_w + 15) / 16;
                let cdef_rows = (mi_h + 15) / 16;
                let tile_y_len = checked_mul_usize(tw, th, "AV1 tile luma")?;
                let tile_uv_len = if mono_chrome {
                    0
                } else {
                    checked_mul_usize(tw >> sx, th >> sy, "AV1 tile chroma")?
                };
                let tile_mi_len = checked_mul_usize(mi_w, mi_h, "AV1 tile MI grid")?;
                let tile_cmi_len = checked_mul_usize(cmi_w, cmi_h, "AV1 tile chroma MI grid")?;
                let tile_cdef_len = checked_mul_usize(cdef_cols, cdef_rows, "AV1 tile CDEF grid")?;

                let off = coded.tile_offsets[tile_idx] as usize;
                let sz = coded.tile_sizes[tile_idx] as usize;
                let tile_bytes = coded
                    .bitstream
                    .get(off..off + sz)
                    .ok_or_else(|| format!("AV1 tile {tile_idx} slice out of bounds"))?;

                let mut dec = Av1SymbolDecoder::new(tile_bytes, disable_cdf);
                let mut cdfs: Box<TileCdfs> = init_cdfs.clone();
                let mid = 1u16 << (u32::from(bit_depth) - 1);
                let sb_stride_y = sb_mi + 2;
                let sb_stride_uv_x = (sb_mi >> sx) + 2;
                let sb_stride_uv_y = (sb_mi >> sy) + 2;

                let mut ctx = TileContext {
                    frame: coded,
                    bit_depth,
                    subsampling_x,
                    subsampling_y,
                    mono_chrome,
                    use_128x128,
                    enable_cdef: seq_flags.get(StdVideoAV1SequenceHeaderFlags::ENABLE_CDEF),
                    enable_filter_intra: seq_flags
                        .get(StdVideoAV1SequenceHeaderFlags::ENABLE_FILTER_INTRA),
                    enable_intra_edge_filter: seq_flags
                        .get(StdVideoAV1SequenceHeaderFlags::ENABLE_INTRA_EDGE_FILTER),
                    enable_interintra: seq_flags
                        .get(StdVideoAV1SequenceHeaderFlags::ENABLE_INTERINTRA_COMPOUND),
                    enable_masked_compound: seq_flags
                        .get(StdVideoAV1SequenceHeaderFlags::ENABLE_MASKED_COMPOUND),
                    enable_dual_filter: seq_flags
                        .get(StdVideoAV1SequenceHeaderFlags::ENABLE_DUAL_FILTER),
                    enable_jnt_comp: seq_flags
                        .get(StdVideoAV1SequenceHeaderFlags::ENABLE_JNT_COMP),
                    enable_order_hint,
                    order_hint_bits,
                    mf_mvs: mf_mvs_slice,
                    mf_w8,
                    mf_h8,
                    refs: refs_ref,
                    prev_seg_ids,
                    frame_mi_cols: mi_cols,
                    frame_mi_rows: mi_rows,
                    mi_c0,
                    mi_r0,
                    mi_w,
                    mi_h,
                    tw,
                    th,
                    y_buf: try_vec_filled(mid, tile_y_len, "AV1 tile Y buffer")?,
                    u_buf: try_vec_filled(mid, tile_uv_len, "AV1 tile U buffer")?,
                    v_buf: try_vec_filled(mid, tile_uv_len, "AV1 tile V buffer")?,
                    mi_sizes: try_vec_filled(BLOCK_4X4 as u8, tile_mi_len, "AV1 tile mi_sizes")?,
                    y_modes: try_vec_filled(DC_PRED, tile_mi_len, "AV1 tile y_modes")?,
                    uv_modes: try_vec_filled(DC_PRED, tile_mi_len, "AV1 tile uv_modes")?,
                    skips: try_vec_filled(false, tile_mi_len, "AV1 tile skips")?,
                    skip_modes: try_vec_filled(false, tile_mi_len, "AV1 tile skip_modes")?,
                    is_inters: try_vec_filled(false, tile_mi_len, "AV1 tile is_inters")?,
                    ref_frames: try_vec_filled([INTRA_FRAME, NONE_FRAME], tile_mi_len, "AV1 tile ref_frames")?,
                    mvs: try_vec_filled([[0i32; 2]; 2], tile_mi_len, "AV1 tile mvs")?,
                    comp_group_idxs: try_vec_filled(0u8, tile_mi_len, "AV1 tile comp_group_idxs")?,
                    compound_idxs: try_vec_filled(1u8, tile_mi_len, "AV1 tile compound_idxs")?,
                    interp_filters: try_vec_filled([0u8; 2], tile_mi_len, "AV1 tile interp_filters")?,
                    inter_tx_sizes: try_vec_filled(TX_4X4 as u8, tile_mi_len, "AV1 tile inter_tx_sizes")?,
                    lf_tx_sizes: [
                        try_vec_filled(TX_4X4 as u8, tile_mi_len, "AV1 tile lf_tx_sizes Y")?,
                        try_vec_filled(TX_4X4 as u8, tile_cmi_len, "AV1 tile lf_tx_sizes U")?,
                        try_vec_filled(TX_4X4 as u8, tile_cmi_len, "AV1 tile lf_tx_sizes V")?,
                    ],
                    tx_types: try_vec_filled(DCT_DCT, tile_mi_len, "AV1 tile tx_types")?,
                    segment_ids: try_vec_filled(0u8, tile_mi_len, "AV1 tile segment_ids")?,
                    above_seg_pred: try_vec_filled(0u8, mi_w, "AV1 tile above_seg_pred")?,
                    left_seg_pred: try_vec_filled(0u8, mi_h, "AV1 tile left_seg_pred")?,
                    delta_lfs: try_vec_filled([0i8; 4], tile_mi_len, "AV1 tile delta_lfs")?,
                    palette_sizes: [
                        try_vec_filled(0u8, tile_mi_len, "AV1 tile palette_sizes Y")?,
                        try_vec_filled(0u8, tile_mi_len, "AV1 tile palette_sizes UV")?,
                    ],
                    palette_colors: [
                        try_vec_filled([0u16; 8], tile_mi_len, "AV1 tile palette_colors Y")?,
                        try_vec_filled([0u16; 8], tile_mi_len, "AV1 tile palette_colors UV")?,
                    ],
                    above_level: [
                        try_vec_filled(0u8, mi_w, "AV1 tile above_level Y")?,
                        try_vec_filled(0u8, cmi_w, "AV1 tile above_level U")?,
                        try_vec_filled(0u8, cmi_w, "AV1 tile above_level V")?,
                    ],
                    left_level: [
                        try_vec_filled(0u8, mi_h, "AV1 tile left_level Y")?,
                        try_vec_filled(0u8, cmi_h, "AV1 tile left_level U")?,
                        try_vec_filled(0u8, cmi_h, "AV1 tile left_level V")?,
                    ],
                    above_dc: [
                        try_vec_filled(0u8, mi_w, "AV1 tile above_dc Y")?,
                        try_vec_filled(0u8, cmi_w, "AV1 tile above_dc U")?,
                        try_vec_filled(0u8, cmi_w, "AV1 tile above_dc V")?,
                    ],
                    left_dc: [
                        try_vec_filled(0u8, mi_h, "AV1 tile left_dc Y")?,
                        try_vec_filled(0u8, cmi_h, "AV1 tile left_dc U")?,
                        try_vec_filled(0u8, cmi_h, "AV1 tile left_dc V")?,
                    ],
                    block_decoded: [
                        try_vec_filled(false, sb_stride_y * sb_stride_y, "AV1 tile block_decoded Y")?,
                        try_vec_filled(
                            false,
                            if mono_chrome { 0 } else { sb_stride_uv_x * sb_stride_uv_y },
                            "AV1 tile block_decoded U",
                        )?,
                        try_vec_filled(
                            false,
                            if mono_chrome { 0 } else { sb_stride_uv_x * sb_stride_uv_y },
                            "AV1 tile block_decoded V",
                        )?,
                    ],
                    sb_stride_y,
                    sb_stride_uv_x,
                    sb_stride_uv_y,
                    cdef_idx: try_vec_filled(-1i8, tile_cdef_len, "AV1 tile cdef_idx")?,
                    cdef_cols,
                    current_q_index: coded.quantization.base_q_idx,
                    current_delta_lf: [0i8; 4],
                    read_deltas: false,
                    seg_id_pre_skip,
                    last_active_seg_id,
                    lossless_array,
                    ref_lr_wiener: [[WIENER_TAPS_MID; 2]; 3],
                    ref_sgr_xqd: [SGRPROJ_XQD_MID; 3],
                    lr_units: Vec::new(),
                    lr_unit_size: lr_state.unit_size,
                    lr_unit_rows: lr_state.unit_rows,
                    lr_unit_cols: lr_state.unit_cols,
                };

                let delta_q_present = coded
                    .flags
                    .get(StdVideoDecodeAV1PictureInfoFlags::DELTA_Q_PRESENT);
                for sr in (0..mi_h).step_by(sb_mi) {
                    ctx.left_level[0].fill(0);
                    ctx.left_level[1].fill(0);
                    ctx.left_level[2].fill(0);
                    ctx.left_dc[0].fill(0);
                    ctx.left_dc[1].fill(0);
                    ctx.left_dc[2].fill(0);
                    ctx.left_seg_pred.fill(0);
                    for sc in (0..mi_w).step_by(sb_mi) {
                        ctx.read_deltas = delta_q_present;
                        ctx.clear_block_decoded_flags(sr, sc, sb_mi);
                        ctx.read_lr(&mut dec, &mut cdfs, sr, sc, sb_mi);
                        ctx.decode_partition(&mut dec, &mut cdfs, sr, sc, sb_bsize)?;
                    }
                }

                let end_cdfs = if !disable_frame_end_cdf && tile_idx == ctx_update_tile_id {
                    cdfs.reset_counts();
                    Some(cdfs)
                } else {
                    None
                };
                let mut ref_frames_0 = Vec::new();
                ref_frames_0
                    .try_reserve_exact(ctx.ref_frames.len())
                    .map_err(|_| "Memory allocation failed for AV1 tile ref_frames_0".to_string())?;
                ref_frames_0.extend(ctx.ref_frames.iter().map(|r| r[0].max(0) as u8));
                let mut saved_ref_frames = Vec::new();
                saved_ref_frames
                    .try_reserve_exact(ctx.ref_frames.len())
                    .map_err(|_| "Memory allocation failed for AV1 tile saved_ref_frames".to_string())?;
                saved_ref_frames.extend(ctx.ref_frames.iter().map(|r| r[0]));
                let mut saved_mvs = Vec::new();
                saved_mvs
                    .try_reserve_exact(ctx.mvs.len())
                    .map_err(|_| "Memory allocation failed for AV1 tile saved_mvs".to_string())?;
                saved_mvs.extend(ctx.mvs.iter().map(|m| m[0]));

                Ok(DecodedTileRect {
                    tile_idx,
                    mi_c0,
                    mi_r0,
                    mi_w,
                    mi_h,
                    y: ctx.y_buf,
                    u: ctx.u_buf,
                    v: ctx.v_buf,
                    mi_sizes: ctx.mi_sizes,
                    skips: ctx.skips,
                    ref_frames_0,
                    saved_ref_frames,
                    saved_mvs,
                    y_modes: ctx.y_modes,
                    segment_ids: ctx.segment_ids,
                    delta_lfs: ctx.delta_lfs,
                    lf_tx_sizes: ctx.lf_tx_sizes,
                    cdef_idx: ctx.cdef_idx,
                    cdef_cols,
                    lr_units: ctx.lr_units,
                    end_cdfs,
                })
            },
        );
        self.last_tile_workers = receipt.threads;

        // Deterministic assembly of full coded frame (`mi_cols*4 x mi_rows*4`) & filter metadata
        let coded_w = checked_mul_usize(mi_cols, 4, "AV1 frame coded_w")?;
        let coded_h = checked_mul_usize(mi_rows, 4, "AV1 frame coded_h")?;
        let coded_cw = if mono_chrome { 0 } else { coded_w >> sx };
        let coded_ch = if mono_chrome { 0 } else { coded_h >> sy };
        let frame_y_len = checked_mul_usize(coded_w, coded_h, "AV1 frame Y samples")?;
        let frame_uv_len = checked_mul_usize(coded_cw, coded_ch, "AV1 frame UV samples")?;
        let frame_mi_len = checked_mul_usize(mi_cols, mi_rows, "AV1 frame MI cells")?;
        let frame_cmi_len = if mono_chrome {
            0
        } else {
            checked_mul_usize(mi_cols >> sx, mi_rows >> sy, "AV1 frame chroma MI cells")?
        };
        let mid = 1u16 << (u32::from(bit_depth) - 1);
        let mut planes = [
            try_vec_filled(mid, frame_y_len, "AV1 assembled Y plane")?,
            try_vec_filled(mid, frame_uv_len, "AV1 assembled U plane")?,
            try_vec_filled(mid, frame_uv_len, "AV1 assembled V plane")?,
        ];
        let f_cdef_cols = (mi_cols + 15) / 16;
        let f_cdef_rows = (mi_rows + 15) / 16;
        let f_cdef_len = checked_mul_usize(f_cdef_cols, f_cdef_rows, "AV1 frame CDEF grid")?;
        let mut meta = FrameFilterMeta {
            mi_cols,
            mi_rows,
            mi_sizes: try_vec_filled(BLOCK_4X4 as u8, frame_mi_len, "AV1 meta mi_sizes")?,
            skips: try_vec_filled(false, frame_mi_len, "AV1 meta skips")?,
            ref_frames_0: try_vec_filled(0u8, frame_mi_len, "AV1 meta ref_frames_0")?,
            y_modes: try_vec_filled(DC_PRED, frame_mi_len, "AV1 meta y_modes")?,
            segment_ids: try_vec_filled(0u8, frame_mi_len, "AV1 meta segment_ids")?,
            delta_lfs: try_vec_filled([0i8; 4], frame_mi_len, "AV1 meta delta_lfs")?,
            lf_tx_sizes: [
                try_vec_filled(TX_4X4 as u8, frame_mi_len, "AV1 meta lf_tx_sizes Y")?,
                try_vec_filled(TX_4X4 as u8, frame_cmi_len, "AV1 meta lf_tx_sizes U")?,
                try_vec_filled(TX_4X4 as u8, frame_cmi_len, "AV1 meta lf_tx_sizes V")?,
            ],
            cdef_idx: try_vec_filled(-1i8, f_cdef_len, "AV1 meta cdef_idx")?,
            cdef_cols: f_cdef_cols,
        };
        let mut saved_end_cdfs = None;
        let mut saved_ref_frames = try_vec_filled(INTRA_FRAME, frame_mi_len, "AV1 saved_ref_frames")?;
        let mut saved_mvs = try_vec_filled([0i32; 2], frame_mi_len, "AV1 saved_mvs")?;

        for tile_res in tile_results {
            let t = tile_res?;
            let _ = t.tile_idx;
            if t.end_cdfs.is_some() {
                saved_end_cdfs = t.end_cdfs;
            }
            let x0 = t.mi_c0 * 4;
            let y0 = t.mi_r0 * 4;
            let tw = t.mi_w * 4;
            let th = t.mi_h * 4;
            for r in 0..th {
                let dst = (y0 + r) * coded_w + x0;
                planes[0][dst..dst + tw].copy_from_slice(&t.y[r * tw..(r + 1) * tw]);
            }
            if !mono_chrome {
                let tcw = tw >> sx;
                let tch = th >> sy;
                for r in 0..tch {
                    let dst = ((y0 >> sy) + r) * coded_cw + (x0 >> sx);
                    planes[1][dst..dst + tcw].copy_from_slice(&t.u[r * tcw..(r + 1) * tcw]);
                    planes[2][dst..dst + tcw].copy_from_slice(&t.v[r * tcw..(r + 1) * tcw]);
                }
            }
            for r in 0..t.mi_h {
                let src_row = r * t.mi_w;
                let dst_row = (t.mi_r0 + r) * mi_cols + t.mi_c0;
                meta.mi_sizes[dst_row..dst_row + t.mi_w]
                    .copy_from_slice(&t.mi_sizes[src_row..src_row + t.mi_w]);
                meta.skips[dst_row..dst_row + t.mi_w]
                    .copy_from_slice(&t.skips[src_row..src_row + t.mi_w]);
                meta.ref_frames_0[dst_row..dst_row + t.mi_w]
                    .copy_from_slice(&t.ref_frames_0[src_row..src_row + t.mi_w]);
                saved_ref_frames[dst_row..dst_row + t.mi_w]
                    .copy_from_slice(&t.saved_ref_frames[src_row..src_row + t.mi_w]);
                saved_mvs[dst_row..dst_row + t.mi_w]
                    .copy_from_slice(&t.saved_mvs[src_row..src_row + t.mi_w]);
                meta.y_modes[dst_row..dst_row + t.mi_w]
                    .copy_from_slice(&t.y_modes[src_row..src_row + t.mi_w]);
                meta.segment_ids[dst_row..dst_row + t.mi_w]
                    .copy_from_slice(&t.segment_ids[src_row..src_row + t.mi_w]);
                meta.delta_lfs[dst_row..dst_row + t.mi_w]
                    .copy_from_slice(&t.delta_lfs[src_row..src_row + t.mi_w]);
                meta.lf_tx_sizes[0][dst_row..dst_row + t.mi_w]
                    .copy_from_slice(&t.lf_tx_sizes[0][src_row..src_row + t.mi_w]);
            }
            if !mono_chrome {
                let cmi_w = t.mi_w >> sx;
                let cmi_h = t.mi_h >> sy;
                let f_cmi_w = mi_cols >> sx;
                for r in 0..cmi_h {
                    let src_row = r * cmi_w;
                    let dst_row = ((t.mi_r0 >> sy) + r) * f_cmi_w + (t.mi_c0 >> sx);
                    meta.lf_tx_sizes[1][dst_row..dst_row + cmi_w]
                        .copy_from_slice(&t.lf_tx_sizes[1][src_row..src_row + cmi_w]);
                    meta.lf_tx_sizes[2][dst_row..dst_row + cmi_w]
                        .copy_from_slice(&t.lf_tx_sizes[2][src_row..src_row + cmi_w]);
                }
            }
            let tcdef_rows = (t.mi_h + 15) / 16;
            for r in 0..tcdef_rows {
                for c in 0..t.cdef_cols {
                    let gr = (t.mi_r0 / 16) + r;
                    let gc = (t.mi_c0 / 16) + c;
                    if gr < f_cdef_rows && gc < f_cdef_cols {
                        meta.cdef_idx[gr * f_cdef_cols + gc] = t.cdef_idx[r * t.cdef_cols + c];
                    }
                }
            }
            for (plane, ur, uc, info) in t.lr_units {
                let ucols = lr_state.unit_cols[plane];
                let idx = ur * ucols + uc;
                if idx < lr_state.units[plane].len() {
                    lr_state.units[plane][idx] = info;
                }
            }
        }

        // In-loop filters (disabled on coded_lossless or allow_intrabc per AV1 §7.14-7.17)
        let allow_intrabc = coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_INTRABC);
        if !coded.coded_lossless && !allow_intrabc {
            // §7.14 Deblocking
            apply_av1_loop_filter(
                &mut planes,
                coded_w,
                coded_h,
                bit_depth,
                subsampling_x,
                subsampling_y,
                mono_chrome,
                &coded.loop_filter,
                seg_enabled,
                &coded.segmentation,
                coded
                    .flags
                    .get(StdVideoDecodeAV1PictureInfoFlags::DELTA_LF_MULTI),
                &meta,
            );
            // §7.15 CDEF & §7.17 Loop Restoration
            let enable_cdef = seq_flags.get(StdVideoAV1SequenceHeaderFlags::ENABLE_CDEF);
            let uses_lr = coded
                .flags
                .get(StdVideoDecodeAV1PictureInfoFlags::USES_LR);
            if enable_cdef && uses_lr {
                let cdef_planes = apply_av1_cdef(
                    &planes,
                    coded_w,
                    coded_h,
                    bit_depth,
                    subsampling_x,
                    subsampling_y,
                    mono_chrome,
                    &coded.cdef,
                    &meta,
                )?;
                planes = apply_av1_loop_restoration(
                    &planes,
                    &cdef_planes,
                    coded_w,
                    coded_h,
                    bit_depth,
                    subsampling_x,
                    subsampling_y,
                    mono_chrome,
                    &coded.loop_restoration,
                    &lr_state,
                )?;
            } else if enable_cdef {
                planes = apply_av1_cdef(
                    &planes,
                    coded_w,
                    coded_h,
                    bit_depth,
                    subsampling_x,
                    subsampling_y,
                    mono_chrome,
                    &coded.cdef,
                    &meta,
                )?;
            } else if uses_lr {
                planes = apply_av1_loop_restoration(
                    &planes,
                    &planes,
                    coded_w,
                    coded_h,
                    bit_depth,
                    subsampling_x,
                    subsampling_y,
                    mono_chrome,
                    &coded.loop_restoration,
                    &lr_state,
                )?;
            }
        }

        let internal = InternalAv1Frame {
            width: w,
            height: h,
            mi_cols,
            mi_rows,
            bit_depth,
            subsampling_x,
            subsampling_y,
            mono_chrome,
            frame_type: coded.frame_type,
            saved_order_hints: coded.order_hints,
            saved_ref_frames,
            saved_mvs,
            planes,
            segment_ids: meta.segment_ids,
        };
        let final_cdfs = saved_end_cdfs.unwrap_or(init_cdfs);
        Ok((internal, Some(final_cdfs)))
    }
}

// ---------------------------------------------------------------------------
// Conforming AV1 Baseline Encoder (Produces Valid Multi-Tile KEY / INTER /
// ShowExisting AV1 OBU Streams + av1C Records for Verification & Live Probes)
// ---------------------------------------------------------------------------

/// Conforming AV1 encoder supporting Main (0), High (1), and Professional (2)
/// profiles at 8/10/12-bit across 4:0:0/4:2:0/4:2:2/4:4:4, generating
/// spec-compliant `av1C` records and OBU temporal units (multi-tile KEY frames,
/// INTER frames with DCT residuals, hidden reference frames, and
/// `show_existing_frame` directives).
pub struct RealAv1Encoder {
    width: usize,
    height: usize,
    fps: u32,
    seq_profile: u32,
    bit_depth: u8,
    mono_chrome: bool,
    subsampling_x: bool,
    subsampling_y: bool,
    base_q_idx: u8,
    tile_cols_log2: u8,
    seq_obu: Vec<u8>,
    av1c: Vec<u8>,
    order_hint: u8,
    refs: [Option<DecodedYuvFrame>; STD_VIDEO_AV1_NUM_REF_FRAMES],
    ref_is_key: [bool; STD_VIDEO_AV1_NUM_REF_FRAMES],
}

impl RealAv1Encoder {
    /// Create a conforming AV1 Main Profile 8-bit 4:2:0 encoder.
    ///
    /// Width and height must be positive multiples of 16.
    pub fn new(width: usize, height: usize, fps: u32, base_q_idx: u8, tile_cols_log2: u8) -> Self {
        Self::new_with_profile(
            width,
            height,
            fps,
            base_q_idx,
            tile_cols_log2,
            STD_VIDEO_AV1_PROFILE_MAIN,
            8,
            false,
            true,
            true,
        )
        .expect("Main 8-bit 4:2:0 encoder configuration is always valid")
    }

    /// Create a conforming AV1 encoder for any valid profile (`0` Main, `1` High,
    /// `2` Professional), bit depth (`8`, `10`, `12`), and chroma layout
    /// (`4:0:0`, `4:2:0`, `4:2:2`, `4:4:4`).
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_profile(
        width: usize,
        height: usize,
        fps: u32,
        base_q_idx: u8,
        tile_cols_log2: u8,
        seq_profile: u32,
        bit_depth: u8,
        mono_chrome: bool,
        subsampling_x: bool,
        subsampling_y: bool,
    ) -> Result<Self, String> {
        let w = width.max(16) & !15;
        let h = height.max(16) & !15;
        let sb_cols = (w + 63) / 64;
        let max_cols_log2 = if sb_cols <= 1 {
            0
        } else {
            (usize::BITS - (sb_cols - 1).leading_zeros()) as u8
        };
        let actual_tile_cols_log2 = tile_cols_log2.min(max_cols_log2);
        let hdr = av1_sequence_header_with_profile(
            w as u32,
            h as u32,
            fps.max(1),
            seq_profile,
            bit_depth,
            mono_chrome,
            subsampling_x,
            subsampling_y,
        )?;
        let level_idx = hdr.operating_point.seq_level_idx;
        let high_bd = u8::from(bit_depth > 8);
        let twelve_bit = u8::from(bit_depth == 12);
        let mono_bit = u8::from(mono_chrome);
        let sub_x_bit = if mono_chrome { 1 } else { u8::from(subsampling_x) };
        let sub_y_bit = if mono_chrome { 1 } else { u8::from(subsampling_y) };
        let mut av1c = Vec::with_capacity(4 + hdr.obu.len());
        av1c.push(0x81); // marker=1, version=1
        av1c.push(((seq_profile as u8 & 0x07) << 5) | (level_idx & 0x1F));
        av1c.push(
            (high_bd << 6)
                | (twelve_bit << 5)
                | (mono_bit << 4)
                | (sub_x_bit << 3)
                | (sub_y_bit << 2),
        );
        av1c.push(0x00);
        av1c.extend_from_slice(&hdr.obu);
        Ok(Self {
            width: w,
            height: h,
            fps: fps.max(1),
            seq_profile,
            bit_depth,
            mono_chrome,
            subsampling_x: if mono_chrome { true } else { subsampling_x },
            subsampling_y: if mono_chrome { true } else { subsampling_y },
            base_q_idx: base_q_idx.clamp(1, 255),
            tile_cols_log2: actual_tile_cols_log2,
            seq_obu: hdr.obu,
            av1c,
            order_hint: 0,
            refs: std::array::from_fn(|_| None),
            ref_is_key: [false; STD_VIDEO_AV1_NUM_REF_FRAMES],
        })
    }

    pub fn sequence_header_obu(&self) -> &[u8] {
        &self.seq_obu
    }

    pub fn av1c_record(&self) -> Vec<u8> {
        self.av1c.clone()
    }

    /// Build a standalone `show_existing_frame` OBU displaying reference buffer `slot` (`0..8`).
    ///
    /// Per AV1 §5.9.2 / §7.20, when `slot` holds a `KEY_FRAME`, all eight encoder
    /// reference slots are refreshed from `slot` so subsequent inter frames stay
    /// in lockstep with conforming decoders.
    pub fn encode_show_existing_frame(&mut self, slot: u8) -> Vec<u8> {
        let idx = usize::from(slot & 7);
        if self.ref_is_key[idx] {
            if let Some(key_ref) = self.refs[idx].clone() {
                for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
                    self.refs[r] = Some(key_ref.clone());
                    self.ref_is_key[r] = true;
                }
            }
        }
        let mut w = RbspWriter::new();
        w.write_bit(true); // show_existing_frame = 1
        w.write_bits(u32::from(slot & 7), 3);
        let payload = finish_av1_obu_bits(w);
        let mut obu = Vec::with_capacity(4 + payload.len());
        obu.push((OBU_FRAME_HEADER << 3) | 0x02);
        write_obu_leb128(&mut obu, payload.len());
        obu.extend_from_slice(&payload);
        obu
    }

    /// Encode one 8-bit YUV 4:2:0 frame as an AV1 `OBU_FRAME` (preceded by
    /// `OBU_SEQUENCE_HEADER` on keyframes).
    pub fn encode_yuv420p(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        keyframe: bool,
        show_frame: bool,
        refresh_frame_flags: u8,
    ) -> Result<Vec<u8>, String> {
        let y16: Vec<u16> = y.iter().map(|&b| u16::from(b)).collect();
        let u16p: Vec<u16> = u.iter().map(|&b| u16::from(b)).collect();
        let v16p: Vec<u16> = v.iter().map(|&b| u16::from(b)).collect();
        self.encode_yuv_u16(&y16, &u16p, &v16p, keyframe, show_frame, refresh_frame_flags)
    }

    /// Encode one native-bit-depth (`8`, `10`, or `12`) YUV frame (`4:0:0`,
    /// `4:2:0`, `4:2:2`, or `4:4:4`) matching the encoder's configured profile
    /// and subsampling as an AV1 `OBU_FRAME`.
    pub fn encode_yuv_u16(
        &mut self,
        y: &[u16],
        u: &[u16],
        v: &[u16],
        keyframe: bool,
        show_frame: bool,
        refresh_frame_flags: u8,
    ) -> Result<Vec<u8>, String> {
        let w = self.width;
        let h = self.height;
        let bd = self.bit_depth;
        let mono = self.mono_chrome;
        let sx = usize::from(self.subsampling_x);
        let sy = usize::from(self.subsampling_y);
        let cw = if mono { 0 } else { w >> sx };
        let ch = if mono { 0 } else { h >> sy };
        if y.len() != w * h || (!mono && (u.len() != cw * ch || v.len() != cw * ch)) {
            return Err("AV1 encoder YUV plane size mismatch".into());
        }
        let is_key = keyframe || self.refs[0].is_none();
        let frame_type = if is_key {
            STD_VIDEO_AV1_FRAME_TYPE_KEY
        } else {
            STD_VIDEO_AV1_FRAME_TYPE_INTER
        };
        let eff_refresh = if is_key && show_frame {
            0xFF
        } else {
            refresh_frame_flags
        };

        let sb_cols = (w + 63) / 64;
        let tile_cols_log2 = self.tile_cols_log2;
        let tile_width_sb = (sb_cols + (1 << tile_cols_log2) - 1) >> tile_cols_log2;
        let mut tile_ranges = Vec::new();
        let mut start_sb = 0usize;
        while start_sb < sb_cols {
            let x0 = start_sb * 64;
            let tw = (tile_width_sb * 64).min(w - x0);
            tile_ranges.push((x0, tw));
            start_sb += tile_width_sb;
        }
        let num_tiles = tile_ranges.len();

        let (dq_y_dc, dq_y_ac) = get_dq_dc_ac(bd, self.base_q_idx, 0, 0);
        let (dq_c_dc, dq_c_ac) = get_dq_dc_ac(bd, self.base_q_idx, 0, 0);
        let mid = 1u16 << (u32::from(bd) - 1);
        let c_bw = 16usize >> sx;
        let c_bh = 16usize >> sy;
        let c_tx_sz = find_tx_size(c_bw, c_bh);
        let c_log2_w = c_bw.trailing_zeros() as usize;
        let c_log2_h = c_bh.trailing_zeros() as usize;
        let c_w4 = c_bw >> 2;
        let c_h4 = c_bh >> 2;

        let mut recon_y16 = vec![mid; w * h];
        let mut recon_u16 = vec![mid; cw * ch];
        let mut recon_v16 = vec![mid; cw * ch];
        let mut encoded_tiles: Vec<Vec<u8>> = Vec::with_capacity(num_tiles);

        for &(tx0, tw) in &tile_ranges {
            let mut enc = Av1SymbolEncoder::new(false);
            let mut cdfs = TileCdfs::default_for_q(self.base_q_idx);
            let tcw = if mono { 0 } else { tw >> sx };
            let mut ty_buf = vec![mid; tw * h];
            let mut tu_buf = vec![mid; tcw * ch];
            let mut tv_buf = vec![mid; tcw * ch];
            let mi_w = tw / 4;
            let mi_h = h / 4;
            let cmi_w = if mono { 0 } else { mi_w >> sx };
            let cmi_h = if mono { 0 } else { mi_h >> sy };
            let mut y_modes = vec![DC_PRED; mi_w * mi_h];
            let mut bsize_w_log2 = vec![0u8; mi_w * mi_h];
            let mut bsize_h_log2 = vec![0u8; mi_w * mi_h];
            let mut above_level = [vec![0u8; mi_w], vec![0u8; cmi_w], vec![0u8; cmi_w]];
            let mut left_level = [vec![0u8; mi_h], vec![0u8; cmi_h], vec![0u8; cmi_h]];
            let mut above_dc = [vec![0u8; mi_w], vec![0u8; cmi_w], vec![0u8; cmi_w]];
            let mut left_dc = [vec![0u8; mi_h], vec![0u8; cmi_h], vec![0u8; cmi_h]];

            let mut encode_block_16 =
                |enc: &mut Av1SymbolEncoder,
                 cdfs: &mut TileCdfs,
                 bsize_w_log2: &mut [u8],
                 bsize_h_log2: &mut [u8],
                 bx: usize,
                 by: usize| {
                    let mi_r = by / 4;
                    let mi_c = bx / 4;
                    if bx == 0 && by % 64 == 0 {
                        for p in 0..3 {
                            left_level[p].fill(0);
                            left_dc[p].fill(0);
                        }
                    }
                    let avail_u = mi_r > 0;
                    let avail_l = mi_c > 0;
                    enc.write_symbol(0, &mut cdfs.skip[0]);

                    if is_key {
                        let above_mode = if avail_u {
                            y_modes[(mi_r - 1) * mi_w + mi_c]
                        } else {
                            DC_PRED
                        };
                        let left_mode = if avail_l {
                            y_modes[mi_r * mi_w + (mi_c - 1)]
                        } else {
                            DC_PRED
                        };
                        enc.write_symbol(
                            usize::from(DC_PRED),
                            &mut cdfs.kf_y_mode[intra_mode_ctx(above_mode)]
                                [intra_mode_ctx(left_mode)],
                        );
                        if !mono {
                            enc.write_symbol(usize::from(DC_PRED), &mut cdfs.uv_mode_cfl[0]);
                        }
                        predict_intra_plane(
                            &mut ty_buf,
                            tw,
                            tw - 1,
                            h - 1,
                            bx,
                            by,
                            4,
                            4,
                            avail_l,
                            avail_u,
                            false,
                            false,
                            DC_PRED,
                            0,
                            false,
                            0,
                            false,
                            false,
                            bd,
                        );
                        if !mono {
                            predict_intra_plane(
                                &mut tu_buf,
                                tcw,
                                tcw - 1,
                                ch - 1,
                                bx >> sx,
                                by >> sy,
                                c_log2_w,
                                c_log2_h,
                                avail_l,
                                avail_u,
                                false,
                                false,
                                DC_PRED,
                                0,
                                false,
                                0,
                                false,
                                false,
                                bd,
                            );
                            predict_intra_plane(
                                &mut tv_buf,
                                tcw,
                                tcw - 1,
                                ch - 1,
                                bx >> sx,
                                by >> sy,
                                c_log2_w,
                                c_log2_h,
                                avail_l,
                                avail_u,
                                false,
                                false,
                                DC_PRED,
                                0,
                                false,
                                0,
                                false,
                                false,
                                bd,
                            );
                        }
                    } else {
                        enc.write_symbol(1, &mut cdfs.is_inter[0]);
                        let nbr_last = usize::from(avail_u) + usize::from(avail_l);
                        let ref_ctx = ref_count_ctx(nbr_last, 0);
                        enc.write_symbol(0, &mut cdfs.single_ref[ref_ctx][0]);
                        enc.write_symbol(0, &mut cdfs.single_ref[ref_ctx][2]);
                        enc.write_symbol(0, &mut cdfs.single_ref[ref_ctx][3]);
                        let new_mv_ctx = match nbr_last {
                            0 => 0,
                            1 => 3,
                            _ => 5,
                        };
                        enc.write_symbol(1, &mut cdfs.new_mv[new_mv_ctx]);
                        enc.write_symbol(0, &mut cdfs.zero_mv[0]);
                        let ref_pic = self.refs[0].as_ref().unwrap();
                        for r in 0..16 {
                            for c in 0..16 {
                                let idx = (by + r) * w + (tx0 + bx + c);
                                ty_buf[(by + r) * tw + (bx + c)] = if bd > 8 {
                                    ref_pic.y16[idx]
                                } else {
                                    u16::from(ref_pic.y[idx])
                                };
                            }
                        }
                        if !mono {
                            for r in 0..c_bh {
                                for c in 0..c_bw {
                                    let idx = ((by >> sy) + r) * cw + (((tx0 + bx) >> sx) + c);
                                    let dst = ((by >> sy) + r) * tcw + ((bx >> sx) + c);
                                    tu_buf[dst] = if bd > 8 {
                                        ref_pic.u16_plane[idx]
                                    } else {
                                        u16::from(ref_pic.u[idx])
                                    };
                                    tv_buf[dst] = if bd > 8 {
                                        ref_pic.v16_plane[idx]
                                    } else {
                                        u16::from(ref_pic.v[idx])
                                    };
                                }
                            }
                        }
                    }

                    for r in mi_r..mi_r + 4 {
                        for c in mi_c..mi_c + 4 {
                            let idx = r * mi_w + c;
                            y_modes[idx] = DC_PRED;
                            bsize_w_log2[idx] = 2;
                            bsize_h_log2[idx] = 2;
                        }
                    }

                    let dc_ctx_for = |above_dc_p: &[u8], left_dc_p: &[u8], x4: usize, y4: usize, w4: usize, h4: usize| -> usize {
                        let mut s = 0i32;
                        for k in 0..w4 {
                            if x4 + k < above_dc_p.len() {
                                match above_dc_p[x4 + k] {
                                    1 => s -= 1,
                                    2 => s += 1,
                                    _ => {}
                                }
                            }
                        }
                        for k in 0..h4 {
                            if y4 + k < left_dc_p.len() {
                                match left_dc_p[y4 + k] {
                                    1 => s -= 1,
                                    2 => s += 1,
                                    _ => {}
                                }
                            }
                        }
                        if s < 0 { 1 } else if s > 0 { 2 } else { 0 }
                    };

                    // Luma 16x16 transform
                    let mut res_y = [0i32; 256];
                    for r in 0..16 {
                        for c in 0..16 {
                            res_y[r * 16 + c] = i32::from(y[(by + r) * w + (tx0 + bx + c)])
                                - i32::from(ty_buf[(by + r) * tw + (bx + c)]);
                        }
                    }
                    let mut coeff_y = [0i32; 256];
                    let mut quant_y = [0i32; 256];
                    forward_dct_2d(&res_y, 16, 16, &mut coeff_y);
                    let y_dc_ctx = dc_ctx_for(&above_dc[0], &left_dc[0], mi_c, mi_r, 4, 4);
                    let (y_cul, y_dc_sign) = encode_tx_block_coeffs(
                        enc,
                        cdfs,
                        TX_16X16,
                        0,
                        0,
                        y_dc_ctx,
                        !is_key,
                        DC_PRED,
                        true,
                        false,
                        dq_y_dc,
                        dq_y_ac,
                        &coeff_y,
                        &mut quant_y,
                    );
                    let y_dc_code = if y_dc_sign < 0 { 1u8 } else if y_dc_sign > 0 { 2u8 } else { 0u8 };
                    for k in 0..4 {
                        above_level[0][mi_c + k] = y_cul;
                        above_dc[0][mi_c + k] = y_dc_code;
                        left_level[0][mi_r + k] = y_cul;
                        left_dc[0][mi_r + k] = y_dc_code;
                    }
                    if y_cul > 0 {
                        reconstruct_tx_block(
                            &mut ty_buf,
                            tw,
                            h,
                            bx,
                            by,
                            TX_16X16,
                            DCT_DCT,
                            false,
                            bd,
                            dq_y_dc,
                            dq_y_ac,
                            &quant_y,
                        );
                    }

                    // Chroma U & V transforms (8x8 for 4:2:0, 8x16 for 4:2:2, 16x16 for 4:4:4)
                    if !mono {
                        let cx4 = (bx >> sx) >> 2;
                        let cy4 = (by >> sy) >> 2;
                        let c_len = c_bw * c_bh;
                        for (plane_idx, src_c, dst_c) in [
                            (1usize, u, &mut tu_buf),
                            (2usize, v, &mut tv_buf),
                        ] {
                            let mut res_c = vec![0i32; c_len];
                            for r in 0..c_bh {
                                for c in 0..c_bw {
                                    res_c[r * c_bw + c] = i32::from(
                                        src_c[((by >> sy) + r) * cw + (((tx0 + bx) >> sx) + c)],
                                    ) - i32::from(
                                        dst_c[((by >> sy) + r) * tcw + ((bx >> sx) + c)],
                                    );
                                }
                            }
                            let mut coeff_c = vec![0i32; c_len];
                            let mut quant_c = vec![0i32; c_len];
                            forward_dct_2d(&res_c, c_bw, c_bh, &mut coeff_c);
                            let mut ab = 0u8;
                            for k in 0..c_w4 {
                                ab |= above_level[plane_idx][cx4 + k] | above_dc[plane_idx][cx4 + k];
                            }
                            let mut lf = 0u8;
                            for k in 0..c_h4 {
                                lf |= left_level[plane_idx][cy4 + k] | left_dc[plane_idx][cy4 + k];
                            }
                            let c_txb_ctx = usize::from(ab != 0) + usize::from(lf != 0) + 7;
                            let c_dc_ctx = dc_ctx_for(
                                &above_dc[plane_idx],
                                &left_dc[plane_idx],
                                cx4,
                                cy4,
                                c_w4,
                                c_h4,
                            );
                            let (c_cul, c_dc_sign) = encode_tx_block_coeffs(
                                enc,
                                cdfs,
                                c_tx_sz,
                                1,
                                c_txb_ctx,
                                c_dc_ctx,
                                !is_key,
                                DC_PRED,
                                true,
                                false,
                                dq_c_dc,
                                dq_c_ac,
                                &coeff_c,
                                &mut quant_c,
                            );
                            let c_dc_code = if c_dc_sign < 0 { 1u8 } else if c_dc_sign > 0 { 2u8 } else { 0u8 };
                            for k in 0..c_w4 {
                                above_level[plane_idx][cx4 + k] = c_cul;
                                above_dc[plane_idx][cx4 + k] = c_dc_code;
                            }
                            for k in 0..c_h4 {
                                left_level[plane_idx][cy4 + k] = c_cul;
                                left_dc[plane_idx][cy4 + k] = c_dc_code;
                            }
                            if c_cul > 0 {
                                reconstruct_tx_block(
                                    dst_c,
                                    tcw,
                                    ch,
                                    bx >> sx,
                                    by >> sy,
                                    c_tx_sz,
                                    DCT_DCT,
                                    false,
                                    bd,
                                    dq_c_dc,
                                    dq_c_ac,
                                    &quant_c,
                                );
                            }
                        }
                    }
                };

            let write_part = |enc: &mut Av1SymbolEncoder,
                              cdfs: &mut TileCdfs,
                              bsize_w_log2: &[u8],
                              bsize_h_log2: &[u8],
                              mi_r: usize,
                              mi_c: usize,
                              bsize: usize,
                              has_r: bool,
                              has_c: bool,
                              sym: usize| {
                let bsl = MI_WIDTH_LOG2[bsize] as u8;
                let above = mi_r > 0 && bsize_w_log2[(mi_r - 1) * mi_w + mi_c] < bsl;
                let left = mi_c > 0 && bsize_h_log2[mi_r * mi_w + (mi_c - 1)] < bsl;
                let pctx = usize::from(left) * 2 + usize::from(above);
                if has_r && has_c {
                    let cdf: &mut [u16] = match bsize {
                        BLOCK_64X64 => &mut cdfs.partition_w64[pctx],
                        BLOCK_32X32 => &mut cdfs.partition_w32[pctx],
                        _ => &mut cdfs.partition_w16[pctx],
                    };
                    enc.write_symbol(sym, cdf);
                } else if has_c {
                    let base: &[u16] = match bsize {
                        BLOCK_64X64 => &cdfs.partition_w64[pctx],
                        BLOCK_32X32 => &cdfs.partition_w32[pctx],
                        _ => &cdfs.partition_w16[pctx],
                    };
                    let mut edge = partition_edge_cdf(base, true, bsize);
                    let prev = enc.disable_cdf_update;
                    enc.disable_cdf_update = true;
                    enc.write_symbol(usize::from(sym == PARTITION_SPLIT), &mut edge);
                    enc.disable_cdf_update = prev;
                } else if has_r {
                    let base: &[u16] = match bsize {
                        BLOCK_64X64 => &cdfs.partition_w64[pctx],
                        BLOCK_32X32 => &cdfs.partition_w32[pctx],
                        _ => &cdfs.partition_w16[pctx],
                    };
                    let mut edge = partition_edge_cdf(base, false, bsize);
                    let prev = enc.disable_cdf_update;
                    enc.disable_cdf_update = true;
                    enc.write_symbol(usize::from(sym == PARTITION_SPLIT), &mut edge);
                    enc.disable_cdf_update = prev;
                }
            };

            // Partition each 64x64 SB -> 32x32 -> 16x16 blocks cleanly.
            for sby in (0..h).step_by(64) {
                for sbx in (0..tw).step_by(64) {
                    write_part(
                        &mut enc,
                        &mut cdfs,
                        &bsize_w_log2,
                        &bsize_h_log2,
                        sby / 4,
                        sbx / 4,
                        BLOCK_64X64,
                        sby + 32 < h,
                        sbx + 32 < tw,
                        PARTITION_SPLIT,
                    );
                    for qy in [0usize, 32] {
                        for qx in [0usize, 32] {
                            let by32 = sby + qy;
                            let bx32 = sbx + qx;
                            if by32 >= h || bx32 >= tw {
                                continue;
                            }
                            write_part(
                                &mut enc,
                                &mut cdfs,
                                &bsize_w_log2,
                                &bsize_h_log2,
                                by32 / 4,
                                bx32 / 4,
                                BLOCK_32X32,
                                by32 + 16 < h,
                                bx32 + 16 < tw,
                                PARTITION_SPLIT,
                            );
                            for suby in [0usize, 16] {
                                for subx in [0usize, 16] {
                                    let by16 = by32 + suby;
                                    let bx16 = bx32 + subx;
                                    if by16 >= h || bx16 >= tw {
                                        continue;
                                    }
                                    write_part(
                                        &mut enc,
                                        &mut cdfs,
                                        &bsize_w_log2,
                                        &bsize_h_log2,
                                        by16 / 4,
                                        bx16 / 4,
                                        BLOCK_16X16,
                                        by16 + 8 < h,
                                        bx16 + 8 < tw,
                                        PARTITION_NONE,
                                    );
                                    encode_block_16(
                                        &mut enc,
                                        &mut cdfs,
                                        &mut bsize_w_log2,
                                        &mut bsize_h_log2,
                                        bx16,
                                        by16,
                                    );
                                }
                            }
                        }
                    }
                }
            }

            for r in 0..h {
                for c in 0..tw {
                    recon_y16[r * w + tx0 + c] = ty_buf[r * tw + c];
                }
            }
            if !mono {
                for r in 0..ch {
                    for c in 0..tcw {
                        let dst = r * cw + (tx0 >> sx) + c;
                        let src = r * tcw + c;
                        recon_u16[dst] = tu_buf[src];
                        recon_v16[dst] = tv_buf[src];
                    }
                }
            }
            encoded_tiles.push(enc.finish());
        }

        let max_tile_sz = encoded_tiles
            .iter()
            .take(num_tiles.saturating_sub(1))
            .map(|t| t.len())
            .max()
            .unwrap_or(1);
        let tile_size_bytes_minus_1: u8 = if max_tile_sz <= 256 {
            0
        } else if max_tile_sz <= 65_536 {
            1
        } else if max_tile_sz <= 16_777_216 {
            2
        } else {
            3
        };

        let mut bw = RbspWriter::new();
        bw.write_bit(false); // show_existing_frame = 0
        bw.write_bits(frame_type, 2);
        bw.write_bit(show_frame);
        if !show_frame {
            bw.write_bit(true); // showable_frame = 1
        }
        if !(is_key && show_frame) {
            bw.write_bit(false); // error_resilient_mode = 0
        }
        bw.write_bit(false); // disable_cdf_update = 0
        bw.write_bit(false); // frame_size_override_flag = 0
        bw.write_bits(u32::from(self.order_hint & 0x7F), 7);
        if !is_key {
            bw.write_bits(7, 3); // primary_ref_frame = NONE
        }
        if !(is_key && show_frame) {
            bw.write_bits(u32::from(eff_refresh), 8);
        }
        if is_key {
            bw.write_bit(false); // render_and_frame_size_different = 0
        } else {
            bw.write_bit(false); // frame_refs_short_signaling = 0
            for _ in 0..7 {
                bw.write_bits(0, 3); // ref_frame_idx[*] = 0
            }
            bw.write_bit(false); // render_and_frame_size_different = 0
            bw.write_bit(false); // allow_high_precision_mv = 0
            bw.write_bit(false); // is_filter_switchable = 0
            bw.write_bits(STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP, 2);
            bw.write_bit(false); // is_motion_mode_switchable = 0
        }
        bw.write_bit(false); // disable_frame_end_update_cdf = 0
        bw.write_bit(true); // uniform_tile_spacing_flag
        let max_cols_log2 = if sb_cols <= 1 {
            0
        } else {
            (usize::BITS - (sb_cols - 1).leading_zeros()) as u8
        };
        for _ in 0..tile_cols_log2 {
            bw.write_bit(true);
        }
        if tile_cols_log2 < max_cols_log2 {
            bw.write_bit(false);
        }
        let sb_rows = (h + 63) / 64;
        if sb_rows > 1 {
            bw.write_bit(false);
        }
        if tile_cols_log2 > 0 {
            bw.write_bits(0, tile_cols_log2);
            bw.write_bits(u32::from(tile_size_bytes_minus_1), 2);
        }
        bw.write_bits(u32::from(self.base_q_idx), 8);
        bw.write_bit(false); // delta_q_y_dc = 0
        if !mono {
            bw.write_bit(false); // delta_q_u_dc = 0
            bw.write_bit(false); // delta_q_u_ac = 0
        }
        bw.write_bit(false); // using_qmatrix = 0
        bw.write_bit(false); // segmentation_enabled = 0
        bw.write_bit(false); // delta_q_present = 0
        bw.write_bits(0, 6); // loop_filter_level[0] = 0
        bw.write_bits(0, 6); // loop_filter_level[1] = 0
        bw.write_bits(0, 3); // loop_filter_sharpness = 0
        bw.write_bit(false); // loop_filter_delta_enabled = 0
        bw.write_bits(0, 2); // cdef_damping_minus_3 = 0
        bw.write_bits(0, 2); // cdef_bits = 0
        bw.write_bits(0, 4); // cdef_y_pri_strength[0]
        bw.write_bits(0, 2); // cdef_y_sec_strength[0]
        if !mono {
            bw.write_bits(0, 4); // cdef_uv_pri_strength[0]
            bw.write_bits(0, 2); // cdef_uv_sec_strength[0]
        }
        bw.write_bit(false); // TX_MODE_LARGEST
        if !is_key {
            bw.write_bit(false); // reference_select = 0
        }
        bw.write_bit(true); // reduced_tx_set = 1
        if !is_key {
            for _ in 0..7 {
                bw.write_bit(false);
            }
        }
        let mut frame_payload = bw.finish_byte_aligned();
        if num_tiles > 1 {
            frame_payload.push(0x00);
        }
        let sz_bytes = usize::from(tile_size_bytes_minus_1) + 1;
        for (idx, tile) in encoded_tiles.iter().enumerate() {
            if idx + 1 < num_tiles {
                let sz_m1 = (tile.len() - 1) as u32;
                for b in 0..sz_bytes {
                    frame_payload.push(((sz_m1 >> (b * 8)) & 0xFF) as u8);
                }
            }
            frame_payload.extend_from_slice(tile);
        }

        let mut out = Vec::with_capacity(self.seq_obu.len() + frame_payload.len() + 8);
        if is_key {
            out.extend_from_slice(&self.seq_obu);
        }
        out.push((OBU_FRAME << 3) | 0x02);
        write_obu_leb128(&mut out, frame_payload.len());
        out.extend_from_slice(&frame_payload);

        let shift = u32::from(bd.saturating_sub(8));
        let to8 = |v: u16| -> u8 {
            if shift == 0 {
                v.min(255) as u8
            } else {
                ((u32::from(v) + (1 << (shift - 1))) >> shift).min(255) as u8
            }
        };
        let recon_y8: Vec<u8> = recon_y16.iter().map(|&v| to8(v)).collect();
        let recon_u8: Vec<u8> = recon_u16.iter().map(|&v| to8(v)).collect();
        let recon_v8: Vec<u8> = recon_v16.iter().map(|&v| to8(v)).collect();
        let recon_frame = DecodedYuvFrame {
            width: w,
            height: h,
            bit_depth: bd,
            chroma_format: YuvChromaFormat::from_subsampling(
                mono,
                self.subsampling_x,
                self.subsampling_y,
            ),
            y: recon_y8,
            u: recon_u8,
            v: recon_v8,
            y16: if bd > 8 { recon_y16 } else { Vec::new() },
            u16_plane: if bd > 8 { recon_u16 } else { Vec::new() },
            v16_plane: if bd > 8 { recon_v16 } else { Vec::new() },
            field_order: H264FieldOrder::Progressive,
            high_bit_depth: None,
        };
        if eff_refresh != 0 {
            for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
                if (eff_refresh & (1u8 << r)) != 0 {
                    self.refs[r] = Some(recon_frame.clone());
                    self.ref_is_key[r] = is_key;
                }
            }
        }
        self.order_hint = self.order_hint.wrapping_add(1) & 0x7F;
        let _ = (
            self.fps,
            self.seq_profile,
            STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY,
            STD_VIDEO_AV1_TX_MODE_LARGEST,
        );
        Ok(out)
    }
}

/// Encode a single AV1 still keyframe (`OBU_SEQUENCE_HEADER` + `OBU_FRAME`)
/// and its ISO/IEC 14496-15 `av1C` configuration record at exact arbitrary
/// dimensions (`1..=65536`), 8/10/12-bit precision, 4:4:4 or monochrome 4:0:0,
/// using full AV1 §8.3.2 entropy contexts.
#[allow(clippy::too_many_arguments)]
pub fn encode_av1_still_keyframe(
    width: usize,
    height: usize,
    bit_depth: u8,
    mono_chrome: bool,
    color_primaries: u8,
    transfer_characteristics: u8,
    matrix_coefficients: u8,
    full_range: bool,
    y_in: &[u16],
    u_in: &[u16],
    v_in: &[u16],
) -> Result<(Vec<u8>, Vec<u8>), String> {
    // Exact reference: AV1 specification §5.5.1 uses 16-bit unsigned
    // `max_frame_width_minus_1` and `max_frame_height_minus_1` (1..=65536).
    if width == 0 || height == 0 || width > 65_536 || height > 65_536 {
        return Err(format!(
            "AV1 still dimensions must be in 1..=65536, got {width}x{height}"
        ));
    }
    // Exact reference: AV1 specification §5.5.2 defines 8-, 10-, and 12-bit
    // sample precisions.
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(format!(
            "AV1 supports 8, 10, or 12 bit depth, got {bit_depth}"
        ));
    }
    let expected = width
        .checked_mul(height)
        .ok_or("AV1 still dimensions overflow")?;
    if y_in.len() != expected {
        return Err("AV1 still luma plane size mismatch".into());
    }
    if !mono_chrome && (u_in.len() != expected || v_in.len() != expected) {
        return Err("AV1 still 4:4:4 chroma plane size mismatch".into());
    }

    // Exact reference: AV1 §A.2 profiles: 2 (Professional) for 12-bit,
    // 0 (Main) for 8/10-bit monochrome, 1 (High) for 8/10-bit 4:4:4.
    let seq_profile: u32 = if bit_depth == 12 {
        STD_VIDEO_AV1_PROFILE_PROFESSIONAL
    } else if mono_chrome {
        STD_VIDEO_AV1_PROFILE_MAIN
    } else {
        STD_VIDEO_AV1_PROFILE_HIGH
    };
    let subsampling_x = mono_chrome;
    let subsampling_y = mono_chrome;

    // Build AV1 §5.5.1 OBU_SEQUENCE_HEADER with exact dimensions and CICP.
    let w_minus_1 = (width - 1) as u32;
    let h_minus_1 = (height - 1) as u32;
    let w_bits = (32 - w_minus_1.leading_zeros()).max(1) as u8;
    let h_bits = (32 - h_minus_1.leading_zeros()).max(1) as u8;
    // Exact reference: AV1 §A.3 level index 31 signals maximum parameters.
    let seq_level_idx: u8 = 31;
    let mut seq_bw = RbspWriter::new();
    seq_bw.write_bits(seq_profile, 3);
    seq_bw.write_bit(false); // still_picture
    seq_bw.write_bit(false); // reduced_still_picture_header
    seq_bw.write_bit(false); // timing_info_present_flag
    seq_bw.write_bit(false); // initial_display_delay_present_flag
    seq_bw.write_bits(0, 5); // operating_points_cnt_minus_1 = 0
    seq_bw.write_bits(0, 12); // operating_point_idc[0]
    seq_bw.write_bits(u32::from(seq_level_idx), 5);
    seq_bw.write_bit(false); // seq_tier[0] = Main
    seq_bw.write_bits((w_bits - 1) as u32, 4);
    seq_bw.write_bits((h_bits - 1) as u32, 4);
    seq_bw.write_bits(w_minus_1, w_bits);
    seq_bw.write_bits(h_minus_1, h_bits);
    seq_bw.write_bit(false); // frame_id_numbers_present_flag
    seq_bw.write_bit(false); // use_128x128_superblock = 0 (64x64)
    seq_bw.write_bit(false); // enable_filter_intra
    seq_bw.write_bit(false); // enable_intra_edge_filter
    seq_bw.write_bit(false); // enable_interintra_compound
    seq_bw.write_bit(false); // enable_masked_compound
    seq_bw.write_bit(false); // enable_warped_motion
    seq_bw.write_bit(false); // enable_dual_filter
    seq_bw.write_bit(false); // enable_order_hint
    seq_bw.write_bit(true); // seq_choose_screen_content_tools
    seq_bw.write_bit(true); // seq_choose_integer_mv
    seq_bw.write_bit(false); // enable_superres
    seq_bw.write_bit(false); // enable_cdef
    seq_bw.write_bit(false); // enable_restoration
    // color_config() (AV1 §5.5.2)
    let high_bd = bit_depth >= 10;
    let twelve_bit = bit_depth == 12;
    seq_bw.write_bit(high_bd);
    if seq_profile == STD_VIDEO_AV1_PROFILE_PROFESSIONAL && high_bd {
        seq_bw.write_bit(twelve_bit);
    }
    if seq_profile != STD_VIDEO_AV1_PROFILE_HIGH {
        seq_bw.write_bit(mono_chrome);
    }
    seq_bw.write_bit(true); // color_description_present_flag
    seq_bw.write_bits(u32::from(color_primaries), 8);
    seq_bw.write_bits(u32::from(transfer_characteristics), 8);
    seq_bw.write_bits(u32::from(matrix_coefficients), 8);
    if mono_chrome {
        seq_bw.write_bit(full_range);
    } else if color_primaries == 1 && transfer_characteristics == 13 && matrix_coefficients == 0 {
        seq_bw.write_bit(false); // separate_uv_delta_q
    } else {
        seq_bw.write_bit(full_range);
        if seq_profile == STD_VIDEO_AV1_PROFILE_PROFESSIONAL && twelve_bit {
            seq_bw.write_bit(false); // subsampling_x = 0 => 4:4:4
        }
        seq_bw.write_bit(false); // separate_uv_delta_q
    }
    seq_bw.write_bit(false); // film_grain_params_present
    // Exact reference: AV1 specification §5.3.2 defines OBU_SEQUENCE_HEADER = 1.
    const OBU_SEQUENCE_HEADER: u8 = 1;
    let seq_payload = finish_av1_obu_bits(seq_bw);
    let mut seq_obu = Vec::with_capacity(4 + seq_payload.len());
    seq_obu.push((OBU_SEQUENCE_HEADER << 3) | 0x02);
    write_obu_leb128(&mut seq_obu, seq_payload.len());
    seq_obu.extend_from_slice(&seq_payload);

    // Build ISO/IEC 14496-15 av1C record.
    let mut av1c = Vec::with_capacity(4 + seq_obu.len());
    av1c.push(0x81); // marker=1, version=1
    av1c.push(((seq_profile as u8 & 0x07) << 5) | (seq_level_idx & 0x1F));
    av1c.push(
        (u8::from(high_bd) << 6)
            | (u8::from(twelve_bit) << 5)
            | (u8::from(mono_chrome) << 4)
            | (u8::from(subsampling_x) << 3)
            | (u8::from(subsampling_y) << 2),
    );
    av1c.push(0x00);
    av1c.extend_from_slice(&seq_obu);

    // Pad planes to AV1 8-pixel coded grid (`mi_cols * 4`, `mi_rows * 4`).
    let coded_w = ((width + 7) >> 3) << 3;
    let coded_h = ((height + 7) >> 3) << 3;
    let mid = 1u16 << (u32::from(bit_depth) - 1);
    let pad_plane = |src: &[u16]| -> Vec<u16> {
        let mut dst = vec![mid; coded_w * coded_h];
        for r in 0..coded_h {
            let sr = r.min(height - 1);
            for c in 0..coded_w {
                let sc = c.min(width - 1);
                dst[r * coded_w + c] = src[sr * width + sc];
            }
        }
        dst
    };
    let y_pad = pad_plane(y_in);
    let u_pad = if mono_chrome {
        Vec::new()
    } else {
        pad_plane(u_in)
    };
    let v_pad = if mono_chrome {
        Vec::new()
    } else {
        pad_plane(v_in)
    };

    // Exact reference: AV1 §5.9.15 tile limits (max tile width = 64 SBs =
    // 4096 px, max tile area = 2304 SBs = 4096 x 2304 px).
    let tile_log2 = |blk_size: usize, target: usize| -> u8 {
        let mut k = 0u8;
        while (blk_size << k) < target {
            k += 1;
        }
        k
    };
    let sb_cols = coded_w.div_ceil(64);
    let sb_rows = coded_h.div_ceil(64);
    let min_log2_tc = tile_log2(64, sb_cols);
    let max_log2_tc = tile_log2(1, sb_cols.min(64));
    let min_log2_tiles = tile_log2(2304, sb_cols * sb_rows).max(min_log2_tc);
    let min_log2_tr = min_log2_tiles.saturating_sub(min_log2_tc);
    let max_log2_tr = tile_log2(1, sb_rows.min(64));
    let tile_cols_log2 = min_log2_tc;
    let tile_rows_log2 = min_log2_tr;

    let tile_width_sb = (sb_cols + (1 << tile_cols_log2) - 1) >> tile_cols_log2;
    let tile_height_sb = (sb_rows + (1 << tile_rows_log2) - 1) >> tile_rows_log2;
    let mut col_ranges = Vec::new();
    let mut start_sb = 0usize;
    while start_sb < sb_cols {
        let x0 = start_sb * 64;
        let tw = (tile_width_sb * 64).min(coded_w - x0);
        col_ranges.push((x0, tw));
        start_sb += tile_width_sb;
    }
    let mut row_ranges = Vec::new();
    let mut start_sbr = 0usize;
    while start_sbr < sb_rows {
        let y0 = start_sbr * 64;
        let th = (tile_height_sb * 64).min(coded_h - y0);
        row_ranges.push((y0, th));
        start_sbr += tile_height_sb;
    }
    let num_tiles = row_ranges.len() * col_ranges.len();

    // Exact reference: base_q_idx = 1 is the lowest non-zero AV1 DCT quantizer
    // index (AV1 §5.9.12 quantization_params range 1..=255 for DCT coding).
    let base_q_idx: u8 = 1;
    let (dq_y_dc, dq_y_ac) = get_dq_dc_ac(bit_depth, base_q_idx, 0, 0);
    let (dq_c_dc, dq_c_ac) = get_dq_dc_ac(bit_depth, base_q_idx, 0, 0);

    let mut encoded_tiles: Vec<Vec<u8>> = Vec::with_capacity(num_tiles);
    for &(ty0, th) in &row_ranges {
        for &(tx0, tw) in &col_ranges {
            let mut enc = Av1SymbolEncoder::new(false);
            let mut cdfs = TileCdfs::default_for_q(base_q_idx);
            let mut ty_buf = vec![mid; tw * th];
            let mut tu_buf = if mono_chrome {
                Vec::new()
            } else {
                vec![mid; tw * th]
            };
            let mut tv_buf = if mono_chrome {
                Vec::new()
            } else {
                vec![mid; tw * th]
            };
            let mi_w = tw / 4;
            let mi_h = th / 4;
            let mut y_modes = vec![DC_PRED; mi_w * mi_h];
            let mut bsize_w_log2 = vec![0u8; mi_w * mi_h];
            let mut bsize_h_log2 = vec![0u8; mi_w * mi_h];
            let mut above_level = [vec![0u8; mi_w], vec![0u8; mi_w], vec![0u8; mi_w]];
            let mut left_level = [vec![0u8; mi_h], vec![0u8; mi_h], vec![0u8; mi_h]];
            let mut above_dc = [vec![0u8; mi_w], vec![0u8; mi_w], vec![0u8; mi_w]];
            let mut left_dc = [vec![0u8; mi_h], vec![0u8; mi_h], vec![0u8; mi_h]];

            let mut encode_square_block =
                |enc: &mut Av1SymbolEncoder,
                 cdfs: &mut TileCdfs,
                 bsize_w_log2: &mut [u8],
                 bsize_h_log2: &mut [u8],
                 bx: usize,
                 by: usize,
                 bs: usize| {
                    let mi_r = by / 4;
                    let mi_c = bx / 4;
                    let w4 = bs / 4;
                    let bs_log2 = bs.trailing_zeros() as usize;
                    let mi_log2 = w4.trailing_zeros() as u8;
                    let tx_sz = if bs == 16 { TX_16X16 } else { TX_8X8 };
                    if bx == 0 && by % 64 == 0 {
                        for p in 0..3 {
                            left_level[p].fill(0);
                            left_dc[p].fill(0);
                        }
                    }
                    let avail_u = mi_r > 0;
                    let avail_l = mi_c > 0;
                    enc.write_symbol(0, &mut cdfs.skip[0]);

                    let above_mode = if avail_u {
                        y_modes[(mi_r - 1) * mi_w + mi_c]
                    } else {
                        DC_PRED
                    };
                    let left_mode = if avail_l {
                        y_modes[mi_r * mi_w + (mi_c - 1)]
                    } else {
                        DC_PRED
                    };
                    enc.write_symbol(
                        usize::from(DC_PRED),
                        &mut cdfs.kf_y_mode[intra_mode_ctx(above_mode)][intra_mode_ctx(left_mode)],
                    );
                    if !mono_chrome {
                        enc.write_symbol(usize::from(DC_PRED), &mut cdfs.uv_mode_cfl[0]);
                    }
                    predict_intra_plane(
                        &mut ty_buf,
                        tw,
                        tw - 1,
                        th - 1,
                        bx,
                        by,
                        bs_log2,
                        bs_log2,
                        avail_l,
                        avail_u,
                        false,
                        false,
                        DC_PRED,
                        0,
                        false,
                        0,
                        false,
                        false,
                        bit_depth,
                    );
                    if !mono_chrome {
                        predict_intra_plane(
                            &mut tu_buf,
                            tw,
                            tw - 1,
                            th - 1,
                            bx,
                            by,
                            bs_log2,
                            bs_log2,
                            avail_l,
                            avail_u,
                            false,
                            false,
                            DC_PRED,
                            0,
                            false,
                            0,
                            false,
                            false,
                            bit_depth,
                        );
                        predict_intra_plane(
                            &mut tv_buf,
                            tw,
                            tw - 1,
                            th - 1,
                            bx,
                            by,
                            bs_log2,
                            bs_log2,
                            avail_l,
                            avail_u,
                            false,
                            false,
                            DC_PRED,
                            0,
                            false,
                            0,
                            false,
                            false,
                            bit_depth,
                        );
                    }

                    for r in mi_r..mi_r + w4 {
                        for c in mi_c..mi_c + w4 {
                            let idx = r * mi_w + c;
                            y_modes[idx] = DC_PRED;
                            bsize_w_log2[idx] = mi_log2;
                            bsize_h_log2[idx] = mi_log2;
                        }
                    }

                    let dc_ctx_for = |above_dc_p: &[u8],
                                      left_dc_p: &[u8],
                                      x4: usize,
                                      y4: usize,
                                      n4: usize|
                     -> usize {
                        let mut s = 0i32;
                        for k in 0..n4 {
                            if x4 + k < above_dc_p.len() {
                                match above_dc_p[x4 + k] {
                                    1 => s -= 1,
                                    2 => s += 1,
                                    _ => {}
                                }
                            }
                        }
                        for k in 0..n4 {
                            if y4 + k < left_dc_p.len() {
                                match left_dc_p[y4 + k] {
                                    1 => s -= 1,
                                    2 => s += 1,
                                    _ => {}
                                }
                            }
                        }
                        if s < 0 {
                            1
                        } else if s > 0 {
                            2
                        } else {
                            0
                        }
                    };

                    let len = bs * bs;
                    let mut res_y = vec![0i32; len];
                    for r in 0..bs {
                        for c in 0..bs {
                            res_y[r * bs + c] = i32::from(y_pad[(ty0 + by + r) * coded_w + (tx0 + bx + c)])
                                - i32::from(ty_buf[(by + r) * tw + (bx + c)]);
                        }
                    }
                    let mut coeff_y = vec![0i32; len];
                    let mut quant_y = vec![0i32; len];
                    forward_dct_2d(&res_y, bs, bs, &mut coeff_y);
                    let y_dc_ctx = dc_ctx_for(&above_dc[0], &left_dc[0], mi_c, mi_r, w4);
                    let (y_cul, y_dc_sign) = encode_tx_block_coeffs(
                        enc,
                        cdfs,
                        tx_sz,
                        0,
                        0,
                        y_dc_ctx,
                        false,
                        DC_PRED,
                        true,
                        false,
                        dq_y_dc,
                        dq_y_ac,
                        &coeff_y,
                        &mut quant_y,
                    );
                    let y_dc_code = if y_dc_sign < 0 {
                        1u8
                    } else if y_dc_sign > 0 {
                        2u8
                    } else {
                        0u8
                    };
                    for k in 0..w4 {
                        above_level[0][mi_c + k] = y_cul;
                        above_dc[0][mi_c + k] = y_dc_code;
                        left_level[0][mi_r + k] = y_cul;
                        left_dc[0][mi_r + k] = y_dc_code;
                    }
                    if y_cul > 0 {
                        reconstruct_tx_block(
                            &mut ty_buf,
                            tw,
                            th,
                            bx,
                            by,
                            tx_sz,
                            DCT_DCT,
                            false,
                            bit_depth,
                            dq_y_dc,
                            dq_y_ac,
                            &quant_y,
                        );
                    }

                    if !mono_chrome {
                        for (plane_idx, src_c, dst_c) in [
                            (1usize, u_pad.as_slice(), &mut tu_buf),
                            (2usize, v_pad.as_slice(), &mut tv_buf),
                        ] {
                            let mut res_c = vec![0i32; len];
                            for r in 0..bs {
                                for c in 0..bs {
                                    res_c[r * bs + c] =
                                        i32::from(src_c[(ty0 + by + r) * coded_w + (tx0 + bx + c)])
                                            - i32::from(dst_c[(by + r) * tw + (bx + c)]);
                                }
                            }
                            let mut coeff_c = vec![0i32; len];
                            let mut quant_c = vec![0i32; len];
                            forward_dct_2d(&res_c, bs, bs, &mut coeff_c);
                            let mut ab = 0u8;
                            for k in 0..w4 {
                                ab |= above_level[plane_idx][mi_c + k] | above_dc[plane_idx][mi_c + k];
                            }
                            let mut lf = 0u8;
                            for k in 0..w4 {
                                lf |= left_level[plane_idx][mi_r + k] | left_dc[plane_idx][mi_r + k];
                            }
                            let c_txb_ctx = usize::from(ab != 0) + usize::from(lf != 0) + 7;
                            let c_dc_ctx = dc_ctx_for(&above_dc[plane_idx], &left_dc[plane_idx], mi_c, mi_r, w4);
                            let (c_cul, c_dc_sign) = encode_tx_block_coeffs(
                                enc,
                                cdfs,
                                tx_sz,
                                1,
                                c_txb_ctx,
                                c_dc_ctx,
                                false,
                                DC_PRED,
                                true,
                                false,
                                dq_c_dc,
                                dq_c_ac,
                                &coeff_c,
                                &mut quant_c,
                            );
                            let c_dc_code = if c_dc_sign < 0 {
                                1u8
                            } else if c_dc_sign > 0 {
                                2u8
                            } else {
                                0u8
                            };
                            for k in 0..w4 {
                                above_level[plane_idx][mi_c + k] = c_cul;
                                above_dc[plane_idx][mi_c + k] = c_dc_code;
                                left_level[plane_idx][mi_r + k] = c_cul;
                                left_dc[plane_idx][mi_r + k] = c_dc_code;
                            }
                            if c_cul > 0 {
                                reconstruct_tx_block(
                                    dst_c,
                                    tw,
                                    th,
                                    bx,
                                    by,
                                    tx_sz,
                                    DCT_DCT,
                                    false,
                                    bit_depth,
                                    dq_c_dc,
                                    dq_c_ac,
                                    &quant_c,
                                );
                            }
                        }
                    }
                };

            let write_part = |enc: &mut Av1SymbolEncoder,
                              cdfs: &mut TileCdfs,
                              bsize_w_log2: &[u8],
                              bsize_h_log2: &[u8],
                              mi_r: usize,
                              mi_c: usize,
                              bsize: usize,
                              has_r: bool,
                              has_c: bool,
                              sym: usize| {
                let bsl = MI_WIDTH_LOG2[bsize] as u8;
                let above = mi_r > 0 && bsize_w_log2[(mi_r - 1) * mi_w + mi_c] < bsl;
                let left = mi_c > 0 && bsize_h_log2[mi_r * mi_w + (mi_c - 1)] < bsl;
                let pctx = usize::from(left) * 2 + usize::from(above);
                if has_r && has_c {
                    let cdf: &mut [u16] = match bsize {
                        BLOCK_64X64 => &mut cdfs.partition_w64[pctx],
                        BLOCK_32X32 => &mut cdfs.partition_w32[pctx],
                        BLOCK_16X16 => &mut cdfs.partition_w16[pctx],
                        _ => &mut cdfs.partition_w8[pctx],
                    };
                    enc.write_symbol(sym, cdf);
                } else if has_c {
                    let base: &[u16] = match bsize {
                        BLOCK_64X64 => &cdfs.partition_w64[pctx],
                        BLOCK_32X32 => &cdfs.partition_w32[pctx],
                        BLOCK_16X16 => &cdfs.partition_w16[pctx],
                        _ => &cdfs.partition_w8[pctx],
                    };
                    let mut edge = partition_edge_cdf(base, true, bsize);
                    let prev = enc.disable_cdf_update;
                    enc.disable_cdf_update = true;
                    enc.write_symbol(usize::from(sym == PARTITION_SPLIT), &mut edge);
                    enc.disable_cdf_update = prev;
                } else if has_r {
                    let base: &[u16] = match bsize {
                        BLOCK_64X64 => &cdfs.partition_w64[pctx],
                        BLOCK_32X32 => &cdfs.partition_w32[pctx],
                        BLOCK_16X16 => &cdfs.partition_w16[pctx],
                        _ => &cdfs.partition_w8[pctx],
                    };
                    let mut edge = partition_edge_cdf(base, false, bsize);
                    let prev = enc.disable_cdf_update;
                    enc.disable_cdf_update = true;
                    enc.write_symbol(usize::from(sym == PARTITION_SPLIT), &mut edge);
                    enc.disable_cdf_update = prev;
                }
            };

            for sby in (0..th).step_by(64) {
                for sbx in (0..tw).step_by(64) {
                    write_part(
                        &mut enc,
                        &mut cdfs,
                        &bsize_w_log2,
                        &bsize_h_log2,
                        sby / 4,
                        sbx / 4,
                        BLOCK_64X64,
                        sby + 32 < th,
                        sbx + 32 < tw,
                        PARTITION_SPLIT,
                    );
                    for qy in [0usize, 32] {
                        for qx in [0usize, 32] {
                            let by32 = sby + qy;
                            let bx32 = sbx + qx;
                            if by32 >= th || bx32 >= tw {
                                continue;
                            }
                            write_part(
                                &mut enc,
                                &mut cdfs,
                                &bsize_w_log2,
                                &bsize_h_log2,
                                by32 / 4,
                                bx32 / 4,
                                BLOCK_32X32,
                                by32 + 16 < th,
                                bx32 + 16 < tw,
                                PARTITION_SPLIT,
                            );
                            for suby in [0usize, 16] {
                                for subx in [0usize, 16] {
                                    let by16 = by32 + suby;
                                    let bx16 = bx32 + subx;
                                    if by16 >= th || bx16 >= tw {
                                        continue;
                                    }
                                    let has_r16 = by16 + 8 < th;
                                    let has_c16 = bx16 + 8 < tw;
                                    if has_r16 && has_c16 {
                                        write_part(
                                            &mut enc,
                                            &mut cdfs,
                                            &bsize_w_log2,
                                            &bsize_h_log2,
                                            by16 / 4,
                                            bx16 / 4,
                                            BLOCK_16X16,
                                            true,
                                            true,
                                            PARTITION_NONE,
                                        );
                                        encode_square_block(
                                            &mut enc,
                                            &mut cdfs,
                                            &mut bsize_w_log2,
                                            &mut bsize_h_log2,
                                            bx16,
                                            by16,
                                            16,
                                        );
                                    } else {
                                        write_part(
                                            &mut enc,
                                            &mut cdfs,
                                            &bsize_w_log2,
                                            &bsize_h_log2,
                                            by16 / 4,
                                            bx16 / 4,
                                            BLOCK_16X16,
                                            has_r16,
                                            has_c16,
                                            PARTITION_SPLIT,
                                        );
                                        for suby8 in [0usize, 8] {
                                            for subx8 in [0usize, 8] {
                                                let by8 = by16 + suby8;
                                                let bx8 = bx16 + subx8;
                                                if by8 >= th || bx8 >= tw {
                                                    continue;
                                                }
                                                write_part(
                                                    &mut enc,
                                                    &mut cdfs,
                                                    &bsize_w_log2,
                                                    &bsize_h_log2,
                                                    by8 / 4,
                                                    bx8 / 4,
                                                    BLOCK_8X8,
                                                    true,
                                                    true,
                                                    PARTITION_NONE,
                                                );
                                                encode_square_block(
                                                    &mut enc,
                                                    &mut cdfs,
                                                    &mut bsize_w_log2,
                                                    &mut bsize_h_log2,
                                                    bx8,
                                                    by8,
                                                    8,
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            encoded_tiles.push(enc.finish());
        }
    }

    let max_tile_sz = encoded_tiles
        .iter()
        .take(num_tiles.saturating_sub(1))
        .map(|t| t.len())
        .max()
        .unwrap_or(1);
    let tile_size_bytes_minus_1: u8 = if max_tile_sz <= 256 {
        0
    } else if max_tile_sz <= 65_536 {
        1
    } else if max_tile_sz <= 16_777_216 {
        2
    } else {
        3
    };

    // Uncompressed KEY_FRAME header (AV1 §5.9.2).
    let mut bw = RbspWriter::new();
    bw.write_bit(false); // show_existing_frame = 0
    bw.write_bits(STD_VIDEO_AV1_FRAME_TYPE_KEY, 2);
    bw.write_bit(true); // show_frame = 1
    bw.write_bit(false); // disable_cdf_update = 0
    bw.write_bit(false); // allow_screen_content_tools = 0
    bw.write_bit(false); // frame_size_override_flag = 0
    bw.write_bit(false); // render_and_frame_size_different = 0
    bw.write_bit(true); // disable_frame_end_update_cdf = 1
    // tile_info()
    bw.write_bit(true); // uniform_tile_spacing_flag
    if tile_cols_log2 < max_log2_tc {
        bw.write_bit(false); // increment_tile_cols_log2 = 0
    }
    if tile_rows_log2 < max_log2_tr {
        bw.write_bit(false); // increment_tile_rows_log2 = 0
    }
    if tile_cols_log2 > 0 || tile_rows_log2 > 0 {
        bw.write_bits(0, tile_cols_log2 + tile_rows_log2);
        bw.write_bits(u32::from(tile_size_bytes_minus_1), 2);
    }
    // quantization_params()
    bw.write_bits(u32::from(base_q_idx), 8);
    bw.write_bit(false); // DeltaQYDc
    if !mono_chrome {
        bw.write_bit(false); // DeltaQUDc
        bw.write_bit(false); // DeltaQUAc
    }
    bw.write_bit(false); // using_qmatrix
    // segmentation_params()
    bw.write_bit(false); // segmentation_enabled
    // delta_q_params()
    bw.write_bit(false); // delta_q_present
    // loop_filter_params()
    bw.write_bits(0, 6); // loop_filter_level[0]
    bw.write_bits(0, 6); // loop_filter_level[1]
    bw.write_bits(0, 3); // loop_filter_sharpness
    bw.write_bit(false); // loop_filter_delta_enabled
    // tx_mode()
    bw.write_bit(false); // TX_MODE_LARGEST
    // reduced_tx_set
    bw.write_bit(true);

    let mut frame_payload = bw.finish_byte_aligned();
    if num_tiles > 1 {
        frame_payload.push(0x00);
    }
    let sz_bytes = usize::from(tile_size_bytes_minus_1) + 1;
    for (idx, tile) in encoded_tiles.iter().enumerate() {
        if idx + 1 < num_tiles {
            let sz_m1 = (tile.len() - 1) as u32;
            for b in 0..sz_bytes {
                frame_payload.push(((sz_m1 >> (b * 8)) & 0xFF) as u8);
            }
        }
        frame_payload.extend_from_slice(tile);
    }

    let mut coded = Vec::with_capacity(seq_obu.len() + frame_payload.len() + 8);
    coded.extend_from_slice(&seq_obu);
    coded.push((OBU_FRAME << 3) | 0x02);
    write_obu_leb128(&mut coded, frame_payload.len());
    coded.extend_from_slice(&frame_payload);
    Ok((av1c, coded))
}

#[cfg(test)]
#[path = "av1_test_vectors.rs"]
pub(crate) mod av1_test_vectors;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn av1_symbol_range_coder_roundtrips_adaptive_cdfs_bools_and_golomb() {
        let mut enc = Av1SymbolEncoder::new(false);
        let mut cdf_enc = DEFAULT_KF_Y_MODE_CDF[0][0];
        let mut mv_enc = DEFAULT_MV_CLASS_CDF[0];

        let mut expected_syms = Vec::new();
        let mut expected_bools = Vec::new();
        let mut expected_golomb = Vec::new();
        let mut state = 0x1234_5678u32;
        for _ in 0..500 {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let s1 = (state % 13) as usize;
            let s2 = ((state >> 8) % 11) as usize;
            let b = ((state >> 16) & 1) != 0;
            let g = (state >> 20) % 90;
            enc.write_symbol(s1, &mut cdf_enc);
            enc.write_symbol(s2, &mut mv_enc);
            enc.write_bool(b);
            enc.write_golomb(g);
            expected_syms.push((s1, s2));
            expected_bools.push(b);
            expected_golomb.push(g);
        }
        let bytes = enc.finish();

        let mut dec = Av1SymbolDecoder::new(&bytes, false);
        let mut cdf_dec = DEFAULT_KF_Y_MODE_CDF[0][0];
        let mut mv_dec = DEFAULT_MV_CLASS_CDF[0];
        for i in 0..500 {
            let s1 = dec.read_symbol(&mut cdf_dec);
            let s2 = dec.read_symbol(&mut mv_dec);
            let b = dec.read_bool();
            let g = dec.read_golomb();
            assert_eq!((s1, s2), expected_syms[i], "symbol mismatch at {i}");
            assert_eq!(b, expected_bools[i], "bool mismatch at {i}");
            assert_eq!(g, expected_golomb[i], "golomb mismatch at {i}");
        }
        assert_eq!(cdf_enc, cdf_dec, "adapted CDF states must stay bit-exact");
        assert_eq!(mv_enc, mv_dec, "adapted MV CDF states must stay bit-exact");
    }

    #[test]
    fn software_av1_decoder_decodes_multitile_key_inter_and_show_existing_frames() {
        let (w, h) = (128usize, 64usize);
        let mut enc = RealAv1Encoder::new(w, h, 30, 16, 1); // 2 tiles across 128px (2 x 64px SBs)
        let av1c = enc.av1c_record();

        let make_yuv = |shift: usize| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            let mut y = vec![0u8; w * h];
            for r in 0..h {
                for c in 0..w {
                    y[r * w + c] = (32 + ((c * 2 + r + shift * 11) % 180)) as u8;
                }
            }
            let cw = w / 2;
            let ch = h / 2;
            let mut u = vec![0u8; cw * ch];
            let mut v = vec![0u8; cw * ch];
            for r in 0..ch {
                for c in 0..cw {
                    u[r * cw + c] = (72 + ((c * 2 + shift * 7) % 110)) as u8;
                    v[r * cw + c] = (188 - ((r * 2 + shift * 5) % 110)) as u8;
                }
            }
            (y, u, v)
        };

        let (y0, u0, v0) = make_yuv(0);
        let (y1, u1, v1) = make_yuv(1);
        let (y2, u2, v2) = make_yuv(2);

        let tu0 = enc.encode_yuv420p(&y0, &u0, &v0, true, true, 0xFF).unwrap();
        let hidden = enc.encode_yuv420p(&y1, &u1, &v1, false, false, 1 << 2).unwrap();
        let tu2 = enc.encode_yuv420p(&y2, &u2, &v2, false, true, 1 << 1).unwrap();
        let tu3 = enc.encode_show_existing_frame(2);

        let mut dec = SoftwareAv1Decoder::from_av1c(&av1c).expect("av1C opens");
        let f0 = dec.decode_temporal_unit(&tu0).expect("keyframe decodes");
        assert_eq!(f0.len(), 1);
        assert_eq!(dec.last_tile_count(), 2);

        let f_hidden = dec.decode_temporal_unit(&hidden).expect("hidden frame decodes");
        assert!(f_hidden.is_empty(), "show_frame=0 emits no display frame yet");

        let f2 = dec.decode_temporal_unit(&tu2).expect("inter frame decodes");
        assert_eq!(f2.len(), 1);

        let f3 = dec.decode_temporal_unit(&tu3).expect("show_existing_frame decodes");
        assert_eq!(f3.len(), 1);

        let mad = |a: &[u8], b: &[u8]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| f64::from(x.abs_diff(y)))
                .sum::<f64>()
                / a.len() as f64
        };
        assert!(mad(&f0[0].y, &y0) < 4.0, "keyframe luma MAD={:.2}", mad(&f0[0].y, &y0));
        assert!(mad(&f0[0].u, &u0) < 4.0, "keyframe U MAD={:.2}", mad(&f0[0].u, &u0));
        assert!(mad(&f0[0].v, &v0) < 4.0, "keyframe V MAD={:.2}", mad(&f0[0].v, &v0));
        assert!(mad(&f2[0].y, &y2) < 4.0, "inter luma MAD={:.2}", mad(&f2[0].y, &y2));
        assert!(mad(&f3[0].y, &y1) < 4.0, "show_existing luma MAD={:.2}", mad(&f3[0].y, &y1));
        assert!(mad(&f3[0].u, &u1) < 4.0, "show_existing U MAD={:.2}", mad(&f3[0].u, &u1));
        assert!(mad(&f3[0].v, &v1) < 4.0, "show_existing V MAD={:.2}", mad(&f3[0].v, &v1));
    }

    #[test]
    fn av1_mv_component_roundtrips_high_precision_and_integer_modes() {
        let mut enc = Av1SymbolEncoder::new(false);
        let mut enc_cdfs = TileCdfs::default_for_q(32);
        let samples = [
            (0usize, -2i32, true, false),
            (1usize, 4i32, true, false),
            (0usize, -18i32, true, false),
            (1usize, 66i32, true, false),
            (0usize, -254i32, true, false),
            (1usize, 1024i32, true, false),
            (0usize, -16i32, false, true),
            (1usize, 48i32, false, true),
        ];
        for &(comp, mv_16, allow_hp, force_int) in &samples {
            write_mv_component(&mut enc, &mut enc_cdfs, comp, mv_16, allow_hp, force_int);
        }
        let bytes = enc.finish();
        let mut dec = Av1SymbolDecoder::new(&bytes, false);
        let mut dec_cdfs = TileCdfs::default_for_q(32);
        for &(comp, expected_mv_16, allow_hp, force_int) in &samples {
            let decoded = read_mv_component(&mut dec, &mut dec_cdfs, comp, allow_hp, force_int);
            assert_eq!(decoded, expected_mv_16, "MV component mismatch");
        }
    }

    fn fnv1a64(bytes: &[u8]) -> u64 {
        let mut h = 0xcbf29ce484222325u64;
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100000001b3);
        }
        h
    }

    fn parse_ivf_frames(ivf: &[u8]) -> (usize, usize, Vec<&[u8]>) {
        assert!(ivf.len() >= 32 && &ivf[0..4] == b"DKIF");
        let w = u16::from_le_bytes([ivf[12], ivf[13]]) as usize;
        let h = u16::from_le_bytes([ivf[14], ivf[15]]) as usize;
        let mut off = 32usize;
        let mut frames = Vec::new();
        while off + 12 <= ivf.len() {
            let sz = u32::from_le_bytes([ivf[off], ivf[off + 1], ivf[off + 2], ivf[off + 3]])
                as usize;
            off += 12;
            frames.push(&ivf[off..off + sz]);
            off += sz;
        }
        (w, h, frames)
    }

    fn block8_means(plane: &[u8], w: usize, h: usize) -> Vec<u8> {
        let mut out = Vec::new();
        for by in (0..h).step_by(8) {
            for bx in (0..w).step_by(8) {
                let mut sum = 0u32;
                let mut n = 0u32;
                for y in by..(by + 8).min(h) {
                    let row = y * w;
                    for x in bx..(bx + 8).min(w) {
                        sum += u32::from(plane[row + x]);
                        n += 1;
                    }
                }
                out.push(((sum + n / 2) / n) as u8);
            }
        }
        out
    }

    #[test]
    fn libaom_and_svtav1_flat_gray_frames_decode_bit_exact() {
        use super::av1_test_vectors::{IVF_AOM_FLAT_GRAY_64X64, IVF_SVT_FLAT_GRAY_64X64};
        for (name, ivf) in [
            ("libaom flat gray 64x64", IVF_AOM_FLAT_GRAY_64X64),
            ("SVT-AV1 flat gray 64x64", IVF_SVT_FLAT_GRAY_64X64),
        ] {
            let (w, h, tus) = parse_ivf_frames(ivf);
            assert_eq!((w, h, tus.len()), (64, 64, 1));
            let mut dec = SoftwareAv1Decoder::from_sequence_obu(tus[0])
                .unwrap_or_else(|e| panic!("{name}: open failed: {e}"));
            let out = dec
                .decode_temporal_unit(tus[0])
                .unwrap_or_else(|e| panic!("{name}: decode failed: {e}"));
            assert_eq!(out.len(), 1);
            let frame = &out[0];
            assert_eq!((frame.width, frame.height), (64, 64));
            assert!(
                frame.y.iter().all(|&p| p == 126),
                "{name}: expected every Y pixel == 126 (bit-exact vs libdav1d)"
            );
            assert!(
                frame.u.iter().all(|&p| p == 128),
                "{name}: expected every U pixel == 128 (bit-exact vs libdav1d)"
            );
            assert!(
                frame.v.iter().all(|&p| p == 128),
                "{name}: expected every V pixel == 128 (bit-exact vs libdav1d)"
            );
        }
    }

    #[test]
    fn libaom_and_svtav1_gradients_and_patterns_decode_bit_exact_with_extended_partitions() {
        use super::av1_test_vectors::{EXACT_INTRA_VECTORS, GOP_VECTORS};
        let before: Vec<usize> = TEST_PART_COUNTS
            .iter()
            .map(|c| c.load(std::sync::atomic::Ordering::Relaxed))
            .collect();

        for vec in EXACT_INTRA_VECTORS {
            let (w, h, tus) = parse_ivf_frames(vec.ivf);
            assert_eq!((w, h), (vec.width, vec.height), "{}: dimensions", vec.name);
            let mut dec = SoftwareAv1Decoder::from_sequence_obu(tus[0])
                .unwrap_or_else(|e| panic!("{}: open failed: {e}", vec.name));
            let mut frames = Vec::new();
            for tu in tus {
                frames.extend(
                    dec.decode_temporal_unit(tu)
                        .unwrap_or_else(|e| panic!("{}: decode failed: {e}", vec.name)),
                );
            }
            assert_eq!(frames.len(), 1, "{}: frame count", vec.name);
            let f = &frames[0];
            assert_eq!((f.width, f.height), (vec.width, vec.height));
            assert_eq!(
                fnv1a64(&f.y),
                vec.ref_fnv_y,
                "{}: Y plane must match FFmpeg/libdav1d bit-for-bit",
                vec.name
            );
            assert_eq!(
                fnv1a64(&f.u),
                vec.ref_fnv_u,
                "{}: U plane must match FFmpeg/libdav1d bit-for-bit",
                vec.name
            );
            assert_eq!(
                fnv1a64(&f.v),
                vec.ref_fnv_v,
                "{}: V plane must match FFmpeg/libdav1d bit-for-bit",
                vec.name
            );
        }

        // Also decode both GOPs here so extended partition coverage covers all 6 symbols 4..=9
        for gop in GOP_VECTORS {
            let (_, _, tus) = parse_ivf_frames(gop.ivf);
            let mut dec = SoftwareAv1Decoder::from_sequence_obu(tus[0]).unwrap();
            for tu in tus {
                let _ = dec.decode_temporal_unit(tu).unwrap();
            }
        }

        // Verify ALL SIX AV1 extended partition symbols (4..=9: HORZ_A..VERT_4) were decoded
        for sym in 4..=9 {
            let delta = TEST_PART_COUNTS[sym].load(std::sync::atomic::Ordering::Relaxed)
                - before[sym];
            assert!(
                delta > 0,
                "Expected real libaom/SVT-AV1 E2E suite to exercise extended partition symbol {sym}"
            );
        }
    }

    #[test]
    fn libaom_and_svtav1_multiframe_gops_decode_accurately() {
        use super::av1_test_vectors::GOP_VECTORS;
        for gop in GOP_VECTORS {
            let (w, h, tus) = parse_ivf_frames(gop.ivf);
            assert_eq!((w, h), (gop.width, gop.height), "{}: dimensions", gop.name);
            let mut dec = SoftwareAv1Decoder::from_sequence_obu(tus[0])
                .unwrap_or_else(|e| panic!("{}: open failed: {e}", gop.name));
            let mut frames = Vec::new();
            for (fi, tu) in tus.iter().enumerate() {
                frames.extend(
                    dec.decode_temporal_unit(tu)
                        .unwrap_or_else(|e| panic!("{}[tu{fi}]: decode failed: {e}", gop.name)),
                );
            }
            assert_eq!(frames.len(), gop.frame_count, "{}: frame count", gop.name);

            // Keyframe (frame 0) must be 100% bit-exact against FFmpeg/libdav1d
            assert_eq!(
                fnv1a64(&frames[0].y),
                gop.kf_fnv_y,
                "{}[f0]: keyframe Y bit-exact",
                gop.name
            );
            assert_eq!(
                fnv1a64(&frames[0].u),
                gop.kf_fnv_u,
                "{}[f0]: keyframe U bit-exact",
                gop.name
            );
            assert_eq!(
                fnv1a64(&frames[0].v),
                gop.kf_fnv_v,
                "{}[f0]: keyframe V bit-exact",
                gop.name
            );

            for fi in 1..gop.frame_count {
                let f = &frames[fi];
                if gop.exact_inter_uv {
                    assert_eq!(
                        fnv1a64(&f.u),
                        gop.inter_fnv_u[fi - 1],
                        "{}[f{fi}]: inter U bit-exact",
                        gop.name
                    );
                    assert_eq!(
                        fnv1a64(&f.v),
                        gop.inter_fnv_v[fi - 1],
                        "{}[f{fi}]: inter V bit-exact",
                        gop.name
                    );
                }
                let got_b8 = block8_means(&f.y, w, h);
                let ref_b8 = gop.inter_y_block8_means[fi - 1];
                assert_eq!(got_b8.len(), ref_b8.len());
                let mae: f64 = got_b8
                    .iter()
                    .zip(ref_b8.iter())
                    .map(|(&a, &b)| f64::from(a.abs_diff(b)))
                    .sum::<f64>()
                    / got_b8.len() as f64;
                assert!(
                    mae <= gop.max_block8_mae,
                    "{}[f{fi}]: Y 8x8-block MAE {mae:.4} exceeded {:.4}",
                    gop.name,
                    gop.max_block8_mae
                );
            }
        }
    }

    #[test]
    fn software_av1_decoder_enforces_memory_budget_and_preserves_uncapped_yolo_with_fallible_alloc() {
        use super::super::types::MemoryPolicy;
        // Build an untrusted 65536x65536 AV1 Main 4:2:0 sequence header OBU.
        let mut w = RbspWriter::new();
        w.write_bits(0, 3); // seq_profile = Main
        w.write_bit(true); // still_picture
        w.write_bit(true); // reduced_still_picture_header
        w.write_bits(0, 5); // seq_level_idx[0]
        w.write_bits(15, 4); // frame_width_bits_minus_1 = 15 (16 bits)
        w.write_bits(15, 4); // frame_height_bits_minus_1 = 15 (16 bits)
        w.write_bits(65535, 16); // 65536 width
        w.write_bits(65535, 16); // 65536 height
        w.write_bit(false); // use_128x128_superblock
        w.write_bit(false); // enable_filter_intra
        w.write_bit(false); // enable_intra_edge_filter
        w.write_bit(false); // enable_superres
        w.write_bit(false); // enable_cdef
        w.write_bit(false); // enable_restoration
        w.write_bit(false); // high_bitdepth
        w.write_bit(false); // mono_chrome
        w.write_bit(false); // color_description_present
        w.write_bit(false); // color_range
        w.write_bits(0, 2); // chroma_sample_position
        w.write_bit(false); // separate_uv_delta_q
        w.write_bit(false); // film_grain_params_present
        let payload = finish_av1_obu_bits(w);
        let mut obu = Vec::new();
        obu.push((1u8 << 3) | 0x02); // OBU_SEQUENCE_HEADER
        write_obu_leb128(&mut obu, payload.len());
        obu.extend_from_slice(&payload);
        let huge_seq = parse_av1_sequence_header_for_decode(&obu).expect("huge seq header parses");

        // Under Standard policy (e.g. 16 GiB ceiling on a 32 GiB host), admission returns
        // a scoped budget error instead of attempting an unbounded multi-gigabyte allocation.
        let std_topo = ComputeTopology::discover_with_memory(
            32 * 1024 * 1024 * 1024,
            None,
            MemoryPolicy::Standard,
            false,
        );
        let err = match SoftwareAv1Decoder::from_sequence_with_topology(huge_seq.clone(), std_topo)
        {
            Ok(_) => panic!("65536x65536 sequence must exceed 16 GiB Standard budget cleanly"),
            Err(e) => e,
        };
        assert!(
            err.contains("memory budget") && err.contains("YOLO"),
            "expected truthful budget error, got: {err}"
        );

        // Under YOLO policy, no artificial dimension ceiling rejects opening the decoder.
        let yolo_topo = ComputeTopology::discover_with_memory(
            32 * 1024 * 1024 * 1024,
            None,
            MemoryPolicy::Yolo,
            false,
        );
        assert_eq!(yolo_topo.memory.resident_ceiling_bytes, u64::MAX);
        let yolo_dec = SoftwareAv1Decoder::from_sequence_with_topology(huge_seq, yolo_topo)
            .expect("YOLO mode must impose no artificial dimension cap");
        assert_eq!((yolo_dec.width(), yolo_dec.height()), (65536, 65536));

        // Fallible allocation helper returns Err cleanly instead of aborting on impossible size.
        assert!(
            try_vec_filled(0u16, usize::MAX / 2, "unbounded test").is_err(),
            "fallible allocation must return scoped Err on OOM"
        );
    }

    #[test]
    fn av1_external_scratch_mp4_cpu_accuracy_check() {
        let Ok(dir) = std::env::var("AV1_VERIFY_SCRATCH_DIR") else {
            return;
        };
        let dir = std::path::PathBuf::from(dir);
        for (mp4_name, yuv_name) in [
            ("svt_128x128_4f.mp4", "svt_128x128_4f.yuv"),
            ("aom_128x128_4f.mp4", "aom_128x128_4f.yuv"),
            ("aom_128x96_12f.mp4", "aom_128x96_12f.yuv"),
        ] {
            let mp4_path = dir.join(mp4_name);
            let yuv_path = dir.join(yuv_name);
            if !mp4_path.is_file() || !yuv_path.is_file() {
                continue;
            }
            let tracks = super::super::mp4::read_tracks(&mp4_path).expect("read MP4 tracks");
            let video = tracks.iter().find(|t| t.is_video()).expect("video track");
            let mut dec = SoftwareAv1Decoder::from_av1c(&video.avcc_record).expect("open CPU AV1");
            let mut f = std::fs::File::open(&mp4_path).expect("open MP4");
            let mut frames = Vec::new();
            for i in 0..video.sizes.len() {
                let sample = super::super::mp4::read_sample(&mut f, video, i).expect("read sample");
                frames.extend(dec.decode_temporal_unit(&sample).expect("decode TU"));
            }
            let ref_yuv = std::fs::read(&yuv_path).expect("read ref YUV");
            let w = video.width as usize;
            let h = video.height as usize;
            let cw = w / 2;
            let ch = h / 2;
            let frame_bytes = w * h + 2 * cw * ch;
            assert_eq!(frames.len() * frame_bytes, ref_yuv.len(), "{mp4_name} frame count/size");
            let mut total_abs = 0u64;
            let mut total_px = 0u64;
            let mut max_delta = 0u8;
            for (fi, fr) in frames.iter().enumerate() {
                let base = fi * frame_bytes;
                let ry = &ref_yuv[base..base + w * h];
                let ru = &ref_yuv[base + w * h..base + w * h + cw * ch];
                let rv = &ref_yuv[base + w * h + cw * ch..base + frame_bytes];
                let mut f_abs = 0u64;
                let mut f_max = 0u8;
                let mut first_diff: Option<(char, usize, usize, u8, u8)> = None;
                for r in 0..h {
                    for c in 0..w {
                        let a = fr.y[r * w + c];
                        let b = ry[r * w + c];
                        let d = a.abs_diff(b);
                        if d > 0 && first_diff.is_none() {
                            first_diff = Some(('Y', c, r, a, b));
                        }
                        f_abs += u64::from(d);
                        f_max = f_max.max(d);
                    }
                }
                for (ch_id, (pa, pb)) in [('U', (&fr.u, ru)), ('V', (&fr.v, rv))] {
                    for r in 0..ch {
                        for c in 0..cw {
                            let a = pa[r * cw + c];
                            let b = pb[r * cw + c];
                            let d = a.abs_diff(b);
                            if d > 0 && first_diff.is_none() {
                                first_diff = Some((ch_id, c, r, a, b));
                            }
                            f_abs += u64::from(d);
                            f_max = f_max.max(d);
                        }
                    }
                }
                total_abs += f_abs;
                total_px += frame_bytes as u64;
                max_delta = max_delta.max(f_max);
                eprintln!(
                    "{mp4_name}[f{fi}]: MAE={:.6} max_delta={f_max} first_diff={first_diff:?}",
                    f_abs as f64 / frame_bytes as f64
                );
            }
            let agg_mae = total_abs as f64 / total_px as f64;
            eprintln!("{mp4_name} AGGREGATE: MAE={agg_mae:.6} max_delta={max_delta}");
            assert!(
                agg_mae < 0.05,
                "{mp4_name}: aggregate CPU MAE {agg_mae:.6} too high (max_delta={max_delta})"
            );
        }
    }

    #[test]
    fn show_existing_keyframe_refreshes_all_eight_reference_slots_on_real_libaom_stream() {
        use super::av1_test_vectors::{
            B8_AOM_FWD_KF_64X64_F12, B8_AOM_FWD_KF_64X64_F13, B8_AOM_FWD_KF_64X64_F14,
            FNV_AOM_FWD_KF_64X64_F0, FNV_AOM_FWD_KF_64X64_F12, IVF_AOM_FWD_KF_64X64,
        };

        let (w, h, tus) = parse_ivf_frames(IVF_AOM_FWD_KF_64X64);
        assert_eq!((w, h, tus.len()), (64, 64, 15));

        // 1) Verify parser refreshes all 8 reference slots when TU 12 displays the hidden KEY_FRAME.
        let seq = parse_av1_sequence_header_for_decode(tus[0]).expect("seq header parses");
        let mut parser = Av1DecodeParser::new(seq);
        let mut saw_key_show_existing = false;
        for (tu_idx, tu) in tus.iter().enumerate() {
            let parsed = parser
                .parse_temporal_unit(tu)
                .unwrap_or_else(|e| panic!("parser failed on TU {tu_idx}: {e}"));
            if tu_idx == 12 {
                assert_eq!(parsed.len(), 1);
                assert!(matches!(
                    parsed[0],
                    Av1ParsedFrame::ShowExisting {
                        frame_to_show_map_idx: 3,
                        refresh_key_frame: true,
                    }
                ));
                saw_key_show_existing = true;
                for slot_idx in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
                    let slot = parser.ref_slot(slot_idx).expect("slot exists");
                    assert!(slot.valid, "slot {slot_idx} must be valid after key show_existing");
                    assert_eq!(
                        slot.frame_type, STD_VIDEO_AV1_FRAME_TYPE_KEY as u8,
                        "slot {slot_idx} must carry KEY_FRAME type after key show_existing"
                    );
                    assert_eq!(
                        slot.order_hint, 12,
                        "slot {slot_idx} must carry displayed keyframe order_hint=12"
                    );
                }
            }
            if tu_idx == 13 {
                let Av1ParsedFrame::Coded(f13) = &parsed[0] else {
                    panic!("expected coded inter frame at TU 13");
                };
                for r in 1..STD_VIDEO_AV1_NUM_REF_FRAMES {
                    assert_eq!(
                        f13.order_hints[r], 12,
                        "TU 13 ref_name {r} (slot 0) must inherit refreshed keyframe order_hint=12"
                    );
                }
            }
        }
        assert!(saw_key_show_existing);

        // 2) Verify SoftwareAv1Decoder decodes all 15 frames and matches libdav1d reference
        //    bit-for-bit on keyframes (f0, f12) and closely on post-refresh inter frames (f13, f14).
        let mut dec = SoftwareAv1Decoder::from_sequence_obu(tus[0]).expect("open CPU AV1");
        let mut frames = Vec::new();
        for (tu_idx, tu) in tus.iter().enumerate() {
            frames.extend(
                dec.decode_temporal_unit(tu)
                    .unwrap_or_else(|e| panic!("decode failed on TU {tu_idx}: {e}")),
            );
        }
        assert_eq!(frames.len(), 15);
        assert_eq!(
            (fnv1a64(&frames[0].y), fnv1a64(&frames[0].u), fnv1a64(&frames[0].v)),
            FNV_AOM_FWD_KF_64X64_F0,
            "frame 0 must match libdav1d bit-for-bit"
        );
        assert_eq!(
            (fnv1a64(&frames[12].y), fnv1a64(&frames[12].u), fnv1a64(&frames[12].v)),
            FNV_AOM_FWD_KF_64X64_F12,
            "displayed delayed keyframe (frame 12) must match libdav1d bit-for-bit"
        );

        for (fi, ref_b8) in [
            (12usize, B8_AOM_FWD_KF_64X64_F12),
            (13usize, B8_AOM_FWD_KF_64X64_F13),
            (14usize, B8_AOM_FWD_KF_64X64_F14),
        ] {
            let got_b8 = block8_means(&frames[fi].y, w, h);
            let mae: f64 = got_b8
                .iter()
                .zip(ref_b8.iter())
                .map(|(&a, &b)| f64::from(a.abs_diff(b)))
                .sum::<f64>()
                / got_b8.len() as f64;
            assert!(
                mae <= 1.0,
                "frame {fi} Y 8x8-block MAE {mae:.4} diverged from libdav1d (stale ref slot 0 bug?)"
            );
        }
    }

    #[test]
    fn real_av1_encoder_delayed_keyframe_show_existing_refreshes_all_slots_end_to_end() {
        let (w, h) = (128usize, 64usize);
        let mut enc = RealAv1Encoder::new(w, h, 30, 16, 1);
        let av1c = enc.av1c_record();

        let make_solid = |yv: u8, uv: u8, vv: u8| -> (Vec<u8>, Vec<u8>, Vec<u8>) {
            (
                vec![yv; w * h],
                vec![uv; (w / 2) * (h / 2)],
                vec![vv; (w / 2) * (h / 2)],
            )
        };
        let (y0, u0, v0) = make_solid(40, 80, 190); // Frame 0: dark keyframe -> slots 0..8
        let (y1, u1, v1) = make_solid(200, 180, 70); // Frame 1: bright hidden keyframe -> slot 3 only
        let (y2, u2, v2) = make_solid(52, 84, 186); // Frame 2: inter from slot 0 (dark) -> slot 0
        let (y4, u4, v4) = make_solid(208, 176, 74); // Frame 4: inter from slot 0 (must now be bright!)

        let tu0 = enc.encode_yuv420p(&y0, &u0, &v0, true, true, 0xFF).unwrap();
        let tu1_hidden_kf = enc.encode_yuv420p(&y1, &u1, &v1, true, false, 1 << 3).unwrap();
        let tu2_inter = enc.encode_yuv420p(&y2, &u2, &v2, false, true, 1 << 0).unwrap();
        let tu3_show_kf = enc.encode_show_existing_frame(3);
        let tu4_inter_after = enc.encode_yuv420p(&y4, &u4, &v4, false, true, 1 << 1).unwrap();
        let tu5_show_slot5 = enc.encode_show_existing_frame(5);

        let mut dec = SoftwareAv1Decoder::from_av1c(&av1c).expect("open CPU AV1");
        let f0 = dec.decode_temporal_unit(&tu0).expect("f0");
        assert_eq!(f0.len(), 1);
        let f1 = dec.decode_temporal_unit(&tu1_hidden_kf).expect("f1 hidden key");
        assert!(f1.is_empty());
        let f2 = dec.decode_temporal_unit(&tu2_inter).expect("f2 inter");
        assert_eq!(f2.len(), 1);
        let f3 = dec.decode_temporal_unit(&tu3_show_kf).expect("f3 show_existing key");
        assert_eq!(f3.len(), 1);
        let f4 = dec.decode_temporal_unit(&tu4_inter_after).expect("f4 inter after key refresh");
        assert_eq!(f4.len(), 1);
        let f5 = dec.decode_temporal_unit(&tu5_show_slot5).expect("f5 show_existing slot 5");
        assert_eq!(f5.len(), 1);

        let mad = |a: &[u8], b: &[u8]| -> f64 {
            a.iter()
                .zip(b.iter())
                .map(|(&x, &y)| f64::from(x.abs_diff(y)))
                .sum::<f64>()
                / a.len() as f64
        };
        assert!(mad(&f0[0].y, &y0) < 4.0, "f0 Y MAD={:.2}", mad(&f0[0].y, &y0));
        assert!(mad(&f2[0].y, &y2) < 4.0, "f2 Y MAD={:.2}", mad(&f2[0].y, &y2));
        assert!(mad(&f3[0].y, &y1) < 4.0, "f3 displayed key Y MAD={:.2}", mad(&f3[0].y, &y1));
        assert!(mad(&f4[0].y, &y4) < 4.0, "f4 post-refresh inter Y MAD={:.2}", mad(&f4[0].y, &y4));
        assert!(mad(&f4[0].u, &u4) < 4.0, "f4 post-refresh inter U MAD={:.2}", mad(&f4[0].u, &u4));
        assert!(mad(&f4[0].v, &v4) < 4.0, "f4 post-refresh inter V MAD={:.2}", mad(&f4[0].v, &v4));
        // Slot 5 was refreshed from slot 3 during TU 3, so showing slot 5 must yield bright keyframe y1.
        assert_eq!(f5[0].y, f3[0].y, "slot 5 must match displayed delayed keyframe");
        assert_eq!(f5[0].u, f3[0].u);
        assert_eq!(f5[0].v, f3[0].v);
    }

    #[test]
    fn av1_native_10bit_and_12bit_precision_is_preserved_end_to_end() {
        use disc_os_ffi::vulkan_video::av1::{
            STD_VIDEO_AV1_PROFILE_HIGH, STD_VIDEO_AV1_PROFILE_MAIN,
            STD_VIDEO_AV1_PROFILE_PROFESSIONAL,
        };
        let (w, h) = (64usize, 64usize);

        // 1. Main 10-bit 4:2:0: use low QP=1 so distinct 10-bit values (500..=503)
        // that collapse to the same 8-bit code (~125) survive in y16 and RGB16!
        let mut enc10 = RealAv1Encoder::new_with_profile(
            w,
            h,
            30,
            1,
            0,
            STD_VIDEO_AV1_PROFILE_MAIN,
            10,
            false,
            true,
            true,
        )
        .expect("Main 10-bit 4:2:0 encoder opens");
        let mut y10 = vec![0u16; w * h];
        for r in 0..h {
            for c in 0..w {
                // Four 16x16 quadrants with 10-bit levels 500, 501, 502, 503 (only 1 LSB apart!)
                let q = ((r / 32) * 2 + (c / 32)) as u16;
                y10[r * w + c] = 500 + q;
            }
        }
        let u10 = vec![513u16; (w / 2) * (h / 2)];
        let v10 = vec![519u16; (w / 2) * (h / 2)];
        let tu10 = enc10
            .encode_yuv_u16(&y10, &u10, &v10, true, true, 0xFF)
            .expect("encode 10-bit keyframe");
        let mut dec10 = SoftwareAv1Decoder::from_av1c(&enc10.av1c_record())
            .expect("decode Main 10-bit 4:2:0");
        let out10 = dec10.decode_temporal_unit(&tu10).expect("decode 10-bit TU");
        assert_eq!(out10.len(), 1);
        let f10 = &out10[0];
        assert_eq!(f10.bit_depth, 10);
        assert_eq!(f10.chroma_format, YuvChromaFormat::Yuv420);
        assert!(f10.is_high_bit_depth());
        assert_eq!(f10.y16.len(), w * h);
        assert_eq!(f10.u16_plane.len(), (w / 2) * (h / 2));
        assert_eq!(f10.v16_plane.len(), (w / 2) * (h / 2));
        // Native 10-bit values must NOT be reduced to multiples of 4!
        let q0 = f10.y16[8 * w + 8];
        let q1 = f10.y16[8 * w + 40];
        let q2 = f10.y16[40 * w + 8];
        let q3 = f10.y16[40 * w + 40];
        assert_eq!(q0, 500, "quadrant 0 native 10-bit Y must be exact 500");
        assert_eq!(q1, 501, "quadrant 1 native 10-bit Y must preserve LSB 501");
        assert_eq!(q2, 502, "quadrant 2 native 10-bit Y must preserve LSB 502");
        assert_eq!(q3, 503, "quadrant 3 native 10-bit Y must preserve LSB 503");
        assert_eq!(f10.u16_plane[0], 513);
        assert_eq!(f10.v16_plane[0], 519);
        // RGB16 conversion must preserve distinct 10-bit levels (q0 != q1) even though 8-bit y[q0] == y[q1] == 125!
        assert_eq!(f10.y[8 * w + 8], f10.y[8 * w + 40]);
        let (r16, g16, b16) = f10.to_rgb16(1, false, None).expect("10-bit to RGB16");
        assert_ne!(
            g16[8 * w + 8],
            g16[8 * w + 40],
            "RGB16 must preserve 10-bit precision lost in 8-bit preview"
        );
        assert_eq!(r16.len(), w * h);
        assert_eq!(b16.len(), w * h);

        // 2. High Profile (1) 10-bit 4:4:4 & Professional Profile (2) 8/10/12-bit 4:2:2,
        // 12-bit 4:2:0, 12-bit 4:4:4, and 8/10/12-bit Monochrome (4:0:0).
        let cases: &[(&str, u32, u8, bool, bool, bool, YuvChromaFormat)] = &[
            ("High 8-bit 4:4:4", STD_VIDEO_AV1_PROFILE_HIGH, 8, false, false, false, YuvChromaFormat::Yuv444),
            ("High 10-bit 4:4:4", STD_VIDEO_AV1_PROFILE_HIGH, 10, false, false, false, YuvChromaFormat::Yuv444),
            ("Pro 8-bit 4:2:2", STD_VIDEO_AV1_PROFILE_PROFESSIONAL, 8, false, true, false, YuvChromaFormat::Yuv422),
            ("Pro 10-bit 4:2:2", STD_VIDEO_AV1_PROFILE_PROFESSIONAL, 10, false, true, false, YuvChromaFormat::Yuv422),
            ("Pro 12-bit 4:2:2", STD_VIDEO_AV1_PROFILE_PROFESSIONAL, 12, false, true, false, YuvChromaFormat::Yuv422),
            ("Pro 12-bit 4:2:0", STD_VIDEO_AV1_PROFILE_PROFESSIONAL, 12, false, true, true, YuvChromaFormat::Yuv420),
            ("Pro 12-bit 4:4:4", STD_VIDEO_AV1_PROFILE_PROFESSIONAL, 12, false, false, false, YuvChromaFormat::Yuv444),
            ("Main 8-bit 4:0:0", STD_VIDEO_AV1_PROFILE_MAIN, 8, true, true, true, YuvChromaFormat::Monochrome400),
            ("Pro 12-bit 4:0:0", STD_VIDEO_AV1_PROFILE_PROFESSIONAL, 12, true, true, true, YuvChromaFormat::Monochrome400),
        ];

        for &(label, profile, bd, mono, sx, sy, expected_fmt) in cases {
            let mut enc = RealAv1Encoder::new_with_profile(
                w, h, 30, 1, 0, profile, bd, mono, sx, sy,
            )
            .unwrap_or_else(|e| panic!("{label}: encoder init failed: {e}"));
            let (cw, ch) = expected_fmt.chroma_dimensions(w, h);
            let shift = u32::from(bd - 8);
            let y_k: Vec<u16> = (0..w * h)
                .map(|i| {
                    let r = i / w;
                    let c = i % w;
                    ((64u16 + ((r / 16) * 20 + (c / 16) * 15) as u16) << shift)
                        + u16::from(bd > 8) * ((r / 32) as u16 + 1)
                })
                .collect();
            let u_k: Vec<u16> = (0..cw * ch)
                .map(|i| ((96u16 + ((i % cw.max(1)) / 8 * 8) as u16) << shift) + u16::from(bd > 8))
                .collect();
            let v_k: Vec<u16> = (0..cw * ch)
                .map(|i| ((160u16 - ((i / cw.max(1)) / 8 * 6) as u16) << shift) + u16::from(bd > 8) * 3)
                .collect();
            let y_i: Vec<u16> = y_k.iter().map(|&v| v.saturating_add(4)).collect();
            let u_i: Vec<u16> = u_k.iter().map(|&v| v.saturating_add(2)).collect();
            let v_i: Vec<u16> = v_k.iter().map(|&v| v.saturating_sub(2)).collect();

            let tu_key = enc
                .encode_yuv_u16(&y_k, &u_k, &v_k, true, true, 0xFF)
                .unwrap_or_else(|e| panic!("{label}: encode key failed: {e}"));
            let tu_hidden = enc
                .encode_yuv_u16(&y_i, &u_i, &v_i, false, false, 1 << 2)
                .unwrap_or_else(|e| panic!("{label}: encode hidden inter failed: {e}"));
            let tu_show = enc.encode_show_existing_frame(2);

            let mut dec = SoftwareAv1Decoder::from_av1c(&enc.av1c_record())
                .unwrap_or_else(|e| panic!("{label}: decoder init failed: {e}"));
            let f_key = dec
                .decode_temporal_unit(&tu_key)
                .unwrap_or_else(|e| panic!("{label}: decode key failed: {e}"));
            assert_eq!(f_key.len(), 1, "{label}: key frame count");
            let f_hid = dec
                .decode_temporal_unit(&tu_hidden)
                .unwrap_or_else(|e| panic!("{label}: decode hidden inter failed: {e}"));
            assert!(f_hid.is_empty(), "{label}: hidden inter must not display");
            let f_show = dec
                .decode_temporal_unit(&tu_show)
                .unwrap_or_else(|e| panic!("{label}: decode show_existing failed: {e}"));
            assert_eq!(f_show.len(), 1, "{label}: show_existing frame count");

            for (tag, frame, ey, eu, ev) in [
                ("key", &f_key[0], &y_k, &u_k, &v_k),
                ("inter", &f_show[0], &y_i, &u_i, &v_i),
            ] {
                assert_eq!(frame.bit_depth, bd, "{label} {tag}: bit_depth");
                assert_eq!(frame.chroma_format, expected_fmt, "{label} {tag}: chroma_format");
                assert_eq!(frame.chroma_dimensions(), (cw, ch), "{label} {tag}: chroma dims");
                let max_tol = (1u32 << shift) as f64 * 2.0;
                if bd > 8 {
                    assert!(frame.is_high_bit_depth(), "{label} {tag}: high bit depth flag");
                    assert_eq!(frame.y16.len(), w * h);
                    let mad_y: f64 = frame
                        .y16
                        .iter()
                        .zip(ey.iter())
                        .map(|(&a, &b)| f64::from(a.abs_diff(b)))
                        .sum::<f64>()
                        / ey.len() as f64;
                    assert!(mad_y <= max_tol, "{label} {tag}: Y16 MAD={mad_y:.3} > {max_tol}");
                    if !mono {
                        let mad_u: f64 = frame
                            .u16_plane
                            .iter()
                            .zip(eu.iter())
                            .map(|(&a, &b)| f64::from(a.abs_diff(b)))
                            .sum::<f64>()
                            / eu.len() as f64;
                        let mad_v: f64 = frame
                            .v16_plane
                            .iter()
                            .zip(ev.iter())
                            .map(|(&a, &b)| f64::from(a.abs_diff(b)))
                            .sum::<f64>()
                            / ev.len() as f64;
                        assert!(mad_u <= max_tol, "{label} {tag}: U16 MAD={mad_u:.3} > {max_tol}");
                        assert!(mad_v <= max_tol, "{label} {tag}: V16 MAD={mad_v:.3} > {max_tol}");
                    } else {
                        assert!(frame.u16_plane.is_empty() && frame.v16_plane.is_empty());
                    }
                } else {
                    let mad_y: f64 = frame
                        .y
                        .iter()
                        .zip(ey.iter())
                        .map(|(&a, &b)| f64::from(u16::from(a).abs_diff(b)))
                        .sum::<f64>()
                        / ey.len() as f64;
                    assert!(mad_y <= max_tol, "{label} {tag}: Y8 MAD={mad_y:.3} > {max_tol}");
                }
                // Verify color conversion works end-to-end for every profile & bit depth.
                let rgb16 = frame
                    .to_rgb16(1, false, None)
                    .unwrap_or_else(|e| panic!("{label} {tag}: to_rgb16 failed: {e}"));
                assert_eq!(rgb16.0.len(), w * h);
                if mono {
                    assert_eq!(rgb16.0, rgb16.1, "{label} {tag}: monochrome R==G");
                    assert_eq!(rgb16.1, rgb16.2, "{label} {tag}: monochrome G==B");
                }
                let rgb24 = frame
                    .to_rgb24(1, false)
                    .unwrap_or_else(|e| panic!("{label} {tag}: to_rgb24 failed: {e}"));
                assert_eq!(rgb24.len(), w * h * 3);
            }
        }
    }

    #[test]
    fn encode_av1_still_keyframe_roundtrips_8bit_12bit_444_and_monochrome() {
        for &(w, h, bd, mono) in &[
            (1usize, 1usize, 8u8, false),
            (13, 9, 8, false),
            (50, 38, 8, false),
            (36, 28, 12, false),
            (36, 28, 12, true),
            (25, 19, 8, true),
        ] {
            let max_v = (1u32 << bd) - 1;
            let mut y = Vec::with_capacity(w * h);
            let mut u = Vec::new();
            let mut v = Vec::new();
            for r in 0..h {
                for c in 0..w {
                    let yv = if c < w / 3 {
                        0u16
                    } else if c < (2 * w) / 3 {
                        (max_v / 2) as u16
                    } else {
                        max_v as u16
                    };
                    y.push(yv);
                    if !mono {
                        let uv = ((c * max_v as usize) / w.max(1)) as u16;
                        let vv = ((r * max_v as usize) / h.max(1)) as u16;
                        u.push(uv);
                        v.push(vv);
                    }
                }
            }
            let (av1c, coded) = encode_av1_still_keyframe(
                w, h, bd, mono, 1, 13, 1, true, &y, &u, &v,
            )
            .unwrap_or_else(|e| panic!("encode {w}x{h} {bd}b mono={mono}: {e}"));
            assert_eq!(av1c[0], 0x81);
            let mut dec = SoftwareAv1Decoder::from_sequence_obu(&coded)
                .unwrap_or_else(|e| panic!("init decoder {w}x{h} {bd}b mono={mono}: {e}"));
            let frames = dec
                .decode_temporal_unit(&coded)
                .unwrap_or_else(|e| panic!("decode {w}x{h} {bd}b mono={mono}: {e}"));
            assert_eq!(frames.len(), 1);
            let frame = &frames[0];
            assert_eq!((frame.width, frame.height, frame.bit_depth), (w, h, bd));
            let tol = if bd == 12 { 16u16 } else { 3u16 };
            for i in 0..(w * h) {
                let got_y = if bd > 8 {
                    frame.y16[i]
                } else {
                    u16::from(frame.y[i])
                };
                assert!(
                    got_y.abs_diff(y[i]) <= tol,
                    "{w}x{h} {bd}b mono={mono} px {i}: expected Y={}, got {got_y}",
                    y[i]
                );
                if !mono {
                    let got_u = if bd > 8 {
                        frame.u16_plane[i]
                    } else {
                        u16::from(frame.u[i])
                    };
                    let got_v = if bd > 8 {
                        frame.v16_plane[i]
                    } else {
                        u16::from(frame.v[i])
                    };
                    assert!(
                        got_u.abs_diff(u[i]) <= tol && got_v.abs_diff(v[i]) <= tol,
                        "{w}x{h} {bd}b px {i}: expected UV=({},{}), got ({got_u},{got_v})",
                        u[i],
                        v[i]
                    );
                }
            }
        }
    }
}
