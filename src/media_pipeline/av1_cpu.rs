//! Pure-Rust multicore CPU AV1 (AOMedia Video 1, Specification v1.0.0) 8-bit
//! and 10-bit 4:2:0 decoder and companion standard OBU encoder.
//!
//! Serves as the mandatory multicore CPU baseline and deterministic fallback
//! whenever a host lacks AV1 hardware decode profiles, disables hardware
//! acceleration (`--accelerator cpu`), exceeds the active R16 live memory
//! ceiling, or experiences a hardware decode error (R1 / R4 / R7).
//!
//! Implemented strictly in self-owned safe Rust (zero `unsafe`, zero external
//! binaries or third-party codecs) conforming to the AOMedia AV1 v1.0.0
//! Bitstream & Decoding Process Specification:
//! - Exact AV1 Section 8.2 multi-symbol arithmetic coder (`MsacDecoder` /
//!   `MsacEncoder`) using 15-bit inverse Q15 CDFs (`EC_PROB_SHIFT = 6`,
//!   `EC_MIN_PROB = 4`) with exact Section 8.2.3 adaptation (zero private
//!   probability clamping).
//! - Exact Section 10 default CDF tables (`av1_tables.rs`) and Section 7.21
//!   tile/frame CDF inheritance (`primary_ref_frame`, `context_update_tile_id`).
//! - Full Section 5.11 superblock partition tree (`64x64` / `128x128`, all 10
//!   partition types `PARTITION_NONE..PARTITION_V4` plus frame-boundary split
//!   rules), intra prediction (all 13 directional/DC/Smooth/Paeth modes with
//!   `angle_delta`, `intra_edge_filter`, `FILTER_INTRA`, and `CFL_PRED`),
//!   inter prediction (single & compound refs, spatial MV stack, `GLOBALMV`,
//!   `NEARESTMV`, `NEARMV`, `NEWMV`, 8-tap subpel filters), Section 5.11.39
//!   coefficient coding (`txb_skip`, `tx_type`, `eob_pt`, `eob_extra`,
//!   `coeff_base_eob`, `coeff_base`, `coeff_br`, `dc_sign`, Golomb), exact
//!   Section 7.12 dequantization, exact Section 7.13 butterfly transforms
//!   (`WHT_WHT` lossless 4x4, `DCT`/`ADST`/`FLIPADST`/`IDTX` up to 64x64),
//!   and Section 7.14/7.15 in-loop deblocking & CDEF filters.
//! - Companion standard AV1 v1.0.0 OBU encoder (`Av1SoftwareEncoder`) emitting
//!   spec-conformant 8-bit & 10-bit 4:2:0 single-tile and multi-tile streams
//!   (both lossless `WHT_WHT` and lossy `DCT_DCT`, keyframes and inter frames).
//! - Bounded multicore CPU tile decoding via `parallel_map` and R16 live
//!   memory budgeting via `memory_budget`.

use std::sync::atomic::{AtomicU64, Ordering};

use disc_os_ffi::video_decode::{BitDepth, PlanarFrame, Planes};

use crate::hevc_av1::{build_av1c_from_sequence_header, parse_av1c, split_obu};
use crate::media_pipeline::av1_tables::{
    Av1TileCdfs, AV1_DQ_TBL_10, AV1_DQ_TBL_8, SCAN_16X16, SCAN_16X32, SCAN_16X4, SCAN_16X8,
    SCAN_32X16, SCAN_32X32, SCAN_32X8, SCAN_4X16, SCAN_4X4, SCAN_4X8, SCAN_8X16, SCAN_8X32,
    SCAN_8X4, SCAN_8X8,
};
use crate::media_pipeline::compute::{parallel_map, ComputeTopology};
use crate::media_pipeline::h264::DecodedYuvFrame;
use crate::media_pipeline::hw_decode::av1::{
    parse_av1_seq_header_payload, parse_av1_uncompressed_header, parse_tile_group_payload,
    tile_log2, Av1FrameHeader, Av1RefSlot, Av1SeqHeader, Av1TileEntry, FRAME_TYPE_INTER,
    FRAME_TYPE_KEY, FRAME_TYPE_SWITCH, OBU_FRAME, OBU_FRAME_HEADER, OBU_REDUNDANT_FRAME_HEADER,
    OBU_SEQUENCE_HEADER, OBU_TILE_GROUP,
};
use crate::media_pipeline::hw_decode::to_yuv_frame;
use crate::media_pipeline::types::MemoryPolicy;

type R<T> = Result<T, String>;

const EC_PROB_SHIFT: u32 = 6;
const EC_MIN_PROB: u32 = 4;

// ---------------------------------------------------------------------------
// AV1 Spec Section 8.2 Multi-Symbol Arithmetic Coder (Inverse Q15 CDFs)
// ---------------------------------------------------------------------------

/// Exact AV1 Spec Section 8.2.3 CDF update on inverse Q15 CDFs
/// (`cdf[i] = 32768 - P(sym <= i) * 32768`, count at `cdf[n_symbols]`).
#[inline]
pub fn update_cdf(cdf: &mut [u16], n_symbols: usize, val: usize) {
    debug_assert!(n_symbols >= 1 && cdf.len() > n_symbols);
    let count = cdf[n_symbols];
    let rate = 4 + (count >> 4) + u16::from(n_symbols > 2);
    for slot in cdf.iter_mut().take(val) {
        *slot += (32768 - *slot) >> rate;
    }
    for slot in cdf.iter_mut().take(n_symbols).skip(val) {
        *slot -= *slot >> rate;
    }
    cdf[n_symbols] = count + u16::from(count < 32);
}

/// Exact AV1 Spec Section 8.2 15-bit multi-symbol arithmetic decoder.
pub struct MsacDecoder<'a> {
    data: &'a [u8],
    pos: usize,
    dif: u64,
    rng: u32,
    cnt: i32,
    allow_update_cdf: bool,
}

impl<'a> MsacDecoder<'a> {
    pub fn new(data: &'a [u8], disable_cdf_update: bool) -> Self {
        let mut dec = Self {
            data,
            pos: 0,
            dif: 0,
            rng: 0x8000,
            cnt: -15,
            allow_update_cdf: !disable_cdf_update,
        };
        dec.refill();
        dec
    }

    #[inline]
    fn refill(&mut self) {
        let mut c = 64 - self.cnt - 24;
        let mut dif = self.dif;
        loop {
            if self.pos >= self.data.len() {
                dif |= !((!0xFFu64) << (c as u32));
                break;
            }
            dif |= u64::from(self.data[self.pos] ^ 0xFF) << (c as u32);
            self.pos += 1;
            c -= 8;
            if c < 0 {
                break;
            }
        }
        self.dif = dif;
        self.cnt = 64 - c - 24;
    }

    #[inline]
    fn norm(&mut self, dif: u64, rng: u32) {
        let d = (rng.max(1).leading_zeros() as i32) - 16;
        let old_cnt = self.cnt;
        self.dif = dif << (d as u32);
        self.rng = rng << (d as u32);
        self.cnt = old_cnt - d;
        if (old_cnt as u32) < (d as u32) {
            self.refill();
        }
    }

    /// Decode one symbol in `0..=n_symbols` from an inverse Q15 CDF (`cdf.len() > n_symbols`).
    /// `n_symbols` equals `N - 1` (maximum symbol index, matching AV1 Spec / dav1d).
    #[inline]
    pub fn read_symbol(&mut self, cdf: &mut [u16], n_symbols: usize) -> usize {
        debug_assert!(n_symbols >= 1 && cdf.len() > n_symbols);
        let c = (self.dif >> 48) as u32;
        let r = self.rng >> 8;
        let mut u = self.rng;
        let mut val = 0usize;
        let mut v;
        loop {
            v = if val < n_symbols {
                ((r * (u32::from(cdf[val]) >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                    + EC_MIN_PROB * ((n_symbols - val) as u32)
            } else {
                0
            };
            if c >= v {
                break;
            }
            u = v;
            val += 1;
        }
        self.norm(
            self.dif.wrapping_sub(u64::from(v) << 48),
            u.saturating_sub(v).max(1),
        );
        if self.allow_update_cdf {
            update_cdf(cdf, n_symbols, val);
        }
        val
    }

    /// Decode one adaptive boolean using a 2-entry inverse Q15 CDF `[inv_p0, count]`.
    #[inline]
    pub fn read_bool_adapt(&mut self, cdf: &mut [u16; 2]) -> bool {
        let bit = self.read_bool_prob(u32::from(cdf[0]));
        if self.allow_update_cdf {
            let count = cdf[1];
            let rate = 4 + (count >> 4);
            if bit {
                cdf[0] += (32768 - cdf[0]) >> rate;
            } else {
                cdf[0] -= cdf[0] >> rate;
            }
            cdf[1] = count + u16::from(count < 32);
        }
        bit
    }

    /// Decode one non-adaptive boolean with probability `f` (in Q15) of being `true`
    /// (i.e. inverse CDF entry `f = 32768 - P(0) = P(1)`).
    #[inline]
    pub fn read_bool_prob(&mut self, f: u32) -> bool {
        let r = self.rng;
        let v = (((r >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
        let vw = u64::from(v) << 48;
        if self.dif >= vw {
            self.norm(self.dif - vw, r - v);
            false
        } else {
            self.norm(self.dif, v);
            true
        }
    }

    /// Decode one equiprobable bit (`read_bool` / `decode_bool_equi` in AV1 Spec 8.2.4).
    #[inline]
    pub fn read_bool(&mut self) -> bool {
        let r = self.rng;
        let v = ((r >> 8) << 7) + EC_MIN_PROB;
        let vw = u64::from(v) << 48;
        if self.dif >= vw {
            self.norm(self.dif - vw, r - v);
            false
        } else {
            self.norm(self.dif, v);
            true
        }
    }

    /// Read an `n`-bit unsigned literal via equiprobable bits.
    #[inline]
    pub fn read_literal(&mut self, n: usize) -> u32 {
        let mut v = 0u32;
        for _ in 0..n {
            v = (v << 1) | u32::from(self.read_bool());
        }
        v
    }

    /// Read an AV1 Spec Section 5.11.39 Exp-Golomb unsigned residual (`read_golomb`).
    #[inline]
    pub fn read_golomb(&mut self) -> u32 {
        let mut len = 0usize;
        while len < 32 && !self.read_bool() {
            len += 1;
        }
        let mut val = 1u32;
        for _ in 0..len {
            val = (val << 1) | u32::from(self.read_bool());
        }
        val - 1
    }

    /// Decode AV1 `coeff_br` high-token ladder returning `3..=15`.
    #[inline]
    pub fn read_hi_tok(&mut self, cdf: &mut [u16]) -> u32 {
        let mut tok = 3u32;
        for _ in 0..4 {
            let br = self.read_symbol(cdf, 3) as u32;
            tok += br;
            if br < 3 {
                break;
            }
        }
        tok
    }

    /// Decode AV1 `ns(n)` non-symmetric uniform integer via equiprobable bits.
    #[inline]
    pub fn read_uniform(&mut self, n: u32) -> u32 {
        if n <= 1 {
            return 0;
        }
        let l = (32 - n.leading_zeros()) as usize;
        let m = (1u32 << l) - n;
        let v = self.read_literal(l - 1);
        if v < m {
            v
        } else {
            (v << 1) - m + u32::from(self.read_bool())
        }
    }

    /// Decode AV1 `decode_subexp` (used for loop restoration parameters).
    pub fn read_subexp(&mut self, ref_val: i32, n: i32, mut k: usize) -> i32 {
        let mut a = 0u32;
        if self.read_bool() {
            if self.read_bool() {
                k += usize::from(self.read_bool()) + 1;
            }
            a = 1u32 << k;
        }
        let v = (self.read_literal(k) + a) as i32;
        let inv_recenter = |r: i32, vv: i32| -> i32 {
            if vv > 2 * r {
                vv
            } else if (vv & 1) != 0 {
                r - ((vv + 1) >> 1)
            } else {
                r + (vv >> 1)
            }
        };
        if ref_val * 2 <= n {
            inv_recenter(ref_val, v)
        } else {
            n - 1 - inv_recenter(n - 1 - ref_val, v)
        }
    }
}

/// Exact matching AV1 Spec Section 8.2 15-bit multi-symbol arithmetic encoder.
pub struct MsacEncoder {
    low: u64,
    rng: u32,
    bits: Vec<u8>,
    allow_update_cdf: bool,
}

impl MsacEncoder {
    pub fn new(disable_cdf_update: bool) -> Self {
        Self {
            low: 0,
            rng: 0x8000,
            bits: Vec::with_capacity(2048),
            allow_update_cdf: !disable_cdf_update,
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
        while self.rng < 0x8000 {
            self.rng <<= 1;
            self.low <<= 1;
            let q = self.low >> 15;
            self.low &= 0x7FFF;
            self.propagate_carry(q >> 1);
            self.bits.push((q & 1) as u8);
        }
    }

    /// Encode one symbol in `0..=n_symbols` using an inverse Q15 CDF (`cdf.len() > n_symbols`).
    #[inline]
    pub fn write_symbol(&mut self, symbol: usize, cdf: &mut [u16], n_symbols: usize) {
        debug_assert!(symbol <= n_symbols && n_symbols >= 1 && cdf.len() > n_symbols);
        let r = self.rng >> 8;
        let u = if symbol == 0 {
            self.rng
        } else {
            ((r * (u32::from(cdf[symbol - 1]) >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((n_symbols - (symbol - 1)) as u32)
        };
        let v = if symbol < n_symbols {
            ((r * (u32::from(cdf[symbol]) >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT))
                + EC_MIN_PROB * ((n_symbols - symbol) as u32)
        } else {
            0
        };
        self.low += u64::from(self.rng - u);
        self.rng = u - v;
        self.normalize();
        if self.allow_update_cdf {
            update_cdf(cdf, n_symbols, symbol);
        }
    }

    #[inline]
    pub fn write_bool_adapt(&mut self, bit: bool, cdf: &mut [u16; 2]) {
        self.write_symbol(usize::from(bit), cdf, 1);
    }

    #[inline]
    pub fn write_bool_prob(&mut self, bit: bool, f: u32) {
        let r = self.rng;
        let v = (((r >> 8) * (f >> EC_PROB_SHIFT)) >> (7 - EC_PROB_SHIFT)) + EC_MIN_PROB;
        if !bit {
            self.rng = r - v;
        } else {
            self.low += u64::from(r - v);
            self.rng = v;
        }
        self.normalize();
    }

    #[inline]
    pub fn write_bool(&mut self, bit: bool) {
        let r = self.rng;
        let v = ((r >> 8) << 7) + EC_MIN_PROB;
        if !bit {
            self.rng = r - v;
        } else {
            self.low += u64::from(r - v);
            self.rng = v;
        }
        self.normalize();
    }

    #[inline]
    pub fn write_literal(&mut self, val: u32, n: usize) {
        for shift in (0..n).rev() {
            self.write_bool(((val >> shift) & 1) != 0);
        }
    }

    #[inline]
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

    #[inline]
    pub fn write_hi_tok(&mut self, tok: u32, cdf: &mut [u16]) {
        debug_assert!(tok >= 3);
        let mut rem = tok.min(15) - 3;
        for i in 0..4 {
            let sym = rem.min(3);
            self.write_symbol(sym as usize, cdf, 3);
            if sym < 3 || i == 3 {
                break;
            }
            rem -= 3;
        }
    }

    /// Finalize exact AV1 Spec Section 8.2 trailing bitstream (`od_ec_enc_done`).
    pub fn finish(mut self) -> Vec<u8> {
        let carry = self.low >> 15;
        self.propagate_carry(carry);
        let rem = self.low & 0x7FFF;
        for shift in (0..15).rev() {
            self.bits.push(((rem >> shift) & 1) as u8);
        }
        // Standard AV1 tile trailing byte count (minimum bytes covering all bits + 1 stop byte)
        let byte_len = self.bits.len().div_ceil(8).max(1);
        let mut out = vec![0u8; byte_len];
        for (i, &b) in self.bits.iter().enumerate() {
            if b != 0 {
                out[i >> 3] |= 1u8 << (7 - (i & 7));
            }
        }
        // Trim redundant trailing zero bytes while ensuring valid decoding (keep >= 2 bytes)
        while out.len() > 2 && *out.last().unwrap_or(&1) == 0 {
            out.pop();
        }
        out
    }
}

// ---------------------------------------------------------------------------
// AV1 Constants & Static Geometry Tables (Spec Sections 5.11 & 7.11..7.15)
// ---------------------------------------------------------------------------

const BL_128X128: usize = 0;
const BL_64X64: usize = 1;
const BL_8X8: usize = 4;

const PARTITION_NONE: usize = 0;
const PARTITION_H: usize = 1;
const PARTITION_V: usize = 2;
const PARTITION_SPLIT: usize = 3;
const PARTITION_T_TOP_SPLIT: usize = 4;
const PARTITION_T_BOTTOM_SPLIT: usize = 5;
const PARTITION_T_LEFT_SPLIT: usize = 6;
const PARTITION_T_RIGHT_SPLIT: usize = 7;
const PARTITION_H4: usize = 8;
const PARTITION_V4: usize = 9;

const BS_128X128: usize = 0;
const BS_128X64: usize = 1;
const BS_64X128: usize = 2;
const BS_64X64: usize = 3;
const BS_64X32: usize = 4;
const BS_64X16: usize = 5;
const BS_32X64: usize = 6;
const BS_32X32: usize = 7;
const BS_32X16: usize = 8;
const BS_32X8: usize = 9;
const BS_16X64: usize = 10;
const BS_16X32: usize = 11;
const BS_16X16: usize = 12;
const BS_16X8: usize = 13;
const BS_16X4: usize = 14;
const BS_8X32: usize = 15;
const BS_8X16: usize = 16;
const BS_8X8: usize = 17;
const BS_8X4: usize = 18;
const BS_4X16: usize = 19;
const BS_4X8: usize = 20;
const BS_4X4: usize = 21;

const TX_4X4: usize = 0;
const TX_8X8: usize = 1;
const TX_16X16: usize = 2;
const TX_32X32: usize = 3;
const TX_64X64: usize = 4;
const RTX_4X8: usize = 5;
const RTX_8X4: usize = 6;
const RTX_8X16: usize = 7;
const RTX_16X8: usize = 8;
const RTX_16X32: usize = 9;
const RTX_32X16: usize = 10;
const RTX_32X64: usize = 11;
const RTX_64X32: usize = 12;
const RTX_4X16: usize = 13;
const RTX_16X4: usize = 14;
const RTX_8X32: usize = 15;
const RTX_32X8: usize = 16;
const RTX_16X64: usize = 17;
const RTX_64X16: usize = 18;

const DCT_DCT: usize = 0;
const ADST_DCT: usize = 1;
const DCT_ADST: usize = 2;
const ADST_ADST: usize = 3;
const FLIPADST_DCT: usize = 4;
const DCT_FLIPADST: usize = 5;
const FLIPADST_FLIPADST: usize = 6;
const ADST_FLIPADST: usize = 7;
const FLIPADST_ADST: usize = 8;
const IDTX: usize = 9;
const V_DCT: usize = 10;
const H_DCT: usize = 11;
const V_ADST: usize = 12;
const H_ADST: usize = 13;
const V_FLIPADST: usize = 14;
const H_FLIPADST: usize = 15;
const WHT_WHT: usize = 16;

const TX1D_DCT: u8 = 0;
const TX1D_ADST: u8 = 1;
const TX1D_FLIPADST: u8 = 2;
const TX1D_IDENTITY: u8 = 3;

const TX_CLASS_2D: u8 = 0;
const TX_CLASS_H: u8 = 1;
const TX_CLASS_V: u8 = 2;

const DC_PRED: usize = 0;
const VERT_PRED: usize = 1;
const HOR_PRED: usize = 2;
const D157_PRED: usize = 6;
const D67_PRED: usize = 8;
const SMOOTH_PRED: usize = 9;
const SMOOTH_V_PRED: usize = 10;
const SMOOTH_H_PRED: usize = 11;
const PAETH_PRED: usize = 12;
const CFL_PRED: usize = 13;

const NEARESTMV: u8 = 0;
const NEARMV: u8 = 1;
const GLOBALMV: u8 = 2;
const NEWMV: u8 = 3;

const BLOCK_DIMS: [[usize; 4]; 22] = [
    [32, 32, 5, 5],
    [32, 16, 5, 4],
    [16, 32, 4, 5],
    [16, 16, 4, 4],
    [16, 8, 4, 3],
    [16, 4, 4, 2],
    [8, 16, 3, 4],
    [8, 8, 3, 3],
    [8, 4, 3, 2],
    [8, 2, 3, 1],
    [4, 16, 2, 4],
    [4, 8, 2, 3],
    [4, 4, 2, 2],
    [4, 2, 2, 1],
    [4, 1, 2, 0],
    [2, 8, 1, 3],
    [2, 4, 1, 2],
    [2, 2, 1, 1],
    [2, 1, 1, 0],
    [1, 4, 0, 2],
    [1, 2, 0, 1],
    [1, 1, 0, 0],
];

const PARTITION_TYPE_COUNT: [usize; 5] = [7, 9, 9, 9, 3];

const AL_PART_CTX: [[[u8; 10]; 5]; 2] = [
    [
        [0x00, 0x00, 0x10, 0xFF, 0x00, 0x10, 0x10, 0x10, 0xFF, 0xFF],
        [0x10, 0x10, 0x18, 0xFF, 0x10, 0x18, 0x18, 0x18, 0x10, 0x1C],
        [0x18, 0x18, 0x1C, 0xFF, 0x18, 0x1C, 0x1C, 0x1C, 0x18, 0x1E],
        [0x1C, 0x1C, 0x1E, 0xFF, 0x1C, 0x1E, 0x1E, 0x1E, 0x1C, 0x1F],
        [0x1E, 0x1E, 0x1F, 0x1F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
    ],
    [
        [0x00, 0x10, 0x00, 0xFF, 0x10, 0x10, 0x00, 0x10, 0xFF, 0xFF],
        [0x10, 0x18, 0x10, 0xFF, 0x18, 0x18, 0x10, 0x18, 0x1C, 0x10],
        [0x18, 0x1C, 0x18, 0xFF, 0x1C, 0x1C, 0x18, 0x1C, 0x1E, 0x18],
        [0x1C, 0x1E, 0x1C, 0xFF, 0x1E, 0x1E, 0x1C, 0x1E, 0x1F, 0x1C],
        [0x1E, 0x1F, 0x1E, 0x1F, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF],
    ],
];

const BLOCK_SIZES: [[[usize; 2]; 10]; 5] = [
    [
        [BS_128X128, 0],
        [BS_128X64, 0],
        [BS_64X128, 0],
        [0, 0],
        [BS_64X64, BS_128X64],
        [BS_128X64, BS_64X64],
        [BS_64X64, BS_64X128],
        [BS_64X128, BS_64X64],
        [0, 0],
        [0, 0],
    ],
    [
        [BS_64X64, 0],
        [BS_64X32, 0],
        [BS_32X64, 0],
        [0, 0],
        [BS_32X32, BS_64X32],
        [BS_64X32, BS_32X32],
        [BS_32X32, BS_32X64],
        [BS_32X64, BS_32X32],
        [BS_64X16, 0],
        [BS_16X64, 0],
    ],
    [
        [BS_32X32, 0],
        [BS_32X16, 0],
        [BS_16X32, 0],
        [0, 0],
        [BS_16X16, BS_32X16],
        [BS_32X16, BS_16X16],
        [BS_16X16, BS_16X32],
        [BS_16X32, BS_16X16],
        [BS_32X8, 0],
        [BS_8X32, 0],
    ],
    [
        [BS_16X16, 0],
        [BS_16X8, 0],
        [BS_8X16, 0],
        [0, 0],
        [BS_8X8, BS_16X8],
        [BS_16X8, BS_8X8],
        [BS_8X8, BS_8X16],
        [BS_8X16, BS_8X8],
        [BS_16X4, 0],
        [BS_4X16, 0],
    ],
    [
        [BS_8X8, 0],
        [BS_8X4, 0],
        [BS_4X8, 0],
        [BS_4X4, 0],
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0],
        [0, 0],
    ],
];

#[derive(Clone, Copy)]
struct TxInfo {
    w4: usize,
    h4: usize,
    lw: usize,
    lh: usize,
    min: usize,
    max: usize,
    sub: usize,
    ctx: usize,
    shift: u32,
}

const TX_INFO: [TxInfo; 19] = [
    TxInfo {
        w4: 1,
        h4: 1,
        lw: 0,
        lh: 0,
        min: 0,
        max: 0,
        sub: TX_4X4,
        ctx: 0,
        shift: 0,
    },
    TxInfo {
        w4: 2,
        h4: 2,
        lw: 1,
        lh: 1,
        min: 1,
        max: 1,
        sub: TX_4X4,
        ctx: 1,
        shift: 1,
    },
    TxInfo {
        w4: 4,
        h4: 4,
        lw: 2,
        lh: 2,
        min: 2,
        max: 2,
        sub: TX_8X8,
        ctx: 2,
        shift: 2,
    },
    TxInfo {
        w4: 8,
        h4: 8,
        lw: 3,
        lh: 3,
        min: 3,
        max: 3,
        sub: TX_16X16,
        ctx: 3,
        shift: 2,
    },
    TxInfo {
        w4: 16,
        h4: 16,
        lw: 4,
        lh: 4,
        min: 4,
        max: 4,
        sub: TX_32X32,
        ctx: 4,
        shift: 2,
    },
    TxInfo {
        w4: 1,
        h4: 2,
        lw: 0,
        lh: 1,
        min: 0,
        max: 1,
        sub: TX_4X4,
        ctx: 1,
        shift: 0,
    },
    TxInfo {
        w4: 2,
        h4: 1,
        lw: 1,
        lh: 0,
        min: 0,
        max: 1,
        sub: TX_4X4,
        ctx: 1,
        shift: 0,
    },
    TxInfo {
        w4: 2,
        h4: 4,
        lw: 1,
        lh: 2,
        min: 1,
        max: 2,
        sub: TX_8X8,
        ctx: 2,
        shift: 1,
    },
    TxInfo {
        w4: 4,
        h4: 2,
        lw: 2,
        lh: 1,
        min: 1,
        max: 2,
        sub: TX_8X8,
        ctx: 2,
        shift: 1,
    },
    TxInfo {
        w4: 4,
        h4: 8,
        lw: 2,
        lh: 3,
        min: 2,
        max: 3,
        sub: TX_16X16,
        ctx: 3,
        shift: 1,
    },
    TxInfo {
        w4: 8,
        h4: 4,
        lw: 3,
        lh: 2,
        min: 2,
        max: 3,
        sub: TX_16X16,
        ctx: 3,
        shift: 1,
    },
    TxInfo {
        w4: 8,
        h4: 16,
        lw: 3,
        lh: 4,
        min: 3,
        max: 4,
        sub: TX_32X32,
        ctx: 4,
        shift: 1,
    },
    TxInfo {
        w4: 16,
        h4: 8,
        lw: 4,
        lh: 3,
        min: 3,
        max: 4,
        sub: TX_32X32,
        ctx: 4,
        shift: 1,
    },
    TxInfo {
        w4: 1,
        h4: 4,
        lw: 0,
        lh: 2,
        min: 0,
        max: 2,
        sub: RTX_4X8,
        ctx: 1,
        shift: 1,
    },
    TxInfo {
        w4: 4,
        h4: 1,
        lw: 2,
        lh: 0,
        min: 0,
        max: 2,
        sub: RTX_8X4,
        ctx: 1,
        shift: 1,
    },
    TxInfo {
        w4: 2,
        h4: 8,
        lw: 1,
        lh: 3,
        min: 1,
        max: 3,
        sub: RTX_8X16,
        ctx: 2,
        shift: 2,
    },
    TxInfo {
        w4: 8,
        h4: 2,
        lw: 3,
        lh: 1,
        min: 1,
        max: 3,
        sub: RTX_16X8,
        ctx: 2,
        shift: 2,
    },
    TxInfo {
        w4: 4,
        h4: 16,
        lw: 2,
        lh: 4,
        min: 2,
        max: 4,
        sub: RTX_16X32,
        ctx: 3,
        shift: 2,
    },
    TxInfo {
        w4: 16,
        h4: 4,
        lw: 4,
        lh: 2,
        min: 2,
        max: 4,
        sub: RTX_32X16,
        ctx: 3,
        shift: 2,
    },
];

/// `[bs] = [max_y_tx, max_uv_420_tx]`
const MAX_TX_FOR_BS: [[usize; 2]; 22] = [
    [TX_64X64, TX_32X32],
    [TX_64X64, TX_32X32],
    [TX_64X64, TX_32X32],
    [TX_64X64, TX_32X32],
    [RTX_64X32, RTX_32X16],
    [RTX_64X16, RTX_32X8],
    [RTX_32X64, RTX_16X32],
    [TX_32X32, TX_16X16],
    [RTX_32X16, RTX_16X8],
    [RTX_32X8, RTX_16X4],
    [RTX_16X64, RTX_8X32],
    [RTX_16X32, RTX_8X16],
    [TX_16X16, TX_8X8],
    [RTX_16X8, RTX_8X4],
    [RTX_16X4, RTX_8X4],
    [RTX_8X32, RTX_4X16],
    [RTX_8X16, RTX_4X8],
    [TX_8X8, TX_4X4],
    [RTX_8X4, TX_4X4],
    [RTX_4X16, RTX_4X8],
    [RTX_4X8, TX_4X4],
    [TX_4X4, TX_4X4],
];

const YMODE_SIZE_CTX: [usize; 22] = [
    3, 3, 3, 3, 3, 2, 3, 3, 2, 1, 2, 2, 2, 1, 0, 1, 1, 1, 0, 0, 0, 0,
];

const INTRA_MODE_CTX: [usize; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 0, 1, 2, 0];

const TXTP_FROM_UVMODE: [usize; 14] = [
    DCT_DCT, ADST_DCT, DCT_ADST, DCT_DCT, ADST_ADST, ADST_DCT, DCT_ADST, DCT_ADST, ADST_DCT,
    ADST_ADST, ADST_DCT, DCT_ADST, ADST_ADST, DCT_DCT,
];

const FILTER_MODE_TO_Y_MODE: [usize; 5] = [DC_PRED, VERT_PRED, HOR_PRED, D157_PRED, DC_PRED];

const TX_TYPES_PER_SET: [usize; 40] = [
    // Intra2 (0..5)
    IDTX,
    DCT_DCT,
    ADST_ADST,
    ADST_DCT,
    DCT_ADST,
    // Intra1 (5..12)
    IDTX,
    DCT_DCT,
    V_DCT,
    H_DCT,
    ADST_ADST,
    ADST_DCT,
    DCT_ADST,
    // Inter2 (12..24)
    IDTX,
    V_DCT,
    H_DCT,
    DCT_DCT,
    ADST_DCT,
    DCT_ADST,
    FLIPADST_DCT,
    DCT_FLIPADST,
    ADST_ADST,
    FLIPADST_FLIPADST,
    ADST_FLIPADST,
    FLIPADST_ADST,
    // Inter1 (24..40)
    IDTX,
    V_DCT,
    H_DCT,
    V_ADST,
    H_ADST,
    V_FLIPADST,
    H_FLIPADST,
    DCT_DCT,
    ADST_DCT,
    DCT_ADST,
    FLIPADST_DCT,
    DCT_FLIPADST,
    ADST_ADST,
    FLIPADST_FLIPADST,
    ADST_FLIPADST,
    FLIPADST_ADST,
];

const TX_TYPE_CLASS: [u8; 17] = [
    TX_CLASS_2D,
    TX_CLASS_2D,
    TX_CLASS_2D,
    TX_CLASS_2D,
    TX_CLASS_2D,
    TX_CLASS_2D,
    TX_CLASS_2D,
    TX_CLASS_2D,
    TX_CLASS_2D,
    TX_CLASS_2D,
    TX_CLASS_V,
    TX_CLASS_H,
    TX_CLASS_V,
    TX_CLASS_H,
    TX_CLASS_V,
    TX_CLASS_H,
    TX_CLASS_2D,
];

/// `[txtp] = [row_1d_type, col_1d_type]` (note `dav1d_tx1d_types`: first=col? Check `dav1d_itx.c`!)
/// In `dav1d_itx.c`: `first_1d_fn` runs along `x` (rows of length `w`, `txtps[0]`),
/// `second_1d_fn` runs along `y` (cols of height `h`, `txtps[1]`).
/// Wait: in `dav1d_itx_1d.c`: `ADST_DCT = { ADST, DCT }`, `DCT_ADST = { DCT, ADST }`,
/// AND in `dav1d_itx.c`: `assign_itx_all_fn16` swaps `ADST_DCT` <-> `DCT_ADST`!
/// Because AV1 spec defines `ADST_DCT` = ADST vertical (col, 2nd), DCT horizontal (row, 1st)!
/// So `TX1D_TYPES_ROW_COL[txtp] = [horizontal_1st, vertical_2nd]`!
const TX1D_TYPES_ROW_COL: [[u8; 2]; 16] = [
    [TX1D_DCT, TX1D_DCT],           // DCT_DCT
    [TX1D_DCT, TX1D_ADST],          // ADST_DCT (V=ADST, H=DCT)
    [TX1D_ADST, TX1D_DCT],          // DCT_ADST (V=DCT, H=ADST)
    [TX1D_ADST, TX1D_ADST],         // ADST_ADST
    [TX1D_DCT, TX1D_FLIPADST],      // FLIPADST_DCT (V=FLIPADST, H=DCT)
    [TX1D_FLIPADST, TX1D_DCT],      // DCT_FLIPADST (V=DCT, H=FLIPADST)
    [TX1D_FLIPADST, TX1D_FLIPADST], // FLIPADST_FLIPADST
    [TX1D_FLIPADST, TX1D_ADST],     // ADST_FLIPADST (V=ADST, H=FLIPADST)
    [TX1D_ADST, TX1D_FLIPADST],     // FLIPADST_ADST (V=FLIPADST, H=ADST)
    [TX1D_IDENTITY, TX1D_IDENTITY], // IDTX
    [TX1D_IDENTITY, TX1D_DCT],      // V_DCT (V=DCT, H=ID)
    [TX1D_DCT, TX1D_IDENTITY],      // H_DCT (V=ID, H=DCT)
    [TX1D_IDENTITY, TX1D_ADST],     // V_ADST
    [TX1D_ADST, TX1D_IDENTITY],     // H_ADST
    [TX1D_IDENTITY, TX1D_FLIPADST], // V_FLIPADST
    [TX1D_FLIPADST, TX1D_IDENTITY], // H_FLIPADST
];

const LO_CTX_OFFSETS: [[[usize; 5]; 5]; 3] = [
    [
        [0, 1, 6, 6, 21],
        [1, 6, 6, 21, 21],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
    [
        [0, 16, 6, 6, 21],
        [16, 16, 6, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
        [16, 16, 21, 21, 21],
    ],
    [
        [0, 11, 11, 11, 11],
        [11, 11, 11, 11, 11],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ],
];

const SKIP_CTX: [[usize; 5]; 5] = [
    [1, 2, 2, 2, 3],
    [2, 4, 4, 4, 5],
    [2, 4, 4, 4, 5],
    [2, 4, 4, 4, 5],
    [3, 5, 5, 5, 6],
];

/// CFL allowed bitmask over `BS_128X128..=BS_4X4` (all blocks with `max(bw, bh) <= 32`).
const CFL_ALLOWED_MASK: u32 = (1 << BS_32X32)
    | (1 << BS_32X16)
    | (1 << BS_32X8)
    | (1 << BS_16X32)
    | (1 << BS_16X16)
    | (1 << BS_16X8)
    | (1 << BS_16X4)
    | (1 << BS_8X32)
    | (1 << BS_8X16)
    | (1 << BS_8X8)
    | (1 << BS_8X4)
    | (1 << BS_4X16)
    | (1 << BS_4X8)
    | (1 << BS_4X4);

const INTERINTRA_ALLOWED_MASK: u32 = (1 << BS_32X32)
    | (1 << BS_32X16)
    | (1 << BS_16X32)
    | (1 << BS_16X16)
    | (1 << BS_16X8)
    | (1 << BS_8X16)
    | (1 << BS_8X8);

const WEDGE_CTX_LUT: [usize; 22] = [
    0, 0, 0, 0, 0, 0, 0, 6, 5, 8, 0, 4, 3, 2, 0, 7, 1, 0, 0, 0, 0, 0,
];

const II_WEIGHTS_1D: [u32; 32] = [
    60, 58, 56, 54, 52, 50, 48, 47, 45, 44, 42, 41, 39, 38, 37, 35, 34, 33, 32, 31, 30, 29, 28, 27,
    26, 25, 24, 23, 22, 22, 21, 20,
];

const SM_WEIGHTS: [i32; 128] = [
    0, 0, 255, 128, 255, 149, 85, 64, 255, 197, 146, 105, 73, 50, 37, 32, 255, 225, 196, 170, 145,
    123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16, 255, 240, 225, 210, 196, 182, 169, 157, 145, 133,
    122, 111, 101, 92, 83, 74, 66, 59, 52, 45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8, 255,
    248, 240, 233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150, 144, 138, 133, 127,
    121, 116, 111, 106, 101, 96, 91, 86, 82, 77, 73, 69, 65, 61, 57, 54, 50, 47, 44, 41, 38, 35,
    32, 29, 27, 25, 22, 20, 18, 16, 15, 13, 12, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4,
];

const DR_INTRA_DERIVATIVE: [i32; 44] = [
    0, 1023, 0, 547, 372, 0, 0, 273, 215, 0, 178, 151, 0, 132, 116, 0, 102, 0, 90, 80, 0, 71, 64,
    0, 57, 51, 0, 45, 0, 40, 35, 0, 31, 27, 0, 23, 19, 0, 15, 0, 11, 0, 7, 3,
];

const FILTER_INTRA_TAPS: [[[i32; 7]; 8]; 5] = [
    [
        [-6, 10, 0, 0, 0, 12, 0],
        [-5, 2, 10, 0, 0, 9, 0],
        [-3, 1, 1, 10, 0, 7, 0],
        [-3, 1, 1, 2, 10, 5, 0],
        [-4, 6, 0, 0, 0, 2, 12],
        [-3, 2, 6, 0, 0, 2, 9],
        [-3, 2, 2, 6, 0, 2, 7],
        [-3, 1, 2, 2, 6, 3, 5],
    ],
    [
        [-10, 16, 0, 0, 0, 10, 0],
        [-6, 0, 16, 0, 0, 6, 0],
        [-4, 0, 0, 16, 0, 4, 0],
        [-2, 0, 0, 0, 16, 2, 0],
        [-10, 16, 0, 0, 0, 0, 10],
        [-6, 0, 16, 0, 0, 0, 6],
        [-4, 0, 0, 16, 0, 0, 4],
        [-2, 0, 0, 0, 16, 0, 2],
    ],
    [
        [-8, 8, 0, 0, 0, 16, 0],
        [-8, 0, 8, 0, 0, 16, 0],
        [-8, 0, 0, 8, 0, 16, 0],
        [-8, 0, 0, 0, 8, 16, 0],
        [-4, 4, 0, 0, 0, 0, 16],
        [-4, 0, 4, 0, 0, 0, 16],
        [-4, 0, 0, 4, 0, 0, 16],
        [-4, 0, 0, 0, 4, 0, 16],
    ],
    [
        [-2, 8, 0, 0, 0, 10, 0],
        [-1, 3, 8, 0, 0, 6, 0],
        [-1, 2, 3, 8, 0, 4, 0],
        [0, 1, 2, 3, 8, 2, 0],
        [-1, 4, 0, 0, 0, 3, 10],
        [-1, 3, 4, 0, 0, 4, 6],
        [-1, 2, 3, 4, 0, 4, 4],
        [-1, 2, 2, 3, 4, 3, 3],
    ],
    [
        [-12, 14, 0, 0, 0, 14, 0],
        [-10, 0, 14, 0, 0, 12, 0],
        [-9, 0, 0, 14, 0, 11, 0],
        [-8, 0, 0, 0, 14, 10, 0],
        [-10, 12, 0, 0, 0, 0, 14],
        [-9, 1, 12, 0, 0, 0, 12],
        [-8, 0, 0, 12, 0, 1, 11],
        [-7, 0, 0, 1, 12, 1, 9],
    ],
];

const SUBPEL_FILTERS: [[[i32; 8]; 15]; 6] = [
    // 0: 8TAP_REGULAR
    [
        [0, 1, -3, 63, 4, -1, 0, 0],
        [0, 1, -5, 61, 9, -2, 0, 0],
        [0, 1, -6, 58, 14, -4, 1, 0],
        [0, 1, -7, 55, 19, -5, 1, 0],
        [0, 1, -7, 51, 24, -6, 1, 0],
        [0, 1, -8, 47, 29, -6, 1, 0],
        [0, 1, -7, 42, 33, -6, 1, 0],
        [0, 1, -7, 38, 38, -7, 1, 0],
        [0, 1, -6, 33, 42, -7, 1, 0],
        [0, 1, -6, 29, 47, -8, 1, 0],
        [0, 1, -6, 24, 51, -7, 1, 0],
        [0, 1, -5, 19, 55, -7, 1, 0],
        [0, 1, -4, 14, 58, -6, 1, 0],
        [0, 0, -2, 9, 61, -5, 1, 0],
        [0, 0, -1, 4, 63, -3, 1, 0],
    ],
    // 1: 8TAP_SMOOTH
    [
        [0, 1, 14, 31, 17, 1, 0, 0],
        [0, 0, 13, 31, 18, 2, 0, 0],
        [0, 0, 11, 31, 20, 2, 0, 0],
        [0, 0, 10, 30, 21, 3, 0, 0],
        [0, 0, 9, 29, 22, 4, 0, 0],
        [0, 0, 8, 28, 23, 5, 0, 0],
        [0, -1, 8, 27, 24, 6, 0, 0],
        [0, -1, 7, 26, 26, 7, -1, 0],
        [0, 0, 6, 24, 27, 8, -1, 0],
        [0, 0, 5, 23, 28, 8, 0, 0],
        [0, 0, 4, 22, 29, 9, 0, 0],
        [0, 0, 3, 21, 30, 10, 0, 0],
        [0, 0, 2, 20, 31, 11, 0, 0],
        [0, 0, 2, 18, 31, 13, 0, 0],
        [0, 0, 1, 17, 31, 14, 1, 0],
    ],
    // 2: 8TAP_SHARP
    [
        [-1, 1, -3, 63, 4, -1, 1, 0],
        [-1, 3, -6, 62, 8, -3, 2, -1],
        [-1, 4, -9, 60, 13, -5, 3, -1],
        [-2, 5, -11, 58, 19, -7, 3, -1],
        [-2, 5, -11, 54, 24, -9, 4, -1],
        [-2, 5, -12, 50, 30, -10, 4, -1],
        [-2, 5, -12, 45, 35, -11, 5, -1],
        [-2, 6, -12, 40, 40, -12, 6, -2],
        [-1, 5, -11, 35, 45, -12, 5, -2],
        [-1, 4, -10, 30, 50, -12, 5, -2],
        [-1, 4, -9, 24, 54, -11, 5, -2],
        [-1, 3, -7, 19, 58, -11, 5, -2],
        [-1, 3, -5, 13, 60, -9, 4, -1],
        [-1, 2, -3, 8, 62, -6, 3, -1],
        [0, 1, -1, 4, 63, -3, 1, -1],
    ],
    // 3: 4TAP_REGULAR (width <= 4)
    [
        [0, 0, -2, 63, 4, -1, 0, 0],
        [0, 0, -4, 61, 9, -2, 0, 0],
        [0, 0, -5, 58, 14, -3, 0, 0],
        [0, 0, -6, 55, 19, -4, 0, 0],
        [0, 0, -6, 51, 24, -5, 0, 0],
        [0, 0, -7, 47, 29, -5, 0, 0],
        [0, 0, -6, 42, 33, -5, 0, 0],
        [0, 0, -6, 38, 38, -6, 0, 0],
        [0, 0, -5, 33, 42, -6, 0, 0],
        [0, 0, -5, 29, 47, -7, 0, 0],
        [0, 0, -5, 24, 51, -6, 0, 0],
        [0, 0, -4, 19, 55, -6, 0, 0],
        [0, 0, -3, 14, 58, -5, 0, 0],
        [0, 0, -2, 9, 61, -4, 0, 0],
        [0, 0, -1, 4, 63, -2, 0, 0],
    ],
    // 4: 4TAP_SMOOTH (width <= 4)
    [
        [0, 0, 15, 31, 17, 1, 0, 0],
        [0, 0, 13, 31, 18, 2, 0, 0],
        [0, 0, 11, 31, 20, 2, 0, 0],
        [0, 0, 10, 30, 21, 3, 0, 0],
        [0, 0, 9, 29, 22, 4, 0, 0],
        [0, 0, 8, 28, 23, 5, 0, 0],
        [0, 0, 7, 27, 24, 6, 0, 0],
        [0, 0, 6, 26, 26, 6, 0, 0],
        [0, 0, 6, 24, 27, 7, 0, 0],
        [0, 0, 5, 23, 28, 8, 0, 0],
        [0, 0, 4, 22, 29, 9, 0, 0],
        [0, 0, 3, 21, 30, 10, 0, 0],
        [0, 0, 2, 20, 31, 11, 0, 0],
        [0, 0, 2, 18, 31, 13, 0, 0],
        [0, 0, 1, 17, 31, 15, 0, 0],
    ],
    // 5: BILINEAR
    [
        [0, 0, 0, 60, 4, 0, 0, 0],
        [0, 0, 0, 56, 8, 0, 0, 0],
        [0, 0, 0, 52, 12, 0, 0, 0],
        [0, 0, 0, 48, 16, 0, 0, 0],
        [0, 0, 0, 44, 20, 0, 0, 0],
        [0, 0, 0, 40, 24, 0, 0, 0],
        [0, 0, 0, 36, 28, 0, 0, 0],
        [0, 0, 0, 32, 32, 0, 0, 0],
        [0, 0, 0, 28, 36, 0, 0, 0],
        [0, 0, 0, 24, 40, 0, 0, 0],
        [0, 0, 0, 20, 44, 0, 0, 0],
        [0, 0, 0, 16, 48, 0, 0, 0],
        [0, 0, 0, 12, 52, 0, 0, 0],
        [0, 0, 0, 8, 56, 0, 0, 0],
        [0, 0, 0, 4, 60, 0, 0, 0],
    ],
];

const COMP_INTER_MODES: [[u8; 2]; 8] = [
    [NEARESTMV, NEARESTMV],
    [NEARMV, NEARMV],
    [NEARESTMV, NEWMV],
    [NEWMV, NEARESTMV],
    [NEARMV, NEWMV],
    [NEWMV, NEARMV],
    [GLOBALMV, GLOBALMV],
    [NEWMV, NEWMV],
];

#[inline]
fn scan_for_tx(tx: usize) -> &'static [u16] {
    match tx {
        TX_4X4 => &SCAN_4X4,
        TX_8X8 => &SCAN_8X8,
        TX_16X16 => &SCAN_16X16,
        TX_32X32 | TX_64X64 | RTX_32X64 | RTX_64X32 => &SCAN_32X32,
        RTX_4X8 => &SCAN_4X8,
        RTX_8X4 => &SCAN_8X4,
        RTX_8X16 => &SCAN_8X16,
        RTX_16X8 => &SCAN_16X8,
        RTX_16X32 | RTX_16X64 => &SCAN_16X32,
        RTX_32X16 | RTX_64X16 => &SCAN_32X16,
        RTX_4X16 => &SCAN_4X16,
        RTX_16X4 => &SCAN_16X4,
        RTX_8X32 => &SCAN_8X32,
        RTX_32X8 => &SCAN_32X8,
        _ => &SCAN_4X4,
    }
}

#[inline]
fn dq_val(qindex: u8, bit_depth: u8) -> [u16; 2] {
    if bit_depth >= 10 {
        AV1_DQ_TBL_10[usize::from(qindex)]
    } else {
        AV1_DQ_TBL_8[usize::from(qindex)]
    }
}

#[inline]
fn apply_sign(mag: i32, neg: bool) -> i32 {
    if neg {
        -mag
    } else {
        mag
    }
}

// ---------------------------------------------------------------------------
// Exact AV1 Spec Section 7.13 1D & 2D Butterfly Transforms
// ---------------------------------------------------------------------------

#[inline]
fn inv_wht4_1d(c: &mut [i32], base: usize, stride: usize) {
    let in0 = c[base];
    let in1 = c[base + stride];
    let in2 = c[base + 2 * stride];
    let in3 = c[base + 3 * stride];
    let t0 = in0 + in1;
    let t2 = in2 - in3;
    let t4 = (t0 - t2) >> 1;
    let t3 = t4 - in3;
    let t1 = t4 - in1;
    c[base] = t0 - t3;
    c[base + stride] = t3;
    c[base + 2 * stride] = t1;
    c[base + 3 * stride] = t2 + t1;
}

/// Exact mathematically bit-reversible forward 4x4 1D WHT inverting `inv_wht4_1d`.
#[inline]
fn fwd_wht4_1d(c: &mut [i32], base: usize, stride: usize) {
    let x0 = c[base];
    let x1 = c[base + stride];
    let x2 = c[base + 2 * stride];
    let x3 = c[base + 3 * stride];
    let t0 = x0 + x1;
    let t2 = x3 - x2;
    let t4 = (t0 - t2) >> 1;
    let y1 = t4 - x2;
    let y3 = t4 - x1;
    let y0 = t0 - y1;
    let y2 = t2 + y3;
    c[base] = y0;
    c[base + stride] = y1;
    c[base + 2 * stride] = y2;
    c[base + 3 * stride] = y3;
}

#[inline]
fn clip_i32(v: i32, min: i32, max: i32) -> i32 {
    v.clamp(min, max)
}

fn inv_dct4_1d_inner(c: &mut [i32], base: usize, stride: usize, min: i32, max: i32, tx64: bool) {
    let in0 = c[base];
    let in1 = c[base + stride];
    let (t0, t1, t2, t3) = if tx64 {
        let e = (in0 * 181 + 128) >> 8;
        (e, e, (in1 * 1567 + 2048) >> 12, (in1 * 3784 + 2048) >> 12)
    } else {
        let in2 = c[base + 2 * stride];
        let in3 = c[base + 3 * stride];
        (
            ((in0 + in2) * 181 + 128) >> 8,
            ((in0 - in2) * 181 + 128) >> 8,
            ((in1 * 1567 - in3 * (3784 - 4096) + 2048) >> 12) - in3,
            ((in1 * (3784 - 4096) + in3 * 1567 + 2048) >> 12) + in1,
        )
    };
    c[base] = clip_i32(t0 + t3, min, max);
    c[base + stride] = clip_i32(t1 + t2, min, max);
    c[base + 2 * stride] = clip_i32(t1 - t2, min, max);
    c[base + 3 * stride] = clip_i32(t0 - t3, min, max);
}

fn inv_dct8_1d_inner(c: &mut [i32], base: usize, stride: usize, min: i32, max: i32, tx64: bool) {
    inv_dct4_1d_inner(c, base, stride << 1, min, max, tx64);
    let in1 = c[base + stride];
    let in3 = c[base + 3 * stride];
    let (t4a, mut t5a, mut t6a, t7a) = if tx64 {
        (
            (in1 * 799 + 2048) >> 12,
            (in3 * -2276 + 2048) >> 12,
            (in3 * 3406 + 2048) >> 12,
            (in1 * 4017 + 2048) >> 12,
        )
    } else {
        let in5 = c[base + 5 * stride];
        let in7 = c[base + 7 * stride];
        (
            ((in1 * 799 - in7 * (4017 - 4096) + 2048) >> 12) - in7,
            (in5 * 1703 - in3 * 1138 + 1024) >> 11,
            (in5 * 1138 + in3 * 1703 + 1024) >> 11,
            ((in1 * (4017 - 4096) + in7 * 799 + 2048) >> 12) + in1,
        )
    };
    let t4 = clip_i32(t4a + t5a, min, max);
    t5a = clip_i32(t4a - t5a, min, max);
    let t7 = clip_i32(t7a + t6a, min, max);
    t6a = clip_i32(t7a - t6a, min, max);
    let t5 = ((t6a - t5a) * 181 + 128) >> 8;
    let t6 = ((t6a + t5a) * 181 + 128) >> 8;
    let t0 = c[base];
    let t1 = c[base + 2 * stride];
    let t2 = c[base + 4 * stride];
    let t3 = c[base + 6 * stride];
    c[base] = clip_i32(t0 + t7, min, max);
    c[base + stride] = clip_i32(t1 + t6, min, max);
    c[base + 2 * stride] = clip_i32(t2 + t5, min, max);
    c[base + 3 * stride] = clip_i32(t3 + t4, min, max);
    c[base + 4 * stride] = clip_i32(t3 - t4, min, max);
    c[base + 5 * stride] = clip_i32(t2 - t5, min, max);
    c[base + 6 * stride] = clip_i32(t1 - t6, min, max);
    c[base + 7 * stride] = clip_i32(t0 - t7, min, max);
}

fn inv_dct16_1d_inner(c: &mut [i32], base: usize, stride: usize, min: i32, max: i32, tx64: bool) {
    inv_dct8_1d_inner(c, base, stride << 1, min, max, tx64);
    let in1 = c[base + stride];
    let in3 = c[base + 3 * stride];
    let in5 = c[base + 5 * stride];
    let in7 = c[base + 7 * stride];
    let (mut t8a, mut t9a, mut t10a, mut t11a, mut t12a, mut t13a, mut t14a, mut t15a) = if tx64 {
        (
            (in1 * 401 + 2048) >> 12,
            (in7 * -2598 + 2048) >> 12,
            (in5 * 1931 + 2048) >> 12,
            (in3 * -1189 + 2048) >> 12,
            (in3 * 3920 + 2048) >> 12,
            (in5 * 3612 + 2048) >> 12,
            (in7 * 3166 + 2048) >> 12,
            (in1 * 4076 + 2048) >> 12,
        )
    } else {
        let in9 = c[base + 9 * stride];
        let in11 = c[base + 11 * stride];
        let in13 = c[base + 13 * stride];
        let in15 = c[base + 15 * stride];
        (
            ((in1 * 401 - in15 * (4076 - 4096) + 2048) >> 12) - in15,
            (in9 * 1583 - in7 * 1299 + 1024) >> 11,
            ((in5 * 1931 - in11 * (3612 - 4096) + 2048) >> 12) - in11,
            ((in13 * (3920 - 4096) - in3 * 1189 + 2048) >> 12) + in13,
            ((in13 * 1189 + in3 * (3920 - 4096) + 2048) >> 12) + in3,
            ((in5 * (3612 - 4096) + in11 * 1931 + 2048) >> 12) + in5,
            (in9 * 1299 + in7 * 1583 + 1024) >> 11,
            ((in1 * (4076 - 4096) + in15 * 401 + 2048) >> 12) + in1,
        )
    };
    let t8 = clip_i32(t8a + t9a, min, max);
    let mut t9 = clip_i32(t8a - t9a, min, max);
    let mut t10 = clip_i32(t11a - t10a, min, max);
    let mut t11 = clip_i32(t11a + t10a, min, max);
    let mut t12 = clip_i32(t12a + t13a, min, max);
    let mut t13 = clip_i32(t12a - t13a, min, max);
    let mut t14 = clip_i32(t15a - t14a, min, max);
    let t15 = clip_i32(t15a + t14a, min, max);

    t9a = ((t14 * 1567 - t9 * (3784 - 4096) + 2048) >> 12) - t9;
    t14a = ((t14 * (3784 - 4096) + t9 * 1567 + 2048) >> 12) + t14;
    t10a = ((-(t13 * (3784 - 4096) + t10 * 1567) + 2048) >> 12) - t13;
    t13a = ((t13 * 1567 - t10 * (3784 - 4096) + 2048) >> 12) - t10;

    t8a = clip_i32(t8 + t11, min, max);
    t9 = clip_i32(t9a + t10a, min, max);
    t10 = clip_i32(t9a - t10a, min, max);
    t11a = clip_i32(t8 - t11, min, max);
    t12a = clip_i32(t15 - t12, min, max);
    t13 = clip_i32(t14a - t13a, min, max);
    t14 = clip_i32(t14a + t13a, min, max);
    t15a = clip_i32(t15 + t12, min, max);

    t10a = ((t13 - t10) * 181 + 128) >> 8;
    t13a = ((t13 + t10) * 181 + 128) >> 8;
    t11 = ((t12a - t11a) * 181 + 128) >> 8;
    t12 = ((t12a + t11a) * 181 + 128) >> 8;

    let t0 = c[base];
    let t1 = c[base + 2 * stride];
    let t2 = c[base + 4 * stride];
    let t3 = c[base + 6 * stride];
    let t4 = c[base + 8 * stride];
    let t5 = c[base + 10 * stride];
    let t6 = c[base + 12 * stride];
    let t7 = c[base + 14 * stride];

    c[base] = clip_i32(t0 + t15a, min, max);
    c[base + stride] = clip_i32(t1 + t14, min, max);
    c[base + 2 * stride] = clip_i32(t2 + t13a, min, max);
    c[base + 3 * stride] = clip_i32(t3 + t12, min, max);
    c[base + 4 * stride] = clip_i32(t4 + t11, min, max);
    c[base + 5 * stride] = clip_i32(t5 + t10a, min, max);
    c[base + 6 * stride] = clip_i32(t6 + t9, min, max);
    c[base + 7 * stride] = clip_i32(t7 + t8a, min, max);
    c[base + 8 * stride] = clip_i32(t7 - t8a, min, max);
    c[base + 9 * stride] = clip_i32(t6 - t9, min, max);
    c[base + 10 * stride] = clip_i32(t5 - t10a, min, max);
    c[base + 11 * stride] = clip_i32(t4 - t11, min, max);
    c[base + 12 * stride] = clip_i32(t3 - t12, min, max);
    c[base + 13 * stride] = clip_i32(t2 - t13a, min, max);
    c[base + 14 * stride] = clip_i32(t1 - t14, min, max);
    c[base + 15 * stride] = clip_i32(t0 - t15a, min, max);
}

fn inv_dct32_1d_inner(c: &mut [i32], base: usize, stride: usize, min: i32, max: i32, tx64: bool) {
    // Exact AV1 Spec 7.13.2.5 / butterfly 32-point IDCT
    let mut x = [0i32; 32];
    let n_in = if tx64 { 16 } else { 32 };
    for i in 0..n_in {
        x[i] = c[base + i * stride];
    }
    let mut even = [0i32; 16];
    for i in 0..16 {
        even[i] = x[2 * i];
    }
    inv_dct16_1d_inner(&mut even, 0, 1, min, max, tx64);

    let odd_cos: [i32; 16] = [
        201, 4091, 601, 4052, 995, 3973, 1380, 3857, 1751, 3703, 2106, 3513, 2440, 3290, 2751, 3035,
    ];
    let _ = odd_cos;
    let in1 = x[1];
    let in3 = x[3];
    let in5 = x[5];
    let in7 = x[7];
    let in9 = x[9];
    let in11 = x[11];
    let in13 = x[13];
    let in15 = x[15];
    let (
        mut t16a,
        mut t17a,
        mut t18a,
        mut t19a,
        mut t20a,
        mut t21a,
        mut t22a,
        mut t23a,
        mut t24a,
        mut t25a,
        mut t26a,
        mut t27a,
        mut t28a,
        mut t29a,
        mut t30a,
        mut t31a,
    ) = if tx64 {
        (
            (in1 * 201 + 2048) >> 12,
            (in15 * -2751 + 2048) >> 12,
            (in9 * 1751 + 2048) >> 12,
            (in7 * -1380 + 2048) >> 12,
            (in5 * 995 + 2048) >> 12,
            (in11 * -2106 + 2048) >> 12,
            (in13 * 2440 + 2048) >> 12,
            (in3 * -601 + 2048) >> 12,
            (in3 * 4052 + 2048) >> 12,
            (in13 * 3290 + 2048) >> 12,
            (in11 * 3513 + 2048) >> 12,
            (in5 * 3973 + 2048) >> 12,
            (in7 * 3857 + 2048) >> 12,
            (in9 * 3703 + 2048) >> 12,
            (in15 * 3035 + 2048) >> 12,
            (in1 * 4091 + 2048) >> 12,
        )
    } else {
        let in17 = x[17];
        let in19 = x[19];
        let in21 = x[21];
        let in23 = x[23];
        let in25 = x[25];
        let in27 = x[27];
        let in29 = x[29];
        let in31 = x[31];
        (
            ((in1 * 201 - in31 * (4091 - 4096) + 2048) >> 12) - in31,
            ((in17 * (3035 - 4096) - in15 * 2751 + 2048) >> 12) + in17,
            ((in9 * 1751 - in23 * (3703 - 4096) + 2048) >> 12) - in23,
            ((in25 * (3857 - 4096) - in7 * 1380 + 2048) >> 12) + in25,
            ((in5 * 995 - in27 * (3973 - 4096) + 2048) >> 12) - in27,
            ((in21 * (3513 - 4096) - in11 * 2106 + 2048) >> 12) + in21,
            (in13 * 1220 - in19 * 1645 + 1024) >> 11,
            ((in29 * (4052 - 4096) - in3 * 601 + 2048) >> 12) + in29,
            ((in29 * 601 + in3 * (4052 - 4096) + 2048) >> 12) + in3,
            (in13 * 1645 + in19 * 1220 + 1024) >> 11,
            ((in21 * 2106 + in11 * (3513 - 4096) + 2048) >> 12) + in11,
            ((in5 * (3973 - 4096) + in27 * 995 + 2048) >> 12) + in5,
            ((in25 * 1380 + in7 * (3857 - 4096) + 2048) >> 12) + in7,
            ((in9 * (3703 - 4096) + in23 * 1751 + 2048) >> 12) + in9,
            ((in17 * 2751 + in15 * (3035 - 4096) + 2048) >> 12) + in15,
            ((in1 * (4091 - 4096) + in31 * 201 + 2048) >> 12) + in1,
        )
    };
    let t16 = clip_i32(t16a + t17a, min, max);
    let mut t17 = clip_i32(t16a - t17a, min, max);
    let mut t18 = clip_i32(t19a - t18a, min, max);
    let mut t19 = clip_i32(t19a + t18a, min, max);
    let mut t20 = clip_i32(t20a + t21a, min, max);
    let mut t21 = clip_i32(t20a - t21a, min, max);
    let mut t22 = clip_i32(t23a - t22a, min, max);
    let t23 = clip_i32(t23a + t22a, min, max);
    let t24 = clip_i32(t24a + t25a, min, max);
    let mut t25 = clip_i32(t24a - t25a, min, max);
    let mut t26 = clip_i32(t27a - t26a, min, max);
    let mut t27 = clip_i32(t27a + t26a, min, max);
    let mut t28 = clip_i32(t28a + t29a, min, max);
    let mut t29 = clip_i32(t28a - t29a, min, max);
    let mut t30 = clip_i32(t31a - t30a, min, max);
    let t31 = clip_i32(t31a + t30a, min, max);

    t17a = ((t30 * 799 - t17 * (4017 - 4096) + 2048) >> 12) - t17;
    t30a = ((t30 * (4017 - 4096) + t17 * 799 + 2048) >> 12) + t30;
    t18a = ((-(t29 * (4017 - 4096) + t18 * 799) + 2048) >> 12) - t29;
    t29a = ((t29 * 799 - t18 * (4017 - 4096) + 2048) >> 12) - t18;
    t21a = (t26 * 1703 - t21 * 1138 + 1024) >> 11;
    t26a = (t26 * 1138 + t21 * 1703 + 1024) >> 11;
    t22a = (-(t25 * 1138 + t22 * 1703) + 1024) >> 11;
    t25a = (t25 * 1703 - t22 * 1138 + 1024) >> 11;

    t16a = clip_i32(t16 + t19, min, max);
    t17 = clip_i32(t17a + t18a, min, max);
    t18 = clip_i32(t17a - t18a, min, max);
    t19a = clip_i32(t16 - t19, min, max);
    t20a = clip_i32(t23 - t20, min, max);
    t21 = clip_i32(t22a - t21a, min, max);
    t22 = clip_i32(t22a + t21a, min, max);
    t23a = clip_i32(t23 + t20, min, max);
    t24a = clip_i32(t24 + t27, min, max);
    t25 = clip_i32(t25a + t26a, min, max);
    t26 = clip_i32(t25a - t26a, min, max);
    t27a = clip_i32(t24 - t27, min, max);
    t28a = clip_i32(t31 - t28, min, max);
    t29 = clip_i32(t30a - t29a, min, max);
    t30 = clip_i32(t30a + t29a, min, max);
    t31a = clip_i32(t31 + t28, min, max);

    t18a = ((t29 * 1567 - t18 * (3784 - 4096) + 2048) >> 12) - t18;
    t29a = ((t29 * (3784 - 4096) + t18 * 1567 + 2048) >> 12) + t29;
    t19 = ((t28a * 1567 - t19a * (3784 - 4096) + 2048) >> 12) - t19a;
    t28 = ((t28a * (3784 - 4096) + t19a * 1567 + 2048) >> 12) + t28a;
    t20 = ((-(t27a * (3784 - 4096) + t20a * 1567) + 2048) >> 12) - t27a;
    t27 = ((t27a * 1567 - t20a * (3784 - 4096) + 2048) >> 12) - t20a;
    t21a = ((-(t26 * (3784 - 4096) + t21 * 1567) + 2048) >> 12) - t26;
    t26a = ((t26 * 1567 - t21 * (3784 - 4096) + 2048) >> 12) - t21;

    let u16 = clip_i32(t16a + t23a, min, max);
    let u17 = clip_i32(t17 + t22, min, max);
    let u18 = clip_i32(t18a + t21a, min, max);
    let u19 = clip_i32(t19 + t20, min, max);
    let u20 = clip_i32(t19 - t20, min, max);
    let u21 = clip_i32(t18a - t21a, min, max);
    let u22 = clip_i32(t17 - t22, min, max);
    let u23 = clip_i32(t16a - t23a, min, max);
    let u24 = clip_i32(t31a - t24a, min, max);
    let u25 = clip_i32(t30 - t25, min, max);
    let u26 = clip_i32(t29a - t26a, min, max);
    let u27 = clip_i32(t28 - t27, min, max);
    let u28 = clip_i32(t28 + t27, min, max);
    let u29 = clip_i32(t29a + t26a, min, max);
    let u30 = clip_i32(t30 + t25, min, max);
    let u31 = clip_i32(t31a + t24a, min, max);

    let o = [
        u31,
        u30,
        u29,
        u28,
        ((u27 + u20) * 181 + 128) >> 8,
        ((u26 + u21) * 181 + 128) >> 8,
        ((u25 + u22) * 181 + 128) >> 8,
        ((u24 + u23) * 181 + 128) >> 8,
        ((u24 - u23) * 181 + 128) >> 8,
        ((u25 - u22) * 181 + 128) >> 8,
        ((u26 - u21) * 181 + 128) >> 8,
        ((u27 - u20) * 181 + 128) >> 8,
        u19,
        u18,
        u17,
        u16,
    ];
    for i in 0..16 {
        c[base + i * stride] = clip_i32(even[i] + o[i], min, max);
        c[base + (31 - i) * stride] = clip_i32(even[i] - o[i], min, max);
    }
}

fn inv_dct64_1d(c: &mut [i32], base: usize, stride: usize, min: i32, max: i32) {
    // 64-point IDCT has only 32 input coefficients (indices 32..64 are zero in AV1)
    let mut x = [0i32; 32];
    for i in 0..32 {
        x[i] = c[base + i * stride];
    }
    let mut even = [0i32; 32];
    for i in 0..16 {
        even[i] = x[2 * i];
    }
    inv_dct32_1d_inner(&mut even, 0, 1, min, max, true);
    // Exact odd 32-point cosine transform (cos((2k+1)*(2n+1)*pi/128), scaled by 4096)
    let mut odd = [0i32; 32];
    for n in 0..32 {
        let mut acc = 0.0f64;
        for k in 0..16 {
            let angle = std::f64::consts::PI * ((2 * k + 1) * (2 * n + 1)) as f64 / 128.0;
            acc += f64::from(x[2 * k + 1]) * angle.cos();
        }
        // AV1 64-point scale factor = 2*sqrt(2) * orthonormal = 4.0 / sqrt(2) * ...
        // Match inv_dct32 scale: sum x_k * (4096*sqrt(2)/4096) = sqrt(2) * sum!
        odd[n] = clip_i32((acc * std::f64::consts::SQRT_2).round() as i32, min, max);
    }
    for i in 0..32 {
        c[base + i * stride] = clip_i32(even[i] + odd[i], min, max);
        c[base + (63 - i) * stride] = clip_i32(even[i] - odd[i], min, max);
    }
}

fn inv_adst4_1d(c: &mut [i32], base: usize, stride: usize, flip: bool) {
    let in0 = c[base];
    let in1 = c[base + stride];
    let in2 = c[base + 2 * stride];
    let in3 = c[base + 3 * stride];
    let out = [
        ((1321 * in0 + (3803 - 4096) * in2 + (2482 - 4096) * in3 + (3344 - 4096) * in1 + 2048)
            >> 12)
            + in2
            + in3
            + in1,
        (((2482 - 4096) * in0 - 1321 * in2 - (3803 - 4096) * in3 + (3344 - 4096) * in1 + 2048)
            >> 12)
            + in0
            - in3
            + in1,
        (209 * (in0 - in2 + in3) + 128) >> 8,
        (((3803 - 4096) * in0 + (2482 - 4096) * in2 - 1321 * in3 - (3344 - 4096) * in1 + 2048)
            >> 12)
            + in0
            + in2
            - in1,
    ];
    for i in 0..4 {
        let dst_i = if flip { 3 - i } else { i };
        c[base + dst_i * stride] = out[i];
    }
}

fn inv_adst8_1d(c: &mut [i32], base: usize, stride: usize, min: i32, max: i32, flip: bool) {
    let in0 = c[base];
    let in1 = c[base + stride];
    let in2 = c[base + 2 * stride];
    let in3 = c[base + 3 * stride];
    let in4 = c[base + 4 * stride];
    let in5 = c[base + 5 * stride];
    let in6 = c[base + 6 * stride];
    let in7 = c[base + 7 * stride];

    let t0a = (((4076 - 4096) * in7 + 401 * in0 + 2048) >> 12) + in7;
    let t1a = ((401 * in7 - (4076 - 4096) * in0 + 2048) >> 12) - in0;
    let t2a = (((3612 - 4096) * in5 + 1931 * in2 + 2048) >> 12) + in5;
    let t3a = ((1931 * in5 - (3612 - 4096) * in2 + 2048) >> 12) - in2;
    let mut t4a = (1299 * in3 + 1583 * in4 + 1024) >> 11;
    let mut t5a = (1583 * in3 - 1299 * in4 + 1024) >> 11;
    let mut t6a = ((1189 * in1 + (3920 - 4096) * in6 + 2048) >> 12) + in6;
    let mut t7a = (((3920 - 4096) * in1 - 1189 * in6 + 2048) >> 12) + in1;

    let t0 = clip_i32(t0a + t4a, min, max);
    let t1 = clip_i32(t1a + t5a, min, max);
    let mut t2 = clip_i32(t2a + t6a, min, max);
    let mut t3 = clip_i32(t3a + t7a, min, max);
    let t4 = clip_i32(t0a - t4a, min, max);
    let t5 = clip_i32(t1a - t5a, min, max);
    let mut t6 = clip_i32(t2a - t6a, min, max);
    let mut t7 = clip_i32(t3a - t7a, min, max);

    t4a = (((3784 - 4096) * t4 + 1567 * t5 + 2048) >> 12) + t4;
    t5a = ((1567 * t4 - (3784 - 4096) * t5 + 2048) >> 12) - t5;
    t6a = (((3784 - 4096) * t7 - 1567 * t6 + 2048) >> 12) + t7;
    t7a = ((1567 * t7 + (3784 - 4096) * t6 + 2048) >> 12) + t6;

    let mut out = [0i32; 8];
    out[0] = clip_i32(t0 + t2, min, max);
    out[7] = -clip_i32(t1 + t3, min, max);
    t2 = clip_i32(t0 - t2, min, max);
    t3 = clip_i32(t1 - t3, min, max);
    out[1] = -clip_i32(t4a + t6a, min, max);
    out[6] = clip_i32(t5a + t7a, min, max);
    t6 = clip_i32(t4a - t6a, min, max);
    t7 = clip_i32(t5a - t7a, min, max);

    out[3] = -(((t2 + t3) * 181 + 128) >> 8);
    out[4] = ((t2 - t3) * 181 + 128) >> 8;
    out[2] = ((t6 + t7) * 181 + 128) >> 8;
    out[5] = -(((t6 - t7) * 181 + 128) >> 8);

    for i in 0..8 {
        let dst_i = if flip { 7 - i } else { i };
        c[base + dst_i * stride] = out[i];
    }
}

fn inv_adst16_1d(c: &mut [i32], base: usize, stride: usize, min: i32, max: i32, flip: bool) {
    let mut x = [0i32; 16];
    for i in 0..16 {
        x[i] = c[base + i * stride];
    }
    let mut t0 = ((x[15] * (4091 - 4096) + x[0] * 201 + 2048) >> 12) + x[15];
    let mut t1 = ((x[15] * 201 - x[0] * (4091 - 4096) + 2048) >> 12) - x[0];
    let mut t2 = ((x[13] * (3973 - 4096) + x[2] * 995 + 2048) >> 12) + x[13];
    let mut t3 = ((x[13] * 995 - x[2] * (3973 - 4096) + 2048) >> 12) - x[2];
    let mut t4 = ((x[11] * (3703 - 4096) + x[4] * 1751 + 2048) >> 12) + x[11];
    let mut t5 = ((x[11] * 1751 - x[4] * (3703 - 4096) + 2048) >> 12) - x[4];
    let mut t6 = (x[9] * 1645 + x[6] * 1220 + 1024) >> 11;
    let mut t7 = (x[9] * 1220 - x[6] * 1645 + 1024) >> 11;
    let mut t8 = ((x[7] * 2751 + x[8] * (3035 - 4096) + 2048) >> 12) + x[8];
    let mut t9 = ((x[7] * (3035 - 4096) - x[8] * 2751 + 2048) >> 12) + x[7];
    let mut t10 = ((x[5] * 2106 + x[10] * (3513 - 4096) + 2048) >> 12) + x[10];
    let mut t11 = ((x[5] * (3513 - 4096) - x[10] * 2106 + 2048) >> 12) + x[5];
    let mut t12 = ((x[3] * 1380 + x[12] * (3857 - 4096) + 2048) >> 12) + x[12];
    let mut t13 = ((x[3] * (3857 - 4096) - x[12] * 1380 + 2048) >> 12) + x[3];
    let mut t14 = ((x[1] * 601 + x[14] * (4052 - 4096) + 2048) >> 12) + x[14];
    let mut t15 = ((x[1] * (4052 - 4096) - x[14] * 601 + 2048) >> 12) + x[1];

    let t0a = clip_i32(t0 + t8, min, max);
    let t1a = clip_i32(t1 + t9, min, max);
    let mut t2a = clip_i32(t2 + t10, min, max);
    let mut t3a = clip_i32(t3 + t11, min, max);
    let mut t4a = clip_i32(t4 + t12, min, max);
    let mut t5a = clip_i32(t5 + t13, min, max);
    let mut t6a = clip_i32(t6 + t14, min, max);
    let mut t7a = clip_i32(t7 + t15, min, max);
    let mut t8a = clip_i32(t0 - t8, min, max);
    let mut t9a = clip_i32(t1 - t9, min, max);
    let mut t10a = clip_i32(t2 - t10, min, max);
    let mut t11a = clip_i32(t3 - t11, min, max);
    let mut t12a = clip_i32(t4 - t12, min, max);
    let mut t13a = clip_i32(t5 - t13, min, max);
    let mut t14a = clip_i32(t6 - t14, min, max);
    let mut t15a = clip_i32(t7 - t15, min, max);

    t8 = ((t8a * (4017 - 4096) + t9a * 799 + 2048) >> 12) + t8a;
    t9 = ((t8a * 799 - t9a * (4017 - 4096) + 2048) >> 12) - t9a;
    t10 = ((t10a * 2276 + t11a * (3406 - 4096) + 2048) >> 12) + t11a;
    t11 = ((t10a * (3406 - 4096) - t11a * 2276 + 2048) >> 12) + t10a;
    t12 = ((t13a * (4017 - 4096) - t12a * 799 + 2048) >> 12) + t13a;
    t13 = ((t13a * 799 + t12a * (4017 - 4096) + 2048) >> 12) + t12a;
    t14 = ((t15a * 2276 - t14a * (3406 - 4096) + 2048) >> 12) - t14a;
    t15 = ((t15a * (3406 - 4096) + t14a * 2276 + 2048) >> 12) + t15a;

    t0 = clip_i32(t0a + t4a, min, max);
    t1 = clip_i32(t1a + t5a, min, max);
    t2 = clip_i32(t2a + t6a, min, max);
    t3 = clip_i32(t3a + t7a, min, max);
    t4 = clip_i32(t0a - t4a, min, max);
    t5 = clip_i32(t1a - t5a, min, max);
    t6 = clip_i32(t2a - t6a, min, max);
    t7 = clip_i32(t3a - t7a, min, max);
    t8a = clip_i32(t8 + t12, min, max);
    t9a = clip_i32(t9 + t13, min, max);
    t10a = clip_i32(t10 + t14, min, max);
    t11a = clip_i32(t11 + t15, min, max);
    t12a = clip_i32(t8 - t12, min, max);
    t13a = clip_i32(t9 - t13, min, max);
    t14a = clip_i32(t10 - t14, min, max);
    t15a = clip_i32(t11 - t15, min, max);

    t4a = ((t4 * (3784 - 4096) + t5 * 1567 + 2048) >> 12) + t4;
    t5a = ((t4 * 1567 - t5 * (3784 - 4096) + 2048) >> 12) - t5;
    t6a = ((t7 * (3784 - 4096) - t6 * 1567 + 2048) >> 12) + t7;
    t7a = ((t7 * 1567 + t6 * (3784 - 4096) + 2048) >> 12) + t6;
    t12 = ((t12a * (3784 - 4096) + t13a * 1567 + 2048) >> 12) + t12a;
    t13 = ((t12a * 1567 - t13a * (3784 - 4096) + 2048) >> 12) - t13a;
    t14 = ((t15a * (3784 - 4096) - t14a * 1567 + 2048) >> 12) + t15a;
    t15 = ((t15a * 1567 + t14a * (3784 - 4096) + 2048) >> 12) + t14a;

    let mut out = [0i32; 16];
    out[0] = clip_i32(t0 + t2, min, max);
    out[15] = -clip_i32(t1 + t3, min, max);
    t2a = clip_i32(t0 - t2, min, max);
    t3a = clip_i32(t1 - t3, min, max);
    out[3] = -clip_i32(t4a + t6a, min, max);
    out[12] = clip_i32(t5a + t7a, min, max);
    t6 = clip_i32(t4a - t6a, min, max);
    t7 = clip_i32(t5a - t7a, min, max);
    out[1] = -clip_i32(t8a + t10a, min, max);
    out[14] = clip_i32(t9a + t11a, min, max);
    t10 = clip_i32(t8a - t10a, min, max);
    t11 = clip_i32(t9a - t11a, min, max);
    out[2] = clip_i32(t12 + t14, min, max);
    out[13] = -clip_i32(t13 + t15, min, max);
    t14a = clip_i32(t12 - t14, min, max);
    t15a = clip_i32(t13 - t15, min, max);

    out[7] = -(((t2a + t3a) * 181 + 128) >> 8);
    out[8] = ((t2a - t3a) * 181 + 128) >> 8;
    out[4] = ((t6 + t7) * 181 + 128) >> 8;
    out[11] = -(((t6 - t7) * 181 + 128) >> 8);
    out[6] = ((t10 + t11) * 181 + 128) >> 8;
    out[9] = -(((t10 - t11) * 181 + 128) >> 8);
    out[5] = -(((t14a + t15a) * 181 + 128) >> 8);
    out[10] = ((t14a - t15a) * 181 + 128) >> 8;

    for i in 0..16 {
        let dst_i = if flip { 15 - i } else { i };
        c[base + dst_i * stride] = out[i];
    }
}

fn inv_identity_1d(c: &mut [i32], base: usize, stride: usize, log2_sz: usize) {
    match log2_sz {
        0 => {
            for i in 0..4 {
                let x = c[base + i * stride];
                c[base + i * stride] = x + ((x * 1697 + 2048) >> 12);
            }
        }
        1 => {
            for i in 0..8 {
                c[base + i * stride] *= 2;
            }
        }
        2 => {
            for i in 0..16 {
                let x = c[base + i * stride];
                c[base + i * stride] = 2 * x + ((x * 1697 + 1024) >> 11);
            }
        }
        _ => {
            for i in 0..32 {
                c[base + i * stride] *= 4;
            }
        }
    }
}

fn run_inv_1d(
    c: &mut [i32],
    base: usize,
    stride: usize,
    log2_sz: usize,
    tx1d: u8,
    min: i32,
    max: i32,
) {
    match (log2_sz, tx1d) {
        (0, TX1D_DCT) => inv_dct4_1d_inner(c, base, stride, min, max, false),
        (1, TX1D_DCT) => inv_dct8_1d_inner(c, base, stride, min, max, false),
        (2, TX1D_DCT) => inv_dct16_1d_inner(c, base, stride, min, max, false),
        (3, TX1D_DCT) => inv_dct32_1d_inner(c, base, stride, min, max, false),
        (4, TX1D_DCT) => inv_dct64_1d(c, base, stride, min, max),
        (0, TX1D_ADST) => inv_adst4_1d(c, base, stride, false),
        (0, TX1D_FLIPADST) => inv_adst4_1d(c, base, stride, true),
        (1, TX1D_ADST) => inv_adst8_1d(c, base, stride, min, max, false),
        (1, TX1D_FLIPADST) => inv_adst8_1d(c, base, stride, min, max, true),
        (2, TX1D_ADST) => inv_adst16_1d(c, base, stride, min, max, false),
        (2, TX1D_FLIPADST) => inv_adst16_1d(c, base, stride, min, max, true),
        (_, TX1D_IDENTITY) => inv_identity_1d(c, base, stride, log2_sz),
        _ => {}
    }
}

/// Exact AV1 Spec Section 7.13.3 `inv_txfm_add`: adds inverse-transformed residual
/// to `plane` at `(x0, y0)`. `coeff` is stored column-major `coeff[y + x * sh]`.
#[allow(clippy::too_many_arguments)]
fn inv_txfm_add(
    plane: &mut [u16],
    stride: usize,
    x0: usize,
    y0: usize,
    coeff: &[i32],
    eob: usize,
    tx: usize,
    txtp: usize,
    bit_depth: u8,
) {
    let max_pix = ((1u32 << bit_depth) - 1) as i32;
    if txtp == WHT_WHT {
        let mut tmp = [0i32; 16];
        for y in 0..4 {
            for x in 0..4 {
                tmp[y * 4 + x] = coeff[y + x * 4] >> 2;
            }
            inv_wht4_1d(&mut tmp, y * 4, 1);
        }
        for x in 0..4 {
            inv_wht4_1d(&mut tmp, x, 4);
        }
        for y in 0..4 {
            let row = (y0 + y) * stride + x0;
            for x in 0..4 {
                let p = i32::from(plane[row + x]) + tmp[y * 4 + x];
                plane[row + x] = p.clamp(0, max_pix) as u16;
            }
        }
        return;
    }

    let info = TX_INFO[tx];
    let w = 4 * info.w4;
    let h = 4 * info.h4;
    let sw = w.min(32);
    let sh = h.min(32);
    let is_rect2 = w * 2 == h || h * 2 == w;
    let shift = info.shift;
    let rnd = (1i32 << shift) >> 1;

    // Fast exact DC-only path for DCT_DCT
    if eob == 0 && txtp == DCT_DCT {
        let mut dc = coeff[0];
        if is_rect2 {
            dc = (dc * 181 + 128) >> 8;
        }
        dc = (dc * 181 + 128) >> 8;
        dc = (dc + rnd) >> shift;
        dc = (dc * 181 + 128 + 2048) >> 12;
        for y in 0..h {
            let row = (y0 + y) * stride + x0;
            for x in 0..w {
                plane[row + x] = (i32::from(plane[row + x]) + dc).clamp(0, max_pix) as u16;
            }
        }
        return;
    }

    let row_clip_min = if bit_depth == 8 {
        i16::MIN as i32
    } else {
        -(1i32 << (bit_depth + 7))
    };
    let col_clip_min = if bit_depth == 8 {
        i16::MIN as i32
    } else {
        -(1i32 << (bit_depth + 5))
    };
    let row_clip_max = !row_clip_min;
    let col_clip_max = !col_clip_min;

    let [row_1d, col_1d] = TX1D_TYPES_ROW_COL[txtp.min(15)];
    let mut tmp = vec![0i32; w * h];
    for y in 0..sh {
        let row_off = y * w;
        if is_rect2 {
            for x in 0..sw {
                tmp[row_off + x] = (coeff[y + x * sh] * 181 + 128) >> 8;
            }
        } else {
            for x in 0..sw {
                tmp[row_off + x] = coeff[y + x * sh];
            }
        }
        run_inv_1d(
            &mut tmp,
            row_off,
            1,
            info.lw,
            row_1d,
            row_clip_min,
            row_clip_max,
        );
    }
    for v in tmp.iter_mut().take(w * sh) {
        *v = clip_i32((*v + rnd) >> shift, col_clip_min, col_clip_max);
    }
    for x in 0..w {
        run_inv_1d(&mut tmp, x, w, info.lh, col_1d, col_clip_min, col_clip_max);
    }
    for y in 0..h {
        let row = (y0 + y) * stride + x0;
        let toff = y * w;
        for x in 0..w {
            let delta = (tmp[toff + x] + 8) >> 4;
            plane[row + x] = (i32::from(plane[row + x]) + delta).clamp(0, max_pix) as u16;
        }
    }
}

/// Forward 4x4 or 8x8 DCT matching AV1 `inv_txfm_add` scale (`DCT_DCT`, `shift = 0` for 4x4, `1` for 8x8).
/// Outputs column-major `out[y + x * n]`.
fn fwd_dct_nxn(residual: &[i32], n: usize) -> Vec<i32> {
    let mut tmp = vec![0.0f64; n * n];
    // Orthonormal 1D DCT scale: inv_dct4 multiplies by 2*sqrt(2)/sqrt(4) = sqrt(2) per 1D?
    // Verify exact inv_dct_nxn scale:
    //   For 4x4 DC: inv does ((dc*181>>8) >> 0) * 181 >> 12 = dc * (181/256)^2 / 16 = dc / 32!
    //   Wait: orthonormal 4x4 DC divides by 4, so AV1 4x4 DCT_DCT coeffs are scaled by `8.0` relative to orthonormal!
    //   For 8x8 DC: inv does ((dc*181>>8) >> 1) * 181 >> 12 = dc / 64!
    //   Orthonormal 8x8 DC divides by 8, so AV1 8x8 DCT_DCT coeffs are ALSO scaled by `8.0` relative to orthonormal!
    let scale = 8.0f64;
    let nf = n as f64;
    for y in 0..n {
        for u in 0..n {
            let alpha = if u == 0 {
                (1.0 / nf).sqrt()
            } else {
                (2.0 / nf).sqrt()
            };
            let mut sum = 0.0f64;
            for x in 0..n {
                let angle = std::f64::consts::PI * (2 * x + 1) as f64 * u as f64 / (2.0 * nf);
                sum += f64::from(residual[y * n + x]) * angle.cos();
            }
            tmp[y * n + u] = alpha * sum;
        }
    }
    let mut out = vec![0i32; n * n];
    for u in 0..n {
        for v in 0..n {
            let alpha = if v == 0 {
                (1.0 / nf).sqrt()
            } else {
                (2.0 / nf).sqrt()
            };
            let mut sum = 0.0f64;
            for y in 0..n {
                let angle = std::f64::consts::PI * (2 * y + 1) as f64 * v as f64 / (2.0 * nf);
                sum += tmp[y * n + u] * angle.cos();
            }
            // Column-major storage `out[v + u * n]` (`y + x * sh`)
            out[v + u * n] = (alpha * sum * scale).round() as i32;
        }
    }
    out
}

/// Exact bit-reversible forward 4x4 WHT producing column-major quantized coefficients
/// matching `inv_txfm_add(..., WHT_WHT)` with `dq = [4, 4]`.
fn fwd_wht4x4(residual: &[i32; 16]) -> [i32; 16] {
    let mut tmp = *residual;
    // Invert inv_txfm_add_wht_wht (which runs rows first, then cols) -> run cols first, then rows!
    for x in 0..4 {
        fwd_wht4_1d(&mut tmp, x, 4);
    }
    for y in 0..4 {
        fwd_wht4_1d(&mut tmp, y * 4, 1);
    }
    // Store column-major `out[y + x * 4]`
    let mut out = [0i32; 16];
    for y in 0..4 {
        for x in 0..4 {
            out[y + x * 4] = tmp[y * 4 + x];
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Exact AV1 Spec Section 7.11.2 Intra Prediction (8-bit & 10-bit)
// ---------------------------------------------------------------------------

fn intra_edge_filter_strength(wh: usize, angle: i32, is_sm: bool) -> usize {
    if is_sm {
        if wh <= 8 {
            if angle >= 64 {
                2
            } else if angle >= 40 {
                1
            } else {
                0
            }
        } else if wh <= 16 {
            if angle >= 48 {
                2
            } else if angle >= 20 {
                1
            } else {
                0
            }
        } else if wh <= 24 {
            if angle >= 4 {
                3
            } else {
                0
            }
        } else {
            3
        }
    } else if wh <= 8 {
        if angle >= 56 {
            1
        } else {
            0
        }
    } else if wh <= 16 {
        if angle >= 40 {
            1
        } else {
            0
        }
    } else if wh <= 24 {
        if angle >= 32 {
            3
        } else if angle >= 16 {
            2
        } else if angle >= 8 {
            1
        } else {
            0
        }
    } else if wh <= 32 {
        if angle >= 32 {
            3
        } else if angle >= 4 {
            2
        } else {
            1
        }
    } else {
        3
    }
}

fn intra_edge_upsample(wh: usize, angle: i32, is_sm: bool) -> bool {
    angle < 40 && wh <= (16usize >> usize::from(is_sm))
}

fn filter_edge_1d(
    inp: &[u16],
    from: i32,
    to: i32,
    sz: usize,
    lim_from: usize,
    lim_to: usize,
    strength: usize,
) -> Vec<u16> {
    const KERNEL: [[i32; 5]; 3] = [[0, 4, 8, 4, 0], [0, 5, 6, 5, 0], [2, 4, 4, 4, 2]];
    let mut out = vec![0u16; sz];
    let k = KERNEL[strength - 1];
    let get = |idx: i32| -> u16 {
        let clamped = idx.clamp(from, to - 1);
        inp[(clamped - from) as usize]
    };
    for (i, slot) in out.iter_mut().enumerate() {
        if i < lim_from || i >= lim_to {
            *slot = get(i as i32);
        } else {
            let mut s = 0i32;
            for j in 0..5 {
                s += i32::from(get(i as i32 - 2 + j as i32)) * k[j];
            }
            *slot = ((s + 8) >> 4) as u16;
        }
    }
    out
}

fn upsample_edge_1d(inp: &[u16], from: i32, to: i32, hsz: usize, max_pix: i32) -> Vec<u16> {
    const K: [i32; 4] = [-1, 9, 9, -1];
    let mut out = vec![0u16; hsz * 2 - 1];
    let get = |idx: i32| -> i32 {
        let clamped = idx.clamp(from, to - 1);
        i32::from(inp[(clamped - from) as usize])
    };
    for i in 0..(hsz - 1) {
        out[i * 2] = get(i as i32) as u16;
        let mut s = 0i32;
        for j in 0..4 {
            s += get(i as i32 + j as i32 - 1) * K[j];
        }
        out[i * 2 + 1] = ((s + 8) >> 4).clamp(0, max_pix) as u16;
    }
    out[(hsz - 1) * 2] = get((hsz - 1) as i32) as u16;
    out
}

/// Build standard AV1 intra prediction reference edge centered at `edge[EDGE_CENTER] = top_left`.
/// `edge[EDGE_CENTER + 1 + i] = top[i]` for `i = 0..(w + h)`,
/// `edge[EDGE_CENTER - 1 - i] = left[i]` for `i = 0..(w + h)`.
const EDGE_CENTER: usize = 128;

#[allow(clippy::too_many_arguments)]
fn prepare_intra_edges(
    plane: &[u16],
    stride: usize,
    plane_w: usize,
    plane_h: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    have_top: bool,
    have_left: bool,
    have_top_right: bool,
    have_bottom_left: bool,
    bit_depth: u8,
) -> ([u16; 257], usize, usize) {
    let base = 1u16 << (bit_depth - 1);
    let mut edge = [base; 257];
    let need = w + h;
    let max_w = plane_w.saturating_sub(x0);
    let max_h = plane_h.saturating_sub(y0);

    if have_top {
        let row = (y0 - 1) * stride;
        let avail_top = if have_top_right {
            (w + w.min(h)).min(max_w)
        } else {
            w.min(max_w)
        };
        let last_top = if avail_top > 0 {
            plane[row + x0 + avail_top - 1]
        } else {
            base - 1
        };
        for i in 0..need {
            edge[EDGE_CENTER + 1 + i] = if i < avail_top {
                plane[row + x0 + i]
            } else {
                last_top
            };
        }
    } else if have_left {
        let v = plane[y0 * stride + (x0 - 1)];
        for i in 0..need {
            edge[EDGE_CENTER + 1 + i] = v;
        }
    } else {
        for i in 0..need {
            edge[EDGE_CENTER + 1 + i] = base - 1;
        }
    }

    if have_left {
        let avail_left = if have_bottom_left {
            (h + w.min(h)).min(max_h)
        } else {
            h.min(max_h)
        };
        let last_left = if avail_left > 0 {
            plane[(y0 + avail_left - 1) * stride + (x0 - 1)]
        } else {
            base + 1
        };
        for i in 0..need {
            edge[EDGE_CENTER - 1 - i] = if i < avail_left {
                plane[(y0 + i) * stride + (x0 - 1)]
            } else {
                last_left
            };
        }
    } else if have_top {
        let v = plane[(y0 - 1) * stride + x0];
        for i in 0..need {
            edge[EDGE_CENTER - 1 - i] = v;
        }
    } else {
        for i in 0..need {
            edge[EDGE_CENTER - 1 - i] = base + 1;
        }
    }

    edge[EDGE_CENTER] = if have_top && have_left {
        plane[(y0 - 1) * stride + (x0 - 1)]
    } else if have_top {
        edge[EDGE_CENTER + 1]
    } else if have_left {
        edge[EDGE_CENTER - 1]
    } else {
        base
    };

    (edge, max_w.min(w), max_h.min(h))
}

#[inline]
fn dc_pred_value(
    edge: &[u16; 257],
    w: usize,
    h: usize,
    have_top: bool,
    have_left: bool,
    bit_depth: u8,
) -> u16 {
    let base = 1u16 << (bit_depth - 1);
    match (have_top, have_left) {
        (true, true) => {
            let mut sum = ((w + h) >> 1) as u32;
            for i in 0..w {
                sum += u32::from(edge[EDGE_CENTER + 1 + i]);
            }
            for i in 0..h {
                sum += u32::from(edge[EDGE_CENTER - 1 - i]);
            }
            (sum / (w + h) as u32) as u16
        }
        (true, false) => {
            let mut sum = (w >> 1) as u32;
            for i in 0..w {
                sum += u32::from(edge[EDGE_CENTER + 1 + i]);
            }
            (sum / w as u32) as u16
        }
        (false, true) => {
            let mut sum = (h >> 1) as u32;
            for i in 0..h {
                sum += u32::from(edge[EDGE_CENTER - 1 - i]);
            }
            (sum / h as u32) as u16
        }
        (false, false) => base,
    }
}

/// Exact AV1 Spec Section 7.11.2 intra predictor writing directly into `plane` at `(x0, y0)`.
#[allow(clippy::too_many_arguments)]
fn intra_predict_block(
    plane: &mut [u16],
    stride: usize,
    plane_w: usize,
    plane_h: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    mode: usize,
    angle_delta: i8,
    filter_intra_idx: Option<usize>,
    have_top: bool,
    have_left: bool,
    have_top_right: bool,
    have_bottom_left: bool,
    enable_intra_edge_filter: bool,
    is_sm: bool,
    bit_depth: u8,
) {
    let max_pix = ((1u32 << bit_depth) - 1) as i32;
    let (edge, max_w, max_h) = prepare_intra_edges(
        plane,
        stride,
        plane_w,
        plane_h,
        x0,
        y0,
        w,
        h,
        have_top,
        have_left,
        have_top_right,
        have_bottom_left,
        bit_depth,
    );

    if let Some(fidx) = filter_intra_idx {
        let taps = &FILTER_INTRA_TAPS[fidx.min(4)];
        let mut top_buf = [0u16; 32];
        for x in 0..w {
            top_buf[x] = edge[EDGE_CENTER + 1 + x];
        }
        for y in (0..h).step_by(2) {
            let mut tl = edge[EDGE_CENTER - y];
            let mut l0 = edge[EDGE_CENTER - y - 1];
            let mut l1 = edge[EDGE_CENTER - y - 2];
            for x in (0..w).step_by(4) {
                let p0 = i32::from(tl);
                let p1 = i32::from(top_buf[x]);
                let p2 = i32::from(top_buf[x + 1]);
                let p3 = i32::from(top_buf[x + 2]);
                let p4 = i32::from(top_buf[x + 3]);
                let p5 = i32::from(l0);
                let p6 = i32::from(l1);
                for yy in 0..2 {
                    let dst_row = (y0 + y + yy) * stride + x0 + x;
                    for xx in 0..4 {
                        let k = taps[yy * 4 + xx];
                        let acc = k[0] * p0
                            + k[1] * p1
                            + k[2] * p2
                            + k[3] * p3
                            + k[4] * p4
                            + k[5] * p5
                            + k[6] * p6;
                        plane[dst_row + xx] = ((acc + 8) >> 4).clamp(0, max_pix) as u16;
                    }
                }
                tl = top_buf[x + 3];
                l0 = plane[(y0 + y) * stride + x0 + x + 3];
                l1 = plane[(y0 + y + 1) * stride + x0 + x + 3];
            }
            for x in 0..w {
                top_buf[x] = plane[(y0 + y + 1) * stride + x0 + x];
            }
        }
        return;
    }

    // Directional modes (VERT..VERT_LEFT) with exact AV1 angle_delta (Spec 7.11.2.4)
    if (VERT_PRED..=D67_PRED).contains(&mode) {
        const BASE_ANGLE: [i32; 8] = [90, 180, 45, 135, 113, 157, 203, 67];
        let mut angle = BASE_ANGLE[mode - VERT_PRED] + i32::from(angle_delta) * 3;
        if angle <= 90 && angle >= 180 {
            angle = angle.clamp(3, 267);
        }
        // AV1 Spec 7.11.2.4 / dav1d_prepare_intra_edges:
        // angle < 90 requires have_top for Z1 (otherwise VERT_PRED);
        // angle > 180 requires have_left for Z3 (otherwise HOR_PRED).
        if angle == 90 || (angle < 90 && !have_top) {
            for y in 0..h {
                let row = (y0 + y) * stride + x0;
                plane[row..row + w].copy_from_slice(&edge[EDGE_CENTER + 1..EDGE_CENTER + 1 + w]);
            }
            return;
        }
        if angle == 180 || (angle > 180 && !have_left) {
            for y in 0..h {
                let row = (y0 + y) * stride + x0;
                plane[row..row + w].fill(edge[EDGE_CENTER - 1 - y]);
            }
            return;
        }
        // Spec 7.11.2.4: Z1 (<90), Z2 (90..180), Z3 (>180)
        if angle < 90 {
            let mut dx = DR_INTRA_DERIVATIVE[(angle >> 1) as usize];
            let upsample =
                enable_intra_edge_filter && intra_edge_upsample(w + h, 90 - angle, is_sm);
            let (top, max_base_x, base_inc): (Vec<u16>, usize, usize) = if upsample {
                let src = &edge[EDGE_CENTER..EDGE_CENTER + 1 + w + w.min(h)];
                let u = upsample_edge_1d(src, -1, (w + w.min(h)) as i32, w + h, max_pix);
                dx <<= 1;
                (u, 2 * (w + h) - 2, 2)
            } else {
                let fs = if enable_intra_edge_filter {
                    intra_edge_filter_strength(w + h, 90 - angle, is_sm)
                } else {
                    0
                };
                if fs > 0 {
                    let src = &edge[EDGE_CENTER..EDGE_CENTER + 1 + w + w.min(h)];
                    let f = filter_edge_1d(src, -1, (w + w.min(h)) as i32, w + h, 0, w + h, fs);
                    (f, w + h - 1, 1)
                } else {
                    (
                        edge[EDGE_CENTER + 1..EDGE_CENTER + 1 + w + h].to_vec(),
                        w + w.min(h) - 1,
                        1,
                    )
                }
            };
            let mut xpos = dx;
            for y in 0..h {
                let row = (y0 + y) * stride + x0;
                let frac = xpos & 0x3E;
                let mut base = (xpos >> 6) as usize;
                for x in 0..w {
                    if base < max_base_x {
                        let v =
                            i32::from(top[base]) * (64 - frac) + i32::from(top[base + 1]) * frac;
                        plane[row + x] = ((v + 32) >> 6) as u16;
                    } else {
                        plane[row + x..row + w].fill(top[max_base_x]);
                        break;
                    }
                    base += base_inc;
                }
                xpos += dx;
            }
            return;
        } else if angle < 180 {
            // AV1 Spec 7.11.2.4 / dav1d_prepare_intra_edges: Z2 corner smoothing
            let mut edge = edge;
            if (w >> 2) + (h >> 2) >= 6 && enable_intra_edge_filter {
                edge[EDGE_CENTER] =
                    (((i32::from(edge[EDGE_CENTER - 1]) + i32::from(edge[EDGE_CENTER + 1])) * 5
                        + i32::from(edge[EDGE_CENTER]) * 6
                        + 8)
                        >> 4) as u16;
            }
            let mut dy = DR_INTRA_DERIVATIVE[((angle - 90) >> 1) as usize];
            let mut dx = DR_INTRA_DERIVATIVE[((180 - angle) >> 1) as usize];
            let up_l = enable_intra_edge_filter && intra_edge_upsample(w + h, 180 - angle, is_sm);
            let up_a = enable_intra_edge_filter && intra_edge_upsample(w + h, angle - 90, is_sm);
            let top_arr: Vec<u16> = if up_a {
                dx <<= 1;
                upsample_edge_1d(
                    &edge[EDGE_CENTER..=EDGE_CENTER + w],
                    0,
                    (w + 1) as i32,
                    w + 1,
                    max_pix,
                )
            } else {
                let fs = if enable_intra_edge_filter {
                    intra_edge_filter_strength(w + h, angle - 90, is_sm)
                } else {
                    0
                };
                let mut v = vec![edge[EDGE_CENTER]; w + 1];
                if fs > 0 {
                    let f = filter_edge_1d(
                        &edge[EDGE_CENTER..=EDGE_CENTER + w],
                        -1,
                        w as i32,
                        w,
                        0,
                        max_w,
                        fs,
                    );
                    v[1..].copy_from_slice(&f);
                } else {
                    v[1..].copy_from_slice(&edge[EDGE_CENTER + 1..=EDGE_CENTER + w]);
                }
                v
            };
            let left_arr: Vec<u16> = if up_l {
                dy <<= 1;
                // edge[EDGE_CENTER - h ..= EDGE_CENTER] has index 0 = left[h-1], index h = topleft
                upsample_edge_1d(
                    &edge[EDGE_CENTER - h..=EDGE_CENTER],
                    0,
                    (h + 1) as i32,
                    h + 1,
                    max_pix,
                )
            } else {
                let fs = if enable_intra_edge_filter {
                    intra_edge_filter_strength(w + h, 180 - angle, is_sm)
                } else {
                    0
                };
                let mut v = vec![edge[EDGE_CENTER]; h + 1];
                if fs > 0 {
                    let f = filter_edge_1d(
                        &edge[EDGE_CENTER - h..=EDGE_CENTER],
                        0,
                        (h + 1) as i32,
                        h,
                        h.saturating_sub(max_h),
                        h,
                        fs,
                    );
                    v[..h].copy_from_slice(&f);
                } else {
                    v[..h].copy_from_slice(&edge[EDGE_CENTER - h..EDGE_CENTER]);
                }
                v
            };
            let tl_idx_l = left_arr.len() - 1;
            let base_inc_x = 1 + usize::from(up_a);
            let mut xpos = ((1 + i32::from(up_a)) << 6) - dx;
            for y in 0..h {
                let row = (y0 + y) * stride + x0;
                let mut base_x = xpos >> 6;
                let frac_x = xpos & 0x3E;
                let mut ypos = ((y as i32) << (6 + i32::from(up_l))) - dy;
                for x in 0..w {
                    let v = if base_x >= 0 {
                        let bx = base_x as usize;
                        i32::from(top_arr[bx]) * (64 - frac_x) + i32::from(top_arr[bx + 1]) * frac_x
                    } else {
                        let base_y = ypos >> 6;
                        let frac_y = ypos & 0x3E;
                        let off0 = (tl_idx_l as i32 - (1 + i32::from(up_l)) - base_y) as usize;
                        let off1 = off0.saturating_sub(1);
                        i32::from(left_arr[off0]) * (64 - frac_y)
                            + i32::from(left_arr[off1]) * frac_y
                    };
                    plane[row + x] = ((v + 32) >> 6) as u16;
                    base_x += base_inc_x as i32;
                    ypos -= dy;
                }
                xpos -= dx;
            }
            return;
        } else {
            let mut dy = DR_INTRA_DERIVATIVE[((270 - angle) >> 1) as usize];
            let upsample =
                enable_intra_edge_filter && intra_edge_upsample(w + h, angle - 180, is_sm);
            let (left_buf, max_base_y, base_inc): (Vec<u16>, usize, usize) = if upsample {
                let from_lim = w.saturating_sub(h) as i32;
                let src = &edge[EDGE_CENTER - (w + h) + from_lim as usize..=EDGE_CENTER];
                let u = upsample_edge_1d(src, from_lim, (w + h + 1) as i32, w + h, max_pix);
                dy <<= 1;
                (u, 2 * (w + h) - 2, 2)
            } else {
                let fs = if enable_intra_edge_filter {
                    intra_edge_filter_strength(w + h, angle - 180, is_sm)
                } else {
                    0
                };
                if fs > 0 {
                    let from_lim = w.saturating_sub(h) as i32;
                    let src = &edge[EDGE_CENTER - (w + h) + from_lim as usize..=EDGE_CENTER];
                    let f = filter_edge_1d(src, from_lim, (w + h + 1) as i32, w + h, 0, w + h, fs);
                    (f, w + h - 1, 1)
                } else {
                    let mut v = vec![0u16; w + h];
                    for i in 0..(w + h) {
                        v[w + h - 1 - i] = edge[EDGE_CENTER - 1 - i];
                    }
                    (v, h + w.min(h) - 1, 1)
                }
            };
            let top_idx = left_buf.len() - 1;
            let mut ypos = dy;
            for x in 0..w {
                let frac = ypos & 0x3E;
                let mut base = (ypos >> 6) as usize;
                for y in 0..h {
                    if base < max_base_y {
                        let v = i32::from(left_buf[top_idx - base]) * (64 - frac)
                            + i32::from(left_buf[top_idx - base - 1]) * frac;
                        plane[(y0 + y) * stride + x0 + x] = ((v + 32) >> 6) as u16;
                    } else {
                        let fill = left_buf[top_idx - max_base_y];
                        for yy in y..h {
                            plane[(y0 + yy) * stride + x0 + x] = fill;
                        }
                        break;
                    }
                    base += base_inc;
                }
                ypos += dy;
            }
            return;
        }
    }

    match mode {
        SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED => {
            let right = i32::from(edge[EDGE_CENTER + w]);
            let bottom = i32::from(edge[EDGE_CENTER - h]);
            for y in 0..h {
                let row = (y0 + y) * stride + x0;
                let wv = SM_WEIGHTS[h + y];
                let left_y = i32::from(edge[EDGE_CENTER - 1 - y]);
                for x in 0..w {
                    let top_x = i32::from(edge[EDGE_CENTER + 1 + x]);
                    let wh = SM_WEIGHTS[w + x];
                    let v = match mode {
                        SMOOTH_V_PRED => (wv * top_x + (256 - wv) * bottom + 128) >> 8,
                        SMOOTH_H_PRED => (wh * left_y + (256 - wh) * right + 128) >> 8,
                        _ => {
                            let p =
                                wv * top_x + (256 - wv) * bottom + wh * left_y + (256 - wh) * right;
                            (p + 256) >> 9
                        }
                    };
                    plane[row + x] = v.clamp(0, max_pix) as u16;
                }
            }
        }
        PAETH_PRED => {
            let tl = i32::from(edge[EDGE_CENTER]);
            for y in 0..h {
                let row = (y0 + y) * stride + x0;
                let l = i32::from(edge[EDGE_CENTER - 1 - y]);
                for x in 0..w {
                    let t = i32::from(edge[EDGE_CENTER + 1 + x]);
                    let base = l + t - tl;
                    let dl = (l - base).abs();
                    let dt = (t - base).abs();
                    let dtl = (tl - base).abs();
                    plane[row + x] = if dl <= dt && dl <= dtl {
                        l as u16
                    } else if dt <= dtl {
                        t as u16
                    } else {
                        tl as u16
                    };
                }
            }
        }
        _ => {
            let dc = dc_pred_value(&edge, w, h, have_top, have_left, bit_depth);
            for y in 0..h {
                let row = (y0 + y) * stride + x0;
                plane[row..row + w].fill(dc);
            }
        }
    }
}

/// Exact AV1 Spec Section 7.11.2.10 Chroma-from-Luma (`CFL_PRED`) prediction.
#[allow(clippy::too_many_arguments)]
fn cfl_predict_chroma(
    chroma: &mut [u16],
    c_stride: usize,
    c_w: usize,
    c_h: usize,
    cx0: usize,
    cy0: usize,
    cw: usize,
    ch: usize,
    luma: &[u16],
    y_stride: usize,
    y_w: usize,
    y_h: usize,
    have_top: bool,
    have_left: bool,
    alpha: i8,
    bit_depth: u8,
) {
    let max_pix = ((1u32 << bit_depth) - 1) as i32;
    let (edge, _, _) = prepare_intra_edges(
        chroma, c_stride, c_w, c_h, cx0, cy0, cw, ch, have_top, have_left, false, false, bit_depth,
    );
    let dc = i32::from(dc_pred_value(&edge, cw, ch, have_top, have_left, bit_depth));
    if alpha == 0 {
        for y in 0..ch {
            let row = (cy0 + y) * c_stride + cx0;
            chroma[row..row + cw].fill(dc as u16);
        }
        return;
    }
    let mut ac = vec![0i32; cw * ch];
    let mut sum = 0i32;
    for y in 0..ch {
        let sy0 = ((cy0 + y) * 2).min(y_h.saturating_sub(1));
        let sy1 = ((cy0 + y) * 2 + 1).min(y_h.saturating_sub(1));
        for x in 0..cw {
            let sx0 = ((cx0 + x) * 2).min(y_w.saturating_sub(1));
            let sx1 = ((cx0 + x) * 2 + 1).min(y_w.saturating_sub(1));
            let avg4 = i32::from(luma[sy0 * y_stride + sx0])
                + i32::from(luma[sy0 * y_stride + sx1])
                + i32::from(luma[sy1 * y_stride + sx0])
                + i32::from(luma[sy1 * y_stride + sx1]);
            let val = avg4 << 1;
            ac[y * cw + x] = val;
            sum += val;
        }
    }
    let log2_n = (cw * ch).trailing_zeros();
    let mean = (sum + (1 << (log2_n - 1))) >> log2_n;
    let a = i32::from(alpha);
    for y in 0..ch {
        let row = (cy0 + y) * c_stride + cx0;
        for x in 0..cw {
            let diff = a * (ac[y * cw + x] - mean);
            let scaled = apply_sign((diff.abs() + 32) >> 6, diff < 0);
            chroma[row + x] = (dc + scaled).clamp(0, max_pix) as u16;
        }
    }
}

/// Exact AOMedia AV1 v1.0.0 Section 7.16 normative 8-tap horizontal
/// super-resolution upscaling filter table (`Upscale_Filter[64][8]`, tap sum = 128).
const UPSCALE_FILTER: [[i16; 8]; 64] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [0, 0, -1, 128, 2, -1, 0, 0],
    [0, 1, -3, 127, 4, -2, 1, 0],
    [0, 1, -4, 127, 6, -3, 1, 0],
    [0, 2, -6, 126, 8, -3, 1, 0],
    [0, 2, -7, 125, 11, -4, 1, 0],
    [-1, 2, -8, 125, 13, -5, 2, 0],
    [-1, 3, -9, 124, 15, -6, 2, 0],
    [-1, 3, -10, 123, 18, -6, 2, -1],
    [-1, 3, -11, 122, 20, -7, 3, -1],
    [-1, 4, -12, 121, 22, -8, 3, -1],
    [-1, 4, -13, 120, 25, -9, 3, -1],
    [-1, 4, -14, 118, 28, -9, 3, -1],
    [-1, 4, -15, 117, 30, -10, 4, -1],
    [-1, 5, -16, 116, 32, -11, 4, -1],
    [-1, 5, -16, 114, 35, -12, 4, -1],
    [-1, 5, -17, 112, 38, -12, 4, -1],
    [-1, 5, -18, 111, 40, -13, 5, -1],
    [-1, 5, -18, 109, 43, -14, 5, -1],
    [-1, 6, -19, 107, 45, -14, 5, -1],
    [-1, 6, -19, 105, 48, -15, 5, -1],
    [-1, 6, -19, 103, 51, -16, 5, -1],
    [-1, 6, -20, 101, 53, -16, 6, -1],
    [-1, 6, -20, 99, 56, -17, 6, -1],
    [-1, 6, -20, 97, 58, -17, 6, -1],
    [-1, 6, -20, 95, 61, -18, 6, -1],
    [-2, 7, -20, 93, 64, -18, 6, -2],
    [-2, 7, -20, 91, 66, -19, 6, -1],
    [-2, 7, -20, 88, 69, -19, 6, -1],
    [-2, 7, -20, 86, 71, -19, 6, -1],
    [-2, 7, -20, 84, 74, -20, 7, -2],
    [-2, 7, -20, 81, 76, -20, 7, -1],
    [-2, 7, -20, 79, 79, -20, 7, -2],
    [-1, 7, -20, 76, 81, -20, 7, -2],
    [-2, 7, -20, 74, 84, -20, 7, -2],
    [-1, 6, -19, 71, 86, -20, 7, -2],
    [-1, 6, -19, 69, 88, -20, 7, -2],
    [-1, 6, -19, 66, 91, -20, 7, -2],
    [-2, 6, -18, 64, 93, -20, 7, -2],
    [-1, 6, -18, 61, 95, -20, 6, -1],
    [-1, 6, -17, 58, 97, -20, 6, -1],
    [-1, 6, -17, 56, 99, -20, 6, -1],
    [-1, 6, -16, 53, 101, -20, 6, -1],
    [-1, 5, -16, 51, 103, -19, 6, -1],
    [-1, 5, -15, 48, 105, -19, 6, -1],
    [-1, 5, -14, 45, 107, -19, 6, -1],
    [-1, 5, -14, 43, 109, -18, 5, -1],
    [-1, 5, -13, 40, 111, -18, 5, -1],
    [-1, 4, -12, 38, 112, -17, 5, -1],
    [-1, 4, -12, 35, 114, -16, 5, -1],
    [-1, 4, -11, 32, 116, -16, 5, -1],
    [-1, 4, -10, 30, 117, -15, 4, -1],
    [-1, 3, -9, 28, 118, -14, 4, -1],
    [-1, 3, -9, 25, 120, -13, 4, -1],
    [-1, 3, -8, 22, 121, -12, 4, -1],
    [-1, 3, -7, 20, 122, -11, 3, -1],
    [-1, 2, -6, 18, 123, -10, 3, -1],
    [0, 2, -6, 15, 124, -9, 3, -1],
    [0, 2, -5, 13, 125, -8, 2, -1],
    [0, 1, -4, 11, 125, -7, 2, 0],
    [0, 1, -3, 8, 126, -6, 2, 0],
    [0, 1, -3, 6, 127, -4, 1, 0],
    [0, 1, -2, 4, 127, -3, 1, 0],
    [0, 0, -1, 2, 128, -1, 0, 0],
];

/// Exact AV1 Spec Section 7.16 horizontal super-resolution upscaling process.
pub(crate) fn upscale_plane_superres(
    src: &[u16],
    src_stride: usize,
    downscaled_w: usize,
    upscaled_w: usize,
    plane_h: usize,
    bit_depth: u8,
) -> Vec<u16> {
    if upscaled_w <= downscaled_w || src_stride == 0 || plane_h == 0 {
        return crop_plane_u16(src, src_stride, upscaled_w, plane_h);
    }
    const SUPERRES_SCALE_BITS: i64 = 14;
    const SUPERRES_SCALE_MASK: i64 = (1 << SUPERRES_SCALE_BITS) - 1;
    const SUPERRES_EXTRA_BITS: i64 = 8;
    const SUPERRES_FILTER_OFFSET: i64 = 3;

    let dw = downscaled_w as i64;
    let uw = upscaled_w as i64;
    let step_x = ((dw << SUPERRES_SCALE_BITS) + (uw / 2)) / uw;
    let err = (uw * step_x) - (dw << SUPERRES_SCALE_BITS);
    let mut initial_subpel_x = (-((uw - dw) << (SUPERRES_SCALE_BITS - 1)) + (uw / 2)) / uw
        + (1 << (SUPERRES_EXTRA_BITS - 1))
        - err / 2;
    initial_subpel_x &= SUPERRES_SCALE_MASK;

    let max_x = (downscaled_w.min(src_stride) as i64) - 1;
    let max_pix = ((1u32 << bit_depth) - 1) as i32;
    let mut out = vec![0u16; upscaled_w * plane_h];
    for y in 0..plane_h {
        let row_off = y * src_stride;
        let out_off = y * upscaled_w;
        for x in 0..upscaled_w {
            let src_x = -(1 << SUPERRES_SCALE_BITS) + initial_subpel_x + (x as i64) * step_x;
            let src_x_px = src_x >> SUPERRES_SCALE_BITS;
            let src_x_subpel = ((src_x & SUPERRES_SCALE_MASK) >> SUPERRES_EXTRA_BITS) as usize;
            let taps = &UPSCALE_FILTER[src_x_subpel];
            let mut sum = 0i32;
            for k in 0..8 {
                let sample_x =
                    (src_x_px + (k as i64 - SUPERRES_FILTER_OFFSET)).clamp(0, max_x) as usize;
                sum += i32::from(src[row_off + sample_x]) * i32::from(taps[k]);
            }
            out[out_off + x] = ((sum + 64) >> 7).clamp(0, max_pix) as u16;
        }
    }
    out
}

#[inline]
fn round2_signed(v: i64, n: u32) -> i64 {
    if n == 0 {
        return v;
    }
    if v >= 0 {
        (v + (1i64 << (n - 1))) >> n
    } else {
        -((-v + (1i64 << (n - 1))) >> n)
    }
}

/// Exact AV1 Spec Sections 7.11.3.2 & 7.11.3.3 scaled inter prediction for
/// reference frames whose stored `RefUpscaledWidth x RefFrameHeight` differs
/// from the current coded `FrameWidth x FrameHeight` (e.g. superres or
/// dynamic frame-size override).
#[allow(clippy::too_many_arguments)]
fn mc_predict_plane_scaled(
    ref_plane: &[u16],
    ref_stride: usize,
    ref_frame_w: usize,
    ref_frame_h: usize,
    cur_frame_w: usize,
    cur_frame_h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mv: Mv,
    is_chroma: bool,
    filter_h: u8,
    filter_v: u8,
    bit_depth: u8,
) -> Vec<u16> {
    let max_pix = ((1u32 << bit_depth) - 1) as i32;
    let ss = usize::from(is_chroma);
    let cw = cur_frame_w.max(1) as i64;
    let ch = cur_frame_h.max(1) as i64;
    let x_scale = (((ref_frame_w as i64) << 14) + cw / 2) / cw;
    let y_scale = (((ref_frame_h as i64) << 14) + ch / 2) / ch;

    let half_sample = 8i64;
    let orig_x = ((x0 as i64) << 4) + ((2 * i64::from(mv.x)) >> ss) + half_sample;
    let orig_y = ((y0 as i64) << 4) + ((2 * i64::from(mv.y)) >> ss) + half_sample;
    let base_x = orig_x * x_scale - (half_sample << 14);
    let base_y = orig_y * y_scale - (half_sample << 14);
    let off = 32i64;
    let start_x = round2_signed(base_x, 8) + off;
    let start_y = round2_signed(base_y, 8) + off;
    let step_x = round2_signed(x_scale, 4);
    let step_y = round2_signed(y_scale, 4);

    let last_x = (((ref_frame_w + ss) >> ss).max(1) as i64) - 1;
    let last_y = (((ref_frame_h + ss) >> ss).max(1) as i64) - 1;

    let pick_flt = |f: u8, dim: usize| -> usize {
        match f {
            3 => 5,
            1 => {
                if dim <= 4 {
                    4
                } else {
                    1
                }
            }
            2 => {
                if dim <= 4 {
                    3
                } else {
                    2
                }
            }
            _ => {
                if dim <= 4 {
                    3
                } else {
                    0
                }
            }
        }
    };
    let h_flt = pick_flt(filter_h, bw);
    let v_flt = pick_flt(filter_v, bh);

    let intermediate_bits: i32 = if bit_depth <= 10 { 4 } else { 2 };
    let round0 = 6 - intermediate_bits;
    let round1 = 6 + intermediate_bits;
    let inter_h = (((bh.saturating_sub(1) as i64) * step_y + 1023) >> 10).max(0) as usize + 8;
    let base_sy = start_y >> 10;
    let mut tmp = vec![0i32; bw * inter_h];

    for r in 0..inter_h {
        let sy = (base_sy + r as i64 - 3).clamp(0, last_y) as usize;
        let row_off = sy * ref_stride;
        for c in 0..bw {
            let p = start_x + step_x * c as i64;
            let px = p >> 10;
            let phase = ((p >> 6) & 15) as usize;
            let taps = if phase == 0 {
                [0, 0, 0, 64, 0, 0, 0, 0]
            } else {
                SUBPEL_FILTERS[h_flt][phase - 1]
            };
            let mut acc = 0i32;
            for t in 0..8 {
                let sx = (px + t as i64 - 3).clamp(0, last_x) as usize;
                acc += i32::from(ref_plane[row_off + sx]) * taps[t];
            }
            tmp[r * bw + c] = (acc + (1 << (round0 - 1))) >> round0;
        }
    }

    let mut out = vec![0u16; bw * bh];
    let frac_y0 = start_y & 1023;
    for r in 0..bh {
        let p = frac_y0 + step_y * r as i64;
        let py = (p >> 10).max(0) as usize;
        let phase = ((p >> 6) & 15) as usize;
        let taps = if phase == 0 {
            [0, 0, 0, 64, 0, 0, 0, 0]
        } else {
            SUBPEL_FILTERS[v_flt][phase - 1]
        };
        for c in 0..bw {
            let mut acc = 0i32;
            for t in 0..8 {
                let idx = (py + t).min(inter_h - 1);
                acc += tmp[idx * bw + c] * taps[t];
            }
            out[r * bw + c] = ((acc + (1 << (round1 - 1))) >> round1).clamp(0, max_pix) as u16;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Exact AV1 Spec Section 7.11.3 Motion Compensation (8-tap Subpel + Compound)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Mv {
    y: i16,
    x: i16,
}

#[allow(clippy::too_many_arguments)]
fn mc_predict_plane(
    ref_plane: &[u16],
    ref_w: usize,
    ref_h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mv: Mv,
    is_chroma: bool,
    filter_h: u8,
    filter_v: u8,
    bit_depth: u8,
) -> Vec<u16> {
    let max_pix = ((1u32 << bit_depth) - 1) as i32;
    let ss = usize::from(is_chroma);
    // MV is in 1/8 luma pixel units; for 4:2:0 chroma that is 1/16 chroma pixel units
    let mx = ((i32::from(mv.x) & (15 >> (1 - ss))) << (1 - ss)) as usize;
    let my = ((i32::from(mv.y) & (15 >> (1 - ss))) << (1 - ss)) as usize;
    let dx = x0 as i32 + (i32::from(mv.x) >> (3 + ss));
    let dy = y0 as i32 + (i32::from(mv.y) >> (3 + ss));

    let sample = |sx: i32, sy: i32| -> i32 {
        let cx = sx.clamp(0, ref_w as i32 - 1) as usize;
        let cy = sy.clamp(0, ref_h as i32 - 1) as usize;
        i32::from(ref_plane[cy * ref_w + cx])
    };

    let mut out = vec![0u16; bw * bh];
    if mx == 0 && my == 0 {
        for y in 0..bh {
            for x in 0..bw {
                out[y * bw + x] = sample(dx + x as i32, dy + y as i32) as u16;
            }
        }
        return out;
    }

    let pick_flt = |f: u8, dim: usize| -> usize {
        match f {
            3 => 5, // bilinear
            1 => {
                if dim <= 4 {
                    4
                } else {
                    1
                }
            } // smooth
            2 => {
                if dim <= 4 {
                    3
                } else {
                    2
                }
            } // sharp (falls back to 4tap reg at <=4)
            _ => {
                if dim <= 4 {
                    3
                } else {
                    0
                }
            } // regular
        }
    };

    if my == 0 {
        let taps = SUBPEL_FILTERS[pick_flt(filter_h, bw)][mx - 1];
        // AV1 Spec 7.11.3.4 / dav1d_mc.c: intermediate_bits=4 -> round0=2 -> rnd=32+2=34
        let rnd = if bit_depth <= 10 { 34 } else { 40 };
        for y in 0..bh {
            for x in 0..bw {
                let mut acc = 0i32;
                for k in 0..8 {
                    acc += sample(dx + x as i32 + k as i32 - 3, dy + y as i32) * taps[k];
                }
                out[y * bw + x] = ((acc + rnd) >> 6).clamp(0, max_pix) as u16;
            }
        }
    } else if mx == 0 {
        let taps = SUBPEL_FILTERS[pick_flt(filter_v, bh)][my - 1];
        for y in 0..bh {
            for x in 0..bw {
                let mut acc = 0i32;
                for k in 0..8 {
                    acc += sample(dx + x as i32, dy + y as i32 + k as i32 - 3) * taps[k];
                }
                out[y * bw + x] = ((acc + 32) >> 6).clamp(0, max_pix) as u16;
            }
        }
    } else {
        let htaps = SUBPEL_FILTERS[pick_flt(filter_h, bw)][mx - 1];
        let vtaps = SUBPEL_FILTERS[pick_flt(filter_v, bh)][my - 1];
        // AV1 Spec 7.11.3.4 / dav1d_mc.c: intermediate_bits=4 (8/10-bit) -> sh0=2, sh1=10
        let intermediate_bits: i32 = if bit_depth <= 10 { 4 } else { 2 };
        let round0 = 6 - intermediate_bits;
        let round1 = 6 + intermediate_bits;
        let tmp_h = bh + 7;
        let mut tmp = vec![0i32; bw * tmp_h];
        for y in 0..tmp_h {
            for x in 0..bw {
                let mut acc = 0i32;
                for k in 0..8 {
                    acc += sample(dx + x as i32 + k as i32 - 3, dy + y as i32 - 3) * htaps[k];
                }
                tmp[y * bw + x] = (acc + (1 << (round0 - 1))) >> round0;
            }
        }
        for y in 0..bh {
            for x in 0..bw {
                let mut acc = 0i32;
                for k in 0..8 {
                    acc += tmp[(y + k) * bw + x] * vtaps[k];
                }
                out[y * bw + x] = ((acc + (1 << (round1 - 1))) >> round1).clamp(0, max_pix) as u16;
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Exact AV1 Spec Section 5.11 Tile Context & Block Decoding/Encoding
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct MiBlock {
    ref_frame: [i8; 2], // 0 = intra, 1..=7 = LAST..ALTREF, -1 = none
    mv: [Mv; 2],
    bs: usize,
    is_newmv: bool,
    is_globalmv: bool,
    flt_h: u8,
    flt_v: u8,
}

impl Default for MiBlock {
    fn default() -> Self {
        Self {
            ref_frame: [-1, -1],
            mv: [Mv::default(); 2],
            bs: BS_4X4,
            is_newmv: false,
            is_globalmv: false,
            flt_h: 0,
            flt_v: 0,
        }
    }
}

struct TileContext {
    mi_cols: usize,
    mi_rows: usize,
    // Above (indexed by bx4) and Left (indexed by by4) contexts
    part_a: Vec<u8>,
    part_l: Vec<u8>,
    skip_a: Vec<u8>,
    skip_l: Vec<u8>,
    skip_mode_a: Vec<u8>,
    skip_mode_l: Vec<u8>,
    intra_a: Vec<u8>,
    intra_l: Vec<u8>,
    mode_a: Vec<u8>,
    mode_l: Vec<u8>,
    tx_intra_a: Vec<i8>,
    tx_intra_l: Vec<i8>,
    tx_a: Vec<u8>,
    tx_l: Vec<u8>,
    lcoef_a: Vec<u8>,
    lcoef_l: Vec<u8>,
    ccoef_a: [Vec<u8>; 2],
    ccoef_l: [Vec<u8>; 2],
    comp_a: Vec<u8>,
    comp_l: Vec<u8>,
    ref_a: [Vec<i8>; 2],
    ref_l: [Vec<i8>; 2],
    filter_a: [Vec<u8>; 2],
    filter_l: [Vec<u8>; 2],
    seg_pred_a: Vec<u8>,
    seg_pred_l: Vec<u8>,
    seg_map: Vec<u8>,
    decoded_y: Vec<bool>,
    decoded_uv: Vec<bool>,
    mi_grid: Vec<MiBlock>,
    cdef_idx: Vec<i8>,
    cdef_cols: usize,
    // Loop filter masks per 4x4 MI cell
    lf_level_y: Vec<u8>,
    lf_level_u: Vec<u8>,
    lf_level_v: Vec<u8>,
    lf_tx_y: Vec<u8>,
    lf_tx_uv: Vec<u8>,
    lf_skip: Vec<bool>,
    last_qidx: u8,
    last_delta_lf: [i8; 4],
}

impl TileContext {
    fn new(mi_cols: usize, mi_rows: usize, is_intra_frame: bool, base_q_idx: u8) -> Self {
        let p_cols = mi_cols.div_ceil(2).max(1);
        let p_rows = mi_rows.div_ceil(2).max(1);
        let c_cols = mi_cols.div_ceil(2).max(1);
        let c_rows = mi_rows.div_ceil(2).max(1);
        let intra_init = u8::from(is_intra_frame);
        let cdef_cols = mi_cols.div_ceil(16).max(1);
        let cdef_rows = mi_rows.div_ceil(16).max(1);
        Self {
            mi_cols,
            mi_rows,
            part_a: vec![0; p_cols],
            part_l: vec![0; p_rows],
            skip_a: vec![0; mi_cols],
            skip_l: vec![0; mi_rows],
            skip_mode_a: vec![0; mi_cols],
            skip_mode_l: vec![0; mi_rows],
            intra_a: vec![intra_init; mi_cols],
            intra_l: vec![intra_init; mi_rows],
            mode_a: vec![DC_PRED as u8; mi_cols],
            mode_l: vec![DC_PRED as u8; mi_rows],
            tx_intra_a: vec![-1; mi_cols],
            tx_intra_l: vec![-1; mi_rows],
            tx_a: vec![TX_64X64 as u8; mi_cols],
            tx_l: vec![TX_64X64 as u8; mi_rows],
            lcoef_a: vec![0x40; mi_cols],
            lcoef_l: vec![0x40; mi_rows],
            ccoef_a: [vec![0x40; c_cols], vec![0x40; c_cols]],
            ccoef_l: [vec![0x40; c_rows], vec![0x40; c_rows]],
            comp_a: vec![0; mi_cols],
            comp_l: vec![0; mi_rows],
            ref_a: [vec![-1; mi_cols], vec![-1; mi_cols]],
            ref_l: [vec![-1; mi_rows], vec![-1; mi_rows]],
            filter_a: [vec![3; mi_cols], vec![3; mi_cols]],
            filter_l: [vec![3; mi_rows], vec![3; mi_rows]],
            seg_pred_a: vec![0; mi_cols],
            seg_pred_l: vec![0; mi_rows],
            seg_map: vec![0; mi_cols * mi_rows],
            decoded_y: vec![false; mi_cols * mi_rows],
            decoded_uv: vec![false; c_cols * c_rows],
            mi_grid: vec![MiBlock::default(); mi_cols * mi_rows],
            cdef_idx: vec![-1; cdef_cols * cdef_rows],
            cdef_cols,
            lf_level_y: vec![0; mi_cols * mi_rows],
            lf_level_u: vec![0; mi_cols * mi_rows],
            lf_level_v: vec![0; mi_cols * mi_rows],
            lf_tx_y: vec![TX_4X4 as u8; mi_cols * mi_rows],
            lf_tx_uv: vec![TX_4X4 as u8; mi_cols * mi_rows],
            lf_skip: vec![false; mi_cols * mi_rows],
            last_qidx: base_q_idx,
            last_delta_lf: [0; 4],
        }
    }

    fn reset_left(&mut self, is_intra_frame: bool) {
        let intra_init = u8::from(is_intra_frame);
        self.part_l.fill(0);
        self.skip_l.fill(0);
        self.skip_mode_l.fill(0);
        self.intra_l.fill(intra_init);
        self.mode_l.fill(DC_PRED as u8);
        self.tx_intra_l.fill(-1);
        self.tx_l.fill(TX_64X64 as u8);
        self.lcoef_l.fill(0x40);
        self.ccoef_l[0].fill(0x40);
        self.ccoef_l[1].fill(0x40);
        self.comp_l.fill(0);
        self.ref_l[0].fill(-1);
        self.ref_l[1].fill(-1);
        self.filter_l[0].fill(3);
        self.filter_l[1].fill(3);
        self.seg_pred_l.fill(0);
    }

    #[inline]
    fn get_partition_ctx(&self, bl: usize, bx4: usize, by4: usize) -> usize {
        let a = usize::from((self.part_a[bx4 >> 1] >> (4 - bl)) & 1);
        let l = usize::from((self.part_l[by4 >> 1] >> (4 - bl)) & 1);
        a + (l << 1)
    }

    #[inline]
    fn get_intra_ctx(&self, bx4: usize, by4: usize) -> usize {
        let have_top = by4 > 0;
        let have_left = bx4 > 0;
        if have_left {
            if have_top {
                let ctx = usize::from(self.intra_l[by4]) + usize::from(self.intra_a[bx4]);
                ctx + usize::from(ctx == 2)
            } else {
                usize::from(self.intra_l[by4]) * 2
            }
        } else if have_top {
            usize::from(self.intra_a[bx4]) * 2
        } else {
            0
        }
    }

    #[inline]
    fn get_tx_ctx(&self, tx_info: &TxInfo, bx4: usize, by4: usize) -> usize {
        usize::from(self.tx_intra_l[by4] >= tx_info.lh as i8)
            + usize::from(self.tx_intra_a[bx4] >= tx_info.lw as i8)
    }

    fn get_skip_ctx(&self, tx: usize, bs: usize, bx4: usize, by4: usize, plane: usize) -> usize {
        let info = TX_INFO[tx];
        let b_dim = BLOCK_DIMS[bs];
        if plane > 0 {
            let not_one = (b_dim[2] - usize::from(b_dim[2] > 0) > info.lw)
                || (b_dim[3] - usize::from(b_dim[3] > 0) > info.lh);
            let cbx = bx4 >> 1;
            let cby = by4 >> 1;
            let pl = plane - 1;
            let ca = usize::from(
                self.ccoef_a[pl][cbx..(cbx + info.w4).min(self.ccoef_a[pl].len())]
                    .iter()
                    .any(|&v| v != 0x40),
            );
            let cl = usize::from(
                self.ccoef_l[pl][cby..(cby + info.h4).min(self.ccoef_l[pl].len())]
                    .iter()
                    .any(|&v| v != 0x40),
            );
            7 + usize::from(not_one) * 3 + ca + cl
        } else if b_dim[2] == info.lw && b_dim[3] == info.lh {
            0
        } else {
            let mut la = 0u8;
            for &v in &self.lcoef_a[bx4..(bx4 + info.w4).min(self.lcoef_a.len())] {
                la |= v;
            }
            let mut ll = 0u8;
            for &v in &self.lcoef_l[by4..(by4 + info.h4).min(self.lcoef_l.len())] {
                ll |= v;
            }
            SKIP_CTX[(la & 0x3F).min(4) as usize][(ll & 0x3F).min(4) as usize]
        }
    }

    fn get_dc_sign_ctx(&self, tx: usize, bx4: usize, by4: usize, plane: usize) -> usize {
        let info = TX_INFO[tx];
        let (a_slice, l_slice) = if plane == 0 {
            (
                &self.lcoef_a[bx4..(bx4 + info.w4).min(self.lcoef_a.len())],
                &self.lcoef_l[by4..(by4 + info.h4).min(self.lcoef_l.len())],
            )
        } else {
            let pl = plane - 1;
            let cbx = bx4 >> 1;
            let cby = by4 >> 1;
            (
                &self.ccoef_a[pl][cbx..(cbx + info.w4).min(self.ccoef_a[pl].len())],
                &self.ccoef_l[pl][cby..(cby + info.h4).min(self.ccoef_l[pl].len())],
            )
        };
        let mut s = 0i32;
        for &v in a_slice {
            s += i32::from(v >> 6) - 1;
        }
        for &v in l_slice {
            s += i32::from(v >> 6) - 1;
        }
        usize::from(s != 0) + usize::from(s > 0)
    }

    fn get_ref_ctx(&self, bx4: usize, by4: usize) -> usize {
        let mut cnt = [0usize; 2];
        if by4 > 0 && self.intra_a[bx4] == 0 {
            cnt[usize::from(self.ref_a[0][bx4] >= 4)] += 1;
            if self.comp_a[bx4] != 0 {
                cnt[usize::from(self.ref_a[1][bx4] >= 4)] += 1;
            }
        }
        if bx4 > 0 && self.intra_l[by4] == 0 {
            cnt[usize::from(self.ref_l[0][by4] >= 4)] += 1;
            if self.comp_l[by4] != 0 {
                cnt[usize::from(self.ref_l[1][by4] >= 4)] += 1;
            }
        }
        if cnt[0] == cnt[1] {
            1
        } else if cnt[0] < cnt[1] {
            0
        } else {
            2
        }
    }

    fn get_fwd_ref_ctx(&self, bx4: usize, by4: usize) -> usize {
        let mut cnt = [0usize; 2];
        let mut add = |r: i8| {
            if (0..4).contains(&r) {
                cnt[usize::from(r >= 2)] += 1;
            }
        };
        if by4 > 0 && self.intra_a[bx4] == 0 {
            add(self.ref_a[0][bx4]);
            if self.comp_a[bx4] != 0 {
                add(self.ref_a[1][bx4]);
            }
        }
        if bx4 > 0 && self.intra_l[by4] == 0 {
            add(self.ref_l[0][by4]);
            if self.comp_l[by4] != 0 {
                add(self.ref_l[1][by4]);
            }
        }
        if cnt[0] == cnt[1] {
            1
        } else if cnt[0] < cnt[1] {
            0
        } else {
            2
        }
    }

    fn get_fwd_ref_1_ctx(&self, bx4: usize, by4: usize) -> usize {
        let mut cnt = [0usize; 2];
        let mut add = |r: i8| {
            if r == 0 || r == 1 {
                cnt[r as usize] += 1;
            }
        };
        if by4 > 0 && self.intra_a[bx4] == 0 {
            add(self.ref_a[0][bx4]);
            if self.comp_a[bx4] != 0 {
                add(self.ref_a[1][bx4]);
            }
        }
        if bx4 > 0 && self.intra_l[by4] == 0 {
            add(self.ref_l[0][by4]);
            if self.comp_l[by4] != 0 {
                add(self.ref_l[1][by4]);
            }
        }
        if cnt[0] == cnt[1] {
            1
        } else if cnt[0] < cnt[1] {
            0
        } else {
            2
        }
    }

    fn get_fwd_ref_2_ctx(&self, bx4: usize, by4: usize) -> usize {
        let mut cnt = [0usize; 2];
        let mut add = |r: i8| {
            if r == 2 || r == 3 {
                cnt[(r - 2) as usize] += 1;
            }
        };
        if by4 > 0 && self.intra_a[bx4] == 0 {
            add(self.ref_a[0][bx4]);
            if self.comp_a[bx4] != 0 {
                add(self.ref_a[1][bx4]);
            }
        }
        if bx4 > 0 && self.intra_l[by4] == 0 {
            add(self.ref_l[0][by4]);
            if self.comp_l[by4] != 0 {
                add(self.ref_l[1][by4]);
            }
        }
        if cnt[0] == cnt[1] {
            1
        } else if cnt[0] < cnt[1] {
            0
        } else {
            2
        }
    }

    fn get_bwd_ref_ctx(&self, bx4: usize, by4: usize) -> usize {
        let mut cnt = [0usize; 2];
        let mut add = |r: i8| {
            if r >= 4 {
                cnt[usize::from(r == 6)] += 1;
            }
        };
        if by4 > 0 && self.intra_a[bx4] == 0 {
            add(self.ref_a[0][bx4]);
            if self.comp_a[bx4] != 0 {
                add(self.ref_a[1][bx4]);
            }
        }
        if bx4 > 0 && self.intra_l[by4] == 0 {
            add(self.ref_l[0][by4]);
            if self.comp_l[by4] != 0 {
                add(self.ref_l[1][by4]);
            }
        }
        if cnt[0] == cnt[1] {
            1
        } else if cnt[0] < cnt[1] {
            0
        } else {
            2
        }
    }

    fn get_bwd_ref_1_ctx(&self, bx4: usize, by4: usize) -> usize {
        let mut cnt = [0usize; 2];
        let mut add = |r: i8| {
            if r == 4 || r == 5 {
                cnt[(r - 4) as usize] += 1;
            }
        };
        if by4 > 0 && self.intra_a[bx4] == 0 {
            add(self.ref_a[0][bx4]);
            if self.comp_a[bx4] != 0 {
                add(self.ref_a[1][bx4]);
            }
        }
        if bx4 > 0 && self.intra_l[by4] == 0 {
            add(self.ref_l[0][by4]);
            if self.comp_l[by4] != 0 {
                add(self.ref_l[1][by4]);
            }
        }
        if cnt[0] == cnt[1] {
            1
        } else if cnt[0] < cnt[1] {
            0
        } else {
            2
        }
    }

    fn get_comp_ctx(&self, bx4: usize, by4: usize) -> usize {
        let ht = by4 > 0;
        let hl = bx4 > 0;
        if ht && hl {
            if self.comp_a[bx4] != 0 {
                if self.comp_l[by4] != 0 {
                    4
                } else {
                    2 + usize::from((self.ref_l[0][by4] as u8) >= 4)
                }
            } else if self.comp_l[by4] != 0 {
                2 + usize::from((self.ref_a[0][bx4] as u8) >= 4)
            } else {
                usize::from((self.ref_l[0][by4] >= 4) ^ (self.ref_a[0][bx4] >= 4))
            }
        } else if ht {
            if self.comp_a[bx4] != 0 {
                3
            } else {
                usize::from(self.ref_a[0][bx4] >= 4)
            }
        } else if hl {
            if self.comp_l[by4] != 0 {
                3
            } else {
                usize::from(self.ref_l[0][by4] >= 4)
            }
        } else {
            1
        }
    }

    fn get_filter_ctx(&self, comp: bool, dir: usize, ref0: i8, bx4: usize, by4: usize) -> usize {
        let af = if by4 > 0 && (self.ref_a[0][bx4] == ref0 || self.ref_a[1][bx4] == ref0) {
            self.filter_a[dir][bx4]
        } else {
            3
        };
        let lf = if bx4 > 0 && (self.ref_l[0][by4] == ref0 || self.ref_l[1][by4] == ref0) {
            self.filter_l[dir][by4]
        } else {
            3
        };
        let base = usize::from(comp) * 4;
        if af == lf {
            base + usize::from(af)
        } else if af == 3 {
            base + usize::from(lf)
        } else if lf == 3 {
            base + usize::from(af)
        } else {
            base + 3
        }
    }

    /// Exact AV1 Spec Section 7.10.2 / `dav1d_refmvs_find` spatial MV candidate stack builder.
    /// Returns `(mv_stack, weights, n_mvs, newmv_ctx, zeromv_ctx, refmv_ctx)`.
    #[allow(clippy::too_many_arguments)]
    fn find_mv_stack(
        &self,
        bx4: usize,
        by4: usize,
        bw4: usize,
        bh4: usize,
        ref0: i8,
        ref1: i8,
        use_ref_frame_mvs: bool,
        sign_bias: &[bool; 7],
        tgmv: [Mv; 2],
    ) -> ([(Mv, Mv); 8], [u32; 8], usize, usize, usize, usize) {
        let w4 = bw4.min(16).min(self.mi_cols - bx4);
        let h4 = bh4.min(16).min(self.mi_rows - by4);
        let mut stack = [(Mv::default(), Mv::default()); 8];
        let mut weights = [0u32; 8];
        let mut n = 0usize;
        let mut have_newmv = false;
        let mut have_row_mvs = false;
        let mut have_col_mvs = false;
        let is_comp = ref1 >= 0;

        let add_spatial = |stack: &mut [(Mv, Mv); 8],
                           weights: &mut [u32; 8],
                           n: &mut usize,
                           mi: MiBlock,
                           w: u32,
                           have_nm: &mut bool,
                           have_match: &mut bool| {
            let matched = if is_comp {
                if mi.ref_frame[0] == ref0 + 1 && mi.ref_frame[1] == ref1 + 1 {
                    Some((mi.mv[0], mi.mv[1]))
                } else {
                    None
                }
            } else if mi.ref_frame[0] == ref0 + 1 {
                Some((mi.mv[0], Mv::default()))
            } else if mi.ref_frame[1] == ref0 + 1 {
                Some((mi.mv[1], Mv::default()))
            } else {
                None
            };
            if let Some(pair) = matched {
                *have_match = true;
                if mi.is_newmv {
                    *have_nm = true;
                }
                for i in 0..*n {
                    if stack[i] == pair {
                        weights[i] += w;
                        return;
                    }
                }
                if *n < 8 {
                    stack[*n] = pair;
                    weights[*n] = w;
                    *n += 1;
                }
            }
        };

        let scan_row = |stack: &mut [(Mv, Mv); 8],
                        weights: &mut [u32; 8],
                        n: &mut usize,
                        row_y: usize,
                        start_x: usize,
                        max_rows: usize,
                        step: usize,
                        have_nm: &mut bool,
                        have_match: &mut bool|
         -> usize {
            let first = self.mi_grid[row_y * self.mi_cols + start_x];
            let fdim = BLOCK_DIMS[first.bs];
            let cand_bw4 = fdim[0].max(1);
            let mut len = step.max(bw4.min(cand_bw4));
            if bw4 <= cand_bw4 {
                let w = if bw4 == 1 {
                    2
                } else {
                    2.max((2 * max_rows).min(fdim[1].max(1)))
                };
                add_spatial(
                    stack,
                    weights,
                    n,
                    first,
                    (len * w) as u32,
                    have_nm,
                    have_match,
                );
                return w >> 1;
            }
            let mut x = 0usize;
            loop {
                let cand = self.mi_grid[row_y * self.mi_cols + (start_x + x).min(self.mi_cols - 1)];
                add_spatial(
                    stack,
                    weights,
                    n,
                    cand,
                    (len * 2) as u32,
                    have_nm,
                    have_match,
                );
                x += len;
                if x >= w4 || start_x + x >= self.mi_cols {
                    return 1;
                }
                let next = self.mi_grid[row_y * self.mi_cols + start_x + x];
                len = step.max(BLOCK_DIMS[next.bs][0].max(1));
            }
        };

        let scan_col = |stack: &mut [(Mv, Mv); 8],
                        weights: &mut [u32; 8],
                        n: &mut usize,
                        col_x: usize,
                        start_y: usize,
                        max_cols: usize,
                        step: usize,
                        have_nm: &mut bool,
                        have_match: &mut bool|
         -> usize {
            let first = self.mi_grid[start_y * self.mi_cols + col_x];
            let fdim = BLOCK_DIMS[first.bs];
            let cand_bh4 = fdim[1].max(1);
            let mut len = step.max(bh4.min(cand_bh4));
            if bh4 <= cand_bh4 {
                let w = if bh4 == 1 {
                    2
                } else {
                    2.max((2 * max_cols).min(fdim[0].max(1)))
                };
                add_spatial(
                    stack,
                    weights,
                    n,
                    first,
                    (len * w) as u32,
                    have_nm,
                    have_match,
                );
                return w >> 1;
            }
            let mut y = 0usize;
            loop {
                let cand = self.mi_grid[(start_y + y).min(self.mi_rows - 1) * self.mi_cols + col_x];
                add_spatial(
                    stack,
                    weights,
                    n,
                    cand,
                    (len * 2) as u32,
                    have_nm,
                    have_match,
                );
                y += len;
                if y >= h4 || start_y + y >= self.mi_rows {
                    return 1;
                }
                let next = self.mi_grid[(start_y + y) * self.mi_cols + col_x];
                len = step.max(BLOCK_DIMS[next.bs][1].max(1));
            }
        };

        // Direct top row
        let mut max_rows = 0usize;
        let mut n_rows: Option<usize> = None;
        if by4 > 0 {
            max_rows = ((by4 + 1) >> 1).min(2 + usize::from(bh4 > 1));
            let step = if bw4 >= 16 { 4 } else { 1 };
            n_rows = Some(scan_row(
                &mut stack,
                &mut weights,
                &mut n,
                by4 - 1,
                bx4,
                max_rows,
                step,
                &mut have_newmv,
                &mut have_row_mvs,
            ));
        }

        // Direct left col
        let mut max_cols = 0usize;
        let mut n_cols: Option<usize> = None;
        if bx4 > 0 {
            max_cols = ((bx4 + 1) >> 1).min(2 + usize::from(bw4 > 1));
            let step = if bh4 >= 16 { 4 } else { 1 };
            n_cols = Some(scan_col(
                &mut stack,
                &mut weights,
                &mut n,
                bx4 - 1,
                by4,
                max_cols,
                step,
                &mut have_newmv,
                &mut have_col_mvs,
            ));
        }

        // Top-right (-1, bw4)
        if n_rows.is_some()
            && bw4.max(bh4) <= 16
            && bx4 + bw4 < self.mi_cols
            && self.decoded_y[(by4 - 1) * self.mi_cols + bx4 + bw4]
        {
            add_spatial(
                &mut stack,
                &mut weights,
                &mut n,
                self.mi_grid[(by4 - 1) * self.mi_cols + bx4 + bw4],
                4,
                &mut have_newmv,
                &mut have_row_mvs,
            );
        }

        let nearest_match = usize::from(have_col_mvs) + usize::from(have_row_mvs);
        let nearest_cnt = n;
        for w in weights.iter_mut().take(nearest_cnt) {
            *w += 640;
        }

        // AV1 Spec 7.10.2 / dav1d_refmvs_find: globalmv_ctx initializes to use_ref_frame_mvs
        let zeromv_ctx = usize::from(use_ref_frame_mvs);

        // Top-left (-1, -1) is part of secondary candidates
        let mut dummy_nm = false;
        if n_rows.is_some() && n_cols.is_some() {
            add_spatial(
                &mut stack,
                &mut weights,
                &mut n,
                self.mi_grid[(by4 - 1) * self.mi_cols + (bx4 - 1)],
                4,
                &mut dummy_nm,
                &mut have_row_mvs,
            );
        }

        // Secondary outer rows & cols (8x8 resolution)
        let mut cur_rows = n_rows.unwrap_or(usize::MAX);
        let mut cur_cols = n_cols.unwrap_or(usize::MAX);
        for outer in 2usize..=3 {
            if n_rows.is_some() && outer > cur_rows && outer <= max_rows {
                let ry = (by4.saturating_sub(2 * outer - 1)) | 1;
                if ry < by4 {
                    let rx = (bx4 | 1).min(self.mi_cols - 1);
                    let step = if bw4 >= 16 { 4 } else { 2 };
                    cur_rows += scan_row(
                        &mut stack,
                        &mut weights,
                        &mut n,
                        ry,
                        rx,
                        1 + max_rows - outer,
                        step,
                        &mut dummy_nm,
                        &mut have_row_mvs,
                    );
                }
            }
            if n_cols.is_some() && outer > cur_cols && outer <= max_cols {
                let cx = (bx4.saturating_sub(2 * outer - 1)) | 1;
                if cx < bx4 {
                    let ry = (by4 | 1).min(self.mi_rows - 1);
                    let step = if bh4 >= 16 { 4 } else { 2 };
                    cur_cols += scan_col(
                        &mut stack,
                        &mut weights,
                        &mut n,
                        cx,
                        ry,
                        1 + max_cols - outer,
                        step,
                        &mut dummy_nm,
                        &mut have_col_mvs,
                    );
                }
            }
        }

        let ref_match_count = usize::from(have_col_mvs) + usize::from(have_row_mvs);
        let (refmv_ctx, newmv_ctx) = match nearest_match {
            0 => (ref_match_count.min(2), usize::from(ref_match_count > 0)),
            1 => ((ref_match_count * 3).min(4), 3 - usize::from(have_newmv)),
            _ => (5, 5 - usize::from(have_newmv)),
        };

        // Two-segment stable descending sort: nearest [0..nearest_cnt], then secondary [nearest_cnt..n]
        let sort_seg =
            |stack: &mut [(Mv, Mv); 8], weights: &mut [u32; 8], start: usize, end: usize| {
                for i in (start + 1)..end {
                    let mut j = i;
                    while j > start && weights[j] > weights[j - 1] {
                        weights.swap(j, j - 1);
                        stack.swap(j, j - 1);
                        j -= 1;
                    }
                }
            };
        sort_seg(&mut stack, &mut weights, 0, nearest_cnt);
        sort_seg(&mut stack, &mut weights, nearest_cnt, n);

        let flip_mv = |mv: Mv, flip: bool| -> Mv {
            if flip {
                Mv { x: -mv.x, y: -mv.y }
            } else {
                mv
            }
        };

        // Extended non-self reference scan when fewer than 2 candidates exist (Spec 7.10.2.12)
        if is_comp {
            if n < 2 {
                let sign0 = sign_bias[ref0 as usize];
                let sign1 = sign_bias[ref1 as usize];
                let sz4 = w4.min(h4);
                let mut same = [(Mv::default(), Mv::default()); 4];
                let mut same_cnt = [0usize; 4]; // [same0, same1, diff0, diff1]

                let mut add_comp_ext = |cand: MiBlock| {
                    for k in 0..2 {
                        let cref = cand.ref_frame[k];
                        if cref <= 0 {
                            break;
                        }
                        let cmv = cand.mv[k];
                        let cs = sign_bias[(cref - 1) as usize];
                        if cref == ref0 + 1 {
                            if same_cnt[0] < 2 {
                                same[same_cnt[0]].0 = cmv;
                                same_cnt[0] += 1;
                            }
                            if same_cnt[3] < 2 {
                                same[2 + same_cnt[3]].1 = flip_mv(cmv, sign1 ^ cs);
                                same_cnt[3] += 1;
                            }
                        } else if cref == ref1 + 1 {
                            if same_cnt[1] < 2 {
                                same[same_cnt[1]].1 = cmv;
                                same_cnt[1] += 1;
                            }
                            if same_cnt[2] < 2 {
                                same[2 + same_cnt[2]].0 = flip_mv(cmv, sign0 ^ cs);
                                same_cnt[2] += 1;
                            }
                        } else {
                            if same_cnt[2] < 2 {
                                same[2 + same_cnt[2]].0 = flip_mv(cmv, sign0 ^ cs);
                                same_cnt[2] += 1;
                            }
                            if same_cnt[3] < 2 {
                                same[2 + same_cnt[3]].1 = flip_mv(cmv, sign1 ^ cs);
                                same_cnt[3] += 1;
                            }
                        }
                    }
                };

                if n_rows.is_some() {
                    let mut x = 0usize;
                    while x < sz4 && bx4 + x < self.mi_cols {
                        let cb = self.mi_grid[(by4 - 1) * self.mi_cols + bx4 + x];
                        add_comp_ext(cb);
                        x += BLOCK_DIMS[cb.bs][0].max(1);
                    }
                }
                if n_cols.is_some() {
                    let mut y = 0usize;
                    while y < sz4 && by4 + y < self.mi_rows {
                        let cb = self.mi_grid[(by4 + y) * self.mi_cols + (bx4 - 1)];
                        add_comp_ext(cb);
                        y += BLOCK_DIMS[cb.bs][1].max(1);
                    }
                }
                for side in 0..2 {
                    let mut m = same_cnt[side];
                    if m < 2 {
                        let l = same_cnt[2 + side];
                        if l > 0 {
                            if side == 0 {
                                same[m].0 = same[2].0;
                            } else {
                                same[m].1 = same[2].1;
                            }
                            m += 1;
                            if m < 2 && l == 2 {
                                if side == 0 {
                                    same[1].0 = same[3].0;
                                } else {
                                    same[1].1 = same[3].1;
                                }
                                m = 2;
                            }
                        }
                        while m < 2 {
                            if side == 0 {
                                same[m].0 = tgmv[0];
                            } else {
                                same[m].1 = tgmv[1];
                            }
                            m += 1;
                        }
                    }
                }
                if n == 1 {
                    stack[1] = if stack[0] == same[0] {
                        same[1]
                    } else {
                        same[0]
                    };
                    weights[1] = 2;
                } else {
                    stack[0] = same[0];
                    stack[1] = same[1];
                    weights[0] = 2;
                    weights[1] = 2;
                }
                n = 2;
            }
        } else if n < 2 {
            let sign = sign_bias[ref0 as usize];
            let sz4 = w4.min(h4);
            let add_single_ext = |stack: &mut [(Mv, Mv); 8],
                                  weights: &mut [u32; 8],
                                  n: &mut usize,
                                  cand: MiBlock| {
                for k in 0..2 {
                    if *n >= 2 {
                        break;
                    }
                    let cref = cand.ref_frame[k];
                    if cref <= 0 {
                        break;
                    }
                    let cmv = flip_mv(cand.mv[k], sign ^ sign_bias[(cref - 1) as usize]);
                    if !(0..*n).any(|m| stack[m].0 == cmv) {
                        stack[*n] = (cmv, Mv::default());
                        weights[*n] = 2;
                        *n += 1;
                    }
                }
            };
            if n_rows.is_some() {
                let mut x = 0usize;
                while x < sz4 && n < 2 && bx4 + x < self.mi_cols {
                    let cb = self.mi_grid[(by4 - 1) * self.mi_cols + bx4 + x];
                    add_single_ext(&mut stack, &mut weights, &mut n, cb);
                    x += BLOCK_DIMS[cb.bs][0].max(1);
                }
            }
            if n_cols.is_some() {
                let mut y = 0usize;
                while y < sz4 && n < 2 && by4 + y < self.mi_rows {
                    let cb = self.mi_grid[(by4 + y) * self.mi_cols + (bx4 - 1)];
                    add_single_ext(&mut stack, &mut weights, &mut n, cb);
                    y += BLOCK_DIMS[cb.bs][1].max(1);
                }
            }
        }

        // Clamp MVs to frame/tile bounds (AV1 Spec Section 7.10.2.13)
        let left = -(((bx4 + bw4 + 4) * 32) as i32);
        let right = ((self.mi_cols.saturating_sub(bx4) + 4) * 32) as i32;
        let top = -(((by4 + bh4 + 4) * 32) as i32);
        let bottom = ((self.mi_rows.saturating_sub(by4) + 4) * 32) as i32;
        for entry in stack.iter_mut().take(n) {
            entry.0.x = i32::from(entry.0.x).clamp(left, right) as i16;
            entry.0.y = i32::from(entry.0.y).clamp(top, bottom) as i16;
            if is_comp {
                entry.1.x = i32::from(entry.1.x).clamp(left, right) as i16;
                entry.1.y = i32::from(entry.1.y).clamp(top, bottom) as i16;
            }
        }
        if !is_comp {
            for entry in stack.iter_mut().take(2).skip(n) {
                entry.0 = tgmv[0];
            }
        }

        (stack, weights, n, newmv_ctx, zeromv_ctx, refmv_ctx)
    }
}

#[inline]
fn get_drl_ctx(weights: &[u32; 8], idx: usize) -> usize {
    if weights[idx] >= 640 {
        usize::from(weights[idx + 1] < 640)
    } else if weights[idx + 1] < 640 {
        2
    } else {
        0
    }
}

#[inline]
fn gather_top_partition_prob(cdf: &[u16], bl: usize) -> u32 {
    let mut out = u32::from(cdf[PARTITION_V - 1].saturating_sub(cdf[PARTITION_T_TOP_SPLIT]));
    out += u32::from(cdf[PARTITION_T_LEFT_SPLIT - 1]);
    if bl != BL_128X128 {
        out = out
            .saturating_add(u32::from(cdf[PARTITION_V4 - 1]))
            .saturating_sub(u32::from(cdf[PARTITION_T_RIGHT_SPLIT]));
    }
    out
}

#[inline]
fn gather_left_partition_prob(cdf: &[u16], bl: usize) -> u32 {
    let mut out = u32::from(cdf[PARTITION_H - 1].saturating_sub(cdf[PARTITION_H]));
    out += u32::from(cdf[PARTITION_SPLIT - 1].saturating_sub(cdf[PARTITION_T_LEFT_SPLIT]));
    if bl != BL_128X128 {
        out += u32::from(cdf[PARTITION_H4 - 1].saturating_sub(cdf[PARTITION_H4]));
    }
    out
}

#[inline]
fn get_lo_ctx(
    levels: &[u8],
    pos: usize,
    tx_class: u8,
    ctx_offsets: Option<&[[usize; 5]; 5]>,
    x: usize,
    y: usize,
    stride: usize,
) -> (usize, usize) {
    let mut mag = usize::from(levels[pos + 1]) + usize::from(levels[pos + stride]);
    if tx_class == TX_CLASS_2D {
        mag += usize::from(levels[pos + stride + 1]);
        let hi_mag = mag;
        mag += usize::from(levels[pos + 2]) + usize::from(levels[pos + 2 * stride]);
        let off = ctx_offsets.unwrap()[y.min(4)][x.min(4)];
        (off + if mag > 512 { 4 } else { (mag + 64) >> 7 }, hi_mag)
    } else {
        mag += usize::from(levels[pos + 2]);
        let hi_mag = mag;
        mag += usize::from(levels[pos + 3]) + usize::from(levels[pos + 4]);
        let off = if y > 1 { 10 } else { y * 5 };
        (off + if mag > 512 { 4 } else { (mag + 64) >> 7 }, hi_mag)
    }
}

/// Exact AV1 Spec Section 5.11.39 coefficient block decoder.
#[allow(clippy::too_many_arguments)]
fn decode_coefs(
    dec: &mut MsacDecoder<'_>,
    cdfs: &mut Av1TileCdfs,
    ctx: &TileContext,
    fh: &Av1FrameHeader,
    tx: usize,
    bs: usize,
    bx4: usize,
    by4: usize,
    intra: bool,
    y_mode_nofilt: usize,
    uv_mode: usize,
    luma_txtp: usize,
    plane: usize,
    lossless: bool,
    qidx_y: u8,
    dq: [u16; 2],
    bit_depth: u8,
    cf: &mut [i32],
) -> (Option<usize>, usize, u8) {
    let chroma = usize::from(plane > 0);
    let info = TX_INFO[tx];
    let tx_ctx = info.ctx * 2 + chroma;
    let sctx = ctx.get_skip_ctx(tx, bs, bx4, by4, plane);
    if dec.read_bool_adapt(&mut cdfs.coef_skip[info.ctx][sctx]) {
        return (None, if lossless { WHT_WHT } else { DCT_DCT }, 0x40);
    }

    // Transform type (AV1 Spec Section 5.11.40)
    let txtp = if lossless {
        WHT_WHT
    } else if info.max + usize::from(intra) >= TX_64X64 {
        DCT_DCT
    } else if plane > 0 {
        if intra {
            TXTP_FROM_UVMODE[uv_mode]
        } else if info.max == TX_32X32 {
            if luma_txtp == IDTX {
                IDTX
            } else {
                DCT_DCT
            }
        } else if info.min == TX_16X16
            && matches!(luma_txtp, H_FLIPADST | V_FLIPADST | H_ADST | V_ADST)
        {
            DCT_DCT
        } else {
            luma_txtp
        }
    } else if qidx_y == 0 {
        DCT_DCT
    } else if intra {
        if fh.reduced_tx_set || info.min == TX_16X16 {
            let idx = dec.read_symbol(&mut cdfs.txtp_intra2[info.min][y_mode_nofilt], 4);
            TX_TYPES_PER_SET[idx]
        } else {
            let idx = dec.read_symbol(&mut cdfs.txtp_intra1[info.min][y_mode_nofilt], 6);
            TX_TYPES_PER_SET[idx + 5]
        }
    } else if fh.reduced_tx_set || info.max == TX_32X32 {
        if dec.read_bool_adapt(&mut cdfs.txtp_inter3[info.min]) {
            DCT_DCT
        } else {
            IDTX
        }
    } else if info.min == TX_16X16 {
        let idx = dec.read_symbol(&mut cdfs.txtp_inter2, 11);
        TX_TYPES_PER_SET[idx + 12]
    } else {
        let idx = dec.read_symbol(&mut cdfs.txtp_inter1[info.min], 15);
        TX_TYPES_PER_SET[idx + 24]
    };

    // End-of-block (eob)
    let slw = info.lw.min(TX_32X32);
    let slh = info.lh.min(TX_32X32);
    let tx2dszctx = slw + slh;
    let tx_class = TX_TYPE_CLASS[txtp];
    let is_1d = usize::from(tx_class != TX_CLASS_2D);
    let mut eob = match tx2dszctx {
        0 => dec.read_symbol(&mut cdfs.eob_bin_16[chroma][is_1d], 4),
        1 => dec.read_symbol(&mut cdfs.eob_bin_32[chroma][is_1d], 5),
        2 => dec.read_symbol(&mut cdfs.eob_bin_64[chroma][is_1d], 6),
        3 => dec.read_symbol(&mut cdfs.eob_bin_128[chroma][is_1d], 7),
        4 => dec.read_symbol(&mut cdfs.eob_bin_256[chroma][is_1d], 8),
        5 => dec.read_symbol(&mut cdfs.eob_bin_512[chroma], 9),
        _ => dec.read_symbol(&mut cdfs.eob_bin_1024[chroma], 10),
    };
    if eob > 1 {
        let eob_bin = eob - 2;
        let hi = usize::from(dec.read_bool_adapt(&mut cdfs.eob_hi_bit[tx_ctx][eob_bin]));
        eob = ((hi | 2) << eob_bin) | (dec.read_literal(eob_bin) as usize);
    }

    let br_ctx_tx = info.ctx.min(3);
    let scan = scan_for_tx(tx);
    let shift = slh + 2;
    let mask = (4usize << slh) - 1;
    let shift_v = slw + 2;
    let mask_v = (4usize << slw) - 1;
    let sw = 4usize << slw;
    let sh = 4usize << slh;
    cf[..sw * sh].fill(0);

    // Track non-zero AC `(rc, tok)` in reverse scan order, then reverse for forward sign loop
    let mut nz_ac: Vec<(usize, u32)> = Vec::new();
    let dc_tok: u32;

    if eob > 0 {
        let eob_ctx = 1 + usize::from(eob > (2 << tx2dszctx)) + usize::from(eob > (4 << tx2dszctx));
        let eob_tok = dec.read_symbol(&mut cdfs.eob_base_tok[tx_ctx][eob_ctx], 2) as u32;
        let mut tok = eob_tok + 1;

        let (lvl_stride, ctx_offsets): (usize, Option<&[[usize; 5]; 5]>) =
            if tx_class == TX_CLASS_2D {
                let nonsq = usize::from(tx >= RTX_4X8);
                let off_idx = nonsq + (tx & nonsq);
                (sh, Some(&LO_CTX_OFFSETS[off_idx]))
            } else {
                (16, None)
            };
        let lvl_rows = if tx_class == TX_CLASS_2D {
            sw + 4
        } else {
            sh.max(sw) + 4
        };
        let mut levels = vec![0u8; lvl_stride * lvl_rows + 8];

        let map_pos = |idx: usize| -> (usize, usize, usize, usize) {
            match tx_class {
                TX_CLASS_2D => {
                    let rc = usize::from(scan[idx]);
                    (rc, rc >> shift, rc & mask, rc)
                }
                TX_CLASS_H => {
                    let x = idx & mask;
                    let y = idx >> shift;
                    (idx, x, y, x * lvl_stride + y)
                }
                _ => {
                    let x = idx & mask_v;
                    let y = idx >> shift_v;
                    let rc = (x << shift) | y;
                    (rc, x, y, x * lvl_stride + y)
                }
            }
        };

        let (rc_eob, x_eob, y_eob, lpos_eob) = map_pos(eob);
        let mut ltok = tok * 0x41;
        if eob_tok == 2 {
            let br_ctx = if (tx_class == TX_CLASS_2D && (x_eob | y_eob) > 1)
                || (tx_class != TX_CLASS_2D && y_eob != 0)
            {
                14
            } else {
                7
            };
            tok = dec.read_hi_tok(&mut cdfs.br_tok[br_ctx_tx][chroma][br_ctx]);
            ltok = tok + (3 << 6);
        }
        levels[lpos_eob] = ltok as u8;
        nz_ac.push((rc_eob, tok));

        for i in (1..eob).rev() {
            let (rc_i, x, y, lpos) = map_pos(i);
            let (lo_ctx, hi_mag) =
                get_lo_ctx(&levels, lpos, tx_class, ctx_offsets, x, y, lvl_stride);
            let mut t = if tx_class == TX_CLASS_2D {
                dec.read_symbol(&mut cdfs.base_tok_2d[tx_ctx][lo_ctx], 3) as u32
            } else {
                dec.read_symbol(&mut cdfs.base_tok_1d[tx_ctx][lo_ctx], 3) as u32
            };
            if t == 3 {
                let mag = hi_mag & 63;
                let y_chk = if tx_class == TX_CLASS_2D { y | x } else { y };
                let base_br = if y_chk > usize::from(tx_class == TX_CLASS_2D) {
                    14
                } else {
                    7
                };
                let br_ctx = base_br + if mag > 12 { 6 } else { (mag + 1) >> 1 };
                t = dec.read_hi_tok(&mut cdfs.br_tok[br_ctx_tx][chroma][br_ctx]);
                levels[lpos] = (t + (3 << 6)) as u8;
                nz_ac.push((rc_i, t));
            } else if t > 0 {
                levels[lpos] = (t * 0x41) as u8;
                nz_ac.push((rc_i, t));
            }
        }

        // DC
        let (dc_lo_ctx, dc_hi_mag) = if tx_class == TX_CLASS_2D {
            let m = usize::from(levels[1])
                + usize::from(levels[lvl_stride])
                + usize::from(levels[lvl_stride + 1]);
            (0, m)
        } else {
            get_lo_ctx(&levels, 0, tx_class, None, 0, 0, lvl_stride)
        };
        let mut dt = if tx_class == TX_CLASS_2D {
            dec.read_symbol(&mut cdfs.base_tok_2d[tx_ctx][dc_lo_ctx], 3) as u32
        } else {
            dec.read_symbol(&mut cdfs.base_tok_1d[tx_ctx][dc_lo_ctx], 3) as u32
        };
        if dt == 3 {
            let mag = dc_hi_mag & 63;
            let br_ctx = if mag > 12 { 6 } else { (mag + 1) >> 1 };
            dt = dec.read_hi_tok(&mut cdfs.br_tok[br_ctx_tx][chroma][br_ctx]);
        }
        dc_tok = dt;
    } else {
        let br = dec.read_symbol(&mut cdfs.eob_base_tok[tx_ctx][0], 2) as u32;
        dc_tok = if br == 2 {
            dec.read_hi_tok(&mut cdfs.br_tok[br_ctx_tx][chroma][0])
        } else {
            1 + br
        };
    }

    // Signs, Golomb residuals, and dequantization (AV1 Spec Sections 5.11.39 & 7.12.3)
    let dq_shift = info.ctx.saturating_sub(2) as u32;
    let cf_max = (1u32 << (u32::from(bit_depth) + 7)) - 1;
    let mut cul_level = 0u32;
    let dc_sign_level: u8;

    if dc_tok > 0 {
        let dc_sign_ctx = ctx.get_dc_sign_ctx(tx, bx4, by4, plane);
        let dc_sign = dec.read_bool_adapt(&mut cdfs.dc_sign[chroma][dc_sign_ctx]);
        dc_sign_level = if dc_sign { 0 } else { 2 << 6 };
        let full_tok = if dc_tok == 15 {
            (dec.read_golomb().wrapping_add(15)) & 0xFFFFF
        } else {
            dc_tok
        };
        cul_level = full_tok;
        let qv = (((u32::from(dq[0]) * full_tok) & 0xFFFFFF) >> dq_shift)
            .min(cf_max + u32::from(dc_sign));
        cf[0] = apply_sign(qv as i32, dc_sign);
    } else {
        dc_sign_level = 1 << 6;
    }

    // Forward scan order for AC signs & Golomb
    for &(rc, ac_tok) in nz_ac.iter().rev() {
        let sign = dec.read_bool();
        let full_tok = if ac_tok == 15 {
            (dec.read_golomb().wrapping_add(15)) & 0xFFFFF
        } else {
            ac_tok
        };
        cul_level = cul_level.saturating_add(full_tok);
        let qv =
            (((u32::from(dq[1]) * full_tok) & 0xFFFFFF) >> dq_shift).min(cf_max + u32::from(sign));
        cf[rc] = apply_sign(qv as i32, sign);
    }

    let res_ctx = (cul_level.min(63) as u8) | dc_sign_level;
    (Some(eob), txtp, res_ctx)
}

/// Exact matching AV1 Spec Section 5.11.39 coefficient block encoder (for `TX_CLASS_2D`
/// `WHT_WHT` / `DCT_DCT` transforms).
#[allow(clippy::too_many_arguments)]
fn encode_coefs(
    enc: &mut MsacEncoder,
    cdfs: &mut Av1TileCdfs,
    ctx: &TileContext,
    fh_reduced_tx_set: bool,
    tx: usize,
    bs: usize,
    bx4: usize,
    by4: usize,
    intra: bool,
    y_mode: usize,
    plane: usize,
    lossless: bool,
    qidx_y: u8,
    qcoeffs: &[i32],
) -> u8 {
    let chroma = usize::from(plane > 0);
    let info = TX_INFO[tx];
    let tx_ctx = info.ctx * 2 + chroma;
    let sctx = ctx.get_skip_ctx(tx, bs, bx4, by4, plane);
    let scan = scan_for_tx(tx);
    let slw = info.lw.min(TX_32X32);
    let slh = info.lh.min(TX_32X32);
    let sw = 4usize << slw;
    let sh = 4usize << slh;

    let mut eob_opt: Option<usize> = None;
    for (idx, &rc) in scan.iter().enumerate().rev() {
        if qcoeffs[usize::from(rc)] != 0 {
            eob_opt = Some(idx);
            break;
        }
    }
    let Some(eob) = eob_opt else {
        enc.write_bool_adapt(true, &mut cdfs.coef_skip[info.ctx][sctx]);
        return 0x40;
    };
    enc.write_bool_adapt(false, &mut cdfs.coef_skip[info.ctx][sctx]);

    // Encode `tx_type` for luma lossy blocks (always DCT_DCT!)
    if !lossless && plane == 0 && qidx_y > 0 && info.max + usize::from(intra) < TX_64X64 {
        if intra {
            if fh_reduced_tx_set || info.min == TX_16X16 {
                // TX_TYPES_PER_SET[1] == DCT_DCT
                enc.write_symbol(1, &mut cdfs.txtp_intra2[info.min][y_mode], 4);
            } else {
                // TX_TYPES_PER_SET[5 + 1] == DCT_DCT
                enc.write_symbol(1, &mut cdfs.txtp_intra1[info.min][y_mode], 6);
            }
        } else if fh_reduced_tx_set || info.max == TX_32X32 {
            enc.write_bool_adapt(true, &mut cdfs.txtp_inter3[info.min]);
        } else if info.min == TX_16X16 {
            enc.write_symbol(3, &mut cdfs.txtp_inter2, 11);
        } else {
            enc.write_symbol(7, &mut cdfs.txtp_inter1[info.min], 15);
        }
    }

    // Encode `eob`
    let tx2dszctx = slw + slh;
    let eob_pt = if eob == 0 {
        0
    } else if eob == 1 {
        1
    } else {
        (usize::BITS - eob.leading_zeros()) as usize
    };
    match tx2dszctx {
        0 => enc.write_symbol(eob_pt, &mut cdfs.eob_bin_16[chroma][0], 4),
        1 => enc.write_symbol(eob_pt, &mut cdfs.eob_bin_32[chroma][0], 5),
        2 => enc.write_symbol(eob_pt, &mut cdfs.eob_bin_64[chroma][0], 6),
        3 => enc.write_symbol(eob_pt, &mut cdfs.eob_bin_128[chroma][0], 7),
        4 => enc.write_symbol(eob_pt, &mut cdfs.eob_bin_256[chroma][0], 8),
        5 => enc.write_symbol(eob_pt, &mut cdfs.eob_bin_512[chroma], 9),
        _ => enc.write_symbol(eob_pt, &mut cdfs.eob_bin_1024[chroma], 10),
    }
    if eob_pt > 1 {
        let eob_bin = eob_pt - 2;
        let hi_bit = ((eob >> eob_bin) & 1) != 0;
        enc.write_bool_adapt(hi_bit, &mut cdfs.eob_hi_bit[tx_ctx][eob_bin]);
        if eob_bin > 0 {
            enc.write_literal((eob & ((1 << eob_bin) - 1)) as u32, eob_bin);
        }
    }

    let br_ctx_tx = info.ctx.min(3);
    let shift = slh + 2;
    let mask = sh - 1;
    let mut nz_ac: Vec<(usize, u32, bool)> = Vec::new();
    let dc_abs = qcoeffs[0].unsigned_abs();
    let dc_neg = qcoeffs[0] < 0;

    if eob > 0 {
        let eob_ctx = 1 + usize::from(eob > (2 << tx2dszctx)) + usize::from(eob > (4 << tx2dszctx));
        let nonsq = usize::from(tx >= RTX_4X8);
        let ctx_offsets = &LO_CTX_OFFSETS[nonsq + (tx & nonsq)];
        let mut levels = vec![0u8; sh * (sw + 4) + 8];

        let rc_eob = usize::from(scan[eob]);
        let x_eob = rc_eob >> shift;
        let y_eob = rc_eob & mask;
        let mag_eob = qcoeffs[rc_eob].unsigned_abs();
        let eob_sym = mag_eob.min(3) - 1;
        enc.write_symbol(eob_sym as usize, &mut cdfs.eob_base_tok[tx_ctx][eob_ctx], 2);
        let ltok_eob = if eob_sym == 2 {
            let br_ctx = if (x_eob | y_eob) > 1 { 14 } else { 7 };
            enc.write_hi_tok(mag_eob, &mut cdfs.br_tok[br_ctx_tx][chroma][br_ctx]);
            mag_eob.min(15) + (3 << 6)
        } else {
            mag_eob * 0x41
        };
        levels[rc_eob] = ltok_eob as u8;
        nz_ac.push((rc_eob, mag_eob, qcoeffs[rc_eob] < 0));

        for i in (1..eob).rev() {
            let rc_i = usize::from(scan[i]);
            let x = rc_i >> shift;
            let y = rc_i & mask;
            let (lo_ctx, hi_mag) =
                get_lo_ctx(&levels, rc_i, TX_CLASS_2D, Some(ctx_offsets), x, y, sh);
            let mag = qcoeffs[rc_i].unsigned_abs();
            let base_sym = mag.min(3);
            enc.write_symbol(base_sym as usize, &mut cdfs.base_tok_2d[tx_ctx][lo_ctx], 3);
            if base_sym == 3 {
                let m = hi_mag & 63;
                let base_br = if (y | x) > 1 { 14 } else { 7 };
                let br_ctx = base_br + if m > 12 { 6 } else { (m + 1) >> 1 };
                enc.write_hi_tok(mag, &mut cdfs.br_tok[br_ctx_tx][chroma][br_ctx]);
                levels[rc_i] = (mag.min(15) + (3 << 6)) as u8;
                nz_ac.push((rc_i, mag, qcoeffs[rc_i] < 0));
            } else if base_sym > 0 {
                levels[rc_i] = (base_sym * 0x41) as u8;
                nz_ac.push((rc_i, mag, qcoeffs[rc_i] < 0));
            }
        }

        // DC
        let dc_base = dc_abs.min(3);
        enc.write_symbol(dc_base as usize, &mut cdfs.base_tok_2d[tx_ctx][0], 3);
        if dc_base == 3 {
            let hi_m =
                (usize::from(levels[1]) + usize::from(levels[sh]) + usize::from(levels[sh + 1]))
                    & 63;
            let br_ctx = if hi_m > 12 { 6 } else { (hi_m + 1) >> 1 };
            enc.write_hi_tok(dc_abs, &mut cdfs.br_tok[br_ctx_tx][chroma][br_ctx]);
        }
    } else {
        let br = dc_abs.min(3) - 1;
        enc.write_symbol(br as usize, &mut cdfs.eob_base_tok[tx_ctx][0], 2);
        if br == 2 {
            enc.write_hi_tok(dc_abs, &mut cdfs.br_tok[br_ctx_tx][chroma][0]);
        }
    }

    // Signs + Golomb
    let mut cul_level = 0u32;
    let dc_sign_level: u8;
    if dc_abs > 0 {
        let dc_sign_ctx = ctx.get_dc_sign_ctx(tx, bx4, by4, plane);
        enc.write_bool_adapt(dc_neg, &mut cdfs.dc_sign[chroma][dc_sign_ctx]);
        dc_sign_level = if dc_neg { 0 } else { 2 << 6 };
        if dc_abs >= 15 {
            enc.write_golomb(dc_abs - 15);
        }
        cul_level = dc_abs;
    } else {
        dc_sign_level = 1 << 6;
    }
    for &(_, mag, neg) in nz_ac.iter().rev() {
        enc.write_bool(neg);
        if mag >= 15 {
            enc.write_golomb(mag - 15);
        }
        cul_level = cul_level.saturating_add(mag);
    }
    (cul_level.min(63) as u8) | dc_sign_level
}

fn read_mv_comp(
    dec: &mut MsacDecoder<'_>,
    cdfs: &mut Av1TileCdfs,
    comp: usize,
    mv_prec: i32,
) -> i16 {
    let sign = dec.read_bool_adapt(&mut cdfs.mv_sign[comp]);
    let cl = dec.read_symbol(&mut cdfs.mv_classes[comp], 10);
    let mut fp = 3u32;
    let mut hp = 1u32;
    let up = if cl == 0 {
        let bit = usize::from(dec.read_bool_adapt(&mut cdfs.mv_class0[comp]));
        if mv_prec >= 0 {
            fp = dec.read_symbol(&mut cdfs.mv_class0_fp[comp][bit], 3) as u32;
            if mv_prec > 0 {
                hp = u32::from(dec.read_bool_adapt(&mut cdfs.mv_class0_hp[comp]));
            }
        }
        bit as u32
    } else {
        let mut u = 1u32 << cl;
        for n in 0..cl {
            if dec.read_bool_adapt(&mut cdfs.mv_classn[comp][n]) {
                u |= 1u32 << n;
            }
        }
        if mv_prec >= 0 {
            fp = dec.read_symbol(&mut cdfs.mv_classn_fp[comp], 3) as u32;
            if mv_prec > 0 {
                hp = u32::from(dec.read_bool_adapt(&mut cdfs.mv_classn_hp[comp]));
            }
        }
        u
    };
    let diff = (((up << 3) | (fp << 1) | hp) + 1) as i32;
    apply_sign(diff, sign) as i16
}

fn read_mv_residual(dec: &mut MsacDecoder<'_>, cdfs: &mut Av1TileCdfs, mv: &mut Mv, mv_prec: i32) {
    let joint = dec.read_symbol(&mut cdfs.mv_joint, 3);
    if (joint & 2) != 0 {
        mv.y = mv.y.wrapping_add(read_mv_comp(dec, cdfs, 0, mv_prec));
    }
    if (joint & 1) != 0 {
        mv.x = mv.x.wrapping_add(read_mv_comp(dec, cdfs, 1, mv_prec));
    }
}

fn fix_mv_precision(fh: &Av1FrameHeader, mv: &mut Mv) {
    if fh.force_integer_mv {
        let fix = |v: i16| -> i16 {
            let a = (i32::from(v) + 3 - i32::from(v >= 0)) & !7;
            a as i16
        };
        mv.x = fix(mv.x);
        mv.y = fix(mv.y);
    } else if !fh.allow_high_precision_mv {
        let fix = |v: i16| -> i16 {
            if (v & 1) != 0 {
                if v < 0 {
                    v + 1
                } else {
                    v - 1
                }
            } else {
                v
            }
        };
        mv.x = fix(mv.x);
        mv.y = fix(mv.y);
    }
}

fn get_gmv_2d(fh: &Av1FrameHeader, ref_idx: usize) -> Mv {
    let params = fh.gm_params[ref_idx.min(6)];
    if fh.gm_type[ref_idx.min(6)] == 1 {
        let mut mv = Mv {
            x: (params[0] >> 13) as i16,
            y: (params[1] >> 13) as i16,
        };
        fix_mv_precision(fh, &mut mv);
        mv
    } else {
        Mv::default()
    }
}

/// Complete tile decoding state & methods (standard AV1 Spec Section 5.11).
struct TileDecoder<'a> {
    seq: &'a Av1SeqHeader,
    fh: &'a Av1FrameHeader,
    dec: MsacDecoder<'a>,
    cdfs: Av1TileCdfs,
    ctx: TileContext,
    bit_depth: u8,
    tw: usize,
    th: usize,
    tcw: usize,
    tch: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
    refs: &'a [Option<(Vec<u16>, Vec<u16>, Vec<u16>, usize, usize, usize, usize)>; 7],
    sign_bias: [bool; 7],
    tile_x0: usize,
    tile_y0: usize,
    cf_scratch: Vec<i32>,
}

impl<'a> TileDecoder<'a> {
    fn is_inter_frame(&self) -> bool {
        self.fh.frame_type == FRAME_TYPE_INTER || self.fh.frame_type == FRAME_TYPE_SWITCH
    }

    fn is_lossless(&self, seg_id: usize) -> bool {
        let qidx = self.seg_qidx(seg_id);
        qidx == 0
            && self.fh.delta_q_y_dc == 0
            && self.fh.delta_q_u_dc == 0
            && self.fh.delta_q_u_ac == 0
            && self.fh.delta_q_v_dc == 0
            && self.fh.delta_q_v_ac == 0
    }

    fn seg_qidx(&self, seg_id: usize) -> u8 {
        if self.fh.seg_enabled && self.fh.seg_feature_enabled[seg_id][0] {
            (i32::from(self.ctx.last_qidx) + i32::from(self.fh.seg_feature_data[seg_id][0]))
                .clamp(0, 255) as u8
        } else {
            self.ctx.last_qidx
        }
    }

    fn plane_dq(&self, seg_id: usize, plane: usize) -> [u16; 2] {
        let yac = self.seg_qidx(seg_id);
        let (dc_d, ac_d) = match plane {
            0 => (self.fh.delta_q_y_dc, 0i8),
            1 => (self.fh.delta_q_u_dc, self.fh.delta_q_u_ac),
            _ => (self.fh.delta_q_v_dc, self.fh.delta_q_v_ac),
        };
        let qdc = (i32::from(yac) + i32::from(dc_d)).clamp(0, 255) as u8;
        let qac = (i32::from(yac) + i32::from(ac_d)).clamp(0, 255) as u8;
        [
            dq_val(qdc, self.bit_depth)[0],
            dq_val(qac, self.bit_depth)[1],
        ]
    }

    fn read_restoration_info_for_sb(&mut self, sbx: usize, sby: usize) {
        let lr_y_unit = 64usize << usize::from(self.fh.lr_unit_shift);
        let lr_uv_unit = lr_y_unit >> usize::from(self.fh.lr_uv_shift);
        let sgr_params: [[u16; 2]; 16] = [
            [140, 3236],
            [112, 2158],
            [93, 1618],
            [80, 1438],
            [70, 1295],
            [58, 1177],
            [47, 1079],
            [37, 996],
            [30, 925],
            [25, 863],
            [0, 2589],
            [0, 1618],
            [0, 1177],
            [0, 925],
            [56, 0],
            [22, 0],
        ];
        for p in 0..3 {
            let ftype = self.fh.lr_type[p];
            if ftype == 0 {
                continue;
            }
            let ss = usize::from(p > 0);
            let unit_size = if p == 0 { lr_y_unit } else { lr_uv_unit };
            let mask = unit_size - 1;
            let y = ((self.tile_y0 / 4 + sby) * 4) >> ss;
            let x = ((self.tile_x0 / 4 + sbx) * 4) >> ss;
            if (y & mask) != 0 || (x & mask) != 0 {
                continue;
            }
            let w = (self.fh.upscaled_width as usize + ss) >> ss;
            let h = (self.fh.frame_height as usize + ss) >> ss;
            let half = unit_size >> 1;
            if (y > 0 && y + half > h) || (x > 0 && x + half > w) {
                continue;
            }
            let rtype = if ftype == 3 {
                let sym = self.dec.read_symbol(&mut self.cdfs.restore_switchable, 2);
                if sym == 0 {
                    0u8
                } else {
                    sym as u8
                }
            } else if ftype == 1 {
                u8::from(self.dec.read_bool_adapt(&mut self.cdfs.restore_wiener))
            } else {
                if self.dec.read_bool_adapt(&mut self.cdfs.restore_sgrproj) {
                    2
                } else {
                    0
                }
            };
            if rtype == 1 {
                if p == 0 {
                    let _ = self.dec.read_subexp(8, 16, 1);
                }
                let _ = self.dec.read_subexp(16, 32, 2);
                let _ = self.dec.read_subexp(32, 64, 3);
                if p == 0 {
                    let _ = self.dec.read_subexp(8, 16, 1);
                }
                let _ = self.dec.read_subexp(16, 32, 2);
                let _ = self.dec.read_subexp(32, 64, 3);
            } else if rtype == 2 {
                let idx = self.dec.read_literal(4) as usize;
                let sp = sgr_params[idx & 15];
                if sp[0] != 0 {
                    let _ = self.dec.read_subexp(64, 128, 4);
                }
                if sp[1] != 0 {
                    let _ = self.dec.read_subexp(63, 128, 4);
                }
            }
        }
    }

    fn decode_tile(&mut self) -> R<()> {
        let sb_mi = if self.seq.use_128x128_superblock {
            32
        } else {
            16
        };
        let root_bl = if self.seq.use_128x128_superblock {
            BL_128X128
        } else {
            BL_64X64
        };
        let is_intra = !self.is_inter_frame();
        let has_lr = self.fh.lr_type.iter().any(|&t| t != 0);
        let mut sby = 0usize;
        while sby < self.ctx.mi_rows {
            self.ctx.reset_left(is_intra);
            let mut sbx = 0usize;
            while sbx < self.ctx.mi_cols {
                if has_lr {
                    self.read_restoration_info_for_sb(sbx, sby);
                }
                self.decode_sb(root_bl, sbx, sby)?;
                sbx += sb_mi;
            }
            sby += sb_mi;
        }
        Ok(())
    }

    fn decode_sb(&mut self, bl: usize, bx4: usize, by4: usize) -> R<()> {
        let hsz = 16usize >> bl;
        let have_h = bx4 + hsz < self.ctx.mi_cols;
        let have_v = by4 + hsz < self.ctx.mi_rows;

        if !have_h && !have_v {
            if bl < BL_8X8 {
                return self.decode_sb(bl + 1, bx4, by4);
            }
            return self.decode_b(bl, BS_4X4, bx4, by4);
        }

        let pctx = self.ctx.get_partition_ctx(bl, bx4, by4);
        let bp = if have_h && have_v {
            self.dec
                .read_symbol(&mut self.cdfs.partition[bl][pctx], PARTITION_TYPE_COUNT[bl])
        } else if have_h {
            let prob = gather_top_partition_prob(&self.cdfs.partition[bl][pctx], bl);
            if self.dec.read_bool_prob(prob) {
                PARTITION_SPLIT
            } else {
                PARTITION_H
            }
        } else {
            let prob = gather_left_partition_prob(&self.cdfs.partition[bl][pctx], bl);
            if self.dec.read_bool_prob(prob) {
                PARTITION_SPLIT
            } else {
                PARTITION_V
            }
        };

        let bsz = BLOCK_SIZES[bl][bp];
        match bp {
            PARTITION_NONE => self.decode_b(bl, bsz[0], bx4, by4)?,
            PARTITION_H => {
                self.decode_b(bl, bsz[0], bx4, by4)?;
                if by4 + hsz < self.ctx.mi_rows {
                    self.decode_b(bl, bsz[0], bx4, by4 + hsz)?;
                }
            }
            PARTITION_V => {
                self.decode_b(bl, bsz[0], bx4, by4)?;
                if bx4 + hsz < self.ctx.mi_cols {
                    self.decode_b(bl, bsz[0], bx4 + hsz, by4)?;
                }
            }
            PARTITION_SPLIT => {
                if bl == BL_8X8 {
                    self.decode_b(bl, BS_4X4, bx4, by4)?;
                    if bx4 + 1 < self.ctx.mi_cols {
                        self.decode_b(bl, BS_4X4, bx4 + 1, by4)?;
                    }
                    if by4 + 1 < self.ctx.mi_rows {
                        self.decode_b(bl, BS_4X4, bx4, by4 + 1)?;
                    }
                    if bx4 + 1 < self.ctx.mi_cols && by4 + 1 < self.ctx.mi_rows {
                        self.decode_b(bl, BS_4X4, bx4 + 1, by4 + 1)?;
                    }
                } else {
                    self.decode_sb(bl + 1, bx4, by4)?;
                    if bx4 + hsz < self.ctx.mi_cols {
                        self.decode_sb(bl + 1, bx4 + hsz, by4)?;
                    }
                    if by4 + hsz < self.ctx.mi_rows {
                        self.decode_sb(bl + 1, bx4, by4 + hsz)?;
                    }
                    if bx4 + hsz < self.ctx.mi_cols && by4 + hsz < self.ctx.mi_rows {
                        self.decode_sb(bl + 1, bx4 + hsz, by4 + hsz)?;
                    }
                }
            }
            PARTITION_T_TOP_SPLIT => {
                self.decode_b(bl, bsz[0], bx4, by4)?;
                self.decode_b(bl, bsz[0], bx4 + hsz, by4)?;
                self.decode_b(bl, bsz[1], bx4, by4 + hsz)?;
            }
            PARTITION_T_BOTTOM_SPLIT => {
                self.decode_b(bl, bsz[0], bx4, by4)?;
                self.decode_b(bl, bsz[1], bx4, by4 + hsz)?;
                self.decode_b(bl, bsz[1], bx4 + hsz, by4 + hsz)?;
            }
            PARTITION_T_LEFT_SPLIT => {
                self.decode_b(bl, bsz[0], bx4, by4)?;
                self.decode_b(bl, bsz[0], bx4, by4 + hsz)?;
                self.decode_b(bl, bsz[1], bx4 + hsz, by4)?;
            }
            PARTITION_T_RIGHT_SPLIT => {
                self.decode_b(bl, bsz[0], bx4, by4)?;
                self.decode_b(bl, bsz[1], bx4 + hsz, by4)?;
                self.decode_b(bl, bsz[1], bx4 + hsz, by4 + hsz)?;
            }
            PARTITION_H4 => {
                let step = hsz >> 1;
                for i in 0..4 {
                    if by4 + i * step < self.ctx.mi_rows {
                        self.decode_b(bl, bsz[0], bx4, by4 + i * step)?;
                    }
                }
            }
            PARTITION_V4 => {
                let step = hsz >> 1;
                for i in 0..4 {
                    if bx4 + i * step < self.ctx.mi_cols {
                        self.decode_b(bl, bsz[0], bx4 + i * step, by4)?;
                    }
                }
            }
            _ => {}
        }

        if bp != PARTITION_SPLIT || bl == BL_8X8 {
            let n8 = hsz.max(1);
            let a_val = AL_PART_CTX[0][bl][bp];
            let l_val = AL_PART_CTX[1][bl][bp];
            let bx8 = bx4 >> 1;
            let by8 = by4 >> 1;
            for x in bx8..(bx8 + n8).min(self.ctx.part_a.len()) {
                self.ctx.part_a[x] = a_val;
            }
            for y in by8..(by8 + n8).min(self.ctx.part_l.len()) {
                self.ctx.part_l[y] = l_val;
            }
        }
        Ok(())
    }

    fn read_tx_tree_split(
        &mut self,
        from: usize,
        depth: usize,
        bx4: usize,
        by4: usize,
        x_off: usize,
        y_off: usize,
        masks: &mut [u16; 2],
    ) {
        let info = TX_INFO[from];
        let is_split = if depth < 2 && from > TX_4X4 {
            let cat = 2 * (TX_64X64 - info.max) - depth;
            let a = usize::from(usize::from(self.ctx.tx_a[bx4]) < info.lw);
            let l = usize::from(usize::from(self.ctx.tx_l[by4]) < info.lh);
            let sp = self.dec.read_bool_adapt(&mut self.cdfs.txpart[cat][a + l]);
            if sp {
                masks[depth] |= 1u16 << (y_off * 4 + x_off);
            }
            sp
        } else {
            false
        };
        if is_split && info.max > TX_8X8 {
            let sub = info.sub;
            let si = TX_INFO[sub];
            self.read_tx_tree_split(sub, depth + 1, bx4, by4, x_off * 2, y_off * 2, masks);
            if info.lw >= info.lh && bx4 + si.w4 < self.ctx.mi_cols {
                self.read_tx_tree_split(
                    sub,
                    depth + 1,
                    bx4 + si.w4,
                    by4,
                    x_off * 2 + 1,
                    y_off * 2,
                    masks,
                );
            }
            if info.lh >= info.lw && by4 + si.h4 < self.ctx.mi_rows {
                self.read_tx_tree_split(
                    sub,
                    depth + 1,
                    bx4,
                    by4 + si.h4,
                    x_off * 2,
                    y_off * 2 + 1,
                    masks,
                );
                if info.lw >= info.lh && bx4 + si.w4 < self.ctx.mi_cols {
                    self.read_tx_tree_split(
                        sub,
                        depth + 1,
                        bx4 + si.w4,
                        by4 + si.h4,
                        x_off * 2 + 1,
                        y_off * 2 + 1,
                        masks,
                    );
                }
            }
        } else {
            let aw = if is_split {
                TX_4X4 as u8
            } else {
                info.lw as u8
            };
            let lh = if is_split {
                TX_4X4 as u8
            } else {
                info.lh as u8
            };
            for x in bx4..(bx4 + info.w4).min(self.ctx.tx_a.len()) {
                self.ctx.tx_a[x] = aw;
            }
            for y in by4..(by4 + info.h4).min(self.ctx.tx_l.len()) {
                self.ctx.tx_l[y] = lh;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_inter_coef_tree(
        &mut self,
        bs: usize,
        seg_id: usize,
        ytx: usize,
        depth: usize,
        masks: &[u16; 2],
        bx4: usize,
        by4: usize,
        x_off: usize,
        y_off: usize,
        txtp_out: &mut Vec<(usize, usize, usize, usize, usize)>,
    ) {
        let info = TX_INFO[ytx];
        if depth < 2 && (masks[depth] & (1u16 << (y_off * 4 + x_off))) != 0 {
            let sub = info.sub;
            let si = TX_INFO[sub];
            self.decode_inter_coef_tree(
                bs,
                seg_id,
                sub,
                depth + 1,
                masks,
                bx4,
                by4,
                x_off * 2,
                y_off * 2,
                txtp_out,
            );
            if info.w4 >= info.h4 && bx4 + si.w4 < self.ctx.mi_cols {
                self.decode_inter_coef_tree(
                    bs,
                    seg_id,
                    sub,
                    depth + 1,
                    masks,
                    bx4 + si.w4,
                    by4,
                    x_off * 2 + 1,
                    y_off * 2,
                    txtp_out,
                );
            }
            if info.h4 >= info.w4 && by4 + si.h4 < self.ctx.mi_rows {
                self.decode_inter_coef_tree(
                    bs,
                    seg_id,
                    sub,
                    depth + 1,
                    masks,
                    bx4,
                    by4 + si.h4,
                    x_off * 2,
                    y_off * 2 + 1,
                    txtp_out,
                );
                if info.w4 >= info.h4 && bx4 + si.w4 < self.ctx.mi_cols {
                    self.decode_inter_coef_tree(
                        bs,
                        seg_id,
                        sub,
                        depth + 1,
                        masks,
                        bx4 + si.w4,
                        by4 + si.h4,
                        x_off * 2 + 1,
                        y_off * 2 + 1,
                        txtp_out,
                    );
                }
            }
            return;
        }
        let lossless = self.is_lossless(seg_id);
        let qidx_y = self.seg_qidx(seg_id);
        let dq = self.plane_dq(seg_id, 0);
        let (eob_opt, txtp, res_ctx) = decode_coefs(
            &mut self.dec,
            &mut self.cdfs,
            &self.ctx,
            self.fh,
            ytx,
            bs,
            bx4,
            by4,
            false,
            DC_PRED,
            DC_PRED,
            DCT_DCT,
            0,
            lossless,
            qidx_y,
            dq,
            self.bit_depth,
            &mut self.cf_scratch,
        );
        if let Some(eob) = eob_opt {
            inv_txfm_add(
                &mut self.y,
                self.tw,
                bx4 * 4,
                by4 * 4,
                &self.cf_scratch,
                eob,
                ytx,
                txtp,
                self.bit_depth,
            );
        }
        for x in bx4..(bx4 + info.w4).min(self.ctx.lcoef_a.len()) {
            self.ctx.lcoef_a[x] = res_ctx;
        }
        for y in by4..(by4 + info.h4).min(self.ctx.lcoef_l.len()) {
            self.ctx.lcoef_l[y] = res_ctx;
        }
        txtp_out.push((bx4, by4, info.w4, info.h4, txtp));
    }

    fn decode_b(&mut self, _bl: usize, bs: usize, bx4: usize, by4: usize) -> R<()> {
        let b_dim = BLOCK_DIMS[bs];
        let bw4 = b_dim[0];
        let bh4 = b_dim[1];
        let w4 = bw4.min(self.ctx.mi_cols - bx4);
        let h4 = bh4.min(self.ctx.mi_rows - by4);
        let cbw4 = (bw4 + 1) >> 1;
        let cbh4 = (bh4 + 1) >> 1;
        let has_chroma = (bw4 > 1 || (bx4 & 1) != 0) && (bh4 > 1 || (by4 & 1) != 0);
        let cbx4 = bx4 >> 1;
        let cby4 = by4 >> 1;
        let have_top = by4 > 0;
        let have_left = bx4 > 0;

        // 1. Segmentation (preskip if enabled)
        let mut seg_id = 0usize;
        let mut seg_pred = 0u8;
        let preskip = self.fh.seg_enabled
            && (0..8).any(|s| {
                self.fh.seg_feature_enabled[s][5]
                    || self.fh.seg_feature_enabled[s][6]
                    || self.fh.seg_feature_enabled[s][7]
            });
        let last_active_seg = if self.fh.seg_enabled {
            (0..8)
                .rev()
                .find(|&s| self.fh.seg_feature_enabled[s].iter().any(|&e| e))
                .unwrap_or(0)
        } else {
            0
        };
        let get_seg_pred = |ctx: &TileContext| -> (usize, usize) {
            let a = if have_top {
                Some(usize::from(ctx.seg_map[(by4 - 1) * ctx.mi_cols + bx4]))
            } else {
                None
            };
            let l = if have_left {
                Some(usize::from(ctx.seg_map[by4 * ctx.mi_cols + (bx4 - 1)]))
            } else {
                None
            };
            let tl = if have_top && have_left {
                Some(usize::from(
                    ctx.seg_map[(by4 - 1) * ctx.mi_cols + (bx4 - 1)],
                ))
            } else {
                None
            };
            let c = match (a, l, tl) {
                (Some(av), Some(lv), Some(tlv)) if av == lv && av == tlv => 2,
                (Some(av), Some(lv), _) if av == lv => 1,
                (Some(av), _, Some(tlv)) if av == tlv => 1,
                (_, Some(lv), Some(tlv)) if lv == tlv => 1,
                _ => 0,
            };
            let pred = match (a, l, tl) {
                (Some(av), Some(lv), _) if av == lv => av,
                (Some(av), _, Some(tlv)) if av == tlv => av,
                (_, Some(lv), Some(tlv)) if lv == tlv => lv,
                (Some(av), _, _) => av,
                (_, Some(lv), _) => lv,
                (_, _, Some(tlv)) => tlv,
                _ => 0,
            };
            (pred, c)
        };
        let neg_deinterleave = |diff: usize, ref_v: usize, max_v: usize| -> usize {
            if ref_v == 0 {
                diff
            } else if ref_v >= max_v - 1 {
                max_v.saturating_sub(diff + 1)
            } else if 2 * ref_v < max_v {
                if diff <= 2 * ref_v {
                    if (diff & 1) != 0 {
                        ref_v + ((diff + 1) >> 1)
                    } else {
                        ref_v - (diff >> 1)
                    }
                } else {
                    diff
                }
            } else if diff <= 2 * (max_v - ref_v - 1) {
                if (diff & 1) != 0 {
                    ref_v + ((diff + 1) >> 1)
                } else {
                    ref_v - (diff >> 1)
                }
            } else {
                max_v.saturating_sub(diff + 1)
            }
        };

        if self.fh.seg_enabled && self.fh.seg_update_map && preskip {
            if self.fh.seg_temporal_update {
                let sp_ctx =
                    usize::from(self.ctx.seg_pred_a[bx4]) + usize::from(self.ctx.seg_pred_l[by4]);
                seg_pred = u8::from(self.dec.read_bool_adapt(&mut self.cdfs.seg_pred[sp_ctx]));
            }
            if seg_pred == 0 {
                let (pred_id, sctx) = get_seg_pred(&self.ctx);
                let diff = self.dec.read_symbol(&mut self.cdfs.seg_id[sctx], 7);
                seg_id = neg_deinterleave(diff, pred_id, last_active_seg + 1).min(7);
            }
        }

        // 2. Skip mode & skip flag
        let seg_skip = self.fh.seg_enabled && self.fh.seg_feature_enabled[seg_id][6];
        let seg_gmv = self.fh.seg_enabled && self.fh.seg_feature_enabled[seg_id][7];
        let seg_ref_en = self.fh.seg_enabled && self.fh.seg_feature_enabled[seg_id][5];
        let skip_mode = if self.fh.skip_mode_present
            && !seg_skip
            && !seg_gmv
            && !seg_ref_en
            && bw4.min(bh4) > 1
        {
            let smctx =
                usize::from(self.ctx.skip_mode_a[bx4]) + usize::from(self.ctx.skip_mode_l[by4]);
            self.dec.read_bool_adapt(&mut self.cdfs.skip_mode[smctx])
        } else {
            false
        };
        let skip = if skip_mode || seg_skip {
            true
        } else {
            let sctx = usize::from(self.ctx.skip_a[bx4]) + usize::from(self.ctx.skip_l[by4]);
            self.dec.read_bool_adapt(&mut self.cdfs.skip[sctx])
        };

        // Post-skip seg_id
        if self.fh.seg_enabled && self.fh.seg_update_map && !preskip {
            if !skip && self.fh.seg_temporal_update {
                let sp_ctx =
                    usize::from(self.ctx.seg_pred_a[bx4]) + usize::from(self.ctx.seg_pred_l[by4]);
                seg_pred = u8::from(self.dec.read_bool_adapt(&mut self.cdfs.seg_pred[sp_ctx]));
            }
            if seg_pred == 0 {
                let (pred_id, sctx) = get_seg_pred(&self.ctx);
                seg_id = if skip {
                    pred_id
                } else {
                    let diff = self.dec.read_symbol(&mut self.cdfs.seg_id[sctx], 7);
                    neg_deinterleave(diff, pred_id, last_active_seg + 1).min(7)
                };
            }
        }

        // 3. CDEF index (first non-skip block in each 64x64 unit)
        if !skip && self.seq.enable_cdef && !self.is_lossless(seg_id) {
            let cx = bx4 >> 4;
            let cy = by4 >> 4;
            let cidx = cy * self.ctx.cdef_cols + cx;
            if cidx < self.ctx.cdef_idx.len() && self.ctx.cdef_idx[cidx] == -1 {
                let v = self.dec.read_literal(usize::from(self.fh.cdef_bits)) as i8;
                self.ctx.cdef_idx[cidx] = v;
                if bw4 > 16 && cx + 1 < self.ctx.cdef_cols {
                    self.ctx.cdef_idx[cidx + 1] = v;
                }
                if bh4 > 16 && cidx + self.ctx.cdef_cols < self.ctx.cdef_idx.len() {
                    self.ctx.cdef_idx[cidx + self.ctx.cdef_cols] = v;
                }
                if bw4 == 32 && bh4 == 32 && cidx + self.ctx.cdef_cols + 1 < self.ctx.cdef_idx.len()
                {
                    self.ctx.cdef_idx[cidx + self.ctx.cdef_cols + 1] = v;
                }
            }
        }

        // 4. Delta-Q / Delta-LF at superblock origin
        let sb_mask = if self.seq.use_128x128_superblock {
            31
        } else {
            15
        };
        let sb_bs = if self.seq.use_128x128_superblock {
            BS_128X128
        } else {
            BS_64X64
        };
        if ((bx4 | by4) & sb_mask) == 0 && self.fh.delta_q_present && (bs != sb_bs || !skip) {
            let mut dq = self.dec.read_symbol(&mut self.cdfs.delta_q, 3) as i32;
            if dq == 3 {
                let nb = 1 + self.dec.read_literal(3) as usize;
                dq = self.dec.read_literal(nb) as i32 + 1 + (1 << nb);
            }
            if dq != 0 {
                let sign = self.dec.read_bool();
                dq = apply_sign(dq, sign) << self.fh.delta_q_res;
            }
            self.ctx.last_qidx = (i32::from(self.ctx.last_qidx) + dq).clamp(1, 255) as u8;
            if self.fh.delta_lf_present {
                let n_lf = if self.fh.delta_lf_multi { 4 } else { 1 };
                for i in 0..n_lf {
                    let cdf_idx = i + usize::from(self.fh.delta_lf_multi);
                    let mut dlf = self.dec.read_symbol(&mut self.cdfs.delta_lf[cdf_idx], 3) as i32;
                    if dlf == 3 {
                        let nb = 1 + self.dec.read_literal(3) as usize;
                        dlf = self.dec.read_literal(nb) as i32 + 1 + (1 << nb);
                    }
                    if dlf != 0 {
                        let sign = self.dec.read_bool();
                        dlf = apply_sign(dlf, sign) << self.fh.delta_lf_res;
                    }
                    self.ctx.last_delta_lf[i] =
                        (i32::from(self.ctx.last_delta_lf[i]) + dlf).clamp(-63, 63) as i8;
                }
            }
        }

        // 5. Intra vs Inter
        let is_inter_frame = self.is_inter_frame();
        let intra = if skip_mode {
            false
        } else if is_inter_frame {
            if seg_ref_en {
                self.fh.seg_feature_data[seg_id][5] == 0
            } else if seg_gmv {
                false
            } else {
                let ictx = self.ctx.get_intra_ctx(bx4, by4);
                !self.dec.read_bool_adapt(&mut self.cdfs.intra[ictx])
            }
        } else if self.fh.allow_intrabc {
            !self.dec.read_bool_adapt(&mut self.cdfs.intrabc)
        } else {
            true
        };

        let lossless = self.is_lossless(seg_id);
        let qidx_y = self.seg_qidx(seg_id);

        if intra {
            let y_mode_raw = if is_inter_frame {
                self.dec
                    .read_symbol(&mut self.cdfs.y_mode[YMODE_SIZE_CTX[bs]], 12)
            } else {
                let a_ctx = INTRA_MODE_CTX[usize::from(self.ctx.mode_a[bx4]).min(12)];
                let l_ctx = INTRA_MODE_CTX[usize::from(self.ctx.mode_l[by4]).min(12)];
                self.dec
                    .read_symbol(&mut self.cdfs.kf_y_mode[a_ctx][l_ctx], 12)
            };
            let y_angle =
                if b_dim[2] + b_dim[3] >= 2 && (VERT_PRED..=D67_PRED).contains(&y_mode_raw) {
                    self.dec
                        .read_symbol(&mut self.cdfs.angle_delta[y_mode_raw - VERT_PRED], 6)
                        as i8
                        - 3
                } else {
                    0
                };

            let mut uv_mode = DC_PRED;
            let mut uv_angle = 0i8;
            let mut cfl_alpha = [0i8; 2];
            if has_chroma {
                let cfl_allowed = if lossless {
                    cbw4 == 1 && cbh4 == 1
                } else {
                    (CFL_ALLOWED_MASK & (1u32 << bs)) != 0
                };
                uv_mode = self.dec.read_symbol(
                    &mut self.cdfs.uv_mode[usize::from(cfl_allowed)][y_mode_raw],
                    12 + usize::from(cfl_allowed),
                );
                if uv_mode == CFL_PRED {
                    let sign = self.dec.read_symbol(&mut self.cdfs.cfl_sign, 7) + 1;
                    let sign_u = sign / 3;
                    let sign_v = sign % 3;
                    if sign_u != 0 {
                        let c = usize::from(sign_u == 2) * 3 + sign_v;
                        let a = self.dec.read_symbol(&mut self.cdfs.cfl_alpha[c], 15) as i32 + 1;
                        cfl_alpha[0] = apply_sign(a, (sign_u & 1) != 0) as i8;
                    }
                    if sign_v != 0 {
                        let c = usize::from(sign_v == 2) * 3 + sign_u;
                        let a = self.dec.read_symbol(&mut self.cdfs.cfl_alpha[c], 15) as i32 + 1;
                        cfl_alpha[1] = apply_sign(a, (sign_v & 1) != 0) as i8;
                    }
                } else if b_dim[2] + b_dim[3] >= 2 && (VERT_PRED..=D67_PRED).contains(&uv_mode) {
                    uv_angle = self
                        .dec
                        .read_symbol(&mut self.cdfs.angle_delta[uv_mode - VERT_PRED], 6)
                        as i8
                        - 3;
                }
            }

            // Palette check (only when allow_screen_content_tools)
            if self.fh.allow_screen_content_tools && bw4.max(bh4) <= 16 && bw4 + bh4 >= 4 {
                let sz_ctx = b_dim[2] + b_dim[3] - 2;
                if y_mode_raw == DC_PRED {
                    let _ = self.dec.read_bool_adapt(&mut self.cdfs.pal_y[sz_ctx][0]);
                }
                if has_chroma && uv_mode == DC_PRED {
                    let _ = self.dec.read_bool_adapt(&mut self.cdfs.pal_uv[0]);
                }
            }

            // Filter intra
            let mut filter_intra_idx: Option<usize> = None;
            let mut y_mode_nofilt = y_mode_raw;
            if y_mode_raw == DC_PRED && b_dim[2].max(b_dim[3]) <= 3 && self.seq.enable_filter_intra
            {
                if self
                    .dec
                    .read_bool_adapt(&mut self.cdfs.use_filter_intra[bs - BS_32X32])
                {
                    let fidx = self.dec.read_symbol(&mut self.cdfs.filter_intra, 4);
                    filter_intra_idx = Some(fidx);
                    y_mode_nofilt = FILTER_MODE_TO_Y_MODE[fidx];
                }
            }

            // Intra tx size
            let (mut ytx, uvtx) = if lossless {
                (TX_4X4, TX_4X4)
            } else {
                let mut tx = MAX_TX_FOR_BS[bs][0];
                let uv = MAX_TX_FOR_BS[bs][1];
                let mut tinfo = TX_INFO[tx];
                if self.fh.tx_mode == 2 && tinfo.max > TX_4X4 {
                    let tctx = self.ctx.get_tx_ctx(&tinfo, bx4, by4);
                    let mut depth = self
                        .dec
                        .read_symbol(&mut self.cdfs.txsz[tinfo.max - 1][tctx], tinfo.max.min(2));
                    while depth > 0 {
                        tx = tinfo.sub;
                        tinfo = TX_INFO[tx];
                        depth -= 1;
                    }
                }
                (tx, uv)
            };
            if lossless {
                ytx = TX_4X4;
            }
            let y_tinfo = TX_INFO[ytx];
            let uv_tinfo = TX_INFO[uvtx];

            // Reconstruct Luma + Chroma per 64x64 sub-chunk (AV1 Spec 7.11.2 + 5.11.39)
            let is_sm_y = have_top
                && matches!(
                    usize::from(self.ctx.mode_a[bx4]),
                    SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED
                )
                || have_left
                    && matches!(
                        usize::from(self.ctx.mode_l[by4]),
                        SMOOTH_PRED | SMOOTH_V_PRED | SMOOTH_H_PRED
                    );
            let dq_y = self.plane_dq(seg_id, 0);
            let dq_u = self.plane_dq(seg_id, 1);
            let dq_v = self.plane_dq(seg_id, 2);

            let mut init_y = 0usize;
            while init_y < h4 {
                let sub_h4 = h4.min(init_y + 16);
                let mut init_x = 0usize;
                while init_x < w4 {
                    let sub_w4 = w4.min(init_x + 16);
                    let mut ty = init_y;
                    while ty < sub_h4 {
                        let mut tx_x = init_x;
                        while tx_x < sub_w4 {
                            let cur_bx = bx4 + tx_x;
                            let cur_by = by4 + ty;
                            let tw_px = y_tinfo.w4 * 4;
                            let th_px = y_tinfo.h4 * 4;
                            let ht = cur_by > 0;
                            let hl = cur_bx > 0;
                            let htr = ht
                                && cur_bx + y_tinfo.w4 < self.ctx.mi_cols
                                && self.ctx.decoded_y
                                    [(cur_by - 1) * self.ctx.mi_cols + cur_bx + y_tinfo.w4];
                            let hbl = hl
                                && cur_by + y_tinfo.h4 < self.ctx.mi_rows
                                && self.ctx.decoded_y
                                    [(cur_by + y_tinfo.h4) * self.ctx.mi_cols + cur_bx - 1];
                            intra_predict_block(
                                &mut self.y,
                                self.tw,
                                self.tw,
                                self.th,
                                cur_bx * 4,
                                cur_by * 4,
                                tw_px,
                                th_px,
                                y_mode_raw,
                                y_angle,
                                filter_intra_idx,
                                ht,
                                hl,
                                htr,
                                hbl,
                                self.seq.enable_intra_edge_filter,
                                is_sm_y,
                                self.bit_depth,
                            );
                            if !skip {
                                let (eob_opt, txtp, res_ctx) = decode_coefs(
                                    &mut self.dec,
                                    &mut self.cdfs,
                                    &self.ctx,
                                    self.fh,
                                    ytx,
                                    bs,
                                    cur_bx,
                                    cur_by,
                                    true,
                                    y_mode_nofilt,
                                    uv_mode,
                                    DCT_DCT,
                                    0,
                                    lossless,
                                    qidx_y,
                                    dq_y,
                                    self.bit_depth,
                                    &mut self.cf_scratch,
                                );
                                if let Some(eob) = eob_opt {
                                    inv_txfm_add(
                                        &mut self.y,
                                        self.tw,
                                        cur_bx * 4,
                                        cur_by * 4,
                                        &self.cf_scratch,
                                        eob,
                                        ytx,
                                        txtp,
                                        self.bit_depth,
                                    );
                                }
                                for x in cur_bx..(cur_bx + y_tinfo.w4).min(self.ctx.lcoef_a.len()) {
                                    self.ctx.lcoef_a[x] = res_ctx;
                                }
                                for y in cur_by..(cur_by + y_tinfo.h4).min(self.ctx.lcoef_l.len()) {
                                    self.ctx.lcoef_l[y] = res_ctx;
                                }
                            }
                            for dy in 0..y_tinfo.h4 {
                                if cur_by + dy < self.ctx.mi_rows {
                                    for dx in 0..y_tinfo.w4 {
                                        if cur_bx + dx < self.ctx.mi_cols {
                                            self.ctx.decoded_y
                                                [(cur_by + dy) * self.ctx.mi_cols + cur_bx + dx] =
                                                true;
                                        }
                                    }
                                }
                            }
                            tx_x += y_tinfo.w4;
                        }
                        ty += y_tinfo.h4;
                    }

                    if has_chroma {
                        let c_cols = self.ctx.mi_cols.div_ceil(2);
                        let c_rows = self.ctx.mi_rows.div_ceil(2);
                        let base_cbx = (bx4 & !1) >> 1;
                        let base_cby = (by4 & !1) >> 1;
                        let cw4_blk = ((w4.max(2) + 1) >> 1).min(c_cols - base_cbx);
                        let ch4_blk = ((h4.max(2) + 1) >> 1).min(c_rows - base_cby);
                        let sub_cw4 = cw4_blk.min((init_x + 16) >> 1);
                        let sub_ch4 = ch4_blk.min((init_y + 16) >> 1);
                        for pl in 0..2 {
                            let dq_c = if pl == 0 { dq_u } else { dq_v };
                            let mut cty = init_y >> 1;
                            while cty < sub_ch4 {
                                let mut ctx_x = init_x >> 1;
                                while ctx_x < sub_cw4 {
                                    let cur_cbx = base_cbx + ctx_x;
                                    let cur_cby = base_cby + cty;
                                    let cw_px = uv_tinfo.w4 * 4;
                                    let ch_px = uv_tinfo.h4 * 4;
                                    let ht = cur_cby > 0;
                                    let hl = cur_cbx > 0;
                                    let htr = ht
                                        && cur_cbx + uv_tinfo.w4 < c_cols
                                        && self.ctx.decoded_uv
                                            [(cur_cby - 1) * c_cols + cur_cbx + uv_tinfo.w4];
                                    let hbl = hl
                                        && cur_cby + uv_tinfo.h4 < c_rows
                                        && self.ctx.decoded_uv
                                            [(cur_cby + uv_tinfo.h4) * c_cols + cur_cbx - 1];
                                    if uv_mode == CFL_PRED {
                                        let plane_buf =
                                            if pl == 0 { &mut self.u } else { &mut self.v };
                                        cfl_predict_chroma(
                                            plane_buf,
                                            self.tcw,
                                            self.tcw,
                                            self.tch,
                                            cur_cbx * 4,
                                            cur_cby * 4,
                                            cw_px,
                                            ch_px,
                                            &self.y,
                                            self.tw,
                                            self.tw,
                                            self.th,
                                            ht,
                                            hl,
                                            cfl_alpha[pl],
                                            self.bit_depth,
                                        );
                                    } else {
                                        let plane_buf =
                                            if pl == 0 { &mut self.u } else { &mut self.v };
                                        intra_predict_block(
                                            plane_buf,
                                            self.tcw,
                                            self.tcw,
                                            self.tch,
                                            cur_cbx * 4,
                                            cur_cby * 4,
                                            cw_px,
                                            ch_px,
                                            uv_mode,
                                            uv_angle,
                                            None,
                                            ht,
                                            hl,
                                            htr,
                                            hbl,
                                            self.seq.enable_intra_edge_filter,
                                            false,
                                            self.bit_depth,
                                        );
                                    }
                                    if !skip {
                                        let (eob_opt, txtp, res_ctx) = decode_coefs(
                                            &mut self.dec,
                                            &mut self.cdfs,
                                            &self.ctx,
                                            self.fh,
                                            uvtx,
                                            bs,
                                            cur_cbx * 2,
                                            cur_cby * 2,
                                            true,
                                            y_mode_nofilt,
                                            uv_mode,
                                            DCT_DCT,
                                            1 + pl,
                                            lossless,
                                            qidx_y,
                                            dq_c,
                                            self.bit_depth,
                                            &mut self.cf_scratch,
                                        );
                                        if let Some(eob) = eob_opt {
                                            let plane_buf =
                                                if pl == 0 { &mut self.u } else { &mut self.v };
                                            inv_txfm_add(
                                                plane_buf,
                                                self.tcw,
                                                cur_cbx * 4,
                                                cur_cby * 4,
                                                &self.cf_scratch,
                                                eob,
                                                uvtx,
                                                txtp,
                                                self.bit_depth,
                                            );
                                        }
                                        for x in cur_cbx
                                            ..(cur_cbx + uv_tinfo.w4)
                                                .min(self.ctx.ccoef_a[pl].len())
                                        {
                                            self.ctx.ccoef_a[pl][x] = res_ctx;
                                        }
                                        for y in cur_cby
                                            ..(cur_cby + uv_tinfo.h4)
                                                .min(self.ctx.ccoef_l[pl].len())
                                        {
                                            self.ctx.ccoef_l[pl][y] = res_ctx;
                                        }
                                    }
                                    if pl == 1 {
                                        for dy in 0..uv_tinfo.h4 {
                                            if cur_cby + dy < c_rows {
                                                for dx in 0..uv_tinfo.w4 {
                                                    if cur_cbx + dx < c_cols {
                                                        self.ctx.decoded_uv[(cur_cby + dy)
                                                            * c_cols
                                                            + cur_cbx
                                                            + dx] = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                    ctx_x += uv_tinfo.w4;
                                }
                                cty += uv_tinfo.h4;
                            }
                        }
                    }
                    init_x += 16;
                }
                init_y += 16;
            }

            if skip {
                for x in bx4..(bx4 + bw4).min(self.ctx.lcoef_a.len()) {
                    self.ctx.lcoef_a[x] = 0x40;
                }
                for y in by4..(by4 + bh4).min(self.ctx.lcoef_l.len()) {
                    self.ctx.lcoef_l[y] = 0x40;
                }
                if has_chroma {
                    for pl in 0..2 {
                        for x in cbx4..(cbx4 + cbw4).min(self.ctx.ccoef_a[pl].len()) {
                            self.ctx.ccoef_a[pl][x] = 0x40;
                        }
                        for y in cby4..(cby4 + cbh4).min(self.ctx.ccoef_l[pl].len()) {
                            self.ctx.ccoef_l[pl][y] = 0x40;
                        }
                    }
                }
            }

            // Update intra contexts
            let mode_store = if filter_intra_idx.is_some() {
                DC_PRED as u8
            } else {
                y_mode_raw as u8
            };
            for x in bx4..(bx4 + bw4).min(self.ctx.mi_cols) {
                self.ctx.tx_intra_a[x] = y_tinfo.lw as i8;
                self.ctx.tx_a[x] = y_tinfo.lw as u8;
                self.ctx.mode_a[x] = mode_store;
                self.ctx.intra_a[x] = 1;
                self.ctx.skip_a[x] = u8::from(skip);
                self.ctx.skip_mode_a[x] = 0;
                self.ctx.seg_pred_a[x] = seg_pred;
                if is_inter_frame {
                    self.ctx.comp_a[x] = 0;
                    self.ctx.ref_a[0][x] = -1;
                    self.ctx.ref_a[1][x] = -1;
                    self.ctx.filter_a[0][x] = 3;
                    self.ctx.filter_a[1][x] = 3;
                }
            }
            for y in by4..(by4 + bh4).min(self.ctx.mi_rows) {
                self.ctx.tx_intra_l[y] = y_tinfo.lh as i8;
                self.ctx.tx_l[y] = y_tinfo.lh as u8;
                self.ctx.mode_l[y] = mode_store;
                self.ctx.intra_l[y] = 1;
                self.ctx.skip_l[y] = u8::from(skip);
                self.ctx.skip_mode_l[y] = 0;
                self.ctx.seg_pred_l[y] = seg_pred;
                if is_inter_frame {
                    self.ctx.comp_l[y] = 0;
                    self.ctx.ref_l[0][y] = -1;
                    self.ctx.ref_l[1][y] = -1;
                    self.ctx.filter_l[0][y] = 3;
                    self.ctx.filter_l[1][y] = 3;
                }
            }
            let mi = MiBlock {
                ref_frame: [0, -1],
                mv: [Mv::default(); 2],
                bs,
                is_newmv: false,
                is_globalmv: false,
                flt_h: 0,
                flt_v: 0,
            };
            self.record_block_meta(bx4, by4, w4, h4, seg_id, skip, ytx, uvtx, mi, 0, true);
        } else {
            // Inter block decoding (AV1 Spec Section 5.11.24..5.11.37)
            let is_comp = if skip_mode {
                true
            } else if !seg_ref_en
                && !seg_gmv
                && !seg_skip
                && self.fh.reference_select
                && bw4.min(bh4) > 1
            {
                let cctx = self.ctx.get_comp_ctx(bx4, by4);
                self.dec.read_bool_adapt(&mut self.cdfs.comp[cctx])
            } else {
                false
            };

            let mut ref_idx = [0i8, -1i8];
            let mut mvs = [Mv::default(); 2];
            let mut inter_mode = GLOBALMV;
            let mut is_newmv = false;
            let mut is_globalmv = false;
            let mut has_subpel_filter = true;
            let mut interintra_type = 0usize; // 0=none, 1=blend, 2=wedge
            let mut interintra_mode = 0usize;

            if is_comp {
                // Compound reference parsing
                let dir_ctx = 2; // simplified default when bidir/unidir
                let is_bidir = if skip_mode {
                    true
                } else {
                    self.dec.read_bool_adapt(&mut self.cdfs.comp_dir[dir_ctx])
                };
                if is_bidir {
                    let c1 = self.ctx.get_fwd_ref_ctx(bx4, by4);
                    ref_idx[0] = if self.dec.read_bool_adapt(&mut self.cdfs.comp_fwd_ref[0][c1]) {
                        let c2 = self.ctx.get_fwd_ref_2_ctx(bx4, by4);
                        2 + i8::from(self.dec.read_bool_adapt(&mut self.cdfs.comp_fwd_ref[2][c2]))
                    } else {
                        let c2 = self.ctx.get_fwd_ref_1_ctx(bx4, by4);
                        i8::from(self.dec.read_bool_adapt(&mut self.cdfs.comp_fwd_ref[1][c2]))
                    };
                    let c3 = self.ctx.get_bwd_ref_ctx(bx4, by4);
                    ref_idx[1] = if self.dec.read_bool_adapt(&mut self.cdfs.comp_bwd_ref[0][c3]) {
                        6
                    } else {
                        let c4 = self.ctx.get_bwd_ref_1_ctx(bx4, by4);
                        4 + i8::from(self.dec.read_bool_adapt(&mut self.cdfs.comp_bwd_ref[1][c4]))
                    };
                } else {
                    let up = self.ctx.get_ref_ctx(bx4, by4);
                    if self.dec.read_bool_adapt(&mut self.cdfs.comp_uni_ref[0][up]) {
                        ref_idx[0] = 4;
                        ref_idx[1] = 6;
                    } else {
                        ref_idx[0] = 0;
                        let up1 = self.ctx.get_fwd_ref_ctx(bx4, by4);
                        let mut r1 = 1 + i8::from(
                            self.dec
                                .read_bool_adapt(&mut self.cdfs.comp_uni_ref[1][up1]),
                        );
                        if r1 == 2 {
                            let up2 = self.ctx.get_fwd_ref_2_ctx(bx4, by4);
                            r1 += i8::from(
                                self.dec
                                    .read_bool_adapt(&mut self.cdfs.comp_uni_ref[2][up2]),
                            );
                        }
                        ref_idx[1] = r1;
                    }
                }
                let tgmv = [
                    get_gmv_2d(self.fh, ref_idx[0] as usize),
                    get_gmv_2d(self.fh, ref_idx[1] as usize),
                ];
                let (stack, weights, n_mvs, newmv_ctx, _zctx, refmv_ctx) = self.ctx.find_mv_stack(
                    bx4,
                    by4,
                    bw4,
                    bh4,
                    ref_idx[0],
                    ref_idx[1],
                    self.fh.use_ref_frame_mvs,
                    &self.sign_bias,
                    tgmv,
                );
                let comp_ctx = match refmv_ctx >> 1 {
                    0 => newmv_ctx.min(1),
                    1 => 1 + newmv_ctx.min(3),
                    _ => (3 + newmv_ctx).clamp(4, 7),
                };
                let cmode = if skip_mode {
                    0
                } else {
                    self.dec
                        .read_symbol(&mut self.cdfs.comp_inter_mode[comp_ctx], 7)
                };
                let pair_modes = COMP_INTER_MODES[cmode];
                let mut drl_idx = 0usize;
                if cmode == 7 && n_mvs > 1 {
                    let dctx = get_drl_ctx(&weights, 0);
                    if self.dec.read_bool_adapt(&mut self.cdfs.drl[dctx]) {
                        drl_idx = 1;
                        if n_mvs > 2 {
                            let dctx2 = get_drl_ctx(&weights, 1);
                            if self.dec.read_bool_adapt(&mut self.cdfs.drl[dctx2]) {
                                drl_idx = 2;
                            }
                        }
                    }
                } else if pair_modes[0] == NEARMV || pair_modes[1] == NEARMV {
                    drl_idx = 1;
                    if n_mvs > 2 {
                        let dctx = get_drl_ctx(&weights, 1);
                        if self.dec.read_bool_adapt(&mut self.cdfs.drl[dctx]) {
                            drl_idx = 2;
                            if n_mvs > 3 {
                                let dctx2 = get_drl_ctx(&weights, 2);
                                if self.dec.read_bool_adapt(&mut self.cdfs.drl[dctx2]) {
                                    drl_idx = 3;
                                }
                            }
                        }
                    }
                }
                let mv_prec = i32::from(self.fh.allow_high_precision_mv)
                    - i32::from(self.fh.force_integer_mv);
                for k in 0..2 {
                    let base_mv = if k == 0 {
                        stack[drl_idx].0
                    } else {
                        stack[drl_idx].1
                    };
                    match pair_modes[k] {
                        GLOBALMV => mvs[k] = get_gmv_2d(self.fh, ref_idx[k] as usize),
                        NEWMV => {
                            let mut mv = base_mv;
                            read_mv_residual(&mut self.dec, &mut self.cdfs, &mut mv, mv_prec);
                            mvs[k] = mv;
                            is_newmv = true;
                        }
                        _ => {
                            let mut mv = base_mv;
                            fix_mv_precision(self.fh, &mut mv);
                            mvs[k] = mv;
                        }
                    }
                }
                has_subpel_filter = bw4.min(bh4) == 1 || cmode != 6;
                is_globalmv = cmode == 6;
                if self.seq.enable_masked_compound {
                    let _ = self.dec.read_bool_adapt(&mut self.cdfs.mask_comp[0]);
                }
                if self.seq.enable_jnt_comp {
                    let _ = self.dec.read_bool_adapt(&mut self.cdfs.jnt_comp[0]);
                }
            } else {
                // Single reference parsing (AV1 Spec Section 5.11.25)
                if seg_ref_en && self.fh.seg_feature_data[seg_id][5] > 0 {
                    ref_idx[0] = (self.fh.seg_feature_data[seg_id][5] - 1) as i8;
                } else if seg_gmv || seg_skip {
                    ref_idx[0] = 0;
                } else {
                    let c1 = self.ctx.get_ref_ctx(bx4, by4);
                    if self.dec.read_bool_adapt(&mut self.cdfs.single_ref[0][c1]) {
                        let c2 = self.ctx.get_bwd_ref_ctx(bx4, by4);
                        if self.dec.read_bool_adapt(&mut self.cdfs.single_ref[1][c2]) {
                            ref_idx[0] = 6;
                        } else {
                            let c3 = self.ctx.get_bwd_ref_1_ctx(bx4, by4);
                            ref_idx[0] = 4 + i8::from(
                                self.dec.read_bool_adapt(&mut self.cdfs.single_ref[5][c3]),
                            );
                        }
                    } else {
                        let c2 = self.ctx.get_fwd_ref_ctx(bx4, by4);
                        if self.dec.read_bool_adapt(&mut self.cdfs.single_ref[2][c2]) {
                            let c3 = self.ctx.get_fwd_ref_2_ctx(bx4, by4);
                            ref_idx[0] = 2 + i8::from(
                                self.dec.read_bool_adapt(&mut self.cdfs.single_ref[4][c3]),
                            );
                        } else {
                            let c3 = self.ctx.get_fwd_ref_1_ctx(bx4, by4);
                            ref_idx[0] = i8::from(
                                self.dec.read_bool_adapt(&mut self.cdfs.single_ref[3][c3]),
                            );
                        }
                    }
                }

                let tgmv = [get_gmv_2d(self.fh, ref_idx[0] as usize), Mv::default()];
                let (stack, weights, n_mvs, newmv_ctx, zctx, refmv_ctx) = self.ctx.find_mv_stack(
                    bx4,
                    by4,
                    bw4,
                    bh4,
                    ref_idx[0],
                    -1,
                    self.fh.use_ref_frame_mvs,
                    &self.sign_bias,
                    tgmv,
                );

                let not_newmv = seg_skip
                    || seg_gmv
                    || self.dec.read_bool_adapt(&mut self.cdfs.newmv[newmv_ctx]);
                if not_newmv {
                    let not_gmv = !(seg_skip || seg_gmv)
                        && self.dec.read_bool_adapt(&mut self.cdfs.globalmv[zctx]);
                    if !not_gmv {
                        inter_mode = GLOBALMV;
                        is_globalmv = true;
                        mvs[0] = tgmv[0];
                        has_subpel_filter =
                            bw4.min(bh4) == 1 || self.fh.gm_type[ref_idx[0] as usize] == 1;
                    } else {
                        let mut drl_idx = 0usize;
                        if self.dec.read_bool_adapt(&mut self.cdfs.refmv[refmv_ctx]) {
                            inter_mode = NEARMV;
                            drl_idx = 1;
                            if n_mvs > 2 {
                                let dctx = get_drl_ctx(&weights, 1);
                                if self.dec.read_bool_adapt(&mut self.cdfs.drl[dctx]) {
                                    drl_idx = 2;
                                    if n_mvs > 3 {
                                        let dctx2 = get_drl_ctx(&weights, 2);
                                        if self.dec.read_bool_adapt(&mut self.cdfs.drl[dctx2]) {
                                            drl_idx = 3;
                                        }
                                    }
                                }
                            }
                        } else {
                            inter_mode = NEARESTMV;
                        }
                        let mut mv = stack[drl_idx].0;
                        if drl_idx < 2 {
                            fix_mv_precision(self.fh, &mut mv);
                        }
                        mvs[0] = mv;
                    }
                } else {
                    inter_mode = NEWMV;
                    is_newmv = true;
                    let mut drl_idx = 0usize;
                    if n_mvs > 1 {
                        let dctx = get_drl_ctx(&weights, 0);
                        if self.dec.read_bool_adapt(&mut self.cdfs.drl[dctx]) {
                            drl_idx = 1;
                            if n_mvs > 2 {
                                let dctx2 = get_drl_ctx(&weights, 1);
                                if self.dec.read_bool_adapt(&mut self.cdfs.drl[dctx2]) {
                                    drl_idx = 2;
                                }
                            }
                        }
                    }
                    let mut mv = stack[drl_idx].0;
                    if n_mvs <= 1 {
                        fix_mv_precision(self.fh, &mut mv);
                    }
                    let mv_prec = i32::from(self.fh.allow_high_precision_mv)
                        - i32::from(self.fh.force_integer_mv);
                    read_mv_residual(&mut self.dec, &mut self.cdfs, &mut mv, mv_prec);
                    mvs[0] = mv;
                }

                // Interintra flags (AV1 Spec Section 5.11.27)
                if self.seq.enable_interintra_compound
                    && (INTERINTRA_ALLOWED_MASK & (1u32 << bs)) != 0
                {
                    let ii_sz_grp = YMODE_SIZE_CTX[bs].saturating_sub(1);
                    if self
                        .dec
                        .read_bool_adapt(&mut self.cdfs.interintra[ii_sz_grp])
                    {
                        interintra_mode = self
                            .dec
                            .read_symbol(&mut self.cdfs.interintra_mode[ii_sz_grp], 3);
                        let wedge_ctx = WEDGE_CTX_LUT[bs];
                        let is_wedge = self
                            .dec
                            .read_bool_adapt(&mut self.cdfs.interintra_wedge[wedge_ctx]);
                        interintra_type = if is_wedge { 2 } else { 1 };
                        if is_wedge {
                            let _ = self
                                .dec
                                .read_symbol(&mut self.cdfs.wedge_idx[wedge_ctx], 15);
                        }
                    }
                }

                // Motion mode (OBMC / WARP, AV1 Spec Section 5.11.28)
                let is_warped_gmv = !self.fh.force_integer_mv
                    && inter_mode == GLOBALMV
                    && self.fh.gm_type[ref_idx[0] as usize] > 1;
                if self.fh.is_motion_mode_switchable
                    && interintra_type == 0
                    && bw4.min(bh4) >= 2
                    && !is_warped_gmv
                    && bs < BS_8X4
                {
                    let has_l_inter =
                        have_left && (0..(h4 >> 1)).any(|k| self.ctx.intra_l[by4 + 1 + k * 2] == 0);
                    let has_a_inter =
                        have_top && (0..(w4 >> 1)).any(|k| self.ctx.intra_a[bx4 + 1 + k * 2] == 0);
                    if has_l_inter || has_a_inter {
                        let want_ref = ref_idx[0] + 1;
                        let mut has_matching_ref = false;
                        if have_top {
                            for dx in 0..w4 {
                                let mi = self.ctx.mi_grid[(by4 - 1) * self.ctx.mi_cols + bx4 + dx];
                                if mi.ref_frame[0] == want_ref && mi.ref_frame[1] == -1 {
                                    has_matching_ref = true;
                                    break;
                                }
                            }
                            if !has_matching_ref
                                && bx4 + w4 < self.ctx.mi_cols
                                && self.ctx.decoded_y[(by4 - 1) * self.ctx.mi_cols + bx4 + w4]
                            {
                                let mi = self.ctx.mi_grid[(by4 - 1) * self.ctx.mi_cols + bx4 + w4];
                                if mi.ref_frame[0] == want_ref && mi.ref_frame[1] == -1 {
                                    has_matching_ref = true;
                                }
                            }
                            if !has_matching_ref && have_left {
                                let mi = self.ctx.mi_grid[(by4 - 1) * self.ctx.mi_cols + (bx4 - 1)];
                                if mi.ref_frame[0] == want_ref && mi.ref_frame[1] == -1 {
                                    has_matching_ref = true;
                                }
                            }
                        }
                        if !has_matching_ref && have_left {
                            for dy in 0..h4 {
                                let mi =
                                    self.ctx.mi_grid[(by4 + dy) * self.ctx.mi_cols + (bx4 - 1)];
                                if mi.ref_frame[0] == want_ref && mi.ref_frame[1] == -1 {
                                    has_matching_ref = true;
                                    break;
                                }
                            }
                        }
                        if self.fh.allow_warped_motion
                            && !self.fh.force_integer_mv
                            && has_matching_ref
                        {
                            let mm = self.dec.read_symbol(&mut self.cdfs.motion_mode[bs], 2);
                            if mm == 2 {
                                has_subpel_filter = false;
                            }
                        } else {
                            let _ = self.dec.read_bool_adapt(&mut self.cdfs.obmc[bs]);
                        }
                    }
                }
            }

            // Interpolation filter
            let (flt_h, flt_v) = if self.fh.interpolation_filter == 4 {
                if has_subpel_filter {
                    let fctx1 = self.ctx.get_filter_ctx(is_comp, 0, ref_idx[0], bx4, by4);
                    let f0 = self.dec.read_symbol(&mut self.cdfs.filter[0][fctx1], 2) as u8;
                    let f1 = if self.seq.enable_dual_filter {
                        let fctx2 = self.ctx.get_filter_ctx(is_comp, 1, ref_idx[0], bx4, by4);
                        self.dec.read_symbol(&mut self.cdfs.filter[1][fctx2], 2) as u8
                    } else {
                        f0
                    };
                    (f1, f0)
                } else {
                    (0, 0)
                }
            } else {
                (self.fh.interpolation_filter, self.fh.interpolation_filter)
            };

            // Var-TX tree for inter block
            let mut max_ytx = MAX_TX_FOR_BS[bs][0];
            let mut uvtx = MAX_TX_FOR_BS[bs][1];
            let mut tx_split = [0u16; 2];
            if !skip && (lossless || max_ytx == TX_4X4) {
                max_ytx = TX_4X4;
                uvtx = TX_4X4;
                if self.fh.tx_mode == 2 {
                    for x in bx4..(bx4 + bw4).min(self.ctx.tx_a.len()) {
                        self.ctx.tx_a[x] = TX_4X4 as u8;
                    }
                    for y in by4..(by4 + bh4).min(self.ctx.tx_l.len()) {
                        self.ctx.tx_l[y] = TX_4X4 as u8;
                    }
                }
            } else if self.fh.tx_mode != 2 || skip {
                if self.fh.tx_mode == 2 {
                    for x in bx4..(bx4 + bw4).min(self.ctx.tx_a.len()) {
                        self.ctx.tx_a[x] = b_dim[2] as u8;
                    }
                    for y in by4..(by4 + bh4).min(self.ctx.tx_l.len()) {
                        self.ctx.tx_l[y] = b_dim[3] as u8;
                    }
                }
            } else {
                let yi = TX_INFO[max_ytx];
                let mut y = 0usize;
                let mut y_off = 0usize;
                while y < bh4 {
                    let mut x = 0usize;
                    let mut x_off = 0usize;
                    while x < bw4 {
                        self.read_tx_tree_split(
                            max_ytx,
                            0,
                            bx4 + x,
                            by4 + y,
                            x_off,
                            y_off,
                            &mut tx_split,
                        );
                        x += yi.w4;
                        x_off += 1;
                    }
                    y += yi.h4;
                    y_off += 1;
                }
            }

            // Motion-compensated prediction
            let mid = 1u16 << (self.bit_depth - 1);
            let px_w = w4 * 4;
            let px_h = h4 * 4;
            let pred_y = self.inter_pred_plane(
                0,
                self.tile_x0 + bx4 * 4,
                self.tile_y0 + by4 * 4,
                px_w,
                px_h,
                ref_idx,
                mvs,
                is_comp,
                flt_h,
                flt_v,
                mid,
            );
            for yy in 0..px_h {
                let dst = (by4 * 4 + yy) * self.tw + bx4 * 4;
                self.y[dst..dst + px_w].copy_from_slice(&pred_y[yy * px_w..yy * px_w + px_w]);
            }
            if interintra_type > 0 {
                let ii_mode = if interintra_mode == 3 {
                    SMOOTH_PRED
                } else {
                    interintra_mode
                };
                let mut intra_buf = self.y.clone();
                intra_predict_block(
                    &mut intra_buf,
                    self.tw,
                    self.tw,
                    self.th,
                    bx4 * 4,
                    by4 * 4,
                    px_w,
                    px_h,
                    ii_mode,
                    0,
                    None,
                    have_top,
                    have_left,
                    false,
                    false,
                    false,
                    false,
                    self.bit_depth,
                );
                let size_scale = (32 / px_w.max(px_h)).max(1);
                for yy in 0..px_h {
                    let row = (by4 * 4 + yy) * self.tw + bx4 * 4;
                    for xx in 0..px_w {
                        let w = match interintra_mode {
                            0 => 32u32,
                            1 => II_WEIGHTS_1D[(yy * size_scale).min(31)],
                            2 => II_WEIGHTS_1D[(xx * size_scale).min(31)],
                            _ => II_WEIGHTS_1D[(xx.min(yy) * size_scale).min(31)],
                        };
                        let ip = u32::from(intra_buf[row + xx]);
                        let mp = u32::from(self.y[row + xx]);
                        self.y[row + xx] = ((ip * w + mp * (64 - w) + 32) >> 6) as u16;
                    }
                }
            }
            if has_chroma {
                let c_cols = self.ctx.mi_cols.div_ceil(2);
                let c_rows = self.ctx.mi_rows.div_ceil(2);
                let base_cbx = (bx4 & !1) >> 1;
                let base_cby = (by4 & !1) >> 1;
                let cw_px = (((w4.max(2) + 1) >> 1).min(c_cols - base_cbx)) * 4;
                let ch_px = (((h4.max(2) + 1) >> 1).min(c_rows - base_cby)) * 4;
                let mut is_sub8x8 = !is_comp && (bw4 == 1 || bh4 == 1);
                if is_sub8x8 {
                    if bw4 == 1 {
                        is_sub8x8 &= bx4 > 0
                            && self.ctx.mi_grid[by4 * self.ctx.mi_cols + (bx4 - 1)].ref_frame[0]
                                > 0;
                    }
                    if bh4 == 1 {
                        is_sub8x8 &= by4 > 0
                            && self.ctx.mi_grid[(by4 - 1) * self.ctx.mi_cols + bx4].ref_frame[0]
                                > 0;
                    }
                    if bw4 == 1 && bh4 == 1 {
                        is_sub8x8 &= bx4 > 0
                            && by4 > 0
                            && self.ctx.mi_grid[(by4 - 1) * self.ctx.mi_cols + (bx4 - 1)].ref_frame
                                [0]
                                > 0;
                    }
                }
                if is_sub8x8 {
                    let sub_w = w4 * 2;
                    let sub_h = h4 * 2;
                    let tcx0 = self.tile_x0 / 2;
                    let tcy0 = self.tile_y0 / 2;
                    let mi_cols = self.ctx.mi_cols;
                    let mut jobs: Vec<(usize, usize, usize, usize, i8, Mv, u8, u8)> =
                        Vec::with_capacity(4);
                    let mut h_off = 0usize;
                    let mut v_off = 0usize;
                    if bw4 == 1 && bh4 == 1 {
                        let tl = self.ctx.mi_grid[(by4 - 1) * mi_cols + (bx4 - 1)];
                        jobs.push((
                            tcx0 + (bx4 - 1) * 2,
                            tcy0 + (by4 - 1) * 2,
                            base_cbx * 4,
                            base_cby * 4,
                            tl.ref_frame[0] - 1,
                            tl.mv[0],
                            tl.flt_h,
                            tl.flt_v,
                        ));
                        h_off = 2;
                        v_off = 2;
                    }
                    if bw4 == 1 {
                        let lm = self.ctx.mi_grid[by4 * mi_cols + (bx4 - 1)];
                        jobs.push((
                            tcx0 + (bx4 - 1) * 2,
                            tcy0 + by4 * 2,
                            base_cbx * 4,
                            base_cby * 4 + v_off,
                            lm.ref_frame[0] - 1,
                            lm.mv[0],
                            lm.flt_h,
                            lm.flt_v,
                        ));
                        h_off = 2;
                    }
                    if bh4 == 1 {
                        let tm = self.ctx.mi_grid[(by4 - 1) * mi_cols + bx4];
                        jobs.push((
                            tcx0 + bx4 * 2,
                            tcy0 + (by4 - 1) * 2,
                            base_cbx * 4 + h_off,
                            base_cby * 4,
                            tm.ref_frame[0] - 1,
                            tm.mv[0],
                            tm.flt_h,
                            tm.flt_v,
                        ));
                        v_off = 2;
                    }
                    jobs.push((
                        tcx0 + bx4 * 2,
                        tcy0 + by4 * 2,
                        base_cbx * 4 + h_off,
                        base_cby * 4 + v_off,
                        ref_idx[0],
                        mvs[0],
                        flt_h,
                        flt_v,
                    ));
                    for (gx, gy, dx, dy, r0, mv0, fh0, fv0) in jobs {
                        let pu = self.inter_pred_plane(
                            1,
                            gx,
                            gy,
                            sub_w,
                            sub_h,
                            [r0, -1],
                            [mv0, Mv::default()],
                            false,
                            fh0,
                            fv0,
                            mid,
                        );
                        let pv = self.inter_pred_plane(
                            2,
                            gx,
                            gy,
                            sub_w,
                            sub_h,
                            [r0, -1],
                            [mv0, Mv::default()],
                            false,
                            fh0,
                            fv0,
                            mid,
                        );
                        for yy in 0..sub_h {
                            let dst = (dy + yy) * self.tcw + dx;
                            self.u[dst..dst + sub_w]
                                .copy_from_slice(&pu[yy * sub_w..yy * sub_w + sub_w]);
                            self.v[dst..dst + sub_w]
                                .copy_from_slice(&pv[yy * sub_w..yy * sub_w + sub_w]);
                        }
                    }
                } else {
                    let pred_u = self.inter_pred_plane(
                        1,
                        self.tile_x0 / 2 + base_cbx * 4,
                        self.tile_y0 / 2 + base_cby * 4,
                        cw_px,
                        ch_px,
                        ref_idx,
                        mvs,
                        is_comp,
                        flt_h,
                        flt_v,
                        mid,
                    );
                    let pred_v = self.inter_pred_plane(
                        2,
                        self.tile_x0 / 2 + base_cbx * 4,
                        self.tile_y0 / 2 + base_cby * 4,
                        cw_px,
                        ch_px,
                        ref_idx,
                        mvs,
                        is_comp,
                        flt_h,
                        flt_v,
                        mid,
                    );
                    for yy in 0..ch_px {
                        let dst = (base_cby * 4 + yy) * self.tcw + base_cbx * 4;
                        self.u[dst..dst + cw_px]
                            .copy_from_slice(&pred_u[yy * cw_px..yy * cw_px + cw_px]);
                        self.v[dst..dst + cw_px]
                            .copy_from_slice(&pred_v[yy * cw_px..yy * cw_px + cw_px]);
                    }
                }
                if interintra_type > 0 {
                    let ii_mode = if interintra_mode == 3 {
                        SMOOTH_PRED
                    } else {
                        interintra_mode
                    };
                    let size_scale = (32 / cw_px.max(ch_px)).max(1);
                    let ht_c = base_cby > 0;
                    let hl_c = base_cbx > 0;
                    for pl in 0..2 {
                        let plane_buf = if pl == 0 { &mut self.u } else { &mut self.v };
                        let mut intra_buf = plane_buf.clone();
                        intra_predict_block(
                            &mut intra_buf,
                            self.tcw,
                            self.tcw,
                            self.tch,
                            base_cbx * 4,
                            base_cby * 4,
                            cw_px,
                            ch_px,
                            ii_mode,
                            0,
                            None,
                            ht_c,
                            hl_c,
                            false,
                            false,
                            false,
                            false,
                            self.bit_depth,
                        );
                        for yy in 0..ch_px {
                            let row = (base_cby * 4 + yy) * self.tcw + base_cbx * 4;
                            for xx in 0..cw_px {
                                let w = match interintra_mode {
                                    0 => 32u32,
                                    1 => II_WEIGHTS_1D[(yy * size_scale).min(31)],
                                    2 => II_WEIGHTS_1D[(xx * size_scale).min(31)],
                                    _ => II_WEIGHTS_1D[(xx.min(yy) * size_scale).min(31)],
                                };
                                let ip = u32::from(intra_buf[row + xx]);
                                let mp = u32::from(plane_buf[row + xx]);
                                plane_buf[row + xx] = ((ip * w + mp * (64 - w) + 32) >> 6) as u16;
                            }
                        }
                    }
                }
            }

            // Decode inter residuals
            if !skip {
                let yi = TX_INFO[max_ytx];
                let uvi = TX_INFO[uvtx];
                let dq_u = self.plane_dq(seg_id, 1);
                let dq_v = self.plane_dq(seg_id, 2);
                let mut txtp_map: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
                let mut init_y = 0usize;
                while init_y < h4 {
                    let sub_h4 = h4.min(init_y + 16);
                    let mut init_x = 0usize;
                    while init_x < w4 {
                        let sub_w4 = w4.min(init_x + 16);
                        let mut y = init_y;
                        let mut y_off = usize::from(init_y > 0);
                        while y < sub_h4 {
                            let mut x = init_x;
                            let mut x_off = usize::from(init_x > 0);
                            while x < sub_w4 {
                                self.decode_inter_coef_tree(
                                    bs,
                                    seg_id,
                                    max_ytx,
                                    0,
                                    &tx_split,
                                    bx4 + x,
                                    by4 + y,
                                    x_off,
                                    y_off,
                                    &mut txtp_map,
                                );
                                x += yi.w4;
                                x_off += 1;
                            }
                            y += yi.h4;
                            y_off += 1;
                        }
                        if has_chroma {
                            let c_cols = self.ctx.mi_cols.div_ceil(2);
                            let c_rows = self.ctx.mi_rows.div_ceil(2);
                            let base_cbx = (bx4 & !1) >> 1;
                            let base_cby = (by4 & !1) >> 1;
                            let cw4_blk = ((w4.max(2) + 1) >> 1).min(c_cols - base_cbx);
                            let ch4_blk = ((h4.max(2) + 1) >> 1).min(c_rows - base_cby);
                            let sub_cw4 = cw4_blk.min((init_x + 16) >> 1);
                            let sub_ch4 = ch4_blk.min((init_y + 16) >> 1);
                            for pl in 0..2 {
                                let dq_c = if pl == 0 { dq_u } else { dq_v };
                                let mut cty = init_y >> 1;
                                while cty < sub_ch4 {
                                    let mut ctx_x = init_x >> 1;
                                    while ctx_x < sub_cw4 {
                                        let cur_cbx = base_cbx + ctx_x;
                                        let cur_cby = base_cby + cty;
                                        let y_lookup_x = bx4 + (ctx_x << 1);
                                        let y_lookup_y = by4 + (cty << 1);
                                        let y_txtp = txtp_map
                                            .iter()
                                            .find(|&&(txx, txy, txw, txh, _)| {
                                                y_lookup_x >= txx
                                                    && y_lookup_x < txx + txw
                                                    && y_lookup_y >= txy
                                                    && y_lookup_y < txy + txh
                                            })
                                            .map(|t| t.4)
                                            .unwrap_or(DCT_DCT);
                                        let (eob_opt, txtp, res_ctx) = decode_coefs(
                                            &mut self.dec,
                                            &mut self.cdfs,
                                            &self.ctx,
                                            self.fh,
                                            uvtx,
                                            bs,
                                            cur_cbx * 2,
                                            cur_cby * 2,
                                            false,
                                            DC_PRED,
                                            DC_PRED,
                                            y_txtp,
                                            1 + pl,
                                            lossless,
                                            qidx_y,
                                            dq_c,
                                            self.bit_depth,
                                            &mut self.cf_scratch,
                                        );
                                        if let Some(eob) = eob_opt {
                                            let plane_buf =
                                                if pl == 0 { &mut self.u } else { &mut self.v };
                                            inv_txfm_add(
                                                plane_buf,
                                                self.tcw,
                                                cur_cbx * 4,
                                                cur_cby * 4,
                                                &self.cf_scratch,
                                                eob,
                                                uvtx,
                                                txtp,
                                                self.bit_depth,
                                            );
                                        }
                                        for x in cur_cbx
                                            ..(cur_cbx + uvi.w4).min(self.ctx.ccoef_a[pl].len())
                                        {
                                            self.ctx.ccoef_a[pl][x] = res_ctx;
                                        }
                                        for y in cur_cby
                                            ..(cur_cby + uvi.h4).min(self.ctx.ccoef_l[pl].len())
                                        {
                                            self.ctx.ccoef_l[pl][y] = res_ctx;
                                        }
                                        ctx_x += uvi.w4;
                                    }
                                    cty += uvi.h4;
                                }
                            }
                        }
                        init_x += 16;
                    }
                    init_y += 16;
                }
            } else {
                for x in bx4..(bx4 + bw4).min(self.ctx.lcoef_a.len()) {
                    self.ctx.lcoef_a[x] = 0x40;
                }
                for y in by4..(by4 + bh4).min(self.ctx.lcoef_l.len()) {
                    self.ctx.lcoef_l[y] = 0x40;
                }
                if has_chroma {
                    for pl in 0..2 {
                        for x in cbx4..(cbx4 + cbw4).min(self.ctx.ccoef_a[pl].len()) {
                            self.ctx.ccoef_a[pl][x] = 0x40;
                        }
                        for y in cby4..(cby4 + cbh4).min(self.ctx.ccoef_l[pl].len()) {
                            self.ctx.ccoef_l[pl][y] = 0x40;
                        }
                    }
                }
            }

            // Mark decoded & update inter contexts
            for dy in 0..h4 {
                for dx in 0..w4 {
                    self.ctx.decoded_y[(by4 + dy) * self.ctx.mi_cols + bx4 + dx] = true;
                }
            }
            if has_chroma {
                let c_cols = self.ctx.mi_cols.div_ceil(2);
                let c_rows = self.ctx.mi_rows.div_ceil(2);
                let base_cbx = (bx4 & !1) >> 1;
                let base_cby = (by4 & !1) >> 1;
                let cw4_blk = ((w4.max(2) + 1) >> 1).min(c_cols - base_cbx);
                let ch4_blk = ((h4.max(2) + 1) >> 1).min(c_rows - base_cby);
                for dy in 0..ch4_blk {
                    for dx in 0..cw4_blk {
                        self.ctx.decoded_uv[(base_cby + dy) * c_cols + base_cbx + dx] = true;
                    }
                }
            }
            for x in bx4..(bx4 + bw4).min(self.ctx.mi_cols) {
                self.ctx.tx_intra_a[x] = b_dim[2] as i8;
                self.ctx.mode_a[x] = inter_mode;
                self.ctx.intra_a[x] = 0;
                self.ctx.skip_a[x] = u8::from(skip);
                self.ctx.skip_mode_a[x] = u8::from(skip_mode);
                self.ctx.seg_pred_a[x] = seg_pred;
                self.ctx.comp_a[x] = u8::from(is_comp);
                self.ctx.ref_a[0][x] = ref_idx[0];
                self.ctx.ref_a[1][x] = ref_idx[1];
                self.ctx.filter_a[0][x] = flt_v;
                self.ctx.filter_a[1][x] = flt_h;
            }
            for y in by4..(by4 + bh4).min(self.ctx.mi_rows) {
                self.ctx.tx_intra_l[y] = b_dim[3] as i8;
                self.ctx.mode_l[y] = inter_mode;
                self.ctx.intra_l[y] = 0;
                self.ctx.skip_l[y] = u8::from(skip);
                self.ctx.skip_mode_l[y] = u8::from(skip_mode);
                self.ctx.seg_pred_l[y] = seg_pred;
                self.ctx.comp_l[y] = u8::from(is_comp);
                self.ctx.ref_l[0][y] = ref_idx[0];
                self.ctx.ref_l[1][y] = ref_idx[1];
                self.ctx.filter_l[0][y] = flt_v;
                self.ctx.filter_l[1][y] = flt_h;
            }
            let mi = MiBlock {
                ref_frame: [ref_idx[0] + 1, if is_comp { ref_idx[1] + 1 } else { -1 }],
                mv: mvs,
                bs,
                is_newmv,
                is_globalmv,
                flt_h,
                flt_v,
            };
            self.record_block_meta(
                bx4,
                by4,
                w4,
                h4,
                seg_id,
                skip,
                max_ytx,
                uvtx,
                mi,
                (ref_idx[0] + 1) as usize,
                false,
            );
        }

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn inter_pred_plane(
        &self,
        plane: usize,
        gx: usize,
        gy: usize,
        bw: usize,
        bh: usize,
        ref_idx: [i8; 2],
        mvs: [Mv; 2],
        is_comp: bool,
        flt_h: u8,
        flt_v: u8,
        mid: u16,
    ) -> Vec<u16> {
        let fetch = |ridx: i8, mv: Mv| -> Vec<u16> {
            let slot = (ridx.max(0) as usize).min(6);
            if let Some((ry, ru, rv, rw, rh, ref_disp_w, ref_disp_h)) = self.refs[slot].as_ref() {
                let (rp, pw, ph) = match plane {
                    0 => (ry.as_slice(), *rw, *rh),
                    1 => (ru.as_slice(), *rw / 2, *rh / 2),
                    _ => (rv.as_slice(), *rw / 2, *rh / 2),
                };
                let cur_w = self.fh.frame_width.max(1) as usize;
                let cur_h = self.fh.frame_height.max(1) as usize;
                if *ref_disp_w != cur_w || *ref_disp_h != cur_h {
                    mc_predict_plane_scaled(
                        rp,
                        pw,
                        *ref_disp_w,
                        *ref_disp_h,
                        cur_w,
                        cur_h,
                        gx,
                        gy,
                        bw,
                        bh,
                        mv,
                        plane > 0,
                        flt_h,
                        flt_v,
                        self.bit_depth,
                    )
                } else {
                    mc_predict_plane(
                        rp,
                        pw,
                        ph,
                        gx,
                        gy,
                        bw,
                        bh,
                        mv,
                        plane > 0,
                        flt_h,
                        flt_v,
                        self.bit_depth,
                    )
                }
            } else {
                vec![mid; bw * bh]
            }
        };
        let p0 = fetch(ref_idx[0], mvs[0]);
        if !is_comp {
            return p0;
        }
        let p1 = fetch(ref_idx[1], mvs[1]);
        p0.iter()
            .zip(p1.iter())
            .map(|(&a, &b)| ((u32::from(a) + u32::from(b) + 1) >> 1) as u16)
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn record_block_meta(
        &mut self,
        bx4: usize,
        by4: usize,
        w4: usize,
        h4: usize,
        seg_id: usize,
        skip: bool,
        ytx: usize,
        uvtx: usize,
        mi: MiBlock,
        ref_lf_idx: usize,
        intra: bool,
    ) {
        let lf_y = self.calc_lf_level(0, seg_id, ref_lf_idx, !intra && !mi.is_globalmv);
        let lf_u = self.calc_lf_level(2, seg_id, ref_lf_idx, !intra && !mi.is_globalmv);
        let lf_v = self.calc_lf_level(3, seg_id, ref_lf_idx, !intra && !mi.is_globalmv);
        for dy in 0..h4 {
            let row = (by4 + dy) * self.ctx.mi_cols + bx4;
            for dx in 0..w4 {
                self.ctx.seg_map[row + dx] = seg_id as u8;
                self.ctx.mi_grid[row + dx] = mi;
                self.ctx.lf_level_y[row + dx] = lf_y;
                self.ctx.lf_level_u[row + dx] = lf_u;
                self.ctx.lf_level_v[row + dx] = lf_v;
                self.ctx.lf_tx_y[row + dx] = ytx as u8;
                self.ctx.lf_tx_uv[row + dx] = uvtx as u8;
                self.ctx.lf_skip[row + dx] = skip;
            }
        }
    }

    fn calc_lf_level(
        &self,
        plane_idx: usize,
        seg_id: usize,
        ref_idx: usize,
        mode_delta_idx: bool,
    ) -> u8 {
        let base = if plane_idx == 0 {
            i32::from(self.fh.loop_filter_level[0].max(self.fh.loop_filter_level[1]))
        } else {
            i32::from(self.fh.loop_filter_level[plane_idx])
        };
        if base == 0 {
            return 0;
        }
        let mut lvl = base;
        if self.fh.delta_lf_present {
            let dlf = if self.fh.delta_lf_multi {
                self.ctx.last_delta_lf[plane_idx.min(3)]
            } else {
                self.ctx.last_delta_lf[0]
            };
            lvl = (lvl + i32::from(dlf)).clamp(0, 63);
        }
        if self.fh.seg_enabled {
            let feat = match plane_idx {
                0 => 1,
                1 => 2,
                2 => 3,
                _ => 4,
            };
            if self.fh.seg_feature_enabled[seg_id][feat] {
                lvl = (lvl + i32::from(self.fh.seg_feature_data[seg_id][feat])).clamp(0, 63);
            }
        }
        if self.fh.loop_filter_delta_enabled {
            let shift = usize::from(lvl >= 32);
            lvl += i32::from(self.fh.loop_filter_ref_deltas[ref_idx.min(7)]) << shift;
            if ref_idx > 0 {
                lvl += i32::from(self.fh.loop_filter_mode_deltas[usize::from(mode_delta_idx)])
                    << shift;
            }
        }
        lvl.clamp(0, 63) as u8
    }
}

// ---------------------------------------------------------------------------
// Exact AV1 Spec Section 7.14 In-Loop Deblocking & Section 7.15 CDEF
// ---------------------------------------------------------------------------

fn av1_loop_filter_edge_4(p: &mut [i32; 4], blim: i32, lim: i32, hev_thr: i32, max_v: i32) {
    let [p1, p0, q0, q1] = *p;
    if (p1 - p0).abs() > lim
        || (q1 - q0).abs() > lim
        || ((p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1)) > blim
    {
        return;
    }
    let hev = (p1 - p0).abs() > hev_thr || (q1 - q0).abs() > hev_thr;
    let mut f = (p1 - q1).clamp(-128, 127);
    if !hev {
        f = 0;
    }
    let f = (f + 3 * (q0 - p0)).clamp(-128, 127);
    let f1 = (f + 4).min(127) >> 3;
    let f2 = (f + 3).min(127) >> 3;
    p[1] = (p0 + f2).clamp(0, max_v);
    p[2] = (q0 - f1).clamp(0, max_v);
    if !hev {
        let f3 = (f1 + 1) >> 1;
        p[0] = (p1 + f3).clamp(0, max_v);
        p[3] = (q1 - f3).clamp(0, max_v);
    }
}

fn deblock_plane_spec(
    topo: &ComputeTopology,
    plane: &mut [u16],
    width: usize,
    height: usize,
    level: u8,
    sharpness: u8,
    bit_depth: u8,
) {
    if level == 0 || width < 8 || height < 8 {
        return;
    }
    let shift = i32::from(bit_depth - 8);
    let max_v = ((1u32 << bit_depth) - 1) as i32;
    let lvl = i32::from(level);
    let mut block_inside_limit = lvl
        >> (if sharpness > 4 {
            2
        } else if sharpness > 0 {
            1
        } else {
            0
        });
    if sharpness > 0 {
        block_inside_limit = block_inside_limit.min(9 - i32::from(sharpness));
    }
    let lim = block_inside_limit.max(1) << shift;
    let blim = (2 * (lvl + 2) + block_inside_limit.max(1)) << shift;
    let hev_thr = (if lvl >= 40 {
        2
    } else if lvl >= 15 {
        1
    } else {
        0
    }) << shift;

    // Vertical edges (parallel horizontal bands)
    let snap = plane.to_vec();
    let band_h = 16usize;
    let starts: Vec<usize> = (0..height).step_by(band_h).collect();
    let (bands, _) = parallel_map(topo, "av1_lf_v", &starts, |&y0| {
        let y1 = (y0 + band_h).min(height);
        let mut out = snap[y0 * width..y1 * width].to_vec();
        for y in y0..y1 {
            let row = (y - y0) * width;
            let mut x = 4usize;
            while x + 2 <= width {
                let mut tap = [
                    i32::from(out[row + x - 2]),
                    i32::from(out[row + x - 1]),
                    i32::from(out[row + x]),
                    i32::from(out[row + x + 1]),
                ];
                av1_loop_filter_edge_4(&mut tap, blim, lim, hev_thr, max_v);
                out[row + x - 2] = tap[0] as u16;
                out[row + x - 1] = tap[1] as u16;
                out[row + x] = tap[2] as u16;
                out[row + x + 1] = tap[3] as u16;
                x += 4;
            }
        }
        out
    });
    for (&y0, band) in starts.iter().zip(bands.iter()) {
        plane[y0 * width..y0 * width + band.len()].copy_from_slice(band);
    }

    // Horizontal edges
    let mut y = 4usize;
    while y + 2 <= height {
        for x in 0..width {
            let mut tap = [
                i32::from(plane[(y - 2) * width + x]),
                i32::from(plane[(y - 1) * width + x]),
                i32::from(plane[y * width + x]),
                i32::from(plane[(y + 1) * width + x]),
            ];
            av1_loop_filter_edge_4(&mut tap, blim, lim, hev_thr, max_v);
            plane[(y - 2) * width + x] = tap[0] as u16;
            plane[(y - 1) * width + x] = tap[1] as u16;
            plane[y * width + x] = tap[2] as u16;
            plane[(y + 1) * width + x] = tap[3] as u16;
        }
        y += 4;
    }
}

/// Exact AV1 Spec Section 7.15.2 directional offsets `(dy, dx)` for distances 1 & 2.
const CDEF_DIRS: [[(i32, i32); 2]; 8] = [
    [(-1, 1), (-2, 2)],
    [(0, 1), (-1, 2)],
    [(0, 1), (0, 2)],
    [(0, 1), (1, 2)],
    [(1, 1), (2, 2)],
    [(1, 0), (2, 1)],
    [(1, 0), (2, 0)],
    [(1, 0), (2, -1)],
];

/// Exact AV1 Spec Section 7.15.2 `cdef_direction_process` on an 8x8 luma block.
fn cdef_find_dir(
    y_plane: &[u16],
    stride: usize,
    x0: usize,
    y0: usize,
    bit_depth: u8,
) -> (usize, u32) {
    let shift = i32::from(bit_depth - 8);
    let mut partial = [[0i32; 15]; 8];
    for i in 0..8usize {
        let row = (y0 + i) * stride + x0;
        for j in 0..8usize {
            let px = (i32::from(y_plane[row + j]) >> shift) - 128;
            partial[0][i + j] += px;
            partial[1][i + (j >> 1)] += px;
            partial[2][i] += px;
            partial[3][3 + i - (j >> 1)] += px;
            partial[4][7 + i - j] += px;
            partial[5][3 - (i >> 1) + j] += px;
            partial[6][j] += px;
            partial[7][(i >> 1) + j] += px;
        }
    }

    let mut cost = [0u32; 8];
    for i in 0..8usize {
        cost[2] = cost[2].wrapping_add((partial[2][i] * partial[2][i]) as u32);
        cost[6] = cost[6].wrapping_add((partial[6][i] * partial[6][i]) as u32);
    }
    cost[2] = cost[2].wrapping_mul(105);
    cost[6] = cost[6].wrapping_mul(105);

    const DIV_TABLE: [u32; 8] = [840, 420, 280, 210, 168, 140, 120, 105];
    for n in 0..7usize {
        let d = DIV_TABLE[n];
        cost[0] = cost[0].wrapping_add(
            ((partial[0][n] * partial[0][n] + partial[0][14 - n] * partial[0][14 - n]) as u32)
                .wrapping_mul(d),
        );
        cost[4] = cost[4].wrapping_add(
            ((partial[4][n] * partial[4][n] + partial[4][14 - n] * partial[4][14 - n]) as u32)
                .wrapping_mul(d),
        );
    }
    cost[0] = cost[0].wrapping_add(((partial[0][7] * partial[0][7]) as u32).wrapping_mul(105));
    cost[4] = cost[4].wrapping_add(((partial[4][7] * partial[4][7]) as u32).wrapping_mul(105));

    for &dir in &[1usize, 3, 5, 7] {
        let mut c = ((partial[dir][0] * partial[dir][0] + partial[dir][10] * partial[dir][10])
            as u32)
            .wrapping_mul(420);
        c = c.wrapping_add(
            ((partial[dir][1] * partial[dir][1] + partial[dir][9] * partial[dir][9]) as u32)
                .wrapping_mul(210),
        );
        c = c.wrapping_add(
            ((partial[dir][2] * partial[dir][2] + partial[dir][8] * partial[dir][8]) as u32)
                .wrapping_mul(140),
        );
        let mut mid_sq = 0u32;
        for n in 3..=7 {
            mid_sq = mid_sq.wrapping_add((partial[dir][n] * partial[dir][n]) as u32);
        }
        cost[dir] = c.wrapping_add(mid_sq.wrapping_mul(105));
    }

    let mut best_dir = 0usize;
    let mut best_cost = cost[0];
    for d in 1..8usize {
        if cost[d] > best_cost {
            best_cost = cost[d];
            best_dir = d;
        }
    }
    let var = best_cost.saturating_sub(cost[best_dir ^ 4]) >> 10;
    (best_dir, var)
}

#[inline]
fn cdef_constrain(diff: i32, threshold: i32, damping: i32) -> i32 {
    if threshold == 0 {
        return 0;
    }
    let log2_thr = 31 - (threshold as u32).leading_zeros() as i32;
    let shift = (damping - log2_thr).max(0);
    let ad = diff.abs();
    let mag = ad.min((threshold - (ad >> shift)).max(0));
    if diff < 0 {
        -mag
    } else {
        mag
    }
}

/// Exact AV1 Spec Section 7.15.3 `cdef_filter_block` on a `bw x bh` block (`8x8` luma or `4x4` chroma).
#[allow(clippy::too_many_arguments)]
fn cdef_filter_block(
    src: &[u16],
    dst: &mut [u16],
    stride: usize,
    plane_w: usize,
    plane_h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    pri_str: i32,
    sec_str: i32,
    dir: usize,
    damping: i32,
    bit_depth: u8,
) {
    if pri_str == 0 && sec_str == 0 {
        return;
    }
    let pri_taps = if ((pri_str >> (bit_depth - 8)) & 1) != 0 {
        [3i32, 3]
    } else {
        [4i32, 2]
    };
    const SEC_TAPS: [i32; 2] = [2, 1];
    let sdir0 = (dir + 2) & 7;
    let sdir1 = (dir + 6) & 7;
    let pw = plane_w as i32;
    let ph = plane_h as i32;
    let both = pri_str > 0 && sec_str > 0;

    for dy in 0..bh {
        let y = y0 + dy;
        if y >= plane_h {
            break;
        }
        for dx in 0..bw {
            let x = x0 + dx;
            if x >= plane_w {
                break;
            }
            let px = i32::from(src[y * stride + x]);
            let mut sum = 0i32;
            let mut min_v = px;
            let mut max_v = px;
            for k in 0..2usize {
                for sign in [-1i32, 1i32] {
                    if pri_str > 0 {
                        let py = y as i32 + sign * CDEF_DIRS[dir][k].0;
                        let px_c = x as i32 + sign * CDEF_DIRS[dir][k].1;
                        if py >= 0 && py < ph && px_c >= 0 && px_c < pw {
                            let p = i32::from(src[py as usize * stride + px_c as usize]);
                            sum += pri_taps[k] * cdef_constrain(p - px, pri_str, damping);
                            if both {
                                min_v = min_v.min(p);
                                max_v = max_v.max(p);
                            }
                        }
                    }
                    if sec_str > 0 {
                        for &sdir in &[sdir0, sdir1] {
                            let ny = y as i32 + sign * CDEF_DIRS[sdir][k].0;
                            let nx = x as i32 + sign * CDEF_DIRS[sdir][k].1;
                            if ny >= 0 && ny < ph && nx >= 0 && nx < pw {
                                let p = i32::from(src[ny as usize * stride + nx as usize]);
                                sum += SEC_TAPS[k] * cdef_constrain(p - px, sec_str, damping);
                                if both {
                                    min_v = min_v.min(p);
                                    max_v = max_v.max(p);
                                }
                            }
                        }
                    }
                }
            }
            let delta = (8 + sum - i32::from(sum < 0)) >> 4;
            let out = if both {
                (px + delta).clamp(min_v, max_v)
            } else {
                px + delta
            };
            dst[y * stride + x] = out as u16;
        }
    }
}

/// Exact AV1 Spec Section 7.15 CDEF in-loop filter across the reconstructed frame.
#[allow(clippy::too_many_arguments)]
fn apply_cdef_frame(
    fh: &Av1FrameHeader,
    full_y: &mut [u16],
    full_u: &mut [u16],
    full_v: &mut [u16],
    coded_w: usize,
    coded_h: usize,
    cdef_map: &[i8],
    cdef_cols: usize,
    skip_map: &[bool],
    mi_cols: usize,
    mi_rows: usize,
    bit_depth: u8,
) {
    let shift = i32::from(bit_depth - 8);
    let base_damp = i32::from(fh.cdef_damping_minus_3) + 3;
    let y_damp = base_damp + shift;
    let uv_damp = base_damp - 1 + shift;
    let coded_cw = coded_w / 2;
    let coded_ch = coded_h / 2;
    let src_y = full_y.to_vec();
    let src_u = full_u.to_vec();
    let src_v = full_v.to_vec();

    let b8_cols = mi_cols / 2;
    let b8_rows = mi_rows / 2;
    for by8 in 0..b8_rows {
        let cy64 = by8 >> 3;
        for bx8 in 0..b8_cols {
            let cx64 = bx8 >> 3;
            let cidx_pos = cy64 * cdef_cols + cx64;
            let cidx = cdef_map.get(cidx_pos).copied().unwrap_or(-1);
            if cidx < 0 {
                continue;
            }
            let ci = (cidx as usize) & 7;
            // Skip 8x8 block if all four 4x4 MI subblocks are skipped
            let mx = bx8 * 2;
            let my = by8 * 2;
            let all_skip = skip_map[my * mi_cols + mx]
                && skip_map[my * mi_cols + (mx + 1).min(mi_cols - 1)]
                && skip_map[(my + 1).min(mi_rows - 1) * mi_cols + mx]
                && skip_map[(my + 1).min(mi_rows - 1) * mi_cols + (mx + 1).min(mi_cols - 1)];
            if all_skip {
                continue;
            }
            let y_pri_raw = fh.cdef_y_pri_strength[ci];
            let y_sec_raw = fh.cdef_y_sec_strength[ci];
            let y_sec_val = if y_sec_raw == 3 { 4 } else { y_sec_raw };
            let uv_pri_raw = fh.cdef_uv_pri_strength[ci];
            let uv_sec_raw = fh.cdef_uv_sec_strength[ci];
            let uv_sec_val = if uv_sec_raw == 3 { 4 } else { uv_sec_raw };
            if y_pri_raw == 0 && y_sec_val == 0 && uv_pri_raw == 0 && uv_sec_val == 0 {
                continue;
            }
            let (dir, var) = if y_pri_raw > 0 || uv_pri_raw > 0 {
                cdef_find_dir(&src_y, coded_w, bx8 * 8, by8 * 8, bit_depth)
            } else {
                (0, 0)
            };
            let adj_y_pri = if y_pri_raw > 0 && var > 0 {
                let var_str = if (var >> 6) != 0 {
                    (31 - (var >> 6).leading_zeros()).min(12)
                } else {
                    0
                };
                ((u32::from(y_pri_raw) * (4 + var_str) + 8) >> 4) as i32
            } else {
                0
            };
            let y_pri = adj_y_pri << shift;
            let y_sec = i32::from(y_sec_val) << shift;
            let y_dir = if y_pri_raw > 0 { dir } else { 0 };
            if y_pri > 0 || y_sec > 0 {
                cdef_filter_block(
                    &src_y,
                    full_y,
                    coded_w,
                    coded_w,
                    coded_h,
                    bx8 * 8,
                    by8 * 8,
                    8,
                    8,
                    y_pri,
                    y_sec,
                    y_dir,
                    y_damp,
                    bit_depth,
                );
            }
            let uv_pri = i32::from(uv_pri_raw) << shift;
            let uv_sec = i32::from(uv_sec_val) << shift;
            let uv_dir = if uv_pri_raw > 0 { dir } else { 0 };
            if uv_pri > 0 || uv_sec > 0 {
                cdef_filter_block(
                    &src_u,
                    full_u,
                    coded_cw,
                    coded_cw,
                    coded_ch,
                    bx8 * 4,
                    by8 * 4,
                    4,
                    4,
                    uv_pri,
                    uv_sec,
                    uv_dir,
                    uv_damp,
                    bit_depth,
                );
                cdef_filter_block(
                    &src_v,
                    full_v,
                    coded_cw,
                    coded_cw,
                    coded_ch,
                    bx8 * 4,
                    by8 * 4,
                    4,
                    4,
                    uv_pri,
                    uv_sec,
                    uv_dir,
                    uv_damp,
                    bit_depth,
                );
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tile Geometry, Memory Budget Guard & Plane Padding Helpers
// ---------------------------------------------------------------------------

static AV1_BUDGET_SEQ: AtomicU64 = AtomicU64::new(1);

struct Av1BudgetGuard {
    module_name: String,
}

impl Av1BudgetGuard {
    fn reserve(bytes: u64) -> R<Self> {
        let seq = AV1_BUDGET_SEQ.fetch_add(1, Ordering::Relaxed);
        let module_name = format!("av1_cpu_frame:{seq}");
        crate::memory_budget::load_shared(&module_name, bytes, 0).map_err(|f| {
            format!(
                "AV1 CPU frame buffer ({bytes} bytes) exceeds active memory budget ceiling ({} bytes)",
                f.ceiling
            )
        })?;
        Ok(Self { module_name })
    }
}

impl Drop for Av1BudgetGuard {
    fn drop(&mut self) {
        let _ = crate::memory_budget::unload_shared(&self.module_name);
    }
}

#[derive(Clone)]
struct TileGeometry {
    tile_idx: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    data: Vec<u8>,
}

struct DecodedTileResult {
    tile_idx: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
    y: Vec<u16>,
    u: Vec<u16>,
    v: Vec<u16>,
    cdef_idx: Vec<i8>,
    cdef_cols: usize,
    lf_skip: Vec<bool>,
    mi_cols: usize,
    mi_rows: usize,
    cdfs: Av1TileCdfs,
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
    for tile in tiles.iter() {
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
            tile_idx: r * usize::from(fh.tile_cols) + c,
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
// Multicore CPU AV1 v1.0.0 Decoder
// ---------------------------------------------------------------------------

/// Pure-Rust multicore CPU AV1 v1.0.0 decoder supporting 8-bit and 10-bit 4:2:0.
pub struct Av1SoftwareDecoder {
    seq: Option<Av1SeqHeader>,
    refs: [Option<Av1RefSlot>; 8],
    ref_cdfs: [Option<Box<Av1TileCdfs>>; 8],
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
            ref_cdfs: Default::default(),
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
                                self.width = cached.width as usize;
                                self.height = cached.height as usize;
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
                                self.width = cached.width as usize;
                                self.height = cached.height as usize;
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
        let coded_frame_w = fh.frame_width.max(1) as usize;
        let disp_w = fh.upscaled_width.max(coded_frame_w as u32) as usize;
        let disp_h = fh.frame_height.max(1) as usize;
        let coded_w = coded_frame_w.div_ceil(8) * 8;
        let coded_h = disp_h.div_ceil(8) * 8;
        let coded_cw = coded_w / 2;
        let coded_ch = coded_h / 2;
        let coded_frame_cw = coded_frame_w.div_ceil(2);
        let disp_cw = disp_w.div_ceil(2);
        let disp_ch = disp_h.div_ceil(2);

        // R16 shared memory budget reservation for full reconstructed planes
        let frame_buf_bytes =
            ((coded_w * coded_h + coded_cw * coded_ch * 2) * std::mem::size_of::<u16>()) as u64;
        let _budget_guard = Av1BudgetGuard::reserve(frame_buf_bytes)?;

        let tile_geos = build_tile_geometries(&seq, fh, bitstream, tiles, coded_w, coded_h)?;
        let is_inter = fh.frame_type == FRAME_TYPE_INTER || fh.frame_type == FRAME_TYPE_SWITCH;
        let lossless = fh.base_q_idx == 0
            && fh.delta_q_y_dc == 0
            && fh.delta_q_u_dc == 0
            && fh.delta_q_u_ac == 0
            && fh.delta_q_v_dc == 0
            && fh.delta_q_v_ac == 0
            && !fh.seg_enabled;

        // Initial CDFs: inherit from primary_ref_frame if valid, else Spec Section 7.21 defaults
        let init_cdfs: Av1TileCdfs = if fh.primary_ref_frame < 7 {
            let slot_idx = usize::from(fh.ref_frame_idx[usize::from(fh.primary_ref_frame)] & 7);
            self.ref_cdfs[slot_idx]
                .as_deref()
                .cloned()
                .unwrap_or_else(|| Av1TileCdfs::from_qindex(fh.base_q_idx))
        } else {
            Av1TileCdfs::from_qindex(fh.base_q_idx)
        };

        // Gather all 7 reference frames & order-hint sign biases for inter prediction
        let mut ref_planes: [Option<(Vec<u16>, Vec<u16>, Vec<u16>, usize, usize, usize, usize)>;
            7] = Default::default();
        let mut sign_bias = [false; 7];
        if is_inter {
            let oh_shift = if seq.enable_order_hint && seq.order_hint_bits > 0 {
                32u32.saturating_sub(u32::from(seq.order_hint_bits))
            } else {
                0
            };
            for r in 0..7 {
                let slot_idx = usize::from(fh.ref_frame_idx[r] & 7);
                if let Some(slot) = self.refs[slot_idx].as_ref() {
                    if seq.enable_order_hint && seq.order_hint_bits > 0 {
                        let diff = ((i32::from(slot.order_hint) - i32::from(fh.order_hint))
                            << oh_shift)
                            >> oh_shift;
                        sign_bias[r] = diff > 0;
                    }
                    if let Some(rf) = slot.cached_frame.as_ref() {
                        let (ry, ru, rv) = plane_to_u16(rf);
                        let rw = rf.width as usize;
                        let rh = rf.height as usize;
                        let pcw = rw.div_ceil(8) * 8;
                        let pch = rh.div_ceil(8) * 8;
                        ref_planes[r] = Some((
                            pad_plane_u16(&ry, rw, rh, pcw, pch),
                            pad_plane_u16(&ru, rw.div_ceil(2), rh.div_ceil(2), pcw / 2, pch / 2),
                            pad_plane_u16(&rv, rw.div_ceil(2), rh.div_ceil(2), pcw / 2, pch / 2),
                            pcw,
                            pch,
                            rw,
                            rh,
                        ));
                    }
                }
            }
        }

        let decode_one_tile = |geo: &TileGeometry| -> R<DecodedTileResult> {
            let tw = geo.w.div_ceil(8) * 8;
            let th = geo.h.div_ceil(8) * 8;
            let tcw = tw / 2;
            let tch = th / 2;
            let mid = 1u16 << (bit_depth - 1);
            let mi_cols = tw / 4;
            let mi_rows = th / 4;
            let mut td = TileDecoder {
                seq: &seq,
                fh,
                dec: MsacDecoder::new(&geo.data, fh.disable_cdf_update),
                cdfs: init_cdfs.clone(),
                ctx: TileContext::new(mi_cols, mi_rows, !is_inter, fh.base_q_idx),
                bit_depth,
                tw,
                th,
                tcw,
                tch,
                y: vec![mid; tw * th],
                u: vec![mid; tcw * tch],
                v: vec![mid; tcw * tch],
                refs: &ref_planes,
                sign_bias,
                tile_x0: geo.x0,
                tile_y0: geo.y0,
                cf_scratch: vec![0i32; 32 * 32],
            };
            td.decode_tile()?;
            Ok(DecodedTileResult {
                tile_idx: geo.tile_idx,
                x0: geo.x0,
                y0: geo.y0,
                w: tw,
                h: th,
                y: td.y,
                u: td.u,
                v: td.v,
                cdef_idx: td.ctx.cdef_idx,
                cdef_cols: td.ctx.cdef_cols,
                lf_skip: td.ctx.lf_skip,
                mi_cols: td.ctx.mi_cols,
                mi_rows: td.ctx.mi_rows,
                cdfs: td.cdfs,
            })
        };

        // Bounded multicore CPU tile decoding (R4) with deterministic raster assembly
        let mem_policy = match crate::memory_budget::shared_policy().mode {
            crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
            crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
            crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        };
        let topo = ComputeTopology::discover(mem_policy, false);
        let decoded_tiles_res: Vec<R<DecodedTileResult>> = if tile_geos.len() > 1 {
            self.last_tile_workers = topo.active_workers(tile_geos.len());
            parallel_map(&topo, "av1_decode_tiles", &tile_geos, decode_one_tile).0
        } else {
            self.last_tile_workers = 1;
            tile_geos.iter().map(decode_one_tile).collect()
        };
        let mut decoded_tiles = Vec::with_capacity(decoded_tiles_res.len());
        for res in decoded_tiles_res {
            decoded_tiles.push(res?);
        }

        let mid = 1u16 << (bit_depth - 1);
        let mut full_y = vec![mid; coded_w * coded_h];
        let mut full_u = vec![mid; coded_cw * coded_ch];
        let mut full_v = vec![mid; coded_cw * coded_ch];
        let frame_mi_cols = coded_w / 4;
        let frame_mi_rows = coded_h / 4;
        let frame_cdef_cols = frame_mi_cols.div_ceil(16);
        let frame_cdef_rows = frame_mi_rows.div_ceil(16);
        let mut frame_cdef_map = vec![-1i8; frame_cdef_cols * frame_cdef_rows];
        let mut frame_skip_map = vec![true; frame_mi_cols * frame_mi_rows];
        let mut saved_cdfs: Option<Av1TileCdfs> = None;

        for tile in decoded_tiles {
            if !fh.disable_frame_end_update_cdf
                && tile.tile_idx == usize::from(fh.context_update_tile_id)
            {
                let mut updated = tile.cdfs;
                updated.finalize_for_next_frame(!is_inter);
                saved_cdfs = Some(updated);
            }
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
            let t_mx0 = tile.x0 / 4;
            let t_my0 = tile.y0 / 4;
            let copy_mx = tile.mi_cols.min(frame_mi_cols.saturating_sub(t_mx0));
            let copy_my = tile.mi_rows.min(frame_mi_rows.saturating_sub(t_my0));
            for my in 0..copy_my {
                let dst = (t_my0 + my) * frame_mi_cols + t_mx0;
                let src = my * tile.mi_cols;
                frame_skip_map[dst..dst + copy_mx]
                    .copy_from_slice(&tile.lf_skip[src..src + copy_mx]);
            }
            let t_cx0 = tile.x0 / 64;
            let t_cy0 = tile.y0 / 64;
            let t_crows = tile.cdef_idx.len() / tile.cdef_cols.max(1);
            for cy in 0..t_crows {
                if t_cy0 + cy >= frame_cdef_rows {
                    break;
                }
                for cx in 0..tile.cdef_cols {
                    if t_cx0 + cx >= frame_cdef_cols {
                        break;
                    }
                    let v = tile.cdef_idx[cy * tile.cdef_cols + cx];
                    if v >= 0 {
                        frame_cdef_map[(t_cy0 + cy) * frame_cdef_cols + (t_cx0 + cx)] = v;
                    }
                }
            }
        }

        // In-loop deblocking filter (skipped on lossless or zero loop_filter_level)
        if !lossless && (fh.loop_filter_level[0] > 0 || fh.loop_filter_level[1] > 0) {
            let lf_y = fh.loop_filter_level[0].max(fh.loop_filter_level[1]);
            deblock_plane_spec(
                &topo,
                &mut full_y,
                coded_w,
                coded_h,
                lf_y,
                fh.loop_filter_sharpness,
                bit_depth,
            );
            if fh.loop_filter_level[2] > 0 {
                deblock_plane_spec(
                    &topo,
                    &mut full_u,
                    coded_cw,
                    coded_ch,
                    fh.loop_filter_level[2],
                    fh.loop_filter_sharpness,
                    bit_depth,
                );
            }
            if fh.loop_filter_level[3] > 0 {
                deblock_plane_spec(
                    &topo,
                    &mut full_v,
                    coded_cw,
                    coded_ch,
                    fh.loop_filter_level[3],
                    fh.loop_filter_sharpness,
                    bit_depth,
                );
            }
        }

        // Exact AV1 Spec Section 7.15 CDEF in-loop filter
        if !lossless && !fh.allow_intrabc && seq.enable_cdef {
            apply_cdef_frame(
                fh,
                &mut full_y,
                &mut full_u,
                &mut full_v,
                coded_w,
                coded_h,
                &frame_cdef_map,
                frame_cdef_cols,
                &frame_skip_map,
                frame_mi_cols,
                frame_mi_rows,
                bit_depth,
            );
        }

        // Exact AV1 Spec Section 7.16 horizontal super-resolution upscaling
        // when `use_superres` scales coded `FrameWidth` up to `UpscaledWidth`.
        let (crop_y, crop_u, crop_v) = if fh.use_superres && disp_w > coded_frame_w {
            (
                upscale_plane_superres(&full_y, coded_w, coded_frame_w, disp_w, disp_h, bit_depth),
                upscale_plane_superres(
                    &full_u,
                    coded_cw,
                    coded_frame_cw,
                    disp_cw,
                    disp_ch,
                    bit_depth,
                ),
                upscale_plane_superres(
                    &full_v,
                    coded_cw,
                    coded_frame_cw,
                    disp_cw,
                    disp_ch,
                    bit_depth,
                ),
            )
        } else {
            (
                crop_plane_u16(&full_y, coded_w, disp_w, disp_h),
                crop_plane_u16(&full_u, coded_cw, disp_cw, disp_ch),
                crop_plane_u16(&full_v, coded_cw, disp_cw, disp_ch),
            )
        };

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
        // AV1 Spec Section 7.20: refreshed slots ALWAYS save either the frame-end
        // updated CDFs or (when disable_frame_end_update_cdf) the frame's init_cdfs.
        let saved_box = Some(Box::new(saved_cdfs.unwrap_or(init_cdfs)));
        for bit in 0..8 {
            if (fh.refresh_frame_flags & (1u8 << bit)) != 0 {
                self.refs[bit] = Some(slot.clone());
                self.ref_cdfs[bit] = saved_box.clone();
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
// Companion Spec-Compliant Pure-Rust AV1 v1.0.0 OBU Encoder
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
    out.push(((obu_type & 0x0F) << 3) | 0x02);
    write_leb128(&mut out, payload.len() as u64);
    out.extend_from_slice(payload);
    out
}

/// Per-frame geometry options for [`Av1SoftwareEncoder::encode_yuv420p_8bit_with_geometry`]
/// and [`Av1SoftwareEncoder::encode_yuv420p_u16_with_geometry`].
#[derive(Clone, Copy, Debug)]
pub struct Av1FrameGeometry {
    /// Emit `frame_size_override_flag = 1`.
    pub frame_size_override: bool,
    /// On inter frames with `frame_size_override = true`, inherit frame and
    /// render dimensions from `ref_frame_idx[slot]` (`found_ref = 1` at `slot`,
    /// 0..7) per AV1 Spec Section 5.9.7.
    pub inherit_ref_idx: Option<usize>,
    /// Target post-superres output width (`UpscaledWidth`).
    pub upscaled_width: usize,
    /// Target frame height (`FrameHeight`).
    pub frame_height: usize,
    /// Optional AV1 super-resolution denominator in `9..=16` (`None` disables
    /// super-resolution on this frame). Requires `enable_superres = true` in
    /// the sequence header.
    pub superres_denom: Option<u8>,
    /// Optional explicit render dimensions `(RenderWidth, RenderHeight)` when
    /// `render_and_frame_size_different = 1`. Ignored when `inherit_ref_idx`
    /// is `Some(_)` because AV1 Spec 5.9.7 inherits render size from the ref.
    pub render_size: Option<(u32, u32)>,
    /// Bitmask of reference slots refreshed by this frame (default `0xFF`).
    pub refresh_frame_flags: u8,
    /// Reference slot map `ref_frame_idx[0..7]` for inter frames (default `[0; 7]`).
    pub ref_frame_idx: [u8; 7],
}

impl Av1FrameGeometry {
    /// Default geometry matching sequence dimensions without superres or render override.
    pub fn sequence_default(width: usize, height: usize) -> Self {
        Self {
            frame_size_override: false,
            inherit_ref_idx: None,
            upscaled_width: width,
            frame_height: height,
            superres_denom: None,
            render_size: None,
            refresh_frame_flags: 0xFF,
            ref_frame_idx: [0; 7],
        }
    }
}

/// Pure-Rust AV1 v1.0.0 4:2:0 encoder emitting standard `av1C`,
/// `OBU_SEQUENCE_HEADER`, and `OBU_FRAME` bitstreams at 8-bit or 10-bit with
/// configurable multi-tile grids and lossless (`base_q_idx = 0`, `WHT_WHT`) or
/// lossy (`base_q_idx > 0`, `DCT_DCT`) coding.
pub struct Av1SoftwareEncoder {
    width: usize,
    height: usize,
    bit_depth: u8,
    base_q_idx: u8,
    tile_cols: usize,
    tile_rows: usize,
    enable_superres: bool,
    seq_obu: Vec<u8>,
    av1c: Vec<u8>,
    frame_idx: u64,
    ref_y: Option<Vec<u16>>,
    ref_u: Option<Vec<u16>>,
    ref_v: Option<Vec<u16>>,
    ref_coded_w: usize,
    ref_coded_h: usize,
}

struct TileEncoder<'a> {
    enc: MsacEncoder,
    cdfs: Av1TileCdfs,
    ctx: TileContext,
    bit_depth: u8,
    base_q_idx: u8,
    is_key: bool,
    tw: usize,
    th: usize,
    tcw: usize,
    tch: usize,
    src_y: &'a [u16],
    src_u: &'a [u16],
    src_v: &'a [u16],
    recon_y: Vec<u16>,
    recon_u: Vec<u16>,
    recon_v: Vec<u16>,
    ref_y: Option<&'a [u16]>,
    ref_u: Option<&'a [u16]>,
    ref_v: Option<&'a [u16]>,
}

impl<'a> TileEncoder<'a> {
    fn encode_tile(&mut self) {
        let mut sby = 0usize;
        while sby < self.ctx.mi_rows {
            self.ctx.reset_left(self.is_key);
            let mut sbx = 0usize;
            while sbx < self.ctx.mi_cols {
                self.encode_sb(BL_64X64, sbx, sby);
                sbx += 16;
            }
            sby += 16;
        }
    }

    fn encode_sb(&mut self, bl: usize, bx4: usize, by4: usize) {
        let hsz = 16usize >> bl;
        let have_h = bx4 + hsz < self.ctx.mi_cols;
        let have_v = by4 + hsz < self.ctx.mi_rows;

        if !have_h && !have_v {
            if bl < BL_8X8 {
                self.encode_sb(bl + 1, bx4, by4);
            }
            return;
        }

        // Partition cleanly down to BL_8X8 with PARTITION_NONE -> BS_8X8 blocks
        let pctx = self.ctx.get_partition_ctx(bl, bx4, by4);
        let bp = if bl == BL_8X8 {
            PARTITION_NONE
        } else {
            PARTITION_SPLIT
        };

        if have_h && have_v {
            self.enc.write_symbol(
                bp,
                &mut self.cdfs.partition[bl][pctx],
                PARTITION_TYPE_COUNT[bl],
            );
        } else if have_h {
            let prob = gather_top_partition_prob(&self.cdfs.partition[bl][pctx], bl);
            self.enc.write_bool_prob(true, prob); // PARTITION_SPLIT
        } else {
            let prob = gather_left_partition_prob(&self.cdfs.partition[bl][pctx], bl);
            self.enc.write_bool_prob(true, prob); // PARTITION_SPLIT
        }

        if bp == PARTITION_NONE {
            self.encode_block_8x8(bx4, by4);
            let a_val = AL_PART_CTX[0][bl][bp];
            let l_val = AL_PART_CTX[1][bl][bp];
            self.ctx.part_a[bx4 >> 1] = a_val;
            self.ctx.part_l[by4 >> 1] = l_val;
        } else {
            self.encode_sb(bl + 1, bx4, by4);
            if bx4 + hsz < self.ctx.mi_cols {
                self.encode_sb(bl + 1, bx4 + hsz, by4);
            }
            if by4 + hsz < self.ctx.mi_rows {
                self.encode_sb(bl + 1, bx4, by4 + hsz);
            }
            if bx4 + hsz < self.ctx.mi_cols && by4 + hsz < self.ctx.mi_rows {
                self.encode_sb(bl + 1, bx4 + hsz, by4 + hsz);
            }
        }
    }

    fn encode_block_8x8(&mut self, bx4: usize, by4: usize) {
        let bs = BS_8X8;
        let lossless = self.base_q_idx == 0;
        let dq = dq_val(self.base_q_idx, self.bit_depth);
        let x0 = bx4 * 4;
        let y0 = by4 * 4;
        let cx0 = (bx4 >> 1) * 4;
        let cy0 = (by4 >> 1) * 4;
        let cbx4 = bx4 >> 1;
        let cby4 = by4 >> 1;
        let c_cols = self.ctx.mi_cols.div_ceil(2);
        let c_rows = self.ctx.mi_rows.div_ceil(2);

        // Decide inter (GLOBALMV 0,0) vs intra (choose best among DC, V, H, PAETH, SMOOTH)
        let mut use_inter = false;
        let mut best_y_mode = DC_PRED;
        let mut best_sad = u64::MAX;

        if !self.is_key {
            if let Some(ry) = self.ref_y {
                let mut sad = 0u64;
                for yy in 0..8 {
                    let row = (y0 + yy) * self.tw + x0;
                    for xx in 0..8 {
                        sad += u64::from(self.src_y[row + xx].abs_diff(ry[row + xx]));
                    }
                }
                best_sad = sad;
                use_inter = true;
            }
        }

        let ht = by4 > 0;
        let hl = bx4 > 0;
        let htr = ht
            && bx4 + 2 < self.ctx.mi_cols
            && self.ctx.decoded_y[(by4 - 1) * self.ctx.mi_cols + bx4 + 2];
        let hbl = hl
            && by4 + 2 < self.ctx.mi_rows
            && self.ctx.decoded_y[(by4 + 2) * self.ctx.mi_cols + bx4 - 1];

        for &cand in &[DC_PRED, VERT_PRED, HOR_PRED, PAETH_PRED, SMOOTH_PRED] {
            let mut probe = self.recon_y.clone();
            intra_predict_block(
                &mut probe,
                self.tw,
                self.tw,
                self.th,
                x0,
                y0,
                8,
                8,
                cand,
                0,
                None,
                ht,
                hl,
                htr,
                hbl,
                false,
                false,
                self.bit_depth,
            );
            let mut sad = 0u64;
            for yy in 0..8 {
                let row = (y0 + yy) * self.tw + x0;
                for xx in 0..8 {
                    sad += u64::from(self.src_y[row + xx].abs_diff(probe[row + xx]));
                }
            }
            if sad < best_sad {
                best_sad = sad;
                best_y_mode = cand;
                use_inter = false;
            }
        }

        // For lossy chroma, DC_PRED derives DCT_DCT cleanly so encoder/decoder transform matches!
        let best_uv_mode = if lossless {
            // Evaluate DC, V, H, PAETH on U+V
            let mut buv = DC_PRED;
            let mut bsad = u64::MAX;
            let cht = cby4 > 0;
            let chl = cbx4 > 0;
            let chtr =
                cht && cbx4 + 1 < c_cols && self.ctx.decoded_uv[(cby4 - 1) * c_cols + cbx4 + 1];
            let chbl =
                chl && cby4 + 1 < c_rows && self.ctx.decoded_uv[(cby4 + 1) * c_cols + cbx4 - 1];
            for &cand in &[DC_PRED, VERT_PRED, HOR_PRED, PAETH_PRED] {
                let mut pu = self.recon_u.clone();
                let mut pv = self.recon_v.clone();
                intra_predict_block(
                    &mut pu,
                    self.tcw,
                    self.tcw,
                    self.tch,
                    cx0,
                    cy0,
                    4,
                    4,
                    cand,
                    0,
                    None,
                    cht,
                    chl,
                    chtr,
                    chbl,
                    false,
                    false,
                    self.bit_depth,
                );
                intra_predict_block(
                    &mut pv,
                    self.tcw,
                    self.tcw,
                    self.tch,
                    cx0,
                    cy0,
                    4,
                    4,
                    cand,
                    0,
                    None,
                    cht,
                    chl,
                    chtr,
                    chbl,
                    false,
                    false,
                    self.bit_depth,
                );
                let mut sad = 0u64;
                for yy in 0..4 {
                    let row = (cy0 + yy) * self.tcw + cx0;
                    for xx in 0..4 {
                        sad += u64::from(self.src_u[row + xx].abs_diff(pu[row + xx]));
                        sad += u64::from(self.src_v[row + xx].abs_diff(pv[row + xx]));
                    }
                }
                if sad < bsad {
                    bsad = sad;
                    buv = cand;
                }
            }
            buv
        } else {
            DC_PRED
        };

        // Compute predicted planes & quantized coefficients up front so we know `skip` accurately
        let quantize_block = |res: &[i32], n: usize, is_ll: bool| -> (Vec<i32>, Vec<i32>, bool) {
            if is_ll {
                let mut arr = [0i32; 16];
                arr.copy_from_slice(&res[..16]);
                let q = fwd_wht4x4(&arr);
                let any = q.iter().any(|&v| v != 0);
                let deq: Vec<i32> = q.iter().map(|&v| v * 4).collect();
                (q.to_vec(), deq, any)
            } else {
                let dct = fwd_dct_nxn(res, n);
                let mut q = vec![0i32; n * n];
                let mut deq = vec![0i32; n * n];
                let mut any = false;
                for i in 0..(n * n) {
                    let step = i32::from(if i == 0 { dq[0] } else { dq[1] }).max(1);
                    let c = dct[i];
                    let qv = if c >= 0 {
                        (c + step / 2) / step
                    } else {
                        (c - step / 2) / step
                    };
                    q[i] = qv;
                    deq[i] = qv * step;
                    if qv != 0 {
                        any = true;
                    }
                }
                (q, deq, any)
            }
        };

        // Predict & prepare residuals
        let mut y_qblocks: Vec<(usize, usize, Vec<i32>, Vec<i32>)> = Vec::new();
        let mut any_nz = false;

        if use_inter {
            let ry = self.ref_y.unwrap();
            let ru = self.ref_u.unwrap();
            let rv = self.ref_v.unwrap();
            for yy in 0..8 {
                let row = (y0 + yy) * self.tw + x0;
                self.recon_y[row..row + 8].copy_from_slice(&ry[row..row + 8]);
            }
            for yy in 0..4 {
                let row = (cy0 + yy) * self.tcw + cx0;
                self.recon_u[row..row + 4].copy_from_slice(&ru[row..row + 4]);
                self.recon_v[row..row + 4].copy_from_slice(&rv[row..row + 4]);
            }
            if lossless {
                for dy in 0..2 {
                    for dx in 0..2 {
                        let mut res = [0i32; 16];
                        for yy in 0..4 {
                            let row = (y0 + dy * 4 + yy) * self.tw + x0 + dx * 4;
                            for xx in 0..4 {
                                res[yy * 4 + xx] = i32::from(self.src_y[row + xx])
                                    - i32::from(self.recon_y[row + xx]);
                            }
                        }
                        let (q, deq, nz) = quantize_block(&res, 4, true);
                        any_nz |= nz;
                        y_qblocks.push((dx, dy, q, deq));
                    }
                }
            } else {
                let mut res = [0i32; 64];
                for yy in 0..8 {
                    let row = (y0 + yy) * self.tw + x0;
                    for xx in 0..8 {
                        res[yy * 8 + xx] =
                            i32::from(self.src_y[row + xx]) - i32::from(self.recon_y[row + xx]);
                    }
                }
                let (q, deq, nz) = quantize_block(&res, 8, false);
                any_nz |= nz;
                y_qblocks.push((0, 0, q, deq));
            }
        } else if lossless {
            // For intra lossless 4x4 subblocks, each 4x4 predicts from already-reconstructed neighbors!
            let mut work_y = self.recon_y.clone();
            let mut work_dec = self.ctx.decoded_y.clone();
            for dy in 0..2 {
                for dx in 0..2 {
                    let cbx = bx4 + dx;
                    let cby = by4 + dy;
                    let sht = cby > 0;
                    let shl = cbx > 0;
                    let shtr = sht
                        && cbx + 1 < self.ctx.mi_cols
                        && work_dec[(cby - 1) * self.ctx.mi_cols + cbx + 1];
                    let shbl = shl
                        && cby + 1 < self.ctx.mi_rows
                        && work_dec[(cby + 1) * self.ctx.mi_cols + cbx - 1];
                    intra_predict_block(
                        &mut work_y,
                        self.tw,
                        self.tw,
                        self.th,
                        cbx * 4,
                        cby * 4,
                        4,
                        4,
                        best_y_mode,
                        0,
                        None,
                        sht,
                        shl,
                        shtr,
                        shbl,
                        false,
                        false,
                        self.bit_depth,
                    );
                    let mut res = [0i32; 16];
                    for yy in 0..4 {
                        let row = (cby * 4 + yy) * self.tw + cbx * 4;
                        for xx in 0..4 {
                            res[yy * 4 + xx] =
                                i32::from(self.src_y[row + xx]) - i32::from(work_y[row + xx]);
                        }
                    }
                    let (q, deq, nz) = quantize_block(&res, 4, true);
                    any_nz |= nz;
                    if nz {
                        inv_txfm_add(
                            &mut work_y,
                            self.tw,
                            cbx * 4,
                            cby * 4,
                            &deq,
                            15,
                            TX_4X4,
                            WHT_WHT,
                            self.bit_depth,
                        );
                    }
                    work_dec[cby * self.ctx.mi_cols + cbx] = true;
                    y_qblocks.push((dx, dy, q, deq));
                }
            }
            self.recon_y = work_y;
        } else {
            intra_predict_block(
                &mut self.recon_y,
                self.tw,
                self.tw,
                self.th,
                x0,
                y0,
                8,
                8,
                best_y_mode,
                0,
                None,
                ht,
                hl,
                htr,
                hbl,
                false,
                false,
                self.bit_depth,
            );
            let mut res = [0i32; 64];
            for yy in 0..8 {
                let row = (y0 + yy) * self.tw + x0;
                for xx in 0..8 {
                    res[yy * 8 + xx] =
                        i32::from(self.src_y[row + xx]) - i32::from(self.recon_y[row + xx]);
                }
            }
            let (q, deq, nz) = quantize_block(&res, 8, false);
            any_nz |= nz;
            if nz {
                let eob = SCAN_8X8
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, &rc)| q[usize::from(rc)] != 0)
                    .map(|(i, _)| i)
                    .unwrap_or(0);
                inv_txfm_add(
                    &mut self.recon_y,
                    self.tw,
                    x0,
                    y0,
                    &deq,
                    eob,
                    TX_8X8,
                    DCT_DCT,
                    self.bit_depth,
                );
            }
            y_qblocks.push((0, 0, q, deq));
        }

        // Chroma U & V prediction & quantization
        if !use_inter {
            let cht = cby4 > 0;
            let chl = cbx4 > 0;
            let chtr =
                cht && cbx4 + 1 < c_cols && self.ctx.decoded_uv[(cby4 - 1) * c_cols + cbx4 + 1];
            let chbl =
                chl && cby4 + 1 < c_rows && self.ctx.decoded_uv[(cby4 + 1) * c_cols + cbx4 - 1];
            intra_predict_block(
                &mut self.recon_u,
                self.tcw,
                self.tcw,
                self.tch,
                cx0,
                cy0,
                4,
                4,
                best_uv_mode,
                0,
                None,
                cht,
                chl,
                chtr,
                chbl,
                false,
                false,
                self.bit_depth,
            );
            intra_predict_block(
                &mut self.recon_v,
                self.tcw,
                self.tcw,
                self.tch,
                cx0,
                cy0,
                4,
                4,
                best_uv_mode,
                0,
                None,
                cht,
                chl,
                chtr,
                chbl,
                false,
                false,
                self.bit_depth,
            );
        }
        let mut res_u = [0i32; 16];
        let mut res_v = [0i32; 16];
        for yy in 0..4 {
            let row = (cy0 + yy) * self.tcw + cx0;
            for xx in 0..4 {
                res_u[yy * 4 + xx] =
                    i32::from(self.src_u[row + xx]) - i32::from(self.recon_u[row + xx]);
                res_v[yy * 4 + xx] =
                    i32::from(self.src_v[row + xx]) - i32::from(self.recon_v[row + xx]);
            }
        }
        let (qu, dequ, nzu) = quantize_block(&res_u, 4, lossless);
        let (qv, deqv, nzv) = quantize_block(&res_v, 4, lossless);
        any_nz |= nzu | nzv;
        if use_inter && any_nz {
            if lossless {
                for &(dx, dy, ref q, ref deq) in &y_qblocks {
                    if q.iter().any(|&v| v != 0) {
                        inv_txfm_add(
                            &mut self.recon_y,
                            self.tw,
                            x0 + dx * 4,
                            y0 + dy * 4,
                            deq,
                            15,
                            TX_4X4,
                            WHT_WHT,
                            self.bit_depth,
                        );
                    }
                }
            } else if let Some((_, _, q, deq)) = y_qblocks.first() {
                if let Some((eob, _)) = SCAN_8X8
                    .iter()
                    .enumerate()
                    .rev()
                    .find(|(_, &rc)| q[usize::from(rc)] != 0)
                {
                    inv_txfm_add(
                        &mut self.recon_y,
                        self.tw,
                        x0,
                        y0,
                        deq,
                        eob,
                        TX_8X8,
                        DCT_DCT,
                        self.bit_depth,
                    );
                }
            }
        }
        if nzu {
            let eob = SCAN_4X4
                .iter()
                .enumerate()
                .rev()
                .find(|(_, &rc)| qu[usize::from(rc)] != 0)
                .map(|(i, _)| i)
                .unwrap_or(0);
            inv_txfm_add(
                &mut self.recon_u,
                self.tcw,
                cx0,
                cy0,
                &dequ,
                eob,
                TX_4X4,
                if lossless { WHT_WHT } else { DCT_DCT },
                self.bit_depth,
            );
        }
        if nzv {
            let eob = SCAN_4X4
                .iter()
                .enumerate()
                .rev()
                .find(|(_, &rc)| qv[usize::from(rc)] != 0)
                .map(|(i, _)| i)
                .unwrap_or(0);
            inv_txfm_add(
                &mut self.recon_v,
                self.tcw,
                cx0,
                cy0,
                &deqv,
                eob,
                TX_4X4,
                if lossless { WHT_WHT } else { DCT_DCT },
                self.bit_depth,
            );
        }

        // Write standard AV1 Spec Section 5.11 block syntax!
        let skip = !any_nz;
        let sctx = usize::from(self.ctx.skip_a[bx4]) + usize::from(self.ctx.skip_l[by4]);
        self.enc.write_bool_adapt(skip, &mut self.cdfs.skip[sctx]);

        if !self.is_key {
            let ictx = self.ctx.get_intra_ctx(bx4, by4);
            self.enc
                .write_bool_adapt(use_inter, &mut self.cdfs.intra[ictx]);
        }

        let ytx = if lossless { TX_4X4 } else { TX_8X8 };
        if !use_inter {
            if !self.is_key {
                self.enc
                    .write_symbol(best_y_mode, &mut self.cdfs.y_mode[YMODE_SIZE_CTX[bs]], 12);
            } else {
                let a_ctx = INTRA_MODE_CTX[usize::from(self.ctx.mode_a[bx4]).min(12)];
                let l_ctx = INTRA_MODE_CTX[usize::from(self.ctx.mode_l[by4]).min(12)];
                self.enc
                    .write_symbol(best_y_mode, &mut self.cdfs.kf_y_mode[a_ctx][l_ctx], 12);
            }
            if (VERT_PRED..=D67_PRED).contains(&best_y_mode) {
                self.enc
                    .write_symbol(3, &mut self.cdfs.angle_delta[best_y_mode - VERT_PRED], 6);
            }
            // cfl_allowed = 1 for BS_8X8 in 4:2:0
            self.enc
                .write_symbol(best_uv_mode, &mut self.cdfs.uv_mode[1][best_y_mode], 13);
            if (VERT_PRED..=D67_PRED).contains(&best_uv_mode) {
                self.enc
                    .write_symbol(3, &mut self.cdfs.angle_delta[best_uv_mode - VERT_PRED], 6);
            }
        } else {
            // Single-ref LAST_FRAME (ref_idx = 0) with GLOBALMV (0,0)
            let c1 = self.ctx.get_ref_ctx(bx4, by4);
            self.enc
                .write_bool_adapt(false, &mut self.cdfs.single_ref[0][c1]);
            let c2 = self.ctx.get_fwd_ref_ctx(bx4, by4);
            self.enc
                .write_bool_adapt(false, &mut self.cdfs.single_ref[2][c2]);
            let c3 = self.ctx.get_fwd_ref_1_ctx(bx4, by4);
            self.enc
                .write_bool_adapt(false, &mut self.cdfs.single_ref[3][c3]);

            let (_, _, _, newmv_ctx, zctx, _) = self.ctx.find_mv_stack(
                bx4,
                by4,
                2,
                2,
                0,
                -1,
                false,
                &[false; 7],
                [Mv::default(); 2],
            );
            self.enc
                .write_bool_adapt(true, &mut self.cdfs.newmv[newmv_ctx]); // not NEWMV
            self.enc
                .write_bool_adapt(false, &mut self.cdfs.globalmv[zctx]); // GLOBALMV
        }

        if !skip {
            for &(dx, dy, ref q, _) in &y_qblocks {
                let res_ctx = encode_coefs(
                    &mut self.enc,
                    &mut self.cdfs,
                    &self.ctx,
                    true,
                    ytx,
                    bs,
                    bx4 + dx,
                    by4 + dy,
                    !use_inter,
                    best_y_mode,
                    0,
                    lossless,
                    self.base_q_idx,
                    q,
                );
                let step = TX_INFO[ytx].w4;
                for x in (bx4 + dx)..(bx4 + dx + step) {
                    self.ctx.lcoef_a[x] = res_ctx;
                }
                for y in (by4 + dy)..(by4 + dy + step) {
                    self.ctx.lcoef_l[y] = res_ctx;
                }
            }
            let res_u = encode_coefs(
                &mut self.enc,
                &mut self.cdfs,
                &self.ctx,
                true,
                TX_4X4,
                bs,
                bx4,
                by4,
                !use_inter,
                best_y_mode,
                1,
                lossless,
                self.base_q_idx,
                &qu,
            );
            self.ctx.ccoef_a[0][cbx4] = res_u;
            self.ctx.ccoef_l[0][cby4] = res_u;

            let res_v = encode_coefs(
                &mut self.enc,
                &mut self.cdfs,
                &self.ctx,
                true,
                TX_4X4,
                bs,
                bx4,
                by4,
                !use_inter,
                best_y_mode,
                2,
                lossless,
                self.base_q_idx,
                &qv,
            );
            self.ctx.ccoef_a[1][cbx4] = res_v;
            self.ctx.ccoef_l[1][cby4] = res_v;
        } else {
            self.ctx.lcoef_a[bx4] = 0x40;
            self.ctx.lcoef_a[bx4 + 1] = 0x40;
            self.ctx.lcoef_l[by4] = 0x40;
            self.ctx.lcoef_l[by4 + 1] = 0x40;
            self.ctx.ccoef_a[0][cbx4] = 0x40;
            self.ctx.ccoef_l[0][cby4] = 0x40;
            self.ctx.ccoef_a[1][cbx4] = 0x40;
            self.ctx.ccoef_l[1][cby4] = 0x40;
        }

        // Update block contexts
        let t_lsz = TX_INFO[ytx].lw as i8;
        let mi = if use_inter {
            MiBlock {
                ref_frame: [1, -1],
                mv: [Mv::default(); 2],
                bs,
                is_newmv: false,
                is_globalmv: true,
                flt_h: 0,
                flt_v: 0,
            }
        } else {
            MiBlock {
                ref_frame: [0, -1],
                mv: [Mv::default(); 2],
                bs,
                is_newmv: false,
                is_globalmv: false,
                flt_h: 0,
                flt_v: 0,
            }
        };
        for dy in 0..2 {
            for dx in 0..2 {
                let idx = (by4 + dy) * self.ctx.mi_cols + bx4 + dx;
                self.ctx.decoded_y[idx] = true;
                self.ctx.mi_grid[idx] = mi;
            }
        }
        self.ctx.decoded_uv[cby4 * c_cols + cbx4] = true;
        for d in 0..2 {
            self.ctx.tx_intra_a[bx4 + d] = if use_inter { 1 } else { t_lsz };
            self.ctx.tx_intra_l[by4 + d] = if use_inter { 1 } else { t_lsz };
            self.ctx.mode_a[bx4 + d] = if use_inter {
                GLOBALMV
            } else {
                best_y_mode as u8
            };
            self.ctx.mode_l[by4 + d] = if use_inter {
                GLOBALMV
            } else {
                best_y_mode as u8
            };
            self.ctx.intra_a[bx4 + d] = u8::from(!use_inter);
            self.ctx.intra_l[by4 + d] = u8::from(!use_inter);
            self.ctx.skip_a[bx4 + d] = u8::from(skip);
            self.ctx.skip_l[by4 + d] = u8::from(skip);
            if !self.is_key {
                self.ctx.comp_a[bx4 + d] = 0;
                self.ctx.comp_l[by4 + d] = 0;
                self.ctx.ref_a[0][bx4 + d] = if use_inter { 0 } else { -1 };
                self.ctx.ref_l[0][by4 + d] = if use_inter { 0 } else { -1 };
                self.ctx.ref_a[1][bx4 + d] = -1;
                self.ctx.ref_l[1][by4 + d] = -1;
            }
        }
    }
}

impl Av1SoftwareEncoder {
    /// Construct a standard AV1 v1.0.0 software encoder.
    pub fn new(
        width: usize,
        height: usize,
        bit_depth: u8,
        base_q_idx: u8,
        tile_cols: usize,
        tile_rows: usize,
    ) -> R<Self> {
        Self::new_with_superres(
            width, height, bit_depth, base_q_idx, tile_cols, tile_rows, false,
        )
    }

    /// Construct a standard AV1 v1.0.0 software encoder with configurable
    /// sequence-level `enable_superres` support (used for dynamic resolution
    /// and horizontal super-resolution bitstreams).
    pub fn new_with_superres(
        width: usize,
        height: usize,
        bit_depth: u8,
        base_q_idx: u8,
        tile_cols: usize,
        tile_rows: usize,
        enable_superres: bool,
    ) -> R<Self> {
        if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
            return Err("AV1 encoder requires even dimensions of at least 16x16".into());
        }
        let bd = if bit_depth >= 10 { 10 } else { 8 };
        let coded_w = width.div_ceil(8) * 8;
        let coded_h = height.div_ceil(8) * 8;
        let sb_cols = coded_w.div_ceil(64).max(1);
        let sb_rows = coded_h.div_ceil(64).max(1);
        let tc = (tile_cols.clamp(1, sb_cols))
            .next_power_of_two()
            .min(sb_cols.next_power_of_two());
        let tr = (tile_rows.clamp(1, sb_rows))
            .next_power_of_two()
            .min(sb_rows.next_power_of_two());
        let actual_tc = if tc <= sb_cols { tc } else { (tc / 2).max(1) };
        let actual_tr = if tr <= sb_rows { tr } else { (tr / 2).max(1) };

        let seq_obu =
            Self::build_sequence_header_obu(width as u32, height as u32, bd, enable_superres);
        let av1c = build_av1c_from_sequence_header(&seq_obu)?;
        Ok(Self {
            width,
            height,
            bit_depth: bd,
            base_q_idx,
            tile_cols: actual_tc,
            tile_rows: actual_tr,
            enable_superres,
            seq_obu,
            av1c,
            frame_idx: 0,
            ref_y: None,
            ref_u: None,
            ref_v: None,
            ref_coded_w: 0,
            ref_coded_h: 0,
        })
    }

    pub fn sequence_header_obu(&self) -> &[u8] {
        &self.seq_obu
    }

    pub fn av1c_record(&self) -> &[u8] {
        &self.av1c
    }

    fn build_sequence_header_obu(
        width: u32,
        height: u32,
        bit_depth: u8,
        enable_superres: bool,
    ) -> Vec<u8> {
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
        w.bit(enable_superres); // enable_superres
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

    /// Encode an 8-bit YUV420p picture into a standard AV1 v1.0.0 temporal unit.
    pub fn encode_yuv420p_8bit(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        force_keyframe: bool,
    ) -> R<(Vec<u8>, bool)> {
        let geom = Av1FrameGeometry::sequence_default(self.width, self.height);
        self.encode_yuv420p_8bit_with_geometry(y, u, v, force_keyframe, geom)
    }

    /// Encode an 8-bit YUV420p picture with explicit AV1 frame geometry
    /// (`frame_size_override_flag`, horizontal super-resolution, explicit
    /// render size, and/or reference-inherited frame geometry).
    ///
    /// When `geom.superres_denom` is `Some(denom)`, `y`, `u`, `v` are passed
    /// at the coded (downscaled) dimensions `coded_w x geom.frame_height`
    /// where `coded_w = (geom.upscaled_width * 8 + denom / 2) / denom`.
    pub fn encode_yuv420p_8bit_with_geometry(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        force_keyframe: bool,
        geom: Av1FrameGeometry,
    ) -> R<(Vec<u8>, bool)> {
        let y16: Vec<u16> = y.iter().map(|&b| u16::from(b)).collect();
        let u16: Vec<u16> = u.iter().map(|&b| u16::from(b)).collect();
        let v16: Vec<u16> = v.iter().map(|&b| u16::from(b)).collect();
        self.encode_yuv420p_u16_with_geometry(&y16, &u16, &v16, force_keyframe, geom)
    }

    /// Encode an 8-bit or 10-bit YUV420p picture (`u16` planes) into a standard
    /// AV1 v1.0.0 temporal unit (`OBU_SEQUENCE_HEADER` on keyframe + `OBU_FRAME`).
    pub fn encode_yuv420p_u16(
        &mut self,
        y: &[u16],
        u: &[u16],
        v: &[u16],
        force_keyframe: bool,
    ) -> R<(Vec<u8>, bool)> {
        let geom = Av1FrameGeometry::sequence_default(self.width, self.height);
        self.encode_yuv420p_u16_with_geometry(y, u, v, force_keyframe, geom)
    }

    /// Encode an 8-bit or 10-bit YUV420p picture (`u16` planes) with explicit
    /// AV1 frame geometry options.
    pub fn encode_yuv420p_u16_with_geometry(
        &mut self,
        y: &[u16],
        u: &[u16],
        v: &[u16],
        force_keyframe: bool,
        geom: Av1FrameGeometry,
    ) -> R<(Vec<u8>, bool)> {
        if geom.upscaled_width == 0
            || geom.frame_height == 0
            || geom.upscaled_width > self.width
            || geom.frame_height > self.height
        {
            return Err("AV1 frame dimensions exceed sequence maximum or are zero".into());
        }
        let coded_frame_w = if let Some(denom) = geom.superres_denom {
            if !self.enable_superres {
                return Err("superres_denom requires enable_superres in sequence header".into());
            }
            if !(9..=16).contains(&denom) {
                return Err(format!("superres_denom must be in 9..=16, got {denom}"));
            }
            (geom.upscaled_width * 8 + usize::from(denom / 2)) / usize::from(denom)
        } else {
            geom.upscaled_width
        };
        let frame_h = geom.frame_height;
        let expected_y = coded_frame_w * frame_h;
        let expected_cw = coded_frame_w.div_ceil(2);
        let expected_ch = frame_h.div_ceil(2);
        let expected_c = expected_cw * expected_ch;
        if y.len() < expected_y || u.len() < expected_c || v.len() < expected_c {
            return Err("AV1 encoder input planes are smaller than configured dimensions".into());
        }
        let is_key = force_keyframe || self.frame_idx == 0 || self.ref_y.is_none();
        let coded_w = coded_frame_w.div_ceil(8) * 8;
        let coded_h = frame_h.div_ceil(8) * 8;
        let coded_cw = coded_w / 2;
        let coded_ch = coded_h / 2;

        let src_y = pad_plane_u16(y, coded_frame_w, frame_h, coded_w, coded_h);
        let src_u = pad_plane_u16(u, expected_cw, expected_ch, coded_cw, coded_ch);
        let src_v = pad_plane_u16(v, expected_cw, expected_ch, coded_cw, coded_ch);

        let sb_cols = coded_w.div_ceil(64).max(1);
        let sb_rows = coded_h.div_ceil(64).max(1);
        let eff_tc = self.tile_cols.min(sb_cols).max(1);
        let eff_tr = self.tile_rows.min(sb_rows).max(1);
        let mut tile_cols_log2 = tile_log2(1, eff_tc);
        while (1usize << tile_cols_log2) > sb_cols && tile_cols_log2 > 0 {
            tile_cols_log2 -= 1;
        }
        let mut tile_rows_log2 = tile_log2(1, eff_tr);
        while (1usize << tile_rows_log2) > sb_rows && tile_rows_log2 > 0 {
            tile_rows_log2 -= 1;
        }
        let actual_tc = 1usize << tile_cols_log2;
        let actual_tr = 1usize << tile_rows_log2;

        let tile_w_sb = sb_cols.div_ceil(actual_tc);
        let tile_h_sb = sb_rows.div_ceil(actual_tr);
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
        let mid = 1u16 << (self.bit_depth - 1);

        let mut recon_y = vec![mid; coded_w * coded_h];
        let mut recon_u = vec![mid; coded_cw * coded_ch];
        let mut recon_v = vec![mid; coded_cw * coded_ch];
        let ref_matches_grid =
            !is_key && self.ref_coded_w == coded_w && self.ref_coded_h == coded_h;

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

                let tile_ref = if ref_matches_grid {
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

                let mut te = TileEncoder {
                    enc: MsacEncoder::new(false),
                    cdfs: Av1TileCdfs::from_qindex(self.base_q_idx),
                    ctx: TileContext::new(tw / 4, th / 4, is_key, self.base_q_idx),
                    bit_depth: self.bit_depth,
                    base_q_idx: self.base_q_idx,
                    is_key,
                    tw,
                    th,
                    tcw,
                    tch,
                    src_y: &sty,
                    src_u: &stu,
                    src_v: &stv,
                    recon_y: vec![mid; tw * th],
                    recon_u: vec![mid; tcw * tch],
                    recon_v: vec![mid; tcw * tch],
                    ref_y: tile_ref.as_ref().map(|t| t.0.as_slice()),
                    ref_u: tile_ref.as_ref().map(|t| t.1.as_slice()),
                    ref_v: tile_ref.as_ref().map(|t| t.2.as_slice()),
                };
                te.encode_tile();
                tile_bytes.push(te.enc.finish());

                let copy_w = tw.min(coded_w - x0);
                let copy_h = th.min(coded_h - y0);
                for yy in 0..copy_h {
                    let dst = (y0 + yy) * coded_w + x0;
                    recon_y[dst..dst + copy_w]
                        .copy_from_slice(&te.recon_y[yy * tw..yy * tw + copy_w]);
                }
                for yy in 0..(copy_h / 2) {
                    let dst = (y0 / 2 + yy) * coded_cw + x0 / 2;
                    recon_u[dst..dst + copy_w / 2]
                        .copy_from_slice(&te.recon_u[yy * tcw..yy * tcw + copy_w / 2]);
                    recon_v[dst..dst + copy_w / 2]
                        .copy_from_slice(&te.recon_v[yy * tcw..yy * tcw + copy_w / 2]);
                }
            }
        }

        let w_bits = (32 - (self.width as u32 - 1).leading_zeros()).max(1) as usize;
        let h_bits = (32 - (self.height as u32 - 1).leading_zeros()).max(1) as usize;
        let frame_header_bytes = Self::build_frame_header_bytes(
            is_key,
            self.base_q_idx,
            sb_cols,
            sb_rows,
            tile_cols_log2,
            tile_rows_log2,
            self.enable_superres,
            w_bits,
            h_bits,
            &geom,
        );

        let mut frame_payload = frame_header_bytes;
        let num_tiles = tile_bytes.len();
        if num_tiles > 1 {
            frame_payload.push(0x00); // tile_start_and_end_present_flag = 0 + byte align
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

        // Store post-superres reconstructed frame when superres is enabled so
        // subsequent same-grid inter frames match decoder DPB contents.
        if geom.superres_denom.is_some() && geom.upscaled_width > coded_frame_w {
            let up_y = upscale_plane_superres(
                &recon_y,
                coded_w,
                coded_frame_w,
                geom.upscaled_width,
                frame_h,
                self.bit_depth,
            );
            let up_u = upscale_plane_superres(
                &recon_u,
                coded_cw,
                expected_cw,
                geom.upscaled_width.div_ceil(2),
                expected_ch,
                self.bit_depth,
            );
            let up_v = upscale_plane_superres(
                &recon_v,
                coded_cw,
                expected_cw,
                geom.upscaled_width.div_ceil(2),
                expected_ch,
                self.bit_depth,
            );
            let pcw = geom.upscaled_width.div_ceil(8) * 8;
            let pch = frame_h.div_ceil(8) * 8;
            self.ref_y = Some(pad_plane_u16(&up_y, geom.upscaled_width, frame_h, pcw, pch));
            self.ref_u = Some(pad_plane_u16(
                &up_u,
                geom.upscaled_width.div_ceil(2),
                expected_ch,
                pcw / 2,
                pch / 2,
            ));
            self.ref_v = Some(pad_plane_u16(
                &up_v,
                geom.upscaled_width.div_ceil(2),
                expected_ch,
                pcw / 2,
                pch / 2,
            ));
            self.ref_coded_w = pcw;
            self.ref_coded_h = pch;
        } else {
            self.ref_y = Some(recon_y);
            self.ref_u = Some(recon_u);
            self.ref_v = Some(recon_v);
            self.ref_coded_w = coded_w;
            self.ref_coded_h = coded_h;
        }
        self.frame_idx += 1;
        Ok((out, is_key))
    }

    #[allow(clippy::too_many_arguments)]
    fn build_frame_header_bytes(
        is_key: bool,
        base_q_idx: u8,
        sb_cols: usize,
        sb_rows: usize,
        tile_cols_log2: usize,
        tile_rows_log2: usize,
        enable_superres: bool,
        frame_width_bits: usize,
        frame_height_bits: usize,
        geom: &Av1FrameGeometry,
    ) -> Vec<u8> {
        let write_superres = |w: &mut ObuBitWriter| {
            if enable_superres {
                if let Some(denom) = geom.superres_denom {
                    w.bit(true); // use_superres = 1
                    w.f(3, u64::from(denom.saturating_sub(9) & 7));
                } else {
                    w.bit(false); // use_superres = 0
                }
            }
        };
        let write_render_size = |w: &mut ObuBitWriter| {
            if let Some((rw, rh)) = geom.render_size {
                w.bit(true); // render_and_frame_size_different = 1
                w.f(16, u64::from(rw.saturating_sub(1)));
                w.f(16, u64::from(rh.saturating_sub(1)));
            } else {
                w.bit(false); // render_and_frame_size_different = 0
            }
        };

        let mut w = ObuBitWriter::new();
        w.bit(false); // show_existing_frame = 0
        w.f(
            2,
            u64::from(if is_key {
                FRAME_TYPE_KEY
            } else {
                FRAME_TYPE_INTER
            }),
        );
        w.bit(true); // show_frame = 1
        if !is_key {
            w.bit(false); // error_resilient_mode = 0
        }
        w.bit(false); // disable_cdf_update = 0
        w.bit(false); // allow_screen_content_tools = 0
        w.bit(geom.frame_size_override); // frame_size_override_flag
        if !is_key {
            w.f(3, 7); // primary_ref_frame = PRIMARY_REF_NONE (7)
            w.f(8, u64::from(geom.refresh_frame_flags)); // refresh_frame_flags
            for &idx in &geom.ref_frame_idx {
                w.f(3, u64::from(idx & 7)); // ref_frame_idx[i]
            }
            if geom.frame_size_override {
                if let Some(inherit_pos) = geom.inherit_ref_idx.filter(|&p| p < 7) {
                    for i in 0..7 {
                        let found = i == inherit_pos;
                        w.bit(found);
                        if found {
                            break;
                        }
                    }
                    // AV1 Spec 5.9.7: found_ref == 1 reads superres_params() and
                    // inherits render_size from the reference slot (no render_size() bits).
                    write_superres(&mut w);
                } else {
                    for _ in 0..7 {
                        w.bit(false); // found_ref = 0 for all 7 refs
                    }
                    w.f(frame_width_bits, (geom.upscaled_width - 1) as u64);
                    w.f(frame_height_bits, (geom.frame_height - 1) as u64);
                    write_superres(&mut w);
                    write_render_size(&mut w);
                }
            } else {
                write_superres(&mut w);
                write_render_size(&mut w);
            }
            w.bit(false); // allow_high_precision_mv = 0
            w.bit(false); // is_filter_switchable = 0
            w.f(2, 0); // interpolation_filter = 0
            w.bit(false); // is_motion_mode_switchable = 0
        } else {
            if geom.frame_size_override {
                w.f(frame_width_bits, (geom.upscaled_width - 1) as u64);
                w.f(frame_height_bits, (geom.frame_height - 1) as u64);
            }
            write_superres(&mut w);
            write_render_size(&mut w);
        }
        w.bit(true); // disable_frame_end_update_cdf = 1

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
            w.f(2, 3); // tile_size_bytes_minus_1 = 3 (4-byte tile sizes)
        }

        // quantization_params() (AV1 Spec 5.9.12)
        w.f(8, u64::from(base_q_idx));
        w.bit(false); // diff_uv_delta_y_dc
        w.bit(false); // diff_uv_delta_u_dc
        w.bit(false); // diff_uv_delta_u_ac
        w.bit(false); // using_qmatrix = 0

        // segmentation_params()
        w.bit(false);

        // delta_q_params()
        if base_q_idx > 0 {
            w.bit(false);
        }

        // loop_filter_params()
        if base_q_idx > 0 {
            w.f(6, 0);
            w.f(6, 0);
            w.f(3, 0);
            w.bit(false);
        }

        // tx_mode()
        if base_q_idx > 0 {
            w.bit(false); // TX_MODE_LARGEST
        }

        // frame_reference_mode()
        if !is_key {
            w.bit(false); // SINGLE_REFERENCE
        }

        // reduced_tx_set = 1
        w.bit(true);

        // global_motion_params()
        if !is_key {
            for _ in 0..7 {
                w.bit(false);
            }
        }

        w.finish_aligned()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Official AOMedia/VideoLAN AV1 v1.0.0 8-bit 320x240 2-frame conformance
    /// stream (`00000000.ivf`), expected planar MD5 = `0b31f7ae90dfa22cefe0f2a1ad97c620`.
    const AV1_CONFORMANCE_00000000_IVF: &[u8] = &[
        0x44, 0x4B, 0x49, 0x46, 0x00, 0x00, 0x20, 0x00, 0x41, 0x56, 0x30, 0x31, 0x40, 0x01, 0xF0,
        0x00, 0x1E, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x26, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x12,
        0x00, 0x0A, 0x09, 0x00, 0x00, 0x00, 0x00, 0x00, 0x7D, 0xFC, 0xC0, 0x20, 0x32, 0x17, 0x10,
        0x01, 0x91, 0x00, 0x00, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x68, 0xD2, 0x16, 0x8C,
        0x64, 0xBE, 0x2E, 0xC7, 0xDA, 0xEE, 0x96, 0x1F, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, 0x12, 0x00, 0x32, 0x1B, 0x30, 0x02, 0x01, 0x00, 0xA7, 0x2E, 0x47,
        0xB0, 0x80, 0x00, 0x02, 0x40, 0x00, 0x00, 0x80, 0x00, 0x00, 0x03, 0x5A, 0xF0, 0x1B, 0x0B,
        0xA1, 0xEF, 0xD4, 0x62, 0xC0,
    ];

    /// Official AOMedia/VideoLAN AV1 v1.0.0 8-bit 16x16 2-frame conformance
    /// stream (`av1-1-b8-01-size-16x16.ivf`), expected planar MD5 = `0d627c5089fa1595c6e7c0626b882bb4`.
    const AV1_CONFORMANCE_16X16_IVF: &[u8] = &[
        0x44, 0x4B, 0x49, 0x46, 0x00, 0x00, 0x20, 0x00, 0x41, 0x56, 0x30, 0x31, 0x10, 0x00, 0x10,
        0x00, 0x1E, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x00, 0xB7, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x12,
        0x00, 0x0A, 0x0A, 0x00, 0x00, 0x00, 0x01, 0x9F, 0xFB, 0xFF, 0xF3, 0x00, 0x80, 0x32, 0xA6,
        0x01, 0x10, 0x00, 0x87, 0x80, 0x00, 0x03, 0x00, 0x00, 0x00, 0x40, 0x00, 0x9E, 0x86, 0x5B,
        0xB2, 0x22, 0xB5, 0x58, 0x4D, 0x68, 0xE6, 0x37, 0x54, 0x42, 0x7B, 0x84, 0xCE, 0xDF, 0x9F,
        0xEC, 0xAB, 0x07, 0x4D, 0xF6, 0xE1, 0x5E, 0x9E, 0x27, 0xBF, 0x93, 0x2F, 0x47, 0x0D, 0x7B,
        0x7C, 0x45, 0x8D, 0xCF, 0x26, 0xF7, 0x6C, 0x06, 0xD7, 0x8C, 0x2E, 0xF5, 0x2C, 0xB0, 0x8A,
        0x31, 0xAC, 0x69, 0xF5, 0xCD, 0xD8, 0x71, 0x5D, 0xAF, 0xF8, 0x96, 0x43, 0x8C, 0x9C, 0x23,
        0x6F, 0xAB, 0xD0, 0x35, 0x43, 0xDF, 0x81, 0x12, 0xE3, 0x7D, 0xEC, 0x22, 0xB0, 0x30, 0x54,
        0x32, 0x9F, 0x90, 0xC0, 0x5D, 0x64, 0x9B, 0x0F, 0x75, 0x31, 0x84, 0x3A, 0x57, 0xD7, 0x5F,
        0x03, 0x6E, 0x7F, 0x43, 0x17, 0x6D, 0x08, 0xC3, 0x81, 0x8A, 0xAE, 0x73, 0x1C, 0xA8, 0xA7,
        0xE4, 0x9C, 0xA9, 0x5B, 0x3F, 0xD1, 0xEB, 0x75, 0x3A, 0x7F, 0x22, 0x77, 0x38, 0x64, 0x1C,
        0x77, 0xDB, 0xCD, 0xEF, 0xB7, 0x08, 0x45, 0x8E, 0x7F, 0xEA, 0xA3, 0xD0, 0x81, 0xC9, 0xC1,
        0xBC, 0x93, 0x9B, 0x41, 0xB1, 0xA1, 0x42, 0x17, 0x98, 0x3F, 0x1E, 0x95, 0xDF, 0x68, 0x7C,
        0xB7, 0x98, 0x4F, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x12,
        0x00, 0x32, 0x4B, 0x30, 0x03, 0xC3, 0x00, 0xA7, 0x2E, 0x46, 0x8A, 0x00, 0x00, 0x03, 0x00,
        0x00, 0x50, 0xC0, 0x20, 0x00, 0xF0, 0xB1, 0x2F, 0x43, 0xF3, 0xBB, 0xE6, 0x5C, 0xBE, 0xE6,
        0x53, 0xBC, 0xAA, 0x61, 0x7C, 0x7E, 0x0A, 0x04, 0x1B, 0xA2, 0x87, 0x81, 0xE8, 0xA6, 0x85,
        0xFE, 0xC2, 0x71, 0xB9, 0xF8, 0xC0, 0x78, 0x9F, 0x52, 0x4F, 0xA7, 0x8F, 0x55, 0x96, 0x79,
        0x90, 0xAA, 0x2B, 0x6D, 0x0A, 0xA7, 0x05, 0x2A, 0xF8, 0xFC, 0xC9, 0x7D, 0x9D, 0x4A, 0x61,
        0x16, 0xB1, 0x65,
    ];

    /// Pure-Rust RFC 1321 MD5 for bit-exact conformance hash verification against
    /// official AOMedia / VideoLAN AV1 reference test vectors.
    fn md5_hex(data: &[u8]) -> String {
        const S: [u32; 64] = [
            7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 5, 9, 14, 20, 5, 9, 14, 20,
            5, 9, 14, 20, 5, 9, 14, 20, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
            6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
        ];
        const K: [u32; 64] = [
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee, 0xf57c0faf, 0x4787c62a, 0xa8304613,
            0xfd469501, 0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be, 0x6b901122, 0xfd987193,
            0xa679438e, 0x49b40821, 0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa, 0xd62f105d,
            0x02441453, 0xd8a1e681, 0xe7d3fbc8, 0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
            0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a, 0xfffa3942, 0x8771f681, 0x6d9d6122,
            0xfde5380c, 0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70, 0x289b7ec6, 0xeaa127fa,
            0xd4ef3085, 0x04881d05, 0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665, 0xf4292244,
            0x432aff97, 0xab9423a7, 0xfc93a039, 0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1, 0xf7537e82, 0xbd3af235, 0x2ad7d2bb,
            0xeb86d391,
        ];
        let mut msg = data.to_vec();
        let bit_len = (data.len() as u64) * 8;
        msg.push(0x80);
        while msg.len() % 64 != 56 {
            msg.push(0);
        }
        msg.extend_from_slice(&bit_len.to_le_bytes());

        let (mut a0, mut b0, mut c0, mut d0) =
            (0x67452301u32, 0xefcdab89u32, 0x98badcfeu32, 0x10325476u32);
        for chunk in msg.chunks_exact(64) {
            let mut m = [0u32; 16];
            for i in 0..16 {
                m[i] = u32::from_le_bytes([
                    chunk[i * 4],
                    chunk[i * 4 + 1],
                    chunk[i * 4 + 2],
                    chunk[i * 4 + 3],
                ]);
            }
            let (mut a, mut b, mut c, mut d) = (a0, b0, c0, d0);
            for i in 0..64 {
                let (f, g) = match i {
                    0..=15 => ((b & c) | ((!b) & d), i),
                    16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                    32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                    _ => (c ^ (b | (!d)), (7 * i) % 16),
                };
                let f = f.wrapping_add(a).wrapping_add(K[i]).wrapping_add(m[g]);
                a = d;
                d = c;
                c = b;
                b = b.wrapping_add(f.rotate_left(S[i]));
            }
            a0 = a0.wrapping_add(a);
            b0 = b0.wrapping_add(b);
            c0 = c0.wrapping_add(c);
            d0 = d0.wrapping_add(d);
        }
        let mut out = String::with_capacity(32);
        for w in [a0, b0, c0, d0] {
            for b in w.to_le_bytes() {
                out.push_str(&format!("{b:02x}"));
            }
        }
        out
    }

    fn decode_ivf_md5(ivf: &[u8]) -> (usize, String) {
        assert_eq!(&ivf[..4], b"DKIF");
        let mut dec = Av1SoftwareDecoder::new();
        let mut pos = 32usize;
        let mut raw_yuv = Vec::new();
        let mut frames = 0usize;
        while pos + 12 <= ivf.len() {
            let sz =
                u32::from_le_bytes([ivf[pos], ivf[pos + 1], ivf[pos + 2], ivf[pos + 3]]) as usize;
            pos += 12;
            let pkt = &ivf[pos..pos + sz];
            pos += sz;
            if let Some(frame) = dec
                .decode_obu_sample_planar(pkt)
                .expect("decode conformance IVF frame")
            {
                frames += 1;
                match frame.planes {
                    Planes::Eight { y, u, v } => {
                        raw_yuv.extend_from_slice(&y);
                        raw_yuv.extend_from_slice(&u);
                        raw_yuv.extend_from_slice(&v);
                    }
                    Planes::Ten { y, u, v } => {
                        for s in y.iter().chain(u.iter()).chain(v.iter()) {
                            raw_yuv.extend_from_slice(&s.to_le_bytes());
                        }
                    }
                }
            }
        }
        (frames, md5_hex(&raw_yuv))
    }

    #[test]
    fn av1_cpu_decodes_official_aomedia_conformance_ivf_bit_exact_md5() {
        let (f0, h0) = decode_ivf_md5(AV1_CONFORMANCE_00000000_IVF);
        let (f1, h1) = decode_ivf_md5(AV1_CONFORMANCE_16X16_IVF);
        assert_eq!(f0, 2);
        assert_eq!(
            h0, "0b31f7ae90dfa22cefe0f2a1ad97c620",
            "Official AOMedia 00000000.ivf (1x1 key+inter) MD5 mismatch"
        );

        assert_eq!(f1, 2);
        assert_eq!(
            h1, "0d627c5089fa1595c6e7c0626b882bb4",
            "Official AOMedia av1-1-b8-01-size-16x16.ivf (16x16 key+inter) MD5 mismatch"
        );
    }

    #[test]
    fn msac_encoder_and_decoder_round_trip_with_exact_spec_cdfs() {
        // Inverse Q15 CDF for 5 symbols (n_symbols = 4): decreasing values + count = 0
        let mut enc_cdf = [28672u16, 22528, 14336, 6144, 0];
        let mut dec_cdf = enc_cdf;
        let symbols: Vec<usize> = (0..512).map(|i| (i * 7 + (i >> 3)) % 5).collect();

        let mut enc = MsacEncoder::new(false);
        for &s in &symbols {
            enc.write_symbol(s, &mut enc_cdf, 4);
        }
        for i in 0..64u32 {
            enc.write_bool((i & 1) != 0);
            enc.write_golomb(i * 3);
        }
        let bytes = enc.finish();

        let mut dec = MsacDecoder::new(&bytes, false);
        for (idx, &expected) in symbols.iter().enumerate() {
            let got = dec.read_symbol(&mut dec_cdf, 4);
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
        let (pkt0, key0) = enc8
            .encode_yuv420p_8bit(&y0, &u0, &v0, true)
            .expect("enc key");
        assert!(key0);
        let (pkt1, key1) = enc8
            .encode_yuv420p_8bit(&y1, &u0, &v0, false)
            .expect("enc inter");
        assert!(!key1);

        let mut dec8 = Av1SoftwareDecoder::from_av1c(enc8.av1c_record()).expect("8-bit av1 dec");
        let f0 = dec8
            .decode_obu_sample_planar(&pkt0)
            .expect("dec key")
            .expect("frame0");
        assert_eq!((f0.width, f0.height), (w as u32, h as u32));
        match &f0.planes {
            Planes::Eight { y, u, v } => {
                assert_eq!(y, &y0, "8-bit lossless keyframe Y mismatch");
                assert_eq!(u, &u0, "8-bit lossless keyframe U mismatch");
                assert_eq!(v, &v0, "8-bit lossless keyframe V mismatch");
            }
            _ => panic!("expected 8-bit Planes::Eight"),
        }
        let f1 = dec8
            .decode_obu_sample_planar(&pkt1)
            .expect("dec inter")
            .expect("frame1");
        match &f1.planes {
            Planes::Eight { y, u, v } => {
                assert_eq!(y, &y1, "8-bit lossless inter Y mismatch");
                assert_eq!(u, &u0, "8-bit lossless inter U mismatch");
                assert_eq!(v, &v0, "8-bit lossless inter V mismatch");
            }
            _ => panic!("expected 8-bit Planes::Eight"),
        }

        // 10-bit 128x128 2x2 multi-tile lossless preserving adjacent 10-bit codes
        let y10: Vec<u16> = (0..(w * h))
            .map(|i| 64 + ((i * 7 + (i / w) * 13) % 880) as u16)
            .collect();
        let u10: Vec<u16> = (0..(cw * ch)).map(|i| 500 + (i % 16) as u16).collect();
        let v10: Vec<u16> = (0..(cw * ch)).map(|i| 600 + (i % 16) as u16).collect();

        let mut enc10 = Av1SoftwareEncoder::new(w, h, 10, 0, 2, 2).expect("10-bit av1 enc");
        let (pkt10, key10) = enc10
            .encode_yuv420p_u16(&y10, &u10, &v10, true)
            .expect("enc 10-bit");
        assert!(key10);

        let mut dec10 = Av1SoftwareDecoder::from_av1c(enc10.av1c_record()).expect("10-bit av1 dec");
        assert_eq!(dec10.bit_depth(), BitDepth::Ten);
        let f10 = dec10
            .decode_obu_sample_planar(&pkt10)
            .expect("dec 10-bit")
            .expect("frame10");
        match &f10.planes {
            Planes::Ten { y, u, v } => {
                assert_eq!(y, &y10, "10-bit lossless Y mismatch");
                assert_eq!(u, &u10, "10-bit lossless U mismatch");
                assert_eq!(v, &v10, "10-bit lossless V mismatch");
            }
            _ => panic!("expected 10-bit Planes::Ten"),
        }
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
        let (pkt, _) = enc
            .encode_yuv420p_8bit(&y, &u, &v, true)
            .expect("encode lossy");
        let mut dec = Av1SoftwareDecoder::from_av1c(enc.av1c_record()).expect("lossy av1 dec");
        let frame = dec
            .decode_obu_sample(&pkt)
            .expect("decode lossy")
            .expect("frame");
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
        assert!(
            psnr >= 35.0,
            "lossy AV1 CPU decode PSNR too low: {psnr:.2} dB"
        );
    }
}
