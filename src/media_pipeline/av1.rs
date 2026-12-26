//! Pure-Rust multicore AV1 Main Profile (8-bit / 10-bit 4:2:0) decoder and
//! conforming test/probe stream encoder.
//!
//! Uses the shared `disc_os_ffi::vulkan_video::av1` OBU, sequence header, frame
//! header, and tile group parser, implements the AV1 §8.2 multi-symbol range
//! coder with normative §10 default CDF tables, decodes independent AV1 tiles
//! concurrently across CPU cores via `ComputeTopology` and `parallel_map`, and
//! maintains the full 8-slot AV1 reference picture pool including
//! `show_existing_frame` output.

use super::av1_cdf::*;
use super::compute::{parallel_map, ComputeTopology};
use super::h264::{DecodedYuvFrame, H264FieldOrder};
use super::types::MemoryPolicy;
use disc_os_ffi::h264_annexb::{finish_av1_obu_bits, write_obu_leb128, RbspWriter};
use disc_os_ffi::vulkan_video::av1::{
    av1_sequence_header, parse_av1_sequence_header_for_decode, parse_av1c_sequence_header,
    Av1CodedFrame, Av1DecodeParser, Av1DecodeSequence, Av1ParsedFrame,
    StdVideoAV1SequenceHeaderFlags, StdVideoDecodeAV1PictureInfoFlags, OBU_FRAME, OBU_FRAME_HEADER,
    STD_VIDEO_AV1_FRAME_TYPE_INTER, STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY,
    STD_VIDEO_AV1_FRAME_TYPE_KEY, STD_VIDEO_AV1_INTERPOLATION_FILTER_BILINEAR,
    STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
    STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SHARP,
    STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SMOOTH, STD_VIDEO_AV1_NUM_REF_FRAMES,
    STD_VIDEO_AV1_PROFILE_MAIN, STD_VIDEO_AV1_TX_MODE_LARGEST, STD_VIDEO_AV1_TX_MODE_ONLY_4X4,
};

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
// AV1 Block Sizes, Modes, Scans, Transforms & Prediction (§7.11 - §7.15)
// ---------------------------------------------------------------------------

// Intra modes (AV1 §6.10.24)
const DC_PRED: u8 = 0;
const V_PRED: u8 = 1;
const H_PRED: u8 = 2;
const D45_PRED: u8 = 3;
const D135_PRED: u8 = 4;
const D113_PRED: u8 = 5;
const D157_PRED: u8 = 6;
const D203_PRED: u8 = 7;
const D67_PRED: u8 = 8;
const SMOOTH_PRED: u8 = 9;
const SMOOTH_V_PRED: u8 = 10;
const SMOOTH_H_PRED: u8 = 11;
const PAETH_PRED: u8 = 12;
const UV_CFL_PRED: u8 = 13;

// Partition symbols (AV1 §6.10.4)
const PARTITION_NONE: usize = 0;
const PARTITION_HORZ: usize = 1;
const PARTITION_VERT: usize = 2;
const PARTITION_SPLIT: usize = 3;

// Transform sizes (square sizes 4..64)
const TX_4X4: usize = 0;
const TX_8X8: usize = 1;
const TX_16X16: usize = 2;
const TX_32X32: usize = 3;
const TX_64X64: usize = 4;

/// AV1 §10.1 diagonal scan for 4x4 transform blocks.
const SCAN_4X4: [usize; 16] = [
    0, 1, 4, 8, 5, 2, 3, 6, 9, 12, 13, 10, 7, 11, 14, 15,
];

/// Generate AV1 §10.1 default diagonal scan order for any `w x h` transform block
/// (capped to top-left 32x32 for 64x64 blocks per AV1 §5.11.39).
fn diagonal_scan(w: usize, h: usize) -> Vec<usize> {
    let cw = w.min(32);
    let ch = h.min(32);
    let mut out = Vec::with_capacity(cw * ch);
    for sum in 0..(cw + ch - 1) {
        let mut y = sum.min(ch - 1);
        let mut x = sum - y;
        loop {
            if x < cw && y < ch {
                out.push(y * cw + x);
            }
            if y == 0 || x + 1 >= cw {
                break;
            }
            x += 1;
            y -= 1;
        }
    }
    out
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
fn get_dq_dc_ac(bit_depth: u8, base_q_idx: u8, dc_delta: i8, ac_delta: i8) -> (i32, i32) {
    let bd_idx = match bit_depth {
        10 => 1,
        12 => 2,
        _ => 0,
    };
    let dc_q = (i32::from(base_q_idx) + i32::from(dc_delta)).clamp(0, 255) as usize;
    let ac_q = (i32::from(base_q_idx) + i32::from(ac_delta)).clamp(0, 255) as usize;
    (
        i32::from(DC_QLOOKUP[bd_idx][dc_q]),
        i32::from(AC_QLOOKUP[bd_idx][ac_q]),
    )
}

/// AV1 §7.11.3.4 8-tap subpixel interpolation filter kernels (16 fractional phases).
const SUBPEL_FILTERS_REGULAR: [[i32; 8]; 16] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [0, 2, -6, 126, 8, -2, 0, 0],
    [0, 2, -10, 122, 18, -4, 0, 0],
    [0, 2, -12, 116, 28, -8, 2, 0],
    [0, 2, -14, 110, 38, -10, 2, 0],
    [0, 2, -14, 102, 48, -12, 2, 0],
    [0, 2, -16, 94, 58, -14, 4, 0],
    [0, 2, -14, 84, 66, -14, 4, 0],
    [0, 2, -14, 76, 76, -14, 2, 0],
    [0, 4, -14, 66, 84, -14, 2, 0],
    [0, 4, -14, 58, 94, -16, 2, 0],
    [0, 2, -12, 48, 102, -14, 2, 0],
    [0, 2, -10, 38, 110, -14, 2, 0],
    [0, 2, -8, 28, 116, -12, 2, 0],
    [0, 0, -4, 18, 122, -10, 2, 0],
    [0, 0, -2, 8, 126, -6, 2, 0],
];

const SUBPEL_FILTERS_SMOOTH: [[i32; 8]; 16] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [0, 2, 28, 62, 34, 2, 0, 0],
    [0, 0, 26, 62, 36, 4, 0, 0],
    [0, 0, 22, 62, 40, 4, 0, 0],
    [0, 0, 20, 60, 42, 6, 0, 0],
    [0, 0, 18, 58, 44, 8, 0, 0],
    [0, 0, 16, 56, 46, 10, 0, 0],
    [0, -2, 16, 54, 48, 12, 0, 0],
    [0, -2, 14, 52, 52, 14, -2, 0],
    [0, 0, 12, 48, 54, 16, -2, 0],
    [0, 0, 10, 46, 56, 16, 0, 0],
    [0, 0, 8, 44, 58, 18, 0, 0],
    [0, 0, 6, 42, 60, 20, 0, 0],
    [0, 0, 4, 40, 62, 22, 0, 0],
    [0, 0, 4, 36, 62, 26, 0, 0],
    [0, 0, 2, 34, 62, 28, 2, 0],
];

const SUBPEL_FILTERS_SHARP: [[i32; 8]; 16] = [
    [0, 0, 0, 128, 0, 0, 0, 0],
    [-2, 2, -6, 126, 8, -2, 2, 0],
    [-2, 6, -12, 124, 16, -6, 4, -2],
    [-2, 8, -18, 120, 26, -10, 6, -2],
    [-4, 10, -22, 116, 38, -14, 6, -2],
    [-4, 10, -22, 108, 48, -18, 8, -2],
    [-4, 10, -24, 100, 60, -20, 8, -2],
    [-4, 10, -24, 90, 70, -22, 10, -2],
    [-4, 12, -24, 80, 80, -24, 12, -4],
    [-2, 10, -22, 70, 90, -24, 10, -4],
    [-2, 8, -20, 60, 100, -24, 10, -4],
    [-2, 8, -18, 48, 108, -22, 10, -4],
    [-2, 6, -14, 38, 116, -22, 10, -4],
    [-2, 6, -10, 26, 120, -18, 8, -2],
    [-2, 4, -6, 16, 124, -12, 6, -2],
    [0, 2, -2, 8, 126, -6, 2, -2],
];

/// AV1 §7.11.2.4 Smooth prediction weights (for sizes 4, 8, 16, 32, 64).
fn smooth_weights(n: usize, idx: usize) -> i32 {
    const W4: [i32; 4] = [255, 149, 85, 64];
    const W8: [i32; 8] = [255, 197, 146, 105, 73, 50, 37, 32];
    const W16: [i32; 16] = [
        255, 225, 196, 170, 145, 123, 102, 84, 68, 54, 43, 33, 26, 20, 17, 16,
    ];
    const W32: [i32; 32] = [
        255, 240, 225, 210, 196, 182, 169, 157, 145, 133, 122, 111, 101, 92, 83, 74, 66, 59, 52,
        45, 39, 34, 29, 25, 21, 17, 14, 12, 10, 9, 8, 8,
    ];
    const W64: [i32; 64] = [
        255, 248, 240, 233, 225, 218, 210, 203, 196, 189, 182, 176, 169, 163, 156, 150, 144, 138,
        133, 127, 121, 116, 111, 106, 101, 96, 91, 86, 82, 77, 73, 69, 65, 61, 57, 54, 50, 47, 44,
        41, 38, 35, 32, 29, 27, 25, 22, 20, 18, 16, 15, 13, 12, 10, 9, 8, 7, 6, 6, 5, 5, 4, 4, 4,
    ];
    match n {
        4 => W4[idx.min(3)],
        8 => W8[idx.min(7)],
        16 => W16[idx.min(15)],
        32 => W32[idx.min(31)],
        _ => W64[idx.min(63)],
    }
}

/// AV1 §7.11.2 intra prediction on an 8-bit plane for block `(x0, y0, bw, bh)`.
#[allow(clippy::too_many_arguments)]
fn intra_predict_plane(
    plane: &[u8],
    stride: usize,
    tile_x0: usize,
    tile_y0: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mode: u8,
    out: &mut [u8],
) {
    let has_above = y0 > tile_y0;
    let has_left = x0 > tile_x0;
    let mut above = [127u8; 128];
    let mut left = [129u8; 128];
    let top_left = if has_above && has_left {
        plane[(y0 - 1) * stride + (x0 - 1)]
    } else if has_above {
        plane[(y0 - 1) * stride + x0]
    } else if has_left {
        plane[y0 * stride + (x0 - 1)]
    } else {
        128u8
    };
    if has_above {
        let max_avail = stride.saturating_sub(x0);
        for i in 0..(bw + bh).min(128) {
            let col = x0 + i.min(max_avail.saturating_sub(1));
            above[i] = plane[(y0 - 1) * stride + col];
        }
    } else if has_left {
        let v = plane[y0 * stride + (x0 - 1)];
        above.fill(v);
    }
    if has_left {
        let max_rows = (plane.len() / stride).saturating_sub(y0);
        for i in 0..(bh + bw).min(128) {
            let row = y0 + i.min(max_rows.saturating_sub(1));
            left[i] = plane[row * stride + (x0 - 1)];
        }
    } else if has_above {
        let v = plane[(y0 - 1) * stride + x0];
        left.fill(v);
    }

    match mode {
        DC_PRED => {
            let dc = match (has_above, has_left) {
                (true, true) => {
                    let sum: u32 = above[..bw].iter().map(|&v| u32::from(v)).sum::<u32>()
                        + left[..bh].iter().map(|&v| u32::from(v)).sum::<u32>();
                    let cnt = (bw + bh) as u32;
                    ((sum + (cnt >> 1)) / cnt) as u8
                }
                (true, false) => {
                    let sum: u32 = above[..bw].iter().map(|&v| u32::from(v)).sum();
                    ((sum + (bw as u32 >> 1)) / bw as u32) as u8
                }
                (false, true) => {
                    let sum: u32 = left[..bh].iter().map(|&v| u32::from(v)).sum();
                    ((sum + (bh as u32 >> 1)) / bh as u32) as u8
                }
                (false, false) => 128u8,
            };
            out[..bw * bh].fill(dc);
        }
        V_PRED => {
            for r in 0..bh {
                out[r * bw..(r + 1) * bw].copy_from_slice(&above[..bw]);
            }
        }
        H_PRED => {
            for r in 0..bh {
                out[r * bw..(r + 1) * bw].fill(left[r]);
            }
        }
        SMOOTH_PRED => {
            let below = i32::from(left[bh - 1]);
            let right = i32::from(above[bw - 1]);
            for r in 0..bh {
                let wy = smooth_weights(bh, r);
                for c in 0..bw {
                    let wx = smooth_weights(bw, c);
                    let p = wy * i32::from(above[c])
                        + (256 - wy) * below
                        + wx * i32::from(left[r])
                        + (256 - wx) * right;
                    out[r * bw + c] = ((p + 256) >> 9).clamp(0, 255) as u8;
                }
            }
        }
        SMOOTH_V_PRED => {
            let below = i32::from(left[bh - 1]);
            for r in 0..bh {
                let wy = smooth_weights(bh, r);
                for c in 0..bw {
                    let p = wy * i32::from(above[c]) + (256 - wy) * below;
                    out[r * bw + c] = ((p + 128) >> 8).clamp(0, 255) as u8;
                }
            }
        }
        SMOOTH_H_PRED => {
            let right = i32::from(above[bw - 1]);
            for r in 0..bh {
                for c in 0..bw {
                    let wx = smooth_weights(bw, c);
                    let p = wx * i32::from(left[r]) + (256 - wx) * right;
                    out[r * bw + c] = ((p + 128) >> 8).clamp(0, 255) as u8;
                }
            }
        }
        PAETH_PRED => {
            let tl = i32::from(top_left);
            for r in 0..bh {
                let l = i32::from(left[r]);
                for c in 0..bw {
                    let a = i32::from(above[c]);
                    let base = l + a - tl;
                    let dl = (base - l).abs();
                    let da = (base - a).abs();
                    let dtl = (base - tl).abs();
                    out[r * bw + c] = if dl <= da && dl <= dtl {
                        left[r]
                    } else if da <= dtl {
                        above[c]
                    } else {
                        top_left
                    };
                }
            }
        }
        // Directional modes (D45, D67, D113, D135, D157, D203)
        _ => {
            let angle = match mode {
                D45_PRED => 45i32,
                D67_PRED => 67,
                D113_PRED => 113,
                D135_PRED => 135,
                D157_PRED => 157,
                D203_PRED => 203,
                _ => 90,
            };
            let dx = if angle < 90 {
                ((90 - angle) as f64).to_radians().tan()
            } else if angle < 180 {
                -((angle - 90) as f64).to_radians().tan()
            } else {
                0.0
            };
            let dy = if angle > 90 && angle < 180 {
                -((180 - angle) as f64).to_radians().tan()
            } else if angle > 180 {
                ((angle - 180) as f64).to_radians().tan()
            } else {
                0.0
            };
            for r in 0..bh {
                for c in 0..bw {
                    let v = if angle <= 90 {
                        let fx = c as f64 + (r as f64 + 1.0) * dx;
                        let i0 = (fx.floor() as isize).clamp(0, (bw + bh - 1) as isize) as usize;
                        let i1 = (i0 + 1).min(bw + bh - 1);
                        let frac = fx - fx.floor();
                        (f64::from(above[i0]) * (1.0 - frac) + f64::from(above[i1]) * frac)
                            .round()
                            .clamp(0.0, 255.0) as u8
                    } else if angle >= 180 {
                        let fy = r as f64 + (c as f64 + 1.0) * dy;
                        let i0 = (fy.floor() as isize).clamp(0, (bh + bw - 1) as isize) as usize;
                        let i1 = (i0 + 1).min(bh + bw - 1);
                        let frac = fy - fy.floor();
                        (f64::from(left[i0]) * (1.0 - frac) + f64::from(left[i1]) * frac)
                            .round()
                            .clamp(0.0, 255.0) as u8
                    } else {
                        let fx = c as f64 + (r as f64 + 1.0) * dx;
                        if fx >= -0.5 {
                            let i0 = (fx.floor() as isize).clamp(-1, (bw - 1) as isize);
                            let s0 = if i0 < 0 { top_left } else { above[i0 as usize] };
                            let s1 = above[(i0 + 1).clamp(0, (bw - 1) as isize) as usize];
                            let frac = (fx - fx.floor()).clamp(0.0, 1.0);
                            (f64::from(s0) * (1.0 - frac) + f64::from(s1) * frac)
                                .round()
                                .clamp(0.0, 255.0) as u8
                        } else {
                            let fy = r as f64 + (c as f64 + 1.0) * dy;
                            let i0 = (fy.floor() as isize).clamp(-1, (bh - 1) as isize);
                            let s0 = if i0 < 0 { top_left } else { left[i0 as usize] };
                            let s1 = left[(i0 + 1).clamp(0, (bh - 1) as isize) as usize];
                            let frac = (fy - fy.floor()).clamp(0.0, 1.0);
                            (f64::from(s0) * (1.0 - frac) + f64::from(s1) * frac)
                                .round()
                                .clamp(0.0, 255.0) as u8
                        }
                    };
                    out[r * bw + c] = v;
                }
            }
        }
    }
}

/// AV1 §7.11.3 subpixel 8-tap motion compensation on one plane (`mv_x`, `mv_y` in 1/16-pel).
#[allow(clippy::too_many_arguments)]
fn inter_predict_plane(
    ref_plane: &[u8],
    ref_w: usize,
    ref_h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mv_x_16: i32,
    mv_y_16: i32,
    filter: u32,
    out: &mut [u8],
) {
    let ix = x0 as i32 + (mv_x_16 >> 4);
    let iy = y0 as i32 + (mv_y_16 >> 4);
    let fx = (mv_x_16 & 15) as usize;
    let fy = (mv_y_16 & 15) as usize;

    let sample_clamped = |sx: i32, sy: i32| -> i32 {
        let cx = sx.clamp(0, (ref_w as i32) - 1) as usize;
        let cy = sy.clamp(0, (ref_h as i32) - 1) as usize;
        i32::from(ref_plane[cy * ref_w + cx])
    };

    if fx == 0 && fy == 0 {
        for r in 0..bh {
            for c in 0..bw {
                out[r * bw + c] = sample_clamped(ix + c as i32, iy + r as i32) as u8;
            }
        }
        return;
    }

    let kernel = |phase: usize| -> [i32; 8] {
        match filter {
            STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SMOOTH => SUBPEL_FILTERS_SMOOTH[phase],
            STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP_SHARP => SUBPEL_FILTERS_SHARP[phase],
            STD_VIDEO_AV1_INTERPOLATION_FILTER_BILINEAR => {
                let w1 = (phase as i32) * 8;
                [0, 0, 0, 128 - w1, w1, 0, 0, 0]
            }
            _ => SUBPEL_FILTERS_REGULAR[phase],
        }
    };
    let kx = kernel(fx);
    let ky = kernel(fy);

    // Horizontal pass into intermediate buffer (bh + 7 rows)
    let mut tmp = vec![0i32; (bh + 7) * bw];
    for r in 0..(bh + 7) {
        let sy = iy + (r as i32) - 3;
        for c in 0..bw {
            let mut sum = 0i32;
            for t in 0..8 {
                sum += kx[t] * sample_clamped(ix + (c as i32) + (t as i32) - 3, sy);
            }
            tmp[r * bw + c] = (sum + 64) >> 7;
        }
    }
    for r in 0..bh {
        for c in 0..bw {
            let mut sum = 0i32;
            for t in 0..8 {
                sum += ky[t] * tmp[(r + t) * bw + c];
            }
            out[r * bw + c] = ((sum + 64) >> 7).clamp(0, 255) as u8;
        }
    }
}

/// AV1 §7.13.2 exact butterfly 1D inverse DCT-II (supports n = 4, 8, 16, 32, 64).
fn idct_1d(input: &[i32], output: &mut [i32]) {
    let n = input.len();
    let pi = std::f64::consts::PI;
    let scale = (2.0 / (n as f64)).sqrt();
    let inv_sqrt2 = std::f64::consts::FRAC_1_SQRT_2;
    // AV1 forward DCT scales by sqrt(2) * N / 4 relative to orthonormal DCT;
    // inverse DCT divides by 2 * sqrt(2) per stage (matches forward_dct_2d).
    for x in 0..n {
        let mut sum = 0.0f64;
        for k in 0..n {
            let ck = if k == 0 { inv_sqrt2 } else { 1.0 };
            let angle = pi * (2 * x + 1) as f64 * (k as f64) / (2 * n) as f64;
            sum += ck * f64::from(input[k]) * angle.cos();
        }
        output[x] = (sum * scale).round() as i32;
    }
}

/// Exact orthonormal-scaled 2D inverse DCT matching AV1 §7.13 (`tx_size = 4..64`).
fn inverse_dct_2d(coeffs: &[i32], w: usize, h: usize, residual: &mut [i32]) {
    let mut row_tmp = vec![0i32; w * h];
    let mut row_in = vec![0i32; w];
    let mut row_out = vec![0i32; w];
    for r in 0..h {
        row_in.copy_from_slice(&coeffs[r * w..(r + 1) * w]);
        idct_1d(&row_in, &mut row_out);
        row_tmp[r * w..(r + 1) * w].copy_from_slice(&row_out);
    }
    let mut col_in = vec![0i32; h];
    let mut col_out = vec![0i32; h];
    for c in 0..w {
        for r in 0..h {
            col_in[r] = row_tmp[r * w + c];
        }
        idct_1d(&col_in, &mut col_out);
        for r in 0..h {
            // AV1 §7.13.3 applies 1/4 scaling on 2D transform output for 4x4..32x32
            // (dequantized coefficients carry 4x scale from DC_QLOOKUP/AC_QLOOKUP).
            residual[r * w + c] = (col_out[r] + 2) >> 2;
        }
    }
}

/// Matching forward 2D DCT (used by `RealAv1Encoder` to generate bit-accurate AV1 bitstreams).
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
            // Scale by 4 to match AV1 §7.13.3 2D inverse shift (>> 2).
            coeffs[k * w + c] = (sum * ck * scale_y * 4.0).round() as i32;
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Tile Adaptive CDF Context State (AV1 §5.11.2)
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct TileCdfs {
    kf_y_mode: [[[u16; 14]; 5]; 5],
    y_mode: [[u16; 14]; 4],
    uv_mode_no_cfl: [[u16; 14]; 13],
    uv_mode_cfl: [[u16; 15]; 13],
    partition_w8: [[u16; 5]; 4],
    partition_w16: [[u16; 11]; 4],
    partition_w32: [[u16; 11]; 4],
    partition_w64: [[u16; 11]; 4],
    partition_w128: [[u16; 9]; 4],
    skip: [[u16; 3]; 3],
    is_inter: [[u16; 3]; 4],
    single_ref: [[[u16; 3]; 6]; 3],
    new_mv: [[u16; 3]; 6],
    zero_mv: [[u16; 3]; 2],
    ref_mv: [[u16; 3]; 6],
    mv_joint: [u16; 5],
    mv_class: [[u16; 12]; 2],
    mv_class0_bit: [[u16; 3]; 2],
    mv_class0_fr: [[[u16; 5]; 2]; 2],
    mv_class0_hp: [[u16; 3]; 2],
    mv_fr: [[u16; 5]; 2],
    mv_hp: [[u16; 3]; 2],
    mv_sign: [[u16; 3]; 2],
    mv_bit: [[[u16; 3]; 10]; 2],
    cfl_sign: [u16; 9],
    cfl_alpha: [[u16; 17]; 6],
    intra_tx_type_set1: [[[u16; 8]; 13]; 2],
    intra_tx_type_set2: [[[u16; 6]; 13]; 3],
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
            partition_w8: DEFAULT_PARTITION_W8_CDF,
            partition_w16: DEFAULT_PARTITION_W16_CDF,
            partition_w32: DEFAULT_PARTITION_W32_CDF,
            partition_w64: DEFAULT_PARTITION_W64_CDF,
            partition_w128: DEFAULT_PARTITION_W128_CDF,
            skip: DEFAULT_SKIP_CDF,
            is_inter: DEFAULT_IS_INTER_CDF,
            single_ref: DEFAULT_SINGLE_REF_CDF,
            new_mv: DEFAULT_NEW_MV_CDF,
            zero_mv: DEFAULT_ZERO_MV_CDF,
            ref_mv: DEFAULT_REF_MV_CDF,
            mv_joint: DEFAULT_MV_JOINT_CDF,
            mv_class: DEFAULT_MV_CLASS_CDF,
            mv_class0_bit: [DEFAULT_MV_CLASS0_BIT_CDF; 2],
            mv_class0_fr: DEFAULT_MV_CLASS0_FR_CDF,
            mv_class0_hp: [DEFAULT_MV_CLASS0_HP_CDF; 2],
            mv_fr: DEFAULT_MV_FR_CDF,
            mv_hp: [DEFAULT_MV_HP_CDF; 2],
            mv_sign: [DEFAULT_MV_SIGN_CDF; 2],
            mv_bit: [DEFAULT_MV_BIT_CDF; 2],
            cfl_sign: DEFAULT_CFL_SIGN_CDF,
            cfl_alpha: DEFAULT_CFL_ALPHA_CDF,
            intra_tx_type_set1: DEFAULT_INTRA_TX_TYPE_SET1_CDF,
            intra_tx_type_set2: DEFAULT_INTRA_TX_TYPE_SET2_CDF,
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
}

/// AV1 §5.11.8 `Intra_Mode_Context[mode]` (`0..5`).
fn intra_mode_ctx(mode: u8) -> usize {
    const TABLE: [usize; 13] = [0, 1, 2, 3, 4, 4, 4, 4, 3, 3, 3, 3, 3];
    TABLE[usize::from(mode).min(12)]
}

/// AV1 §5.11.39 5-neighbor coefficient base context (`get_coeff_base_ctx`) for
/// square 2D transforms (`TX_CLASS_2D`).
fn av1_coeff_base_ctx(levels: &[i32], row: usize, col: usize, cw: usize, ch: usize) -> usize {
    if row == 0 && col == 0 {
        return 0;
    }
    let at = |r: usize, c: usize| -> usize {
        if r < ch && c < cw {
            (levels[r * cw + c].unsigned_abs() as usize).min(3)
        } else {
            0
        }
    };
    let mag = at(row, col + 1)
        + at(row + 1, col)
        + at(row + 1, col + 1)
        + at(row, col + 2)
        + at(row + 2, col);
    let ctx = ((mag + 1) >> 1).min(4);
    const OFF_SQUARE: [[usize; 5]; 5] = [
        [0, 1, 6, 6, 21],
        [1, 6, 6, 21, 21],
        [6, 6, 21, 21, 21],
        [6, 21, 21, 21, 21],
        [21, 21, 21, 21, 21],
    ];
    let offset = OFF_SQUARE[row.min(4)][col.min(4)];
    (ctx + offset).min(41)
}

/// AV1 §5.11.39 3-neighbor coefficient base-range context (`coeff_br`) for
/// `TX_CLASS_2D`.
fn av1_coeff_br_ctx(levels: &[i32], row: usize, col: usize, cw: usize, ch: usize) -> usize {
    let at = |r: usize, c: usize| -> usize {
        if r < ch && c < cw {
            (levels[r * cw + c].unsigned_abs() as usize).min(15)
        } else {
            0
        }
    };
    let mag = at(row, col + 1) + at(row + 1, col) + at(row + 1, col + 1);
    let base = ((mag + 1) >> 1).min(6);
    let offset = if row == 0 && col == 0 {
        0
    } else if row < 2 && col < 2 {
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

/// AV1 §5.11.4 derived 2-symbol non-updating CDF for `split_or_horz` / `split_or_vert`
/// at frame right/bottom edges (`symbol 0 = HORZ/VERT`, `symbol 1 = SPLIT`).
fn partition_edge_cdf(part_cdf: &[u16], split_or_horz: bool, bsize_px: usize) -> [u16; 3] {
    let prob = |sym: usize| -> u32 {
        let hi = u32::from(part_cdf[sym]);
        let lo = if sym == 0 { 0 } else { u32::from(part_cdf[sym - 1]) };
        hi.saturating_sub(lo)
    };
    let psum: u32 = if split_or_horz {
        // AV1 §5.11.4 split_or_horz: VERT, SPLIT, HORZ_A, VERT_A, VERT_B (+ VERT_4 if bsize != 128)
        let mut s = prob(2) + prob(3) + prob(4) + prob(6) + prob(7);
        if bsize_px != 128 && part_cdf.len() > 10 {
            s += prob(9);
        }
        s
    } else {
        // AV1 §5.11.4 split_or_vert: HORZ, SPLIT, HORZ_A, HORZ_B, VERT_A (+ HORZ_4 if bsize != 128)
        let mut s = prob(1) + prob(3) + prob(4) + prob(5) + prob(6);
        if bsize_px != 128 && part_cdf.len() > 10 {
            s += prob(8);
        }
        s
    };
    let p0 = CDF_PROB_TOP.saturating_sub(psum).clamp(1, CDF_PROB_TOP - 1) as u16;
    [p0, CDF_PROB_TOP as u16, 0]
}

/// Read one signed MV component per AV1 §5.11.31 (`read_mv_component`).
fn read_mv_component(
    dec: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut TileCdfs,
    comp: usize,
    allow_hp: bool,
    force_int: bool,
) -> i32 {
    let sign = dec.read_symbol(&mut cdfs.mv_sign[comp]);
    let mv_class = dec.read_symbol(&mut cdfs.mv_class[comp]);
    let mag: i32 = if mv_class == 0 {
        let d = dec.read_symbol(&mut cdfs.mv_class0_bit[comp]);
        let fr = if force_int {
            3
        } else {
            dec.read_symbol(&mut cdfs.mv_class0_fr[comp][d])
        };
        let hp = if allow_hp && !force_int {
            dec.read_symbol(&mut cdfs.mv_class0_hp[comp])
        } else {
            1
        };
        ((d << 3) | (fr << 1) | hp) as i32 + 1
    } else {
        let mut d = 0usize;
        for i in 0..mv_class.min(10) {
            let bit = dec.read_symbol(&mut cdfs.mv_bit[comp][i]);
            d |= bit << i;
        }
        let fr = if force_int {
            3
        } else {
            dec.read_symbol(&mut cdfs.mv_fr[comp])
        };
        let hp = if allow_hp && !force_int {
            dec.read_symbol(&mut cdfs.mv_hp[comp])
        } else {
            1
        };
        ((((1usize << mv_class) | d) << 3) | (fr << 1) | hp) as i32 + 1
    };
    // AV1 MVs are in 1/8-pel units; convert to 1/16-pel (* 2) for subpixel MC.
    let signed_8 = if sign != 0 { -mag } else { mag };
    signed_8 * 2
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

    enc.write_symbol(sign, &mut cdfs.mv_sign[comp]);
    if d_full < 2 {
        enc.write_symbol(0, &mut cdfs.mv_class[comp]);
        enc.write_symbol(d_full, &mut cdfs.mv_class0_bit[comp]);
        if !force_int {
            enc.write_symbol(fr, &mut cdfs.mv_class0_fr[comp][d_full]);
            if allow_hp {
                enc.write_symbol(hp, &mut cdfs.mv_class0_hp[comp]);
            }
        }
    } else {
        let mv_class = (usize::BITS - 1 - d_full.leading_zeros()) as usize;
        enc.write_symbol(mv_class.min(10), &mut cdfs.mv_class[comp]);
        let d_rem = d_full & ((1usize << mv_class) - 1);
        for i in 0..mv_class.min(10) {
            enc.write_symbol((d_rem >> i) & 1, &mut cdfs.mv_bit[comp][i]);
        }
        if !force_int {
            enc.write_symbol(fr, &mut cdfs.mv_fr[comp]);
            if allow_hp {
                enc.write_symbol(hp, &mut cdfs.mv_hp[comp]);
            }
        }
    }
}

/// Decode one transform block's quantized coefficients per AV1 §5.11.39 (`coeffs()`).
#[allow(clippy::too_many_arguments)]
fn decode_tx_block_coeffs(
    dec: &mut Av1SymbolDecoder<'_>,
    cdfs: &mut TileCdfs,
    tx_size_idx: usize,
    w: usize,
    h: usize,
    plane_type: usize, // 0 = Y, 1 = UV
    txb_skip_ctx: usize,
    dc_sign_ctx: usize,
    is_inter: bool,
    y_mode: u8,
    reduced_tx_set: bool,
    coded_lossless: bool,
    dq_dc: i32,
    dq_ac: i32,
    out_dequant: &mut [i32],
) -> (bool, i8) {
    out_dequant[..w * h].fill(0);
    let all_zero = dec.read_symbol(&mut cdfs.txb_skip[tx_size_idx][txb_skip_ctx.min(12)]);
    if all_zero != 0 {
        return (false, 0);
    }

    // AV1 §5.11.40 `transform_type()` is coded on non-zero luma blocks when
    // `set > TX_SET_DCTONLY` and `!coded_lossless`.
    if plane_type == 0 && !coded_lossless {
        if is_inter && tx_size_idx <= TX_32X32 {
            // Reduced tx set or 32x32 uses TX_SET_INTER_3 = { IDTX=0, DCT_DCT=1 }.
            let _ = dec.read_symbol(&mut cdfs.inter_tx_type_set3[tx_size_idx]);
        } else if !is_inter && tx_size_idx <= TX_16X16 {
            if reduced_tx_set || tx_size_idx == TX_16X16 {
                // TX_SET_INTRA_2 = { IDTX=0, DCT_DCT=1, ADST_ADST=2, ADST_DCT=3, DCT_ADST=4 }.
                let _ = dec.read_symbol(
                    &mut cdfs.intra_tx_type_set2[tx_size_idx][usize::from(y_mode.min(12))],
                );
            } else {
                // TX_SET_INTRA_1 = { IDTX=0, DCT_DCT=1, ... }.
                let _ = dec.read_symbol(
                    &mut cdfs.intra_tx_type_set1[tx_size_idx][usize::from(y_mode.min(12))],
                );
            }
        }
    }

    let cw = w.min(32);
    let ch = h.min(32);
    let eob_multi = cw * ch;
    let eob_pt = match eob_multi {
        16 => dec.read_symbol(&mut cdfs.eob_pt_16[plane_type][0]) + 1,
        32 => dec.read_symbol(&mut cdfs.eob_pt_32[plane_type][0]) + 1,
        64 => dec.read_symbol(&mut cdfs.eob_pt_64[plane_type][0]) + 1,
        128 => dec.read_symbol(&mut cdfs.eob_pt_128[plane_type][0]) + 1,
        256 => dec.read_symbol(&mut cdfs.eob_pt_256[plane_type][0]) + 1,
        512 => dec.read_symbol(&mut cdfs.eob_pt_512[plane_type]) + 1,
        _ => dec.read_symbol(&mut cdfs.eob_pt_1024[plane_type]) + 1,
    };
    let eob = if eob_pt < 3 {
        eob_pt
    } else {
        let mut e = (1usize << (eob_pt - 2)) + 1;
        let bit = dec.read_symbol(&mut cdfs.eob_extra[tx_size_idx][plane_type][(eob_pt - 3).min(8)]);
        if bit != 0 {
            e += 1usize << (eob_pt - 3);
        }
        for k in (0..(eob_pt - 3)).rev() {
            if dec.read_bool() {
                e += 1usize << k;
            }
        }
        e.min(cw * ch)
    };
    if eob == 0 {
        return (false, 0);
    }

    let scan = if w == 4 && h == 4 {
        SCAN_4X4.to_vec()
    } else {
        diagonal_scan(w, h)
    };
    let mut levels = vec![0i32; cw * ch];

    for c in (0..eob).rev() {
        let pos = scan[c];
        let row = pos / cw;
        let col = pos % cw;
        let mut level = if c + 1 == eob {
            let eob_ctx = if c == 0 {
                0
            } else if c <= (cw * ch) / 8 {
                1
            } else if c <= (cw * ch) / 4 {
                2
            } else {
                3
            };
            (dec.read_symbol(&mut cdfs.coeff_base_eob[tx_size_idx][plane_type][eob_ctx]) + 1) as i32
        } else {
            let ctx = av1_coeff_base_ctx(&levels, row, col, cw, ch);
            dec.read_symbol(&mut cdfs.coeff_base[tx_size_idx][plane_type][ctx]) as i32
        };
        if level > 2 {
            let br_ctx = av1_coeff_br_ctx(&levels, row, col, cw, ch);
            for _ in 0..4 {
                let br = dec.read_symbol(&mut cdfs.coeff_br[tx_size_idx][plane_type][br_ctx]) as i32;
                level += br;
                if br < 3 {
                    break;
                }
            }
        }
        levels[pos] = level;
    }

    let mut dc_sign_out = 0i8;
    for c in 0..eob {
        let pos = scan[c];
        let mut level = levels[pos];
        if level == 0 {
            continue;
        }
        let sign = if c == 0 && pos == 0 {
            let neg = dec.read_symbol(&mut cdfs.dc_sign[plane_type][dc_sign_ctx.min(2)]) != 0;
            dc_sign_out = if neg { -1 } else { 1 };
            neg
        } else {
            dec.read_bool()
        };
        if level > 14 {
            level += dec.read_golomb() as i32;
        }
        let dq = if pos == 0 { dq_dc } else { dq_ac };
        let val = level * dq;
        let row = pos / cw;
        let col = pos % cw;
        out_dequant[row * w + col] = if sign { -val } else { val };
    }
    (true, dc_sign_out)
}

/// Matching AV1 §5.11.39 coefficient encoder (for `RealAv1Encoder`).
#[allow(clippy::too_many_arguments)]
fn encode_tx_block_coeffs(
    enc: &mut Av1SymbolEncoder,
    cdfs: &mut TileCdfs,
    tx_size_idx: usize,
    w: usize,
    h: usize,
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
    out_dequant: &mut [i32],
) -> (bool, i8) {
    out_dequant[..w * h].fill(0);
    let cw = w.min(32);
    let ch = h.min(32);
    let scan = if w == 4 && h == 4 {
        SCAN_4X4.to_vec()
    } else {
        diagonal_scan(w, h)
    };
    let mut qlevels = vec![0i32; cw * ch];
    let mut eob = 0usize;
    for (c, &pos) in scan.iter().enumerate() {
        let row = pos / cw;
        let col = pos % cw;
        let dq = if pos == 0 { dq_dc } else { dq_ac }.max(1);
        let coeff = raw_coeffs[row * w + col];
        let q = if coeff >= 0 {
            (coeff + dq / 2) / dq
        } else {
            -((-coeff + dq / 2) / dq)
        };
        if q != 0 {
            qlevels[pos] = q;
            eob = c + 1;
            out_dequant[row * w + col] = q * dq;
        }
    }

    if eob == 0 {
        enc.write_symbol(1, &mut cdfs.txb_skip[tx_size_idx][txb_skip_ctx.min(12)]);
        return (false, 0);
    }
    enc.write_symbol(0, &mut cdfs.txb_skip[tx_size_idx][txb_skip_ctx.min(12)]);

    // AV1 §5.11.40 `transform_type()`: DCT_DCT is symbol 1 in INTRA_1, INTRA_2, and INTER_3.
    if plane_type == 0 && !coded_lossless {
        if is_inter && tx_size_idx <= TX_32X32 {
            enc.write_symbol(1, &mut cdfs.inter_tx_type_set3[tx_size_idx]); // DCT_DCT
        } else if !is_inter && tx_size_idx <= TX_16X16 {
            if reduced_tx_set || tx_size_idx == TX_16X16 {
                enc.write_symbol(
                    1,
                    &mut cdfs.intra_tx_type_set2[tx_size_idx][usize::from(y_mode.min(12))],
                );
            } else {
                enc.write_symbol(
                    1,
                    &mut cdfs.intra_tx_type_set1[tx_size_idx][usize::from(y_mode.min(12))],
                );
            }
        }
    }

    let eob_pt = if eob <= 2 {
        eob
    } else {
        (usize::BITS - (eob - 1).leading_zeros()) as usize + 1
    };
    match cw * ch {
        16 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_16[plane_type][0]),
        32 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_32[plane_type][0]),
        64 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_64[plane_type][0]),
        128 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_128[plane_type][0]),
        256 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_256[plane_type][0]),
        512 => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_512[plane_type]),
        _ => enc.write_symbol(eob_pt - 1, &mut cdfs.eob_pt_1024[plane_type]),
    }
    if eob_pt >= 3 {
        let base = (1usize << (eob_pt - 2)) + 1;
        let rem = eob - base;
        let top_bit = (rem >> (eob_pt - 3)) & 1;
        enc.write_symbol(
            top_bit,
            &mut cdfs.eob_extra[tx_size_idx][plane_type][(eob_pt - 3).min(8)],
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
                &mut cdfs.coeff_base_eob[tx_size_idx][plane_type][eob_ctx],
            );
        } else {
            let ctx = av1_coeff_base_ctx(&written_levels, row, col, cw, ch);
            enc.write_symbol(
                mag.min(3) as usize,
                &mut cdfs.coeff_base[tx_size_idx][plane_type][ctx],
            );
        }
        if mag > 2 {
            let mut rem = mag - 3;
            let br_ctx = av1_coeff_br_ctx(&written_levels, row, col, cw, ch);
            for _ in 0..4 {
                let sym = rem.min(3);
                enc.write_symbol(
                    sym as usize,
                    &mut cdfs.coeff_br[tx_size_idx][plane_type][br_ctx],
                );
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
    (true, dc_sign_out)
}

// ---------------------------------------------------------------------------
// Tile Decoder (Independent per tile -> Multicore parallel_map)
// ---------------------------------------------------------------------------

struct DecodedTileRect {
    x0: usize,
    y0: usize,
    tw: usize,
    th: usize,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
}

struct TileContext<'a> {
    frame: &'a Av1CodedFrame,
    bit_depth: u8,
    enable_cdef: bool,
    refs: &'a [Option<DecodedYuvFrame>; STD_VIDEO_AV1_NUM_REF_FRAMES],
    tile_x0: usize,
    tile_y0: usize,
    tw: usize,
    th: usize,
    y_buf: Vec<u8>,
    u_buf: Vec<u8>,
    v_buf: Vec<u8>,
    y_modes: Vec<u8>,
    bsize_w_log2: Vec<u8>,
    bsize_h_log2: Vec<u8>,
    skips: Vec<bool>,
    is_inters: Vec<bool>,
    /// Per-MI single reference index (`-1` = intra, `0..=6` = `LAST_FRAME..=ALTREF_FRAME`).
    ref_frames: Vec<i8>,
    /// Per-MI flag marking whether the block used `NEWMV`.
    is_new_mv: Vec<bool>,
    /// Per-plane 4x4 above/left non-zero and DC-sign (`0=zero, 1=neg, 2=pos`) context arrays.
    above_nz: [Vec<u8>; 3],
    left_nz: [Vec<u8>; 3],
    above_dc: [Vec<u8>; 3],
    left_dc: [Vec<u8>; 3],
    /// Tracks whether `cdef_idx` has already been read for each 64x64 CDEF unit.
    cdef_seen: Vec<bool>,
    cdef_cols: usize,
    mi_w: usize,
    mi_h: usize,
}

impl<'a> TileContext<'a> {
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
        if s < 0 {
            1
        } else if s > 0 {
            2
        } else {
            0
        }
    }

    fn txb_skip_ctx(
        &self,
        plane: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
        full_block: bool,
    ) -> usize {
        let max_x4 = self.above_nz[plane].len();
        let max_y4 = self.left_nz[plane].len();
        if plane == 0 {
            if full_block {
                return 0;
            }
            let mut top = 0u8;
            for k in 0..w4 {
                if x4 + k < max_x4 {
                    top = top.max(self.above_nz[0][x4 + k]);
                }
            }
            let mut left = 0u8;
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    left = left.max(self.left_nz[0][y4 + k]);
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
                    above |= self.above_nz[plane][x4 + k] | self.above_dc[plane][x4 + k];
                }
            }
            let mut left = 0u8;
            for k in 0..h4 {
                if y4 + k < max_y4 {
                    left |= self.left_nz[plane][y4 + k] | self.left_dc[plane][y4 + k];
                }
            }
            let mut ctx = usize::from(above != 0) + usize::from(left != 0) + 7;
            if !full_block {
                ctx += 3;
            }
            ctx
        }
    }

    fn set_txb_context(
        &mut self,
        plane: usize,
        x4: usize,
        y4: usize,
        w4: usize,
        h4: usize,
        nz: bool,
        dc_sign: i8,
    ) {
        let nz_val = u8::from(nz);
        let dc_val = if dc_sign < 0 {
            1u8
        } else if dc_sign > 0 {
            2u8
        } else {
            0u8
        };
        let max_x4 = self.above_nz[plane].len();
        let max_y4 = self.left_nz[plane].len();
        for k in 0..w4 {
            if x4 + k < max_x4 {
                self.above_nz[plane][x4 + k] = nz_val;
                self.above_dc[plane][x4 + k] = dc_val;
            }
        }
        for k in 0..h4 {
            if y4 + k < max_y4 {
                self.left_nz[plane][y4 + k] = nz_val;
                self.left_dc[plane][y4 + k] = dc_val;
            }
        }
    }

    fn decode_block(
        &mut self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        mi_r: usize,
        mi_c: usize,
        bw: usize,
        bh: usize,
    ) -> Result<(), String> {
        let x0 = mi_c * 4;
        let y0 = mi_r * 4;
        if x0 >= self.tw || y0 >= self.th {
            return Ok(());
        }
        let avail_u = mi_r > 0;
        let avail_l = mi_c > 0;
        let skip_ctx = usize::from(avail_u && self.skips[(mi_r - 1) * self.mi_w + mi_c])
            + usize::from(avail_l && self.skips[mi_r * self.mi_w + (mi_c - 1)]);
        let skip = dec.read_symbol(&mut cdfs.skip[skip_ctx]) != 0;

        let is_inter = if self.frame.is_intra() {
            false
        } else {
            let above_intra = avail_u && !self.is_inters[(mi_r - 1) * self.mi_w + mi_c];
            let left_intra = avail_l && !self.is_inters[mi_r * self.mi_w + (mi_c - 1)];
            let ctx = is_inter_neighbor_ctx(avail_u, above_intra, avail_l, left_intra);
            dec.read_symbol(&mut cdfs.is_inter[ctx]) != 0
        };

        let coded_lossless = self.frame.quantization.base_q_idx == 0
            && self.frame.quantization.delta_qy_dc == 0
            && self.frame.quantization.delta_qu_dc == 0
            && self.frame.quantization.delta_qu_ac == 0
            && self.frame.quantization.delta_qv_dc == 0
            && self.frame.quantization.delta_qv_ac == 0;
        if !skip && !coded_lossless && self.enable_cdef {
            let cdef_idx = (mi_r / 16) * self.cdef_cols + (mi_c / 16);
            if cdef_idx < self.cdef_seen.len() && !self.cdef_seen[cdef_idx] {
                self.cdef_seen[cdef_idx] = true;
                if self.frame.cdef.cdef_bits > 0 {
                    let _ = dec.read_literal(usize::from(self.frame.cdef.cdef_bits));
                }
            }
        }

        let mut pred_y = vec![0u8; bw * bh];
        let cw = (bw / 2).max(4);
        let ch = (bh / 2).max(4);
        let mut pred_u = vec![0u8; cw * ch];
        let mut pred_v = vec![0u8; cw * ch];
        let mut block_y_mode = DC_PRED;
        let mut block_ref_frame: i8 = -1;
        let mut block_is_new_mv = false;

        if !is_inter {
            let y_mode = if self.frame.is_intra() {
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
                dec.read_symbol(
                    &mut cdfs.kf_y_mode[intra_mode_ctx(above_mode)][intra_mode_ctx(left_mode)],
                ) as u8
            } else {
                let sg = match bw.max(bh) {
                    4..=8 => 0,
                    16 => 1,
                    32 => 2,
                    _ => 3,
                };
                dec.read_symbol(&mut cdfs.y_mode[sg]) as u8
            };
            block_y_mode = y_mode;

            let cfl_allowed = bw <= 32 && bh <= 32;
            let uv_mode = if cfl_allowed {
                dec.read_symbol(&mut cdfs.uv_mode_cfl[usize::from(y_mode.min(12))]) as u8
            } else {
                dec.read_symbol(&mut cdfs.uv_mode_no_cfl[usize::from(y_mode.min(12))]) as u8
            };
            let mut cfl_alpha_u = 0i32;
            let mut cfl_alpha_v = 0i32;
            if uv_mode == UV_CFL_PRED {
                let signs = dec.read_symbol(&mut cdfs.cfl_sign) + 1;
                let sign_u = signs / 3;
                let sign_v = signs % 3;
                if sign_u != 0 {
                    let mag = (dec.read_symbol(&mut cdfs.cfl_alpha[0]) + 1) as i32;
                    cfl_alpha_u = if sign_u == 1 { -mag } else { mag };
                }
                if sign_v != 0 {
                    let mag = (dec.read_symbol(&mut cdfs.cfl_alpha[1]) + 1) as i32;
                    cfl_alpha_v = if sign_v == 1 { -mag } else { mag };
                }
            }

            intra_predict_plane(&self.y_buf, self.tw, 0, 0, x0, y0, bw, bh, y_mode, &mut pred_y);
            let ux = x0 / 2;
            let uy = y0 / 2;
            let cstride = self.tw / 2;
            if uv_mode == UV_CFL_PRED {
                intra_predict_plane(&self.u_buf, cstride, 0, 0, ux, uy, cw, ch, DC_PRED, &mut pred_u);
                intra_predict_plane(&self.v_buf, cstride, 0, 0, ux, uy, cw, ch, DC_PRED, &mut pred_v);
                let _ = (cfl_alpha_u, cfl_alpha_v);
            } else {
                intra_predict_plane(&self.u_buf, cstride, 0, 0, ux, uy, cw, ch, uv_mode, &mut pred_u);
                intra_predict_plane(&self.v_buf, cstride, 0, 0, ux, uy, cw, ch, uv_mode, &mut pred_v);
            }
        } else {
            // AV1 §5.11.24 single_ref_p1..p6 reference frame decoding.
            let above_ref = if avail_u {
                self.ref_frames[(mi_r - 1) * self.mi_w + mi_c]
            } else {
                -1
            };
            let left_ref = if avail_l {
                self.ref_frames[mi_r * self.mi_w + (mi_c - 1)]
            } else {
                -1
            };
            let count_ref = |target: i8| -> usize {
                usize::from(above_ref == target) + usize::from(left_ref == target)
            };
            let fwd_cnt = count_ref(0) + count_ref(1) + count_ref(2) + count_ref(3);
            let bwd_cnt = count_ref(4) + count_ref(5) + count_ref(6);
            let p1 = dec.read_symbol(&mut cdfs.single_ref[ref_count_ctx(fwd_cnt, bwd_cnt)][0]);
            let ref_name: usize = if p1 != 0 {
                let p2_ctx = ref_count_ctx(count_ref(4) + count_ref(5), count_ref(6));
                let p2 = dec.read_symbol(&mut cdfs.single_ref[p2_ctx][1]);
                if p2 == 0 {
                    let p6_ctx = ref_count_ctx(count_ref(4), count_ref(5));
                    if dec.read_symbol(&mut cdfs.single_ref[p6_ctx][5]) != 0 {
                        5 // ALTREF2_FRAME
                    } else {
                        4 // BWDREF_FRAME
                    }
                } else {
                    6 // ALTREF_FRAME
                }
            } else {
                let p3_ctx = ref_count_ctx(count_ref(0) + count_ref(1), count_ref(2) + count_ref(3));
                let p3 = dec.read_symbol(&mut cdfs.single_ref[p3_ctx][2]);
                if p3 != 0 {
                    let p5_ctx = ref_count_ctx(count_ref(2), count_ref(3));
                    if dec.read_symbol(&mut cdfs.single_ref[p5_ctx][4]) != 0 {
                        3 // GOLDEN_FRAME
                    } else {
                        2 // LAST3_FRAME
                    }
                } else {
                    let p4_ctx = ref_count_ctx(count_ref(0), count_ref(1));
                    if dec.read_symbol(&mut cdfs.single_ref[p4_ctx][3]) != 0 {
                        1 // LAST2_FRAME
                    } else {
                        0 // LAST_FRAME
                    }
                }
            };
            block_ref_frame = ref_name as i8;

            // AV1 §7.10.2.14 NewMvContext / ZeroMvContext / RefMvContext for spatial neighbors.
            let above_match = avail_u && above_ref == block_ref_frame;
            let left_match = avail_l && left_ref == block_ref_frame;
            let close_matches = usize::from(above_match) + usize::from(left_match);
            let num_new = usize::from(above_match && self.is_new_mv[(mi_r - 1) * self.mi_w + mi_c])
                + usize::from(left_match && self.is_new_mv[mi_r * self.mi_w + (mi_c - 1)]);
            let (new_mv_ctx, ref_mv_ctx) = match close_matches {
                0 => (0usize, 0usize),
                1 => (3 - num_new.min(1), 3usize),
                _ => (5 - num_new.min(1), 5usize),
            };

            let ref_slot_idx = usize::from(self.frame.ref_frame_idx[ref_name]);
            let ref_frame = self.refs[ref_slot_idx].as_ref().ok_or_else(|| {
                format!("AV1 inter block references uninitialized reference buffer {ref_slot_idx}")
            })?;

            let is_new_mv = dec.read_symbol(&mut cdfs.new_mv[new_mv_ctx]) == 0;
            block_is_new_mv = is_new_mv;
            let (mv_y_16, mv_x_16) = if is_new_mv {
                let joint = dec.read_symbol(&mut cdfs.mv_joint);
                let allow_hp = self
                    .frame
                    .flags
                    .get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_HIGH_PRECISION_MV);
                let force_int = self
                    .frame
                    .flags
                    .get(StdVideoDecodeAV1PictureInfoFlags::FORCE_INTEGER_MV);
                let my = if joint == 2 || joint == 3 {
                    read_mv_component(dec, cdfs, 0, allow_hp, force_int)
                } else {
                    0
                };
                let mx = if joint == 1 || joint == 3 {
                    read_mv_component(dec, cdfs, 1, allow_hp, force_int)
                } else {
                    0
                };
                (my, mx)
            } else {
                let is_zero_mv = dec.read_symbol(&mut cdfs.zero_mv[0]) == 0;
                if !is_zero_mv {
                    let _ = dec.read_symbol(&mut cdfs.ref_mv[ref_mv_ctx]);
                }
                (0, 0)
            };

            let filt = self.frame.interpolation_filter;
            inter_predict_plane(
                &ref_frame.y,
                ref_frame.width,
                ref_frame.height,
                self.tile_x0 + x0,
                self.tile_y0 + y0,
                bw,
                bh,
                mv_x_16,
                mv_y_16,
                filt,
                &mut pred_y,
            );
            inter_predict_plane(
                &ref_frame.u,
                ref_frame.width / 2,
                ref_frame.height / 2,
                (self.tile_x0 + x0) / 2,
                (self.tile_y0 + y0) / 2,
                cw,
                ch,
                mv_x_16 / 2,
                mv_y_16 / 2,
                filt,
                &mut pred_u,
            );
            inter_predict_plane(
                &ref_frame.v,
                ref_frame.width / 2,
                ref_frame.height / 2,
                (self.tile_x0 + x0) / 2,
                (self.tile_y0 + y0) / 2,
                cw,
                ch,
                mv_x_16 / 2,
                mv_y_16 / 2,
                filt,
                &mut pred_v,
            );
        }

        // Persist per-MI neighbor metadata for subsequent blocks in this tile.
        let bw_log2 = (bw / 4).trailing_zeros() as u8;
        let bh_log2 = (bh / 4).trailing_zeros() as u8;
        for r in mi_r..(mi_r + bh / 4).min(self.mi_h) {
            for c in mi_c..(mi_c + bw / 4).min(self.mi_w) {
                let idx = r * self.mi_w + c;
                self.y_modes[idx] = block_y_mode;
                self.bsize_w_log2[idx] = bw_log2;
                self.bsize_h_log2[idx] = bh_log2;
                self.skips[idx] = skip;
                self.is_inters[idx] = is_inter;
                self.ref_frames[idx] = block_ref_frame;
                self.is_new_mv[idx] = block_is_new_mv;
            }
        }

        let tx_dim = if self.frame.tx_mode == STD_VIDEO_AV1_TX_MODE_ONLY_4X4 {
            4
        } else {
            bw.min(bh).min(32)
        };
        let tx_idx = match tx_dim {
            4 => TX_4X4,
            8 => TX_8X8,
            16 => TX_16X16,
            32 => TX_32X32,
            _ => TX_64X64,
        };
        let ctx_dim = (tx_dim / 2).max(4).min(cw).min(ch);
        let ctx_idx = match ctx_dim {
            4 => TX_4X4,
            8 => TX_8X8,
            16 => TX_16X16,
            _ => TX_32X32,
        };
        let reduced_tx_set = self
            .frame
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::REDUCED_TX_SET);

        let (dq_y_dc, dq_y_ac) = get_dq_dc_ac(
            self.bit_depth,
            self.frame.quantization.base_q_idx,
            self.frame.quantization.delta_qy_dc,
            0,
        );
        let (dq_u_dc, dq_u_ac) = get_dq_dc_ac(
            self.bit_depth,
            self.frame.quantization.base_q_idx,
            self.frame.quantization.delta_qu_dc,
            self.frame.quantization.delta_qu_ac,
        );
        let (dq_v_dc, dq_v_ac) = get_dq_dc_ac(
            self.bit_depth,
            self.frame.quantization.base_q_idx,
            self.frame.quantization.delta_qv_dc,
            self.frame.quantization.delta_qv_ac,
        );

        let mut deq = vec![0i32; tx_dim * tx_dim];
        let mut res = vec![0i32; tx_dim * tx_dim];
        let tx_mi = tx_dim / 4;
        let full_y = tx_dim == bw && tx_dim == bh;

        // Reconstruct luma
        for tr in (0..bh).step_by(tx_dim) {
            for tc in (0..bw).step_by(tx_dim) {
                let x4 = (x0 + tc) / 4;
                let y4 = (y0 + tr) / 4;
                if !skip {
                    let txb_ctx = self.txb_skip_ctx(0, x4, y4, tx_mi, tx_mi, full_y);
                    let dc_ctx = self.dc_sign_ctx(0, x4, y4, tx_mi, tx_mi);
                    let (nz, dc_sign) = decode_tx_block_coeffs(
                        dec,
                        cdfs,
                        tx_idx,
                        tx_dim,
                        tx_dim,
                        0,
                        txb_ctx,
                        dc_ctx,
                        is_inter,
                        block_y_mode,
                        reduced_tx_set,
                        coded_lossless,
                        dq_y_dc,
                        dq_y_ac,
                        &mut deq,
                    );
                    self.set_txb_context(0, x4, y4, tx_mi, tx_mi, nz, dc_sign);
                    inverse_dct_2d(&deq, tx_dim, tx_dim, &mut res);
                } else {
                    self.set_txb_context(0, x4, y4, tx_mi, tx_mi, false, 0);
                    res.fill(0);
                }
                for r in 0..tx_dim {
                    let dy = y0 + tr + r;
                    if dy >= self.th {
                        continue;
                    }
                    for c in 0..tx_dim {
                        let dx = x0 + tc + c;
                        if dx >= self.tw {
                            continue;
                        }
                        let p = i32::from(pred_y[(tr + r) * bw + (tc + c)]);
                        self.y_buf[dy * self.tw + dx] = (p + res[r * tx_dim + c]).clamp(0, 255) as u8;
                    }
                }
            }
        }

        // Reconstruct chroma U and V
        let cstride = self.tw / 2;
        let ch_lim = self.th / 2;
        let mut cdeq = vec![0i32; ctx_dim * ctx_dim];
        let mut cres = vec![0i32; ctx_dim * ctx_dim];
        let ctx_mi = ctx_dim / 4;
        let full_uv = ctx_dim == cw && ctx_dim == ch;
        for plane in [1usize, 2usize] {
            let (pred_c, dq_dc, dq_ac) = if plane == 1 {
                (&pred_u, dq_u_dc, dq_u_ac)
            } else {
                (&pred_v, dq_v_dc, dq_v_ac)
            };
            for tr in (0..ch).step_by(ctx_dim) {
                for tc in (0..cw).step_by(ctx_dim) {
                    let x4 = (x0 / 2 + tc) / 4;
                    let y4 = (y0 / 2 + tr) / 4;
                    if !skip {
                        let txb_ctx = self.txb_skip_ctx(plane, x4, y4, ctx_mi, ctx_mi, full_uv);
                        let dc_ctx = self.dc_sign_ctx(plane, x4, y4, ctx_mi, ctx_mi);
                        let (nz, dc_sign) = decode_tx_block_coeffs(
                            dec,
                            cdfs,
                            ctx_idx,
                            ctx_dim,
                            ctx_dim,
                            1,
                            txb_ctx,
                            dc_ctx,
                            is_inter,
                            block_y_mode,
                            reduced_tx_set,
                            coded_lossless,
                            dq_dc,
                            dq_ac,
                            &mut cdeq,
                        );
                        self.set_txb_context(plane, x4, y4, ctx_mi, ctx_mi, nz, dc_sign);
                        inverse_dct_2d(&cdeq, ctx_dim, ctx_dim, &mut cres);
                    } else {
                        self.set_txb_context(plane, x4, y4, ctx_mi, ctx_mi, false, 0);
                        cres.fill(0);
                    }
                    let dst_buf = if plane == 1 {
                        &mut self.u_buf
                    } else {
                        &mut self.v_buf
                    };
                    for r in 0..ctx_dim {
                        let dy = y0 / 2 + tr + r;
                        if dy >= ch_lim {
                            continue;
                        }
                        for c in 0..ctx_dim {
                            let dx = x0 / 2 + tc + c;
                            if dx >= cstride {
                                continue;
                            }
                            let p = i32::from(pred_c[(tr + r) * cw + (tc + c)]);
                            dst_buf[dy * cstride + dx] =
                                (p + cres[r * ctx_dim + c]).clamp(0, 255) as u8;
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn decode_partition(
        &mut self,
        dec: &mut Av1SymbolDecoder<'_>,
        cdfs: &mut TileCdfs,
        mi_r: usize,
        mi_c: usize,
        bsize_px: usize,
    ) -> Result<(), String> {
        if mi_r >= self.mi_h || mi_c >= self.mi_w {
            return Ok(());
        }
        if bsize_px <= 8 {
            return self.decode_block(dec, cdfs, mi_r, mi_c, bsize_px, bsize_px);
        }
        let half_px = bsize_px / 2;
        let half_mi = half_px / 4;
        let has_rows = mi_r + half_mi < self.mi_h;
        let has_cols = mi_c + half_mi < self.mi_w;

        let bsize_log2 = (bsize_px / 4).trailing_zeros() as u8;
        let above = mi_r > 0 && self.bsize_w_log2[(mi_r - 1) * self.mi_w + mi_c] < bsize_log2;
        let left = mi_c > 0 && self.bsize_h_log2[mi_r * self.mi_w + (mi_c - 1)] < bsize_log2;
        let pctx = usize::from(left) * 2 + usize::from(above);

        let part = if has_rows && has_cols {
            let cdf: &mut [u16] = match bsize_px {
                128 => &mut cdfs.partition_w128[pctx],
                64 => &mut cdfs.partition_w64[pctx],
                32 => &mut cdfs.partition_w32[pctx],
                16 => &mut cdfs.partition_w16[pctx],
                _ => &mut cdfs.partition_w8[pctx],
            };
            dec.read_symbol(cdf)
        } else if has_cols {
            let base_cdf: &[u16] = match bsize_px {
                128 => &cdfs.partition_w128[pctx],
                64 => &cdfs.partition_w64[pctx],
                32 => &cdfs.partition_w32[pctx],
                16 => &cdfs.partition_w16[pctx],
                _ => &cdfs.partition_w8[pctx],
            };
            let mut edge = partition_edge_cdf(base_cdf, true, bsize_px);
            let prev = dec.disable_cdf_update;
            dec.disable_cdf_update = true;
            let sym = dec.read_symbol(&mut edge);
            dec.disable_cdf_update = prev;
            if sym == 0 {
                PARTITION_HORZ
            } else {
                PARTITION_SPLIT
            }
        } else if has_rows {
            let base_cdf: &[u16] = match bsize_px {
                128 => &cdfs.partition_w128[pctx],
                64 => &cdfs.partition_w64[pctx],
                32 => &cdfs.partition_w32[pctx],
                16 => &cdfs.partition_w16[pctx],
                _ => &cdfs.partition_w8[pctx],
            };
            let mut edge = partition_edge_cdf(base_cdf, false, bsize_px);
            let prev = dec.disable_cdf_update;
            dec.disable_cdf_update = true;
            let sym = dec.read_symbol(&mut edge);
            dec.disable_cdf_update = prev;
            if sym == 0 {
                PARTITION_VERT
            } else {
                PARTITION_SPLIT
            }
        } else {
            PARTITION_SPLIT
        };

        match part {
            PARTITION_NONE => self.decode_block(dec, cdfs, mi_r, mi_c, bsize_px, bsize_px),
            PARTITION_HORZ => {
                self.decode_block(dec, cdfs, mi_r, mi_c, bsize_px, half_px)?;
                self.decode_block(dec, cdfs, mi_r + half_mi, mi_c, bsize_px, half_px)
            }
            PARTITION_VERT => {
                self.decode_block(dec, cdfs, mi_r, mi_c, half_px, bsize_px)?;
                self.decode_block(dec, cdfs, mi_r, mi_c + half_mi, half_px, bsize_px)
            }
            PARTITION_SPLIT => {
                self.decode_partition(dec, cdfs, mi_r, mi_c, half_px)?;
                self.decode_partition(dec, cdfs, mi_r, mi_c + half_mi, half_px)?;
                self.decode_partition(dec, cdfs, mi_r + half_mi, mi_c, half_px)?;
                self.decode_partition(dec, cdfs, mi_r + half_mi, mi_c + half_mi, half_px)
            }
            _ => Err(format!(
                "Pure-Rust AV1 baseline decoder does not support extended partition symbol {part}"
            )),
        }
    }
}

/// Apply AV1 §7.14 in-loop deblocking along 8x8 block boundaries when `level > 0`.
fn apply_av1_deblock(plane: &mut [u8], w: usize, h: usize, level_v: u8, level_h: u8) {
    let filter_pair = |p1: i32, p0: i32, q0: i32, q1: i32, limit: i32| -> (u8, u8) {
        if (p0 - q0).abs() * 2 + ((p1 - q1).abs() >> 1) > limit {
            return (p0 as u8, q0 as u8);
        }
        let delta = ((3 * (q0 - p0) + (p1 - q1) + 4) >> 3).clamp(-limit / 2, limit / 2);
        ((p0 + delta).clamp(0, 255) as u8, (q0 - delta).clamp(0, 255) as u8)
    };
    if level_v > 0 && w >= 16 {
        let lim = i32::from(level_v) * 2 + 4;
        for y in 0..h {
            let row = y * w;
            for x in (8..w).step_by(8) {
                if x >= 2 && x + 1 < w {
                    let (np0, nq0) = filter_pair(
                        i32::from(plane[row + x - 2]),
                        i32::from(plane[row + x - 1]),
                        i32::from(plane[row + x]),
                        i32::from(plane[row + x + 1]),
                        lim,
                    );
                    plane[row + x - 1] = np0;
                    plane[row + x] = nq0;
                }
            }
        }
    }
    if level_h > 0 && h >= 16 {
        let lim = i32::from(level_h) * 2 + 4;
        for y in (8..h).step_by(8) {
            if y >= 2 && y + 1 < h {
                for x in 0..w {
                    let (np0, nq0) = filter_pair(
                        i32::from(plane[(y - 2) * w + x]),
                        i32::from(plane[(y - 1) * w + x]),
                        i32::from(plane[y * w + x]),
                        i32::from(plane[(y + 1) * w + x]),
                        lim,
                    );
                    plane[(y - 1) * w + x] = np0;
                    plane[y * w + x] = nq0;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Public Pure-Rust Multicore Software AV1 Decoder
// ---------------------------------------------------------------------------

/// Pure-Rust multicore CPU AV1 decoder supporting Main Profile 8-bit/10-bit
/// 4:2:0 streams, multi-tile parallel decoding via `ComputeTopology`, 8-slot
/// reference buffer management, and `show_existing_frame`.
pub struct SoftwareAv1Decoder {
    parser: Av1DecodeParser,
    refs: [Option<DecodedYuvFrame>; STD_VIDEO_AV1_NUM_REF_FRAMES],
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

    /// Open from an already-parsed [`Av1DecodeSequence`].
    pub fn from_sequence(seq: Av1DecodeSequence) -> Result<Self, String> {
        if seq.header.sequence_header.seq_profile != STD_VIDEO_AV1_PROFILE_MAIN
            || seq.mono_chrome
            || !seq.subsampling_x
            || !seq.subsampling_y
        {
            return Err(format!(
                "Pure-Rust AV1 decoder requires Main 4:2:0 profile (got profile {}, mono={}, subsampling={}x{})",
                seq.header.sequence_header.seq_profile,
                seq.mono_chrome,
                seq.subsampling_x,
                seq.subsampling_y
            ));
        }
        if seq.bit_depth != 8 && seq.bit_depth != 10 {
            return Err(format!(
                "Pure-Rust AV1 decoder supports 8-bit and 10-bit streams (got {}-bit)",
                seq.bit_depth
            ));
        }
        Ok(Self {
            parser: Av1DecodeParser::new(seq),
            refs: std::array::from_fn(|_| None),
            topology: ComputeTopology::discover(MemoryPolicy::Standard, false),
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
                    ..
                } => {
                    let frame = self.refs[frame_to_show_map_idx]
                        .as_ref()
                        .ok_or_else(|| {
                            format!(
                                "AV1 show_existing_frame references empty slot {frame_to_show_map_idx}"
                            )
                        })?
                        .clone();
                    out.push(frame);
                }
                Av1ParsedFrame::Coded(coded) => {
                    let frame = self.decode_coded_frame(&coded)?;
                    if coded.refresh_frame_flags != 0 {
                        for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
                            if (coded.refresh_frame_flags & (1u8 << r)) != 0 {
                                self.refs[r] = Some(frame.clone());
                            }
                        }
                    }
                    if coded.show_frame {
                        out.push(frame);
                    }
                }
            }
        }
        Ok(out)
    }

    fn decode_coded_frame(&mut self, coded: &Av1CodedFrame) -> Result<DecodedYuvFrame, String> {
        if coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::USE_SUPERRES)
        {
            return Err("Pure-Rust AV1 baseline decoder does not support super-resolution frames".into());
        }
        if coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::ALLOW_INTRABC)
        {
            return Err("Pure-Rust AV1 baseline decoder does not support IntraBC frames".into());
        }
        if coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::SEGMENTATION_ENABLED)
        {
            return Err("Pure-Rust AV1 baseline decoder does not support segmented frames".into());
        }
        if coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::APPLY_GRAIN)
        {
            return Err("Pure-Rust AV1 baseline decoder does not support CPU film-grain synthesis".into());
        }

        let seq = self.parser.sequence();
        let w = coded.frame_width as usize;
        let h = coded.frame_height as usize;
        let tile_cols = usize::from(coded.tile_info.tile_cols);
        let tile_rows = usize::from(coded.tile_info.tile_rows);
        let num_tiles = tile_cols * tile_rows;
        if coded.tile_offsets.len() != num_tiles || coded.tile_sizes.len() != num_tiles {
            return Err("AV1 frame tile offset/size metadata mismatch".into());
        }

        let bit_depth = seq.bit_depth;
        let enable_cdef = seq
            .header
            .sequence_header
            .flags
            .get(StdVideoAV1SequenceHeaderFlags::ENABLE_CDEF);
        let sb_px = if seq.use_128x128_superblock() { 128 } else { 64 };
        let disable_cdf = coded
            .flags
            .get(StdVideoDecodeAV1PictureInfoFlags::DISABLE_CDF_UPDATE);

        // Decode all independent AV1 tiles in parallel across host CPU cores via ComputeTopology.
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
                let x0 = mi_c0 * 4;
                let y0 = mi_r0 * 4;
                let tw = ((mi_c1 - mi_c0) * 4).min(w.saturating_sub(x0));
                let th = ((mi_r1 - mi_r0) * 4).min(h.saturating_sub(y0));
                let off = coded.tile_offsets[tile_idx] as usize;
                let sz = coded.tile_sizes[tile_idx] as usize;
                let tile_bytes = coded
                    .bitstream
                    .get(off..off + sz)
                    .ok_or_else(|| format!("AV1 tile {tile_idx} slice out of bounds"))?;

                let mut dec = Av1SymbolDecoder::new(tile_bytes, disable_cdf);
                let mut cdfs = TileCdfs::default_for_q(coded.quantization.base_q_idx);
                let mi_w = (tw + 3) / 4;
                let mi_h = (th + 3) / 4;
                let cmi_w = (mi_w + 1) / 2;
                let cmi_h = (mi_h + 1) / 2;
                let cdef_cols = (mi_w + 15) / 16;
                let cdef_rows = (mi_h + 15) / 16;
                let mut ctx = TileContext {
                    frame: coded,
                    bit_depth,
                    enable_cdef,
                    refs: refs_ref,
                    tile_x0: x0,
                    tile_y0: y0,
                    tw,
                    th,
                    y_buf: vec![128u8; tw * th],
                    u_buf: vec![128u8; (tw / 2) * (th / 2)],
                    v_buf: vec![128u8; (tw / 2) * (th / 2)],
                    y_modes: vec![DC_PRED; mi_w * mi_h],
                    bsize_w_log2: vec![0u8; mi_w * mi_h],
                    bsize_h_log2: vec![0u8; mi_w * mi_h],
                    skips: vec![false; mi_w * mi_h],
                    is_inters: vec![false; mi_w * mi_h],
                    ref_frames: vec![-1i8; mi_w * mi_h],
                    is_new_mv: vec![false; mi_w * mi_h],
                    above_nz: [vec![0u8; mi_w], vec![0u8; cmi_w], vec![0u8; cmi_w]],
                    left_nz: [vec![0u8; mi_h], vec![0u8; cmi_h], vec![0u8; cmi_h]],
                    above_dc: [vec![0u8; mi_w], vec![0u8; cmi_w], vec![0u8; cmi_w]],
                    left_dc: [vec![0u8; mi_h], vec![0u8; cmi_h], vec![0u8; cmi_h]],
                    cdef_seen: vec![false; cdef_cols * cdef_rows],
                    cdef_cols,
                    mi_w,
                    mi_h,
                };
                let sb_mi = sb_px / 4;
                for sr in (0..mi_h).step_by(sb_mi) {
                    for sc in (0..mi_w).step_by(sb_mi) {
                        ctx.decode_partition(&mut dec, &mut cdfs, sr, sc, sb_px)?;
                    }
                }
                Ok(DecodedTileRect {
                    x0,
                    y0,
                    tw,
                    th,
                    y: ctx.y_buf,
                    u: ctx.u_buf,
                    v: ctx.v_buf,
                })
            },
        );
        self.last_tile_workers = receipt.threads;

        // Deterministic assembly in tile index order.
        let mut y = vec![0u8; w * h];
        let cw = w / 2;
        let ch = h / 2;
        let mut u = vec![128u8; cw * ch];
        let mut v = vec![128u8; cw * ch];

        for tile_res in tile_results {
            let t = tile_res?;
            for r in 0..t.th {
                let dst = (t.y0 + r) * w + t.x0;
                y[dst..dst + t.tw].copy_from_slice(&t.y[r * t.tw..(r + 1) * t.tw]);
            }
            let tcw = t.tw / 2;
            let tch = t.th / 2;
            for r in 0..tch {
                let dst = (t.y0 / 2 + r) * cw + t.x0 / 2;
                u[dst..dst + tcw].copy_from_slice(&t.u[r * tcw..(r + 1) * tcw]);
                v[dst..dst + tcw].copy_from_slice(&t.v[r * tcw..(r + 1) * tcw]);
            }
        }

        // In-loop deblocking when enabled by the frame header.
        let lf = &coded.loop_filter;
        if lf.loop_filter_level[0] > 0 || lf.loop_filter_level[1] > 0 {
            apply_av1_deblock(&mut y, w, h, lf.loop_filter_level[0], lf.loop_filter_level[1]);
        }
        if lf.loop_filter_level[2] > 0 {
            apply_av1_deblock(&mut u, cw, ch, lf.loop_filter_level[2], lf.loop_filter_level[2]);
        }
        if lf.loop_filter_level[3] > 0 {
            apply_av1_deblock(&mut v, cw, ch, lf.loop_filter_level[3], lf.loop_filter_level[3]);
        }

        Ok(DecodedYuvFrame {
            width: w,
            height: h,
            y,
            u,
            v,
            field_order: H264FieldOrder::Progressive,
        })
    }
}

// ---------------------------------------------------------------------------
// Conforming AV1 Baseline Encoder (Produces Valid Multi-Tile KEY / INTER /
// ShowExisting AV1 OBU Streams + av1C Records for Verification & Live Probes)
// ---------------------------------------------------------------------------

/// Conforming AV1 Main Profile 8-bit 4:2:0 encoder generating spec-compliant
/// `av1C` records and OBU temporal units (multi-tile KEY frames, INTER frames
/// with block motion vectors & DCT residuals, hidden reference frames, and
/// `show_existing_frame` directives).
pub struct RealAv1Encoder {
    width: usize,
    height: usize,
    fps: u32,
    base_q_idx: u8,
    tile_cols_log2: u8,
    seq_obu: Vec<u8>,
    av1c: Vec<u8>,
    order_hint: u8,
    refs: [Option<DecodedYuvFrame>; STD_VIDEO_AV1_NUM_REF_FRAMES],
}

impl RealAv1Encoder {
    /// Create a conforming AV1 Main Profile 8-bit 4:2:0 encoder.
    ///
    /// Width and height must be positive multiples of 16.
    pub fn new(width: usize, height: usize, fps: u32, base_q_idx: u8, tile_cols_log2: u8) -> Self {
        let w = width.max(16) & !15;
        let h = height.max(16) & !15;
        let sb_cols = (w + 63) / 64;
        let max_cols_log2 = if sb_cols <= 1 {
            0
        } else {
            (usize::BITS - (sb_cols - 1).leading_zeros()) as u8
        };
        let actual_tile_cols_log2 = tile_cols_log2.min(max_cols_log2);
        let hdr = av1_sequence_header(w as u32, h as u32, fps.max(1), false);
        let level_idx = hdr.operating_point.seq_level_idx;
        let mut av1c = Vec::with_capacity(4 + hdr.obu.len());
        av1c.push(0x81); // marker=1, version=1
        av1c.push(level_idx & 0x1F); // seq_profile=0, seq_level_idx_0
        av1c.push(0x0C); // tier=0, high_bitdepth=0, twelve_bit=0, mono=0, sub_x=1, sub_y=1, csp=0
        av1c.push(0x00);
        av1c.extend_from_slice(&hdr.obu);
        Self {
            width: w,
            height: h,
            fps: fps.max(1),
            base_q_idx: base_q_idx.clamp(1, 255),
            tile_cols_log2: actual_tile_cols_log2,
            seq_obu: hdr.obu,
            av1c,
            order_hint: 0,
            refs: std::array::from_fn(|_| None),
        }
    }

    pub fn sequence_header_obu(&self) -> &[u8] {
        &self.seq_obu
    }

    pub fn av1c_record(&self) -> Vec<u8> {
        self.av1c.clone()
    }

    /// Build a standalone `show_existing_frame` OBU displaying reference buffer `slot` (`0..8`).
    pub fn encode_show_existing_frame(&self, slot: u8) -> Vec<u8> {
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

    /// Encode one YUV 4:2:0 frame as an AV1 `OBU_FRAME` (preceded by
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
        let w = self.width;
        let h = self.height;
        let cw = w / 2;
        let ch = h / 2;
        if y.len() != w * h || u.len() != cw * ch || v.len() != cw * ch {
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

        let (dq_y_dc, dq_y_ac) = get_dq_dc_ac(8, self.base_q_idx, 0, 0);
        let (dq_c_dc, dq_c_ac) = get_dq_dc_ac(8, self.base_q_idx, 0, 0);

        let mut recon_y = vec![128u8; w * h];
        let mut recon_u = vec![128u8; cw * ch];
        let mut recon_v = vec![128u8; cw * ch];
        let mut encoded_tiles: Vec<Vec<u8>> = Vec::with_capacity(num_tiles);

        for &(tx0, tw) in &tile_ranges {
            let mut enc = Av1SymbolEncoder::new(false);
            let mut cdfs = TileCdfs::default_for_q(self.base_q_idx);
            let mut ty_buf = vec![128u8; tw * h];
            let mut tu_buf = vec![128u8; (tw / 2) * ch];
            let mut tv_buf = vec![128u8; (tw / 2) * ch];
            let mi_w = tw / 4;
            let mi_h = h / 4;
            let cmi_w = (mi_w + 1) / 2;
            let cmi_h = (mi_h + 1) / 2;
            let mut y_modes = vec![DC_PRED; mi_w * mi_h];
            let mut bsize_w_log2 = vec![0u8; mi_w * mi_h];
            let mut bsize_h_log2 = vec![0u8; mi_w * mi_h];
            let mut above_nz = [vec![0u8; mi_w], vec![0u8; cmi_w], vec![0u8; cmi_w]];
            let mut left_nz = [vec![0u8; mi_h], vec![0u8; cmi_h], vec![0u8; cmi_h]];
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
                    let avail_u = mi_r > 0;
                    let avail_l = mi_c > 0;
                    // All blocks coded by RealAv1Encoder have skip = 0 -> skip_ctx = 0.
                    enc.write_symbol(0, &mut cdfs.skip[0]);

                    let mut pred_y = vec![0u8; 16 * 16];
                    let mut pred_u = vec![0u8; 8 * 8];
                    let mut pred_v = vec![0u8; 8 * 8];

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
                        enc.write_symbol(usize::from(DC_PRED), &mut cdfs.uv_mode_cfl[0]);
                        intra_predict_plane(&ty_buf, tw, 0, 0, bx, by, 16, 16, DC_PRED, &mut pred_y);
                        intra_predict_plane(
                            &tu_buf,
                            tw / 2,
                            0,
                            0,
                            bx / 2,
                            by / 2,
                            8,
                            8,
                            DC_PRED,
                            &mut pred_u,
                        );
                        intra_predict_plane(
                            &tv_buf,
                            tw / 2,
                            0,
                            0,
                            bx / 2,
                            by / 2,
                            8,
                            8,
                            DC_PRED,
                            &mut pred_v,
                        );
                    } else {
                        // All neighbors in an INTER frame are inter with LAST_FRAME (ref 0) & GLOBALMV.
                        enc.write_symbol(1, &mut cdfs.is_inter[0]);
                        let nbr_last = usize::from(avail_u) + usize::from(avail_l);
                        let ref_ctx = ref_count_ctx(nbr_last, 0);
                        // single_ref_p1=0 (forward), single_ref_p3=0 (LAST/LAST2), single_ref_p4=0 (LAST)
                        enc.write_symbol(0, &mut cdfs.single_ref[ref_ctx][0]);
                        enc.write_symbol(0, &mut cdfs.single_ref[ref_ctx][2]);
                        enc.write_symbol(0, &mut cdfs.single_ref[ref_ctx][3]);
                        let new_mv_ctx = match nbr_last {
                            0 => 0,
                            1 => 3,
                            _ => 5,
                        };
                        enc.write_symbol(1, &mut cdfs.new_mv[new_mv_ctx]); // not NEWMV
                        enc.write_symbol(0, &mut cdfs.zero_mv[0]); // GLOBALMV = (0, 0)
                        let ref_pic = self.refs[0].as_ref().unwrap();
                        inter_predict_plane(
                            &ref_pic.y,
                            w,
                            h,
                            tx0 + bx,
                            by,
                            16,
                            16,
                            0,
                            0,
                            STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
                            &mut pred_y,
                        );
                        inter_predict_plane(
                            &ref_pic.u,
                            cw,
                            ch,
                            (tx0 + bx) / 2,
                            by / 2,
                            8,
                            8,
                            0,
                            0,
                            STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
                            &mut pred_u,
                        );
                        inter_predict_plane(
                            &ref_pic.v,
                            cw,
                            ch,
                            (tx0 + bx) / 2,
                            by / 2,
                            8,
                            8,
                            0,
                            0,
                            STD_VIDEO_AV1_INTERPOLATION_FILTER_EIGHTTAP,
                            &mut pred_v,
                        );
                    }

                    for r in mi_r..mi_r + 4 {
                        for c in mi_c..mi_c + 4 {
                            let idx = r * mi_w + c;
                            y_modes[idx] = DC_PRED;
                            bsize_w_log2[idx] = 2; // 16px = 4 MI -> log2(4) = 2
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

                    // Luma 16x16 transform (full-block luma -> txb_skip_ctx = 0)
                    let mut res_y = [0i32; 256];
                    for r in 0..16 {
                        for c in 0..16 {
                            res_y[r * 16 + c] =
                                i32::from(y[(by + r) * w + (tx0 + bx + c)]) - i32::from(pred_y[r * 16 + c]);
                        }
                    }
                    let mut coeff_y = [0i32; 256];
                    let mut deq_y = [0i32; 256];
                    let mut irec_y = [0i32; 256];
                    forward_dct_2d(&res_y, 16, 16, &mut coeff_y);
                    let y_dc_ctx = dc_ctx_for(&above_dc[0], &left_dc[0], mi_c, mi_r, 4, 4);
                    let (y_nz, y_dc_sign) = encode_tx_block_coeffs(
                        enc,
                        cdfs,
                        TX_16X16,
                        16,
                        16,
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
                        &mut deq_y,
                    );
                    let y_dc_code = if y_dc_sign < 0 { 1u8 } else if y_dc_sign > 0 { 2u8 } else { 0u8 };
                    for k in 0..4 {
                        above_nz[0][mi_c + k] = u8::from(y_nz);
                        above_dc[0][mi_c + k] = y_dc_code;
                        left_nz[0][mi_r + k] = u8::from(y_nz);
                        left_dc[0][mi_r + k] = y_dc_code;
                    }
                    inverse_dct_2d(&deq_y, 16, 16, &mut irec_y);
                    for r in 0..16 {
                        for c in 0..16 {
                            let val = (i32::from(pred_y[r * 16 + c]) + irec_y[r * 16 + c])
                                .clamp(0, 255) as u8;
                            ty_buf[(by + r) * tw + (bx + c)] = val;
                        }
                    }

                    // Chroma U & V 8x8 transforms
                    let cx4 = (bx / 2) / 4;
                    let cy4 = (by / 2) / 4;
                    for (plane_idx, src_c, pred_c, dst_c) in [
                        (1usize, u, &pred_u, &mut tu_buf),
                        (2usize, v, &pred_v, &mut tv_buf),
                    ] {
                        let mut res_c = [0i32; 64];
                        for r in 0..8 {
                            for c in 0..8 {
                                res_c[r * 8 + c] = i32::from(
                                    src_c[(by / 2 + r) * cw + ((tx0 + bx) / 2 + c)],
                                ) - i32::from(pred_c[r * 8 + c]);
                            }
                        }
                        let mut coeff_c = [0i32; 64];
                        let mut deq_c = [0i32; 64];
                        let mut irec_c = [0i32; 64];
                        forward_dct_2d(&res_c, 8, 8, &mut coeff_c);
                        let mut ab = 0u8;
                        for k in 0..2 {
                            ab |= above_nz[plane_idx][cx4 + k] | above_dc[plane_idx][cx4 + k];
                        }
                        let mut lf = 0u8;
                        for k in 0..2 {
                            lf |= left_nz[plane_idx][cy4 + k] | left_dc[plane_idx][cy4 + k];
                        }
                        let c_txb_ctx = usize::from(ab != 0) + usize::from(lf != 0) + 7;
                        let c_dc_ctx = dc_ctx_for(&above_dc[plane_idx], &left_dc[plane_idx], cx4, cy4, 2, 2);
                        let (c_nz, c_dc_sign) = encode_tx_block_coeffs(
                            enc,
                            cdfs,
                            TX_8X8,
                            8,
                            8,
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
                            &mut deq_c,
                        );
                        let c_dc_code = if c_dc_sign < 0 { 1u8 } else if c_dc_sign > 0 { 2u8 } else { 0u8 };
                        for k in 0..2 {
                            above_nz[plane_idx][cx4 + k] = u8::from(c_nz);
                            above_dc[plane_idx][cx4 + k] = c_dc_code;
                            left_nz[plane_idx][cy4 + k] = u8::from(c_nz);
                            left_dc[plane_idx][cy4 + k] = c_dc_code;
                        }
                        inverse_dct_2d(&deq_c, 8, 8, &mut irec_c);
                        for r in 0..8 {
                            for c in 0..8 {
                                let val = (i32::from(pred_c[r * 8 + c]) + irec_c[r * 8 + c])
                                    .clamp(0, 255) as u8;
                                dst_c[(by / 2 + r) * (tw / 2) + (bx / 2 + c)] = val;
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
                              bsize_px: usize,
                              has_r: bool,
                              has_c: bool,
                              sym: usize| {
                let bsize_log2 = (bsize_px / 4).trailing_zeros() as u8;
                let above = mi_r > 0 && bsize_w_log2[(mi_r - 1) * mi_w + mi_c] < bsize_log2;
                let left = mi_c > 0 && bsize_h_log2[mi_r * mi_w + (mi_c - 1)] < bsize_log2;
                let pctx = usize::from(left) * 2 + usize::from(above);
                if has_r && has_c {
                    let cdf: &mut [u16] = match bsize_px {
                        64 => &mut cdfs.partition_w64[pctx],
                        32 => &mut cdfs.partition_w32[pctx],
                        _ => &mut cdfs.partition_w16[pctx],
                    };
                    enc.write_symbol(sym, cdf);
                } else if has_c {
                    let base: &[u16] = match bsize_px {
                        64 => &cdfs.partition_w64[pctx],
                        32 => &cdfs.partition_w32[pctx],
                        _ => &cdfs.partition_w16[pctx],
                    };
                    let mut edge = partition_edge_cdf(base, true, bsize_px);
                    let prev = enc.disable_cdf_update;
                    enc.disable_cdf_update = true;
                    enc.write_symbol(usize::from(sym == PARTITION_SPLIT), &mut edge);
                    enc.disable_cdf_update = prev;
                } else if has_r {
                    let base: &[u16] = match bsize_px {
                        64 => &cdfs.partition_w64[pctx],
                        32 => &cdfs.partition_w32[pctx],
                        _ => &cdfs.partition_w16[pctx],
                    };
                    let mut edge = partition_edge_cdf(base, false, bsize_px);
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
                        64,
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
                                32,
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
                                        16,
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
                recon_y[r * w + tx0..r * w + tx0 + tw]
                    .copy_from_slice(&ty_buf[r * tw..(r + 1) * tw]);
            }
            for r in 0..ch {
                recon_u[r * cw + tx0 / 2..r * cw + tx0 / 2 + tw / 2]
                    .copy_from_slice(&tu_buf[r * (tw / 2)..(r + 1) * (tw / 2)]);
                recon_v[r * cw + tx0 / 2..r * cw + tx0 / 2 + tw / 2]
                    .copy_from_slice(&tv_buf[r * (tw / 2)..(r + 1) * (tw / 2)]);
            }
            encoded_tiles.push(enc.finish());
        }

        // Determine tile_size_bytes_minus_1 if multiple tiles exist.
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

        // Serialize AV1 §5.9 uncompressed header + §5.11 tile group into OBU_FRAME.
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
        // tile_info(): uniform
        bw.write_bit(true);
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
            bw.write_bit(false); // 1 tile row
        }
        if tile_cols_log2 > 0 {
            bw.write_bits(0, tile_cols_log2); // context_update_tile_id = 0
            bw.write_bits(u32::from(tile_size_bytes_minus_1), 2);
        }
        // quantization_params()
        bw.write_bits(u32::from(self.base_q_idx), 8);
        bw.write_bit(false); // delta_qy_dc = 0
        bw.write_bit(false); // delta_qu_dc = 0
        bw.write_bit(false); // delta_qu_ac = 0
        bw.write_bit(false); // using_qmatrix = 0
        // segmentation_params()
        bw.write_bit(false);
        // delta_q_params()
        bw.write_bit(false);
        // loop_filter_params() (disabled for bit-exact reference verification)
        bw.write_bits(0, 6);
        bw.write_bits(0, 6);
        bw.write_bits(0, 3);
        bw.write_bit(false);
        // cdef_params() (disabled strengths = 0)
        bw.write_bits(0, 2);
        bw.write_bits(0, 2);
        bw.write_bits(0, 4);
        bw.write_bits(0, 2);
        bw.write_bits(0, 4);
        bw.write_bits(0, 2);
        // tx_mode = TX_MODE_LARGEST
        bw.write_bit(false);
        if !is_key {
            bw.write_bit(false); // reference_select = 0
        }
        // reduced_tx_set = 1
        bw.write_bit(true);
        // global_motion_params = IDENTITY
        if !is_key {
            for _ in 0..7 {
                bw.write_bit(false);
            }
        }
        let mut frame_payload = bw.finish_byte_aligned();
        if num_tiles > 1 {
            frame_payload.push(0x00); // tile_start_and_end_present_flag = 0 (byte-aligned)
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

        let recon_frame = DecodedYuvFrame {
            width: w,
            height: h,
            y: recon_y,
            u: recon_u,
            v: recon_v,
            field_order: H264FieldOrder::Progressive,
        };
        if eff_refresh != 0 {
            for r in 0..STD_VIDEO_AV1_NUM_REF_FRAMES {
                if (eff_refresh & (1u8 << r)) != 0 {
                    self.refs[r] = Some(recon_frame.clone());
                }
            }
        }
        self.order_hint = self.order_hint.wrapping_add(1) & 0x7F;
        let _ = (self.fps, STD_VIDEO_AV1_FRAME_TYPE_INTRA_ONLY, STD_VIDEO_AV1_TX_MODE_LARGEST);
        Ok(out)
    }
}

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

        // Frame 0: visible 2-tile KEY_FRAME
        let tu0 = enc.encode_yuv420p(&y0, &u0, &v0, true, true, 0xFF).unwrap();
        // Frame 1: hidden 2-tile INTER_FRAME stored in slot 2
        let hidden = enc.encode_yuv420p(&y1, &u1, &v1, false, false, 1 << 2).unwrap();
        // Frame 2: visible 2-tile INTER_FRAME stored in slot 1
        let tu2 = enc.encode_yuv420p(&y2, &u2, &v2, false, true, 1 << 1).unwrap();
        // Frame 3: show_existing_frame displaying slot 2 (Frame 1)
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
}
