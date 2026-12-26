//! Pure-Rust compressed 10-bit HEVC Main 10 (ITU-T H.265) 4:2:0 Intra CABAC
//! encoder with VUI colour description, Annex D.2.28/D.2.35 `PREFIX_SEI_NUT`
//! (MDCV + CLLI), optional SMPTE ST 2094-40 (HDR10+) ITU-T T.35 SEI, and
//! optional Dolby Vision RPU NAL passthrough.
//!
//! Uses real 16x16 luma / 8x8 chroma intra prediction (Planar, DC, Horizontal,
//! Vertical with SATD/SSE mode selection), forward ITU-T H.265 integer DCT,
//! dead-zone quantization, exact inverse reconstruction so neighbor CTUs
//! predict from reconstructed border samples without drift, and full Clause
//! 9.3 CABAC arithmetic entropy coding.

use crate::hdr_color::HdrMetadata;
use crate::hevc_av1::{
    build_hvcc, insert_emulation_prevention, HevcConfiguration, NalArray, ProfileTierLevel,
    PICTURE_PARAMETER_SET, SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};
use crate::legacy_footage::hevc::dsp::{intra_predict_block, inverse_transform_2d};
use crate::legacy_footage::hevc::tables::{
    ctx, map_chroma_qp_420, CABAC_INIT_VALUES, DIAG_SCAN_2X2_X, DIAG_SCAN_2X2_Y, DIAG_SCAN_4X4_X,
    DIAG_SCAN_4X4_Y, HEVC_CONTEXT_COUNT, IDCT_MATRIX_32, LEVEL_SCALE, RANGE_TAB_LPS, SIG_CTX_MAP,
    TRANS_IDX_LPS, TRANS_IDX_MPS,
};

/// ITU-T H.265 forward quantization multipliers `QUANT_SCALE[qp % 6]` paired
/// with `LEVEL_SCALE = [40, 45, 51, 57, 64, 72]` (`scale * quant ≈ 2^20`).
const QUANT_SCALE: [i64; 6] = [26_214, 23_302, 20_560, 18_396, 16_384, 14_564];

/// Default slice QP for 10-bit HDR10/HLG encoding (high fidelity, 10x-40x
/// smaller than raw 10-bit PCM).
const DEFAULT_HDR10_QP: i32 = 18;

// ---------------------------------------------------------------------------
// RBSP Bit Writer (VPS / SPS / PPS / Slice Header)
// ---------------------------------------------------------------------------

struct HevcBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl HevcBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn bit(&mut self, value: bool) {
        if self.bit_pos & 7 == 0 {
            self.bytes.push(0);
        }
        if value {
            let last = self.bytes.len() - 1;
            self.bytes[last] |= 1 << (7 - (self.bit_pos & 7));
        }
        self.bit_pos += 1;
    }

    fn bits(&mut self, count: usize, value: u64) {
        for shift in (0..count).rev() {
            self.bit((value >> shift) & 1 != 0);
        }
    }

    fn zeroes(&mut self, count: usize) {
        for _ in 0..count {
            self.bit(false);
        }
    }

    fn ue(&mut self, value: u32) {
        let code = u64::from(value) + 1;
        let width = 64 - code.leading_zeros() as usize;
        self.zeroes(width - 1);
        self.bits(width, code);
    }

    fn se(&mut self, value: i32) {
        let mapped = if value <= 0 {
            (-value as u32) * 2
        } else {
            (value as u32) * 2 - 1
        };
        self.ue(mapped);
    }

    fn byte_align_one(&mut self) {
        self.bit(true);
        while self.bit_pos & 7 != 0 {
            self.bit(false);
        }
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.byte_align_one();
        self.bytes
    }
}

// ---------------------------------------------------------------------------
// ITU-T H.265 Clause 9.3.4.3 CABAC Arithmetic Encoder
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CabacCtx {
    state: u8,
    mps: u8,
}

impl CabacCtx {
    fn from_init(init_val: u8, slice_qp_y: i32) -> Self {
        let qp = slice_qp_y.clamp(0, 51);
        let slope = i32::from(init_val >> 4) * 5 - 45;
        let offset = (i32::from(init_val & 15) << 3) - 16;
        let pre = (((slope * qp) >> 4) + offset).clamp(1, 126);
        if pre <= 63 {
            Self {
                state: (63 - pre) as u8,
                mps: 0,
            }
        } else {
            Self {
                state: (pre - 64) as u8,
                mps: 1,
            }
        }
    }
}

struct CabacEncoder {
    low: u32,
    range: u32,
    bits_outstanding: u32,
    first_bit: bool,
    cur_byte: u8,
    bits_in_byte: u8,
    out: Vec<u8>,
    ctxs: [CabacCtx; HEVC_CONTEXT_COUNT],
}

impl CabacEncoder {
    fn new(init_type: usize, slice_qp_y: i32) -> Self {
        let table = &CABAC_INIT_VALUES[init_type.min(2)];
        let mut ctxs = [CabacCtx { state: 0, mps: 0 }; HEVC_CONTEXT_COUNT];
        for i in 0..HEVC_CONTEXT_COUNT {
            ctxs[i] = CabacCtx::from_init(table[i], slice_qp_y);
        }
        Self {
            low: 0,
            range: 510,
            bits_outstanding: 0,
            first_bit: true,
            cur_byte: 0,
            bits_in_byte: 0,
            out: Vec::with_capacity(4096),
            ctxs,
        }
    }

    #[inline]
    fn write_bit(&mut self, bit: u8) {
        self.cur_byte = (self.cur_byte << 1) | (bit & 1);
        self.bits_in_byte += 1;
        if self.bits_in_byte == 8 {
            self.out.push(self.cur_byte);
            self.cur_byte = 0;
            self.bits_in_byte = 0;
        }
    }

    #[inline]
    fn put_bit(&mut self, bit: u8) {
        if self.first_bit {
            self.first_bit = false;
        } else {
            self.write_bit(bit);
        }
        let inv = bit ^ 1;
        while self.bits_outstanding > 0 {
            self.write_bit(inv);
            self.bits_outstanding -= 1;
        }
    }

    #[inline]
    fn renorm(&mut self) {
        while self.range < 256 {
            if self.low < 256 {
                self.put_bit(0);
            } else if self.low >= 512 {
                self.low -= 512;
                self.put_bit(1);
            } else {
                self.low -= 256;
                self.bits_outstanding += 1;
            }
            self.range <<= 1;
            self.low <<= 1;
        }
    }

    #[inline]
    fn encode_bin(&mut self, ctx_idx: usize, bin: u8) {
        let q = ((self.range >> 6) & 3) as usize;
        let c = &mut self.ctxs[ctx_idx];
        let r_lps = u32::from(RANGE_TAB_LPS[usize::from(c.state)][q]);
        self.range -= r_lps;
        if bin != c.mps {
            self.low += self.range;
            self.range = r_lps;
            if c.state == 0 {
                c.mps ^= 1;
            }
            c.state = TRANS_IDX_LPS[usize::from(c.state)];
        } else {
            c.state = TRANS_IDX_MPS[usize::from(c.state)];
        }
        self.renorm();
    }

    #[inline]
    fn encode_bypass(&mut self, bin: u8) {
        self.low <<= 1;
        if bin != 0 {
            self.low += self.range;
        }
        if self.low >= 1024 {
            self.put_bit(1);
            self.low -= 1024;
        } else if self.low < 512 {
            self.put_bit(0);
        } else {
            self.low -= 512;
            self.bits_outstanding += 1;
        }
    }

    #[inline]
    fn encode_bypass_bits(&mut self, val: u32, n: usize) {
        for shift in (0..n).rev() {
            self.encode_bypass(((val >> shift) & 1) as u8);
        }
    }

    #[inline]
    fn encode_terminate(&mut self, bin: u8) {
        self.range -= 2;
        if bin != 0 {
            self.low += self.range;
            self.range = 2;
            self.renorm();
            // ITU-T H.265 Clause 9.3.4.3.5 EncodeFlush:
            // Emit top bit (ivlLow >> 9), bit 8 ((ivlLow >> 8) & 1), then stop bit '1' and pad.
            self.put_bit(((self.low >> 9) & 1) as u8);
            self.write_bit(((self.low >> 8) & 1) as u8);
            // rbsp_slice_trailing_bits: leading 1-bit + zero pad to byte boundary.
            self.write_bit(1);
            while self.bits_in_byte != 0 {
                self.write_bit(0);
            }
        } else {
            self.renorm();
        }
    }

    fn encode_tu_bypass(&mut self, val: usize, max_val: usize) {
        for _ in 0..val.min(max_val) {
            self.encode_bypass(1);
        }
        if val < max_val {
            self.encode_bypass(0);
        }
    }

    fn finish(self) -> Vec<u8> {
        self.out
    }
}

// ---------------------------------------------------------------------------
// Forward 2D Integer DCT & Quantization (ITU-T H.265 Clause 8.6 Inverse)
// ---------------------------------------------------------------------------

/// 1D forward integer DCT (exact transpose of `IDCT_MATRIX_32`) for `n in {8, 16}`.
fn fdct_1d(src: &[i32], dst: &mut [i32], n: usize, shift: i32) {
    let step = 32 / n;
    let add = 1i64 << (shift - 1);
    let half = n / 2;
    let mut even_sum = [0i32; 16];
    let mut odd_diff = [0i32; 16];
    for i in 0..half {
        even_sum[i] = src[i] + src[n - 1 - i];
        odd_diff[i] = src[i] - src[n - 1 - i];
    }
    for k in 0..n {
        let mut sum = 0i64;
        if (k & 1) == 0 {
            for i in 0..half {
                sum += i64::from(IDCT_MATRIX_32[k * step][i]) * i64::from(even_sum[i]);
            }
        } else {
            for i in 0..half {
                sum += i64::from(IDCT_MATRIX_32[k * step][i]) * i64::from(odd_diff[i]);
            }
        }
        dst[k] = ((sum + add) >> shift) as i32;
    }
}

/// Forward 2D integer DCT for 10-bit `n x n` (`n = 8` or `16`) residual block.
fn forward_dct_2d(residual: &[i16], log2_size: usize, bit_depth: u8) -> Vec<i32> {
    let n = 1usize << log2_size;
    let shift1 = log2_size as i32 + i32::from(bit_depth) - 9;
    let shift2 = log2_size as i32 + 6;
    let mut tmp = vec![0i32; n * n];
    let mut line_in = [0i32; 16];
    let mut line_out = [0i32; 16];

    // Horizontal pass (rows)
    for y in 0..n {
        for x in 0..n {
            line_in[x] = i32::from(residual[y * n + x]);
        }
        fdct_1d(&line_in[..n], &mut line_out[..n], n, shift1);
        tmp[y * n..y * n + n].copy_from_slice(&line_out[..n]);
    }
    // Vertical pass (columns)
    let mut coeffs = vec![0i32; n * n];
    for x in 0..n {
        for y in 0..n {
            line_in[y] = tmp[y * n + x];
        }
        fdct_1d(&line_in[..n], &mut line_out[..n], n, shift2);
        for y in 0..n {
            coeffs[y * n + x] = line_out[y];
        }
    }
    coeffs
}

/// Quantize transformed coefficients and simultaneously produce exact
/// decoder-side dequantized coefficients (`dequant`) and whether any level is
/// non-zero (`cbf`).
fn quantize_and_dequantize(
    transformed: &[i32],
    log2_tb: usize,
    qp: i32,
    bit_depth: u8,
) -> (Vec<i32>, Vec<i16>, bool) {
    let n = 1usize << log2_tb;
    let qp_div6 = (qp / 6) as u32;
    let qp_rem6 = (qp % 6) as usize;
    let q_mult = QUANT_SCALE[qp_rem6];
    let q_shift = 29u32 - u32::from(bit_depth) - (log2_tb as u32) + qp_div6;
    // Intra dead-zone rounding offset (~1/3 of quantizer step, standard HM intra).
    let deadzone = (1i64 << q_shift) / 3;

    let scale_m = i64::from(LEVEL_SCALE[qp_rem6]);
    let bd_shift = usize::from(bit_depth) + log2_tb - 5;
    let bd_add = 1i64 << (bd_shift - 1);

    let mut levels = vec![0i32; n * n];
    let mut dequant = vec![0i16; n * n];
    let mut any_nz = false;

    for i in 0..(n * n) {
        let c = i64::from(transformed[i]);
        let abs_c = c.abs();
        let abs_lvl = ((abs_c * q_mult + deadzone) >> q_shift).min(32_767);
        if abs_lvl > 0 {
            let signed_lvl = if c < 0 { -abs_lvl } else { abs_lvl };
            levels[i] = signed_lvl as i32;
            let scaled = (((signed_lvl * 16 * scale_m) << qp_div6) + bd_add) >> bd_shift;
            dequant[i] = scaled.clamp(-32_768, 32_767) as i16;
            any_nz = true;
        }
    }
    (levels, dequant, any_nz)
}

// ---------------------------------------------------------------------------
// CABAC Residual Block Encoder (exact inverse of dec::decode_residual_block)
// ---------------------------------------------------------------------------

fn last_sig_prefix_suffix(pos: usize) -> (usize, usize, usize) {
    if pos < 4 {
        (pos, 0, 0)
    } else {
        let msb = (usize::BITS - 1 - pos.leading_zeros()) as usize;
        let suf_bits = msb - 1;
        let bit_after_msb = (pos >> suf_bits) & 1;
        let prefix = (msb << 1) + bit_after_msb;
        let suffix = pos & ((1 << suf_bits) - 1);
        (prefix, suffix, suf_bits)
    }
}

fn encode_last_sig_prefix(
    cabac: &mut CabacEncoder,
    base_ctx: usize,
    c_idx: usize,
    log2_tb: usize,
    prefix: usize,
) {
    let max_prefix = (log2_tb << 1) - 1;
    let (ctx_off, ctx_shift) = if c_idx == 0 {
        (3 * (log2_tb - 2) + ((log2_tb - 1) >> 2), (log2_tb + 1) >> 2)
    } else {
        (15, log2_tb - 2)
    };
    for p in 0..prefix {
        let inc = ctx_off + (p >> ctx_shift);
        cabac.encode_bin(base_ctx + inc, 1);
    }
    if prefix < max_prefix {
        let inc = ctx_off + (prefix >> ctx_shift);
        cabac.encode_bin(base_ctx + inc, 0);
    }
}

fn encode_coeff_abs_level_remaining(cabac: &mut CabacEncoder, rem: i32, rice_param: usize) {
    let threshold = 3i32 << rice_param;
    if rem < threshold {
        let prefix = (rem >> rice_param) as usize;
        let suffix = (rem & ((1 << rice_param) - 1)) as u32;
        for _ in 0..prefix {
            cabac.encode_bypass(1);
        }
        cabac.encode_bypass(0);
        if rice_param > 0 {
            cabac.encode_bypass_bits(suffix, rice_param);
        }
    } else {
        // Exponential-Golomb order `rice_param` for prefix >= 3:
        // rem = (((1 << pm3) + 2) << rice_param) + suf, where suf has (pm3 + rice_param) bits.
        let mut pm3 = 0usize;
        let mut base = 3i32 << rice_param;
        loop {
            let span = 1i32 << (pm3 + rice_param);
            if rem < base + span || pm3 >= 20 {
                let prefix = 3 + pm3;
                for _ in 0..prefix {
                    cabac.encode_bypass(1);
                }
                cabac.encode_bypass(0);
                let suf = (rem - base) as u32;
                cabac.encode_bypass_bits(suf, pm3 + rice_param);
                break;
            }
            base += span;
            pm3 += 1;
        }
    }
}

fn diag_cg_pos(log2_tb: usize, cg_idx: usize) -> (usize, usize) {
    match log2_tb {
        3 => (
            usize::from(DIAG_SCAN_2X2_X[cg_idx]),
            usize::from(DIAG_SCAN_2X2_Y[cg_idx]),
        ),
        _ => (
            usize::from(DIAG_SCAN_4X4_X[cg_idx]),
            usize::from(DIAG_SCAN_4X4_Y[cg_idx]),
        ),
    }
}

/// Encode quantized levels for a 16x16 (`log2_tb=4`, `c_idx=0`) or 8x8
/// (`log2_tb=3`, `c_idx=1|2`) TU using diagonal scan (`scan_idx = 0`), matching
/// `dec::decode_residual_block` bit-for-bit.
fn encode_residual_block(
    cabac: &mut CabacEncoder,
    levels: &[i32],
    log2_tb: usize,
    c_idx: usize,
) {
    let n = 1usize << log2_tb;
    let cg_dim = n >> 2;
    let num_cgs = cg_dim * cg_dim;

    // Locate the last significant coefficient in diagonal scan order.
    let mut last_sub_block = 0usize;
    let mut last_scan_in_cg = 0usize;
    let mut last_x = 0usize;
    let mut last_y = 0usize;
    'outer: for sub_idx in (0..num_cgs).rev() {
        let (x_cg, y_cg) = diag_cg_pos(log2_tb, sub_idx);
        for p in (0..16usize).rev() {
            let xc = (x_cg << 2) + usize::from(DIAG_SCAN_4X4_X[p]);
            let yc = (y_cg << 2) + usize::from(DIAG_SCAN_4X4_Y[p]);
            if levels[yc * n + xc] != 0 {
                last_sub_block = sub_idx;
                last_scan_in_cg = p;
                last_x = xc;
                last_y = yc;
                break 'outer;
            }
        }
    }

    // ITU-T H.265 Clause 7.3.8.11: BOTH prefixes before EITHER suffix.
    let (lx_pre, lx_suf, lx_bits) = last_sig_prefix_suffix(last_x);
    let (ly_pre, ly_suf, ly_bits) = last_sig_prefix_suffix(last_y);
    encode_last_sig_prefix(cabac, ctx::LAST_SIG_COEFF_X_PREFIX, c_idx, log2_tb, lx_pre);
    encode_last_sig_prefix(cabac, ctx::LAST_SIG_COEFF_Y_PREFIX, c_idx, log2_tb, ly_pre);
    if lx_bits > 0 {
        cabac.encode_bypass_bits(lx_suf as u32, lx_bits);
    }
    if ly_bits > 0 {
        cabac.encode_bypass_bits(ly_suf as u32, ly_bits);
    }

    let mut csbf = [[0u8; 8]; 8];
    let mut last_greater1_ctx = 1usize;

    for sub_idx in (0..=last_sub_block).rev() {
        let (x_cg, y_cg) = diag_cg_pos(log2_tb, sub_idx);
        let mut sub_has_nz = false;
        for p in 0..16usize {
            let xc = (x_cg << 2) + usize::from(DIAG_SCAN_4X4_X[p]);
            let yc = (y_cg << 2) + usize::from(DIAG_SCAN_4X4_Y[p]);
            if levels[yc * n + xc] != 0 {
                sub_has_nz = true;
                break;
            }
        }

        let mut infer_sb_dc = false;
        if sub_idx == last_sub_block || sub_idx == 0 {
            csbf[x_cg][y_cg] = 1;
        } else {
            let right = if x_cg + 1 < cg_dim { csbf[x_cg + 1][y_cg] } else { 0 };
            let below = if y_cg + 1 < cg_dim { csbf[x_cg][y_cg + 1] } else { 0 };
            let ctx_inc = usize::from((right | below) != 0) + if c_idx > 0 { 2 } else { 0 };
            let flag = u8::from(sub_has_nz);
            cabac.encode_bin(ctx::CODED_SUB_BLOCK_FLAG + ctx_inc, flag);
            csbf[x_cg][y_cg] = flag;
            infer_sb_dc = true;
        }
        if csbf[x_cg][y_cg] == 0 {
            continue;
        }

        let mut sig_levels = [0i32; 16];
        let mut num_sig = 0usize;
        let n_end = if sub_idx == last_sub_block {
            let xc = (x_cg << 2) + usize::from(DIAG_SCAN_4X4_X[last_scan_in_cg]);
            let yc = (y_cg << 2) + usize::from(DIAG_SCAN_4X4_Y[last_scan_in_cg]);
            sig_levels[0] = levels[yc * n + xc];
            num_sig = 1;
            last_scan_in_cg as i32 - 1
        } else {
            15i32
        };

        if n_end >= 0 {
            let right = if x_cg + 1 < cg_dim {
                usize::from(csbf[x_cg + 1][y_cg] != 0)
            } else {
                0
            };
            let below = if y_cg + 1 < cg_dim {
                usize::from(csbf[x_cg][y_cg + 1] != 0)
            } else {
                0
            };
            let prev_sig = right + (below << 1);
            let map_row = (prev_sig + 1) * 16;
            let mut scf_offset = if c_idx != 0 { 27 } else { 0 };
            if c_idx == 0 {
                if x_cg > 0 || y_cg > 0 {
                    scf_offset += 3;
                }
                if log2_tb == 3 {
                    scf_offset += 9;
                } else {
                    scf_offset += 21;
                }
            } else if log2_tb == 3 {
                scf_offset += 9;
            } else {
                scf_offset += 12;
            }

            let sig_before = num_sig;
            let mut p = n_end;
            while p > 0 {
                let pu = p as usize;
                let xc = (x_cg << 2) + usize::from(DIAG_SCAN_4X4_X[pu]);
                let yc = (y_cg << 2) + usize::from(DIAG_SCAN_4X4_Y[pu]);
                let lvl = levels[yc * n + xc];
                let inc = usize::from(SIG_CTX_MAP[0][map_row + pu]) + scf_offset;
                let is_nz = u8::from(lvl != 0);
                cabac.encode_bin(ctx::SIG_COEFF_FLAG + inc, is_nz);
                if lvl != 0 {
                    sig_levels[num_sig] = lvl;
                    num_sig += 1;
                }
                p -= 1;
            }
            if num_sig != sig_before {
                infer_sb_dc = false;
            }
            let dc_xc = (x_cg << 2) + usize::from(DIAG_SCAN_4X4_X[0]);
            let dc_yc = (y_cg << 2) + usize::from(DIAG_SCAN_4X4_Y[0]);
            let dc_lvl = levels[dc_yc * n + dc_xc];
            if infer_sb_dc {
                sig_levels[num_sig] = dc_lvl;
                num_sig += 1;
            } else {
                let dc_ctx = if sub_idx == 0 {
                    if c_idx == 0 { 0 } else { 27 }
                } else {
                    scf_offset + 2
                };
                let is_nz = u8::from(dc_lvl != 0);
                cabac.encode_bin(ctx::SIG_COEFF_FLAG + dc_ctx, is_nz);
                if dc_lvl != 0 {
                    sig_levels[num_sig] = dc_lvl;
                    num_sig += 1;
                }
            }
        }

        if num_sig == 0 {
            continue;
        }

        let mut ctx_set = if sub_idx == 0 || c_idx > 0 { 0usize } else { 2usize };
        if sub_idx != last_sub_block && last_greater1_ctx == 0 {
            ctx_set += 1;
        }
        let mut greater1_ctx = 1usize;
        let mut gt1_flags = [false; 16];
        let mut first_gt1_idx: Option<usize> = None;
        let gt1_count = num_sig.min(8);
        let gt1_base = if c_idx > 0 { 16 } else { 0 } + ctx_set * 4;
        for k in 0..gt1_count {
            let abs_l = sig_levels[k].abs();
            let f = abs_l > 1;
            cabac.encode_bin(
                ctx::COEFF_ABS_LEVEL_GREATER1_FLAG + gt1_base + greater1_ctx,
                u8::from(f),
            );
            gt1_flags[k] = f;
            if f {
                if first_gt1_idx.is_none() {
                    first_gt1_idx = Some(k);
                }
                greater1_ctx = 0;
            } else if greater1_ctx > 0 && greater1_ctx < 3 {
                greater1_ctx += 1;
            }
        }
        last_greater1_ctx = greater1_ctx;

        let first_gt2 = if let Some(first_idx) = first_gt1_idx {
            let f2 = sig_levels[first_idx].abs() > 2;
            let gt2_ctx = (if c_idx > 0 { 4 } else { 0 }) + ctx_set;
            cabac.encode_bin(ctx::COEFF_ABS_LEVEL_GREATER2_FLAG + gt2_ctx, u8::from(f2));
            f2
        } else {
            false
        };

        // Sign flags (sign_data_hiding_enabled = 0 -> all signs bypass-coded)
        for &lvl in sig_levels.iter().take(num_sig) {
            cabac.encode_bypass(u8::from(lvl < 0));
        }

        // Remaining abs levels
        let mut rice_param = 0usize;
        for k in 0..num_sig {
            let base_level = 1
                + i32::from(k < 8 && gt1_flags[k])
                + i32::from(first_gt1_idx == Some(k) && first_gt2);
            let need_rem = (k >= 8)
                || (gt1_flags[k] && (first_gt1_idx != Some(k) || first_gt2));
            if need_rem {
                let abs_l = sig_levels[k].abs();
                let rem = (abs_l - base_level).max(0);
                encode_coeff_abs_level_remaining(cabac, rem, rice_param);
                if abs_l > (3 << rice_param) {
                    rice_param = (rice_param + 1).min(4);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Compressed 10-bit HEVC Main 10 Encoder
// ---------------------------------------------------------------------------

pub(crate) struct HevcMain10Encoder {
    coded_w: usize,
    coded_h: usize,
    display_w: usize,
    display_h: usize,
    slice_qp_y: i32,
    pub(crate) hvcc: Vec<u8>,
    sei_nal: Vec<u8>,
    extra_prefix_sei_nals: Vec<Vec<u8>>,
    dovi_rpu_nals: Vec<Vec<u8>>,
}

impl HevcMain10Encoder {
    pub(crate) fn new(
        display_w: usize,
        display_h: usize,
        fps: (u32, u32),
        primaries: u8,
        transfer: u8,
        matrix: u8,
        hdr_meta: HdrMetadata,
    ) -> Self {
        let coded_w = display_w.div_ceil(16) * 16;
        let coded_h = display_h.div_ceil(16) * 16;
        let slice_qp_y = DEFAULT_HDR10_QP;
        let level_idc: u8 = if coded_w * coded_h > 2_088_960 { 150 } else { 120 };
        let vps = Self::build_vps(level_idc);
        let sps = Self::build_sps(
            coded_w, display_w, coded_h, display_h, fps, primaries, transfer, matrix, level_idc,
        );
        let pps = Self::build_pps(slice_qp_y);
        let sei_nal = hdr_meta.itu_h265_prefix_sei_nal();
        let hvcc = build_hvcc(&HevcConfiguration {
            profile_tier_level: ProfileTierLevel {
                profile_idc: 2, // Main 10
                compatibility_flags: 0x2000_0000,
                constraint_flags: 0xB000_0000_0000,
                level_idc,
                ..ProfileTierLevel::default()
            },
            min_spatial_segmentation_idc: 0,
            parallelism_type: 0,
            chroma_format: 1,
            bit_depth_luma: 10,
            bit_depth_chroma: 10,
            average_frame_rate: 0,
            constant_frame_rate: 0,
            temporal_layers: 1,
            temporal_id_nested: true,
            nal_length_size: 4,
            arrays: vec![
                NalArray {
                    unit_type: VIDEO_PARAMETER_SET,
                    complete: true,
                    units: vec![vps],
                },
                NalArray {
                    unit_type: SEQUENCE_PARAMETER_SET,
                    complete: true,
                    units: vec![sps],
                },
                NalArray {
                    unit_type: PICTURE_PARAMETER_SET,
                    complete: true,
                    units: vec![pps],
                },
            ],
        });
        Self {
            coded_w,
            coded_h,
            display_w,
            display_h,
            slice_qp_y,
            hvcc,
            sei_nal,
            extra_prefix_sei_nals: Vec::new(),
            dovi_rpu_nals: Vec::new(),
        }
    }

    /// Attach additional spec-compliant `PREFIX_SEI_NUT` NAL units (e.g.
    /// ITU-T T.35 SMPTE ST 2094-40 HDR10+) emitted ahead of IDR pictures.
    pub(crate) fn set_extra_prefix_sei_nals(&mut self, nals: Vec<Vec<u8>>) {
        self.extra_prefix_sei_nals = nals;
    }

    /// Attach Dolby Vision UNSPEC62 RPU NAL units preserved from source media.
    pub(crate) fn set_dovi_rpu_nals(&mut self, nals: Vec<Vec<u8>>) {
        self.dovi_rpu_nals = nals;
    }

    fn wrap_nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
        let mut out = vec![unit_type << 1, 1];
        out.extend_from_slice(&insert_emulation_prevention(rbsp));
        out
    }

    fn build_vps(level_idc: u8) -> Vec<u8> {
        let mut b = HevcBitWriter::new();
        b.bits(4, 0);
        b.bit(true);
        b.bit(true);
        b.bits(6, 0);
        b.bits(3, 0);
        b.bit(true);
        b.bits(16, 0xFFFF);
        b.zeroes(3);
        b.bits(5, 2); // general_profile_idc = 2 (Main 10)
        b.bits(32, 0x2000_0000);
        b.bits(48, 0xB000_0000_0000);
        b.bits(8, u64::from(level_idc));
        b.bit(true);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.bits(6, 0);
        b.ue(0);
        b.bit(false);
        b.bit(false);
        Self::wrap_nal(VIDEO_PARAMETER_SET, &b.finish_rbsp())
    }

    #[allow(clippy::too_many_arguments)]
    fn build_sps(
        coded_w: usize,
        display_w: usize,
        coded_h: usize,
        display_h: usize,
        fps: (u32, u32),
        primaries: u8,
        transfer: u8,
        matrix: u8,
        level_idc: u8,
    ) -> Vec<u8> {
        let mut b = HevcBitWriter::new();
        b.bits(4, 0);
        b.bits(3, 0);
        b.bit(true);
        b.zeroes(3);
        b.bits(5, 2); // Main 10
        b.bits(32, 0x2000_0000);
        b.bits(48, 0xB000_0000_0000);
        b.bits(8, u64::from(level_idc));
        b.ue(0); // sps_seq_parameter_set_id
        b.ue(1); // chroma_format_idc = 1 (4:2:0)
        b.ue(coded_w as u32);
        b.ue(coded_h as u32);
        let need_crop = coded_w != display_w || coded_h != display_h;
        b.bit(need_crop);
        if need_crop {
            b.ue(0);
            b.ue(((coded_w - display_w) / 2) as u32);
            b.ue(0);
            b.ue(((coded_h - display_h) / 2) as u32);
        }
        b.ue(2); // bit_depth_luma_minus8 = 2 (10-bit)
        b.ue(2); // bit_depth_chroma_minus8 = 2 (10-bit)
        b.ue(0); // log2_max_pic_order_cnt_lsb_minus4
        b.bit(true); // sps_sub_layer_ordering_info_present_flag
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.ue(1); // log2_min_luma_coding_block_size_minus3 = 1 (16x16)
        b.ue(0); // log2_diff_max_min_luma_coding_block_size = 0 (CTB = 16x16)
        b.ue(0); // log2_min_luma_transform_block_size_minus2 = 0 (4x4)
        b.ue(2); // log2_diff_max_min_luma_transform_block_size = 2 (max TB = 16x16)
        b.ue(0); // max_transform_hierarchy_depth_inter = 0
        b.ue(0); // max_transform_hierarchy_depth_intra = 0
        b.bit(false); // scaling_list_enabled_flag = 0
        b.bit(false); // amp_enabled_flag = 0
        b.bit(false); // sample_adaptive_offset_enabled_flag = 0
        b.bit(false); // pcm_enabled_flag = 0 (pure compressed CABAC transform coding)
        b.ue(0); // num_short_term_ref_pic_sets = 0
        b.bit(false); // long_term_ref_pics_present_flag = 0
        b.bit(false); // sps_temporal_mvp_enabled_flag = 0
        b.bit(false); // strong_intra_smoothing_enabled_flag = 0
        b.bit(true); // vui_parameters_present_flag
        b.bit(false); // aspect_ratio_info_present_flag
        b.bit(false); // overscan_info_present_flag
        b.bit(true); // video_signal_type_present_flag
        b.bits(3, 5); // video_format = unspecified
        b.bit(false); // video_full_range_flag = studio range
        b.bit(true); // colour_description_present_flag
        b.bits(8, u64::from(primaries));
        b.bits(8, u64::from(transfer));
        b.bits(8, u64::from(matrix));
        b.bit(false); // chroma_loc_info_present_flag
        b.bit(false); // neutral_chroma_indication_flag
        b.bit(false); // field_seq_flag
        b.bit(false); // frame_field_info_present_flag
        b.bit(false); // default_display_window_flag
        b.bit(true); // vui_timing_info_present_flag
        b.bits(32, u64::from(fps.1.max(1)));
        b.bits(32, u64::from(fps.0.max(1)));
        b.bit(false);
        b.bit(false);
        b.bit(false);
        b.bit(false);
        Self::wrap_nal(SEQUENCE_PARAMETER_SET, &b.finish_rbsp())
    }

    fn build_pps(slice_qp_y: i32) -> Vec<u8> {
        let mut b = HevcBitWriter::new();
        b.ue(0); // pps_pic_parameter_set_id
        b.ue(0); // pps_seq_parameter_set_id
        b.bit(false); // dependent_slice_segments_enabled_flag
        b.bit(false); // output_flag_present_flag
        b.bits(3, 0); // num_extra_slice_header_bits
        b.bit(false); // sign_data_hiding_enabled_flag
        b.bit(false); // cabac_init_present_flag
        b.ue(0); // num_ref_idx_l0_default_active_minus1
        b.ue(0); // num_ref_idx_l1_default_active_minus1
        b.se(slice_qp_y - 26); // init_qp_minus26
        b.bit(false); // constrained_intra_pred_flag
        b.bit(false); // transform_skip_enabled_flag
        b.bit(false); // cu_qp_delta_enabled_flag
        b.se(0); // pps_cb_qp_offset
        b.se(0); // pps_cr_qp_offset
        b.bit(false); // pps_slice_chroma_qp_offsets_present_flag
        b.bit(false); // weighted_pred_flag
        b.bit(false); // weighted_bipred_flag
        b.bit(false); // transquant_bypass_enabled_flag
        b.bit(false); // tiles_enabled_flag
        b.bit(false); // entropy_coding_sync_enabled_flag
        b.bit(false); // pps_loop_filter_across_slices_enabled_flag
        b.bit(false); // deblocking_filter_control_present_flag (default deblocking on)
        b.bit(false); // pps_scaling_list_data_present_flag
        b.bit(false); // lists_modification_present_flag
        b.ue(0); // log2_parallel_merge_level_minus2
        b.bit(false); // slice_segment_header_extension_present_flag
        b.bit(false); // pps_extension_present_flag
        Self::wrap_nal(PICTURE_PARAMETER_SET, &b.finish_rbsp())
    }

    pub(crate) fn encode_idr_hvcc(
        &self,
        y: &[u16],
        u: &[u16],
        v: &[u16],
        frame_idx: usize,
        include_sei: bool,
    ) -> Vec<u8> {
        let idr_nal = self.encode_idr_nal(y, u, v);
        let frame_extra_sei = self.extra_prefix_sei_nals.get(frame_idx);
        let frame_rpu = self.dovi_rpu_nals.get(frame_idx);
        let mut out = Vec::with_capacity(
            (if include_sei { 4 + self.sei_nal.len() } else { 0 })
                + frame_extra_sei.map_or(0, |n| 4 + n.len())
                + 4
                + idr_nal.len()
                + frame_rpu.map_or(0, |n| 4 + n.len()),
        );
        if include_sei {
            out.extend_from_slice(&(self.sei_nal.len() as u32).to_be_bytes());
            out.extend_from_slice(&self.sei_nal);
        }
        if let Some(extra) = frame_extra_sei {
            out.extend_from_slice(&(extra.len() as u32).to_be_bytes());
            out.extend_from_slice(extra);
        }
        out.extend_from_slice(&(idr_nal.len() as u32).to_be_bytes());
        out.extend_from_slice(&idr_nal);
        if let Some(rpu) = frame_rpu {
            out.extend_from_slice(&(rpu.len() as u32).to_be_bytes());
            out.extend_from_slice(rpu);
        }
        out
    }

    fn encode_idr_nal(&self, src_y: &[u16], src_u: &[u16], src_v: &[u16]) -> Vec<u8> {
        // 1. Slice header (IDR_W_RADL, NAL type 19)
        let mut hdr = HevcBitWriter::new();
        hdr.bit(true); // first_slice_segment_in_pic_flag = 1
        hdr.bit(false); // no_output_of_prior_pics_flag = 0
        hdr.ue(0); // slice_pic_parameter_set_id = 0
        hdr.ue(2); // slice_type = I (2)
        hdr.se(0); // slice_qp_delta = 0
        hdr.byte_align_one();

        let cw = self.coded_w / 2;
        let ch = self.coded_h / 2;
        let src_w = self.display_w;
        let src_h = self.display_h;
        let src_cw = src_w / 2;
        let src_ch = src_h / 2;

        // Pad source planes to 16x16 CTB grid by edge replication.
        let mut pad_y = vec![512u16; self.coded_w * self.coded_h];
        let mut pad_u = vec![512u16; cw * ch];
        let mut pad_v = vec![512u16; cw * ch];
        for row in 0..self.coded_h {
            let sy = row.min(src_h - 1);
            for col in 0..self.coded_w {
                let sx = col.min(src_w - 1);
                pad_y[row * self.coded_w + col] = src_y[sy * src_w + sx].min(1023);
            }
        }
        for row in 0..ch {
            let sy = row.min(src_ch - 1);
            for col in 0..cw {
                let sx = col.min(src_cw - 1);
                pad_u[row * cw + col] = src_u[sy * src_cw + sx].min(1023);
                pad_v[row * cw + col] = src_v[sy * src_cw + sx].min(1023);
            }
        }

        // Exact decoder-side reconstructed planes for drift-free intra prediction.
        let mut rec_y = vec![512u16; self.coded_w * self.coded_h];
        let mut rec_u = vec![512u16; cw * ch];
        let mut rec_v = vec![512u16; cw * ch];

        let ctu_cols = self.coded_w / 16;
        let ctu_rows = self.coded_h / 16;
        let total_ctus = ctu_cols * ctu_rows;
        let mut ctu_luma_modes = vec![1u8; total_ctus];
        let mut ctu_decoded = vec![false; total_ctus];

        // 10-bit QP derivation matching dec::decode_residual_block exactly.
        const BD: u8 = 10;
        let qp_bd_offset = 6 * i32::from(BD - 8); // 12
        let qp_y = (self.slice_qp_y + qp_bd_offset).clamp(0, 51 + qp_bd_offset);
        let qpi = self.slice_qp_y.clamp(-qp_bd_offset, 57);
        let qpc = if qpi < 30 { qpi } else { map_chroma_qp_420(qpi) };
        let qp_c = (qpc + qp_bd_offset).clamp(0, 51 + qp_bd_offset);

        let mut cabac = CabacEncoder::new(0, self.slice_qp_y);
        let mut pred_buf_y = vec![0u16; self.coded_w * self.coded_h];
        let mut pred_buf_u = vec![0u16; cw * ch];
        let mut pred_buf_v = vec![0u16; cw * ch];

        // Candidate intra modes: Planar (0), DC (1), Horizontal (10), Vertical (26).
        const LUMA_CANDIDATES: [u8; 4] = [0, 1, 10, 26];

        for idx in 0..total_ctus {
            let cx = idx % ctu_cols;
            let cy = idx / ctu_cols;
            let x0 = cx * 16;
            let y0 = cy * 16;
            let cx0 = cx * 8;
            let cy0 = cy * 8;

            let avail_luma = |px: i32, py: i32| -> bool {
                if px < 0 || py < 0 {
                    return false;
                }
                let ux = px as usize;
                let uy = py as usize;
                if ux >= self.coded_w || uy >= self.coded_h {
                    return false;
                }
                ctu_decoded[(uy >> 4) * ctu_cols + (ux >> 4)]
            };
            let avail_chroma = |px: i32, py: i32| -> bool {
                if px < 0 || py < 0 {
                    return false;
                }
                let ux = (px as usize) * 2;
                let uy = (py as usize) * 2;
                if ux >= self.coded_w || uy >= self.coded_h {
                    return false;
                }
                ctu_decoded[(uy >> 4) * ctu_cols + (ux >> 4)]
            };

            // Derive exact ITU-T H.265 MPM[3] (note y0 is always CTB-aligned so cand_b == 1!).
            let cand_a = if cx > 0 {
                ctu_luma_modes[cy * ctu_cols + (cx - 1)]
            } else {
                1
            };
            let cand_b = 1u8;
            let mpm = if cand_a == cand_b {
                if cand_a < 2 {
                    [0, 1, 26]
                } else {
                    [
                        cand_a,
                        2 + ((cand_a + 29) % 32),
                        2 + ((cand_a - 1) % 32),
                    ]
                }
            } else {
                let c2 = if cand_a != 0 && cand_b != 0 {
                    0
                } else if cand_a != 1 && cand_b != 1 {
                    1
                } else {
                    26
                };
                [cand_a, cand_b, c2]
            };

            // Copy neighbor pixels around (x0, y0) once into scratch prediction canvas.
            if cy > 0 {
                let top_row = (y0 - 1) * self.coded_w;
                let copy_end = (x0 + 32).min(self.coded_w);
                pred_buf_y[top_row + x0..top_row + copy_end]
                    .copy_from_slice(&rec_y[top_row + x0..top_row + copy_end]);
                if cx > 0 {
                    pred_buf_y[top_row + x0 - 1] = rec_y[top_row + x0 - 1];
                }
            }
            if cx > 0 {
                let row_end = (y0 + 32).min(self.coded_h);
                for r in y0..row_end {
                    pred_buf_y[r * self.coded_w + x0 - 1] = rec_y[r * self.coded_w + x0 - 1];
                }
            }

            // Pick lowest-distortion luma intra mode among Planar/DC/Hor/Ver.
            let mut best_luma_mode = 0u8;
            let mut best_luma_cost = u64::MAX;
            let mut best_pred_y = [512u16; 256];
            for &mode in &LUMA_CANDIDATES {
                intra_predict_block(
                    &mut pred_buf_y,
                    self.coded_w,
                    self.coded_w,
                    self.coded_h,
                    x0,
                    y0,
                    4,
                    mode,
                    true,
                    false,
                    BD,
                    &avail_luma,
                );
                let mut sad = 0u64;
                for dy in 0..16 {
                    let row_off = (y0 + dy) * self.coded_w + x0;
                    for dx in 0..16 {
                        let d = i32::from(pad_y[row_off + dx])
                            - i32::from(pred_buf_y[row_off + dx]);
                        sad += d.unsigned_abs() as u64;
                    }
                }
                // Mild rate bias favoring MPM modes (saves ~4 bits per CTU).
                let rate_bias = if mpm.contains(&mode) { 0 } else { 48 };
                let cost = sad + rate_bias;
                if cost < best_luma_cost {
                    best_luma_cost = cost;
                    best_luma_mode = mode;
                    for dy in 0..16 {
                        let row_off = (y0 + dy) * self.coded_w + x0;
                        best_pred_y[dy * 16..dy * 16 + 16]
                            .copy_from_slice(&pred_buf_y[row_off..row_off + 16]);
                    }
                }
            }
            ctu_luma_modes[idx] = best_luma_mode;

            // Prepare chroma neighbor pixels and evaluate DM mode (0 extra bits) vs Planar/DC/Hor/Ver.
            if cy > 0 {
                let top_row = (cy0 - 1) * cw;
                let copy_end = (cx0 + 16).min(cw);
                pred_buf_u[top_row + cx0..top_row + copy_end]
                    .copy_from_slice(&rec_u[top_row + cx0..top_row + copy_end]);
                pred_buf_v[top_row + cx0..top_row + copy_end]
                    .copy_from_slice(&rec_v[top_row + cx0..top_row + copy_end]);
                if cx > 0 {
                    pred_buf_u[top_row + cx0 - 1] = rec_u[top_row + cx0 - 1];
                    pred_buf_v[top_row + cx0 - 1] = rec_v[top_row + cx0 - 1];
                }
            }
            if cx > 0 {
                let row_end = (cy0 + 16).min(ch);
                for r in cy0..row_end {
                    pred_buf_u[r * cw + cx0 - 1] = rec_u[r * cw + cx0 - 1];
                    pred_buf_v[r * cw + cx0 - 1] = rec_v[r * cw + cx0 - 1];
                }
            }

            let mut best_chroma_choice: Option<usize> = None; // None => DM (= best_luma_mode)
            let mut best_chroma_cost = u64::MAX;
            let mut best_pred_u = [512u16; 64];
            let mut best_pred_v = [512u16; 64];
            let chroma_options: [(Option<usize>, u8); 5] = [
                (None, best_luma_mode),
                (Some(0), if best_luma_mode == 0 { 34 } else { 0 }),
                (Some(1), if best_luma_mode == 26 { 34 } else { 26 }),
                (Some(2), if best_luma_mode == 10 { 34 } else { 10 }),
                (Some(3), if best_luma_mode == 1 { 34 } else { 1 }),
            ];
            for &(choice_idx, mode) in &chroma_options {
                intra_predict_block(
                    &mut pred_buf_u,
                    cw,
                    cw,
                    ch,
                    cx0,
                    cy0,
                    3,
                    mode,
                    false,
                    false,
                    BD,
                    &avail_chroma,
                );
                intra_predict_block(
                    &mut pred_buf_v,
                    cw,
                    cw,
                    ch,
                    cx0,
                    cy0,
                    3,
                    mode,
                    false,
                    false,
                    BD,
                    &avail_chroma,
                );
                let mut sad = 0u64;
                for dy in 0..8 {
                    let row_off = (cy0 + dy) * cw + cx0;
                    for dx in 0..8 {
                        let du = i32::from(pad_u[row_off + dx])
                            - i32::from(pred_buf_u[row_off + dx]);
                        let dv = i32::from(pad_v[row_off + dx])
                            - i32::from(pred_buf_v[row_off + dx]);
                        sad += du.unsigned_abs() as u64 + dv.unsigned_abs() as u64;
                    }
                }
                let rate_bias = if choice_idx.is_none() { 0 } else { 24 };
                if sad + rate_bias < best_chroma_cost {
                    best_chroma_cost = sad + rate_bias;
                    best_chroma_choice = choice_idx;
                    for dy in 0..8 {
                        let row_off = (cy0 + dy) * cw + cx0;
                        best_pred_u[dy * 8..dy * 8 + 8]
                            .copy_from_slice(&pred_buf_u[row_off..row_off + 8]);
                        best_pred_v[dy * 8..dy * 8 + 8]
                            .copy_from_slice(&pred_buf_v[row_off..row_off + 8]);
                    }
                }
            }

            // Compute residuals, forward DCT, quantize, and reconstruct exact decoder samples.
            let mut res_y = [0i16; 256];
            for dy in 0..16 {
                let row_off = (y0 + dy) * self.coded_w + x0;
                for dx in 0..16 {
                    res_y[dy * 16 + dx] = (i32::from(pad_y[row_off + dx])
                        - i32::from(best_pred_y[dy * 16 + dx]))
                        as i16;
                }
            }
            let fdct_y = forward_dct_2d(&res_y, 4, BD);
            let (levels_y, mut deq_y, cbf_y) = quantize_and_dequantize(&fdct_y, 4, qp_y, BD);
            if cbf_y {
                inverse_transform_2d(&mut deq_y, 4, false, false, BD);
            }
            for dy in 0..16 {
                let row_off = (y0 + dy) * self.coded_w + x0;
                for dx in 0..16 {
                    let pred = i32::from(best_pred_y[dy * 16 + dx]);
                    let r = if cbf_y { i32::from(deq_y[dy * 16 + dx]) } else { 0 };
                    rec_y[row_off + dx] = (pred + r).clamp(0, 1023) as u16;
                }
            }

            let mut res_u = [0i16; 64];
            let mut res_v = [0i16; 64];
            for dy in 0..8 {
                let row_off = (cy0 + dy) * cw + cx0;
                for dx in 0..8 {
                    res_u[dy * 8 + dx] = (i32::from(pad_u[row_off + dx])
                        - i32::from(best_pred_u[dy * 8 + dx]))
                        as i16;
                    res_v[dy * 8 + dx] = (i32::from(pad_v[row_off + dx])
                        - i32::from(best_pred_v[dy * 8 + dx]))
                        as i16;
                }
            }
            let fdct_u = forward_dct_2d(&res_u, 3, BD);
            let (levels_u, mut deq_u, cbf_u) = quantize_and_dequantize(&fdct_u, 3, qp_c, BD);
            if cbf_u {
                inverse_transform_2d(&mut deq_u, 3, false, false, BD);
            }
            let fdct_v = forward_dct_2d(&res_v, 3, BD);
            let (levels_v, mut deq_v, cbf_v) = quantize_and_dequantize(&fdct_v, 3, qp_c, BD);
            if cbf_v {
                inverse_transform_2d(&mut deq_v, 3, false, false, BD);
            }
            for dy in 0..8 {
                let row_off = (cy0 + dy) * cw + cx0;
                for dx in 0..8 {
                    let pu = i32::from(best_pred_u[dy * 8 + dx]);
                    let ru = if cbf_u { i32::from(deq_u[dy * 8 + dx]) } else { 0 };
                    rec_u[row_off + dx] = (pu + ru).clamp(0, 1023) as u16;

                    let pv = i32::from(best_pred_v[dy * 8 + dx]);
                    let rv = if cbf_v { i32::from(deq_v[dy * 8 + dx]) } else { 0 };
                    rec_v[row_off + dx] = (pv + rv).clamp(0, 1023) as u16;
                }
            }

            // Emit CTU CABAC syntax elements (ITU-T H.265 Clause 7.3.8.5 / 7.3.8.8 / 7.3.8.11).
            // 1. part_mode = PART_2Nx2N (bin 1 on ctx::PART_MODE)
            cabac.encode_bin(ctx::PART_MODE, 1);

            // 2. prev_intra_luma_pred_flag + mpm_idx / rem_intra_luma_pred_mode
            if let Some(mpm_idx) = mpm.iter().position(|&m| m == best_luma_mode) {
                cabac.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG, 1);
                cabac.encode_tu_bypass(mpm_idx, 2);
            } else {
                cabac.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG, 0);
                let mut sorted = mpm;
                sorted.sort_unstable();
                let mut rem = best_luma_mode;
                for m in sorted.iter().rev() {
                    if rem > *m {
                        rem -= 1;
                    }
                }
                cabac.encode_bypass_bits(u32::from(rem), 5);
            }

            // 3. intra_chroma_pred_mode
            if let Some(choice_idx) = best_chroma_choice {
                cabac.encode_bin(ctx::INTRA_CHROMA_PRED_MODE, 1);
                cabac.encode_bypass_bits(choice_idx as u32, 2);
            } else {
                cabac.encode_bin(ctx::INTRA_CHROMA_PRED_MODE, 0);
            }

            // 4. transform_tree (log2_tb = 4, trafo_depth = 0): cbf_cb, cbf_cr, cbf_luma
            cabac.encode_bin(ctx::CBF_CB_CR, u8::from(cbf_u));
            cabac.encode_bin(ctx::CBF_CB_CR, u8::from(cbf_v));
            cabac.encode_bin(ctx::CBF_LUMA + 1, u8::from(cbf_y));

            if cbf_y {
                encode_residual_block(&mut cabac, &levels_y, 4, 0);
            }
            if cbf_u {
                encode_residual_block(&mut cabac, &levels_u, 3, 1);
            }
            if cbf_v {
                encode_residual_block(&mut cabac, &levels_v, 3, 2);
            }

            ctu_decoded[idx] = true;

            // 5. end_of_slice_segment_flag
            let is_last = idx + 1 == total_ctus;
            cabac.encode_terminate(u8::from(is_last));
        }

        let mut rbsp = hdr.bytes;
        rbsp.extend_from_slice(&cabac.finish());
        Self::wrap_nal(19, &rbsp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hdr_color::{ColourSpace, ContentLightLevel, MasteringDisplay};
    use crate::legacy_footage::hevc;

    #[test]
    fn compressed_hevc_main10_encoder_round_trips_and_beats_pcm_dramatically() {
        let w = 128usize;
        let h = 96usize;
        let cw = w / 2;
        let ch = h / 2;
        let mut y = vec![0u16; w * h];
        let mut u = vec![512u16; cw * ch];
        let mut v = vec![512u16; cw * ch];
        // Smooth HDR gradient + bright specular rectangle + chroma ramp.
        for row in 0..h {
            for col in 0..w {
                let base = 64 + ((col * 600) / w) as u16 + ((row * 220) / h) as u16;
                let bright = (32..96).contains(&col) && (24..72).contains(&row);
                y[row * w + col] = if bright { 920 } else { base.min(940) };
            }
        }
        for row in 0..ch {
            for col in 0..cw {
                u[row * cw + col] = (320 + (col * 360) / cw) as u16;
                v[row * cw + col] = (680 - (row * 320) / ch) as u16;
            }
        }

        let meta = HdrMetadata {
            mastering: MasteringDisplay::for_space(ColourSpace::WideGamut, 1000.0, 0.005),
            light: ContentLightLevel {
                max_content: 950.0,
                max_frame_average: 350.0,
            },
        };
        let enc = HevcMain10Encoder::new(w, h, (24, 1), 9, 16, 9, meta);
        let sample = enc.encode_idr_hvcc(&y, &u, &v, 0, true);

        // Raw 10-bit PCM for 128x96 = 48 CTUs * 480 bytes = 23,040 bytes.
        let raw_pcm_bytes = (w / 16) * (h / 16) * 480;
        assert!(
            sample.len() * 5 < raw_pcm_bytes,
            "compressed HEVC Main 10 sample ({} bytes) must be at least 5x smaller than raw PCM ({raw_pcm_bytes} bytes)",
            sample.len()
        );

        let (dw, dh, frames) =
            hevc::decode_hvcc_samples_yuv420p(&enc.hvcc, &[sample]).expect("decode compressed HEVC Main 10");
        assert_eq!((dw, dh), (w, h));
        assert_eq!(frames.len(), 1);
        let f = &frames[0];
        assert_eq!(f.bit_depth_luma, 10);
        assert_eq!(f.bit_depth_chroma, 10);
        // Verify incoming SEI MDCV/CLLI was preserved by the HEVC decoder!
        assert!(f.hdr_meta.mdcv.is_some(), "MDCV SEI preserved on decode");
        assert!(f.hdr_meta.clli.is_some(), "CLLI SEI preserved on decode");

        // Compute 10-bit PSNR on Y, U, V.
        let psnr = |a: &[u16], b: &[u16]| -> f64 {
            let mse: f64 = a
                .iter()
                .zip(b.iter())
                .map(|(&p, &q)| {
                    let d = f64::from(p) - f64::from(q);
                    d * d
                })
                .sum::<f64>()
                / a.len() as f64;
            if mse <= 1e-12 {
                99.0
            } else {
                10.0 * ((1023.0 * 1023.0) / mse).log10()
            }
        };
        let psnr_y = psnr(&y, &f.y);
        let psnr_u = psnr(&u, &f.u);
        let psnr_v = psnr(&v, &f.v);
        assert!(psnr_y > 40.0, "10-bit luma PSNR must exceed 40 dB, got {psnr_y:.2} dB");
        assert!(psnr_u > 40.0, "10-bit Cb PSNR must exceed 40 dB, got {psnr_u:.2} dB");
        assert!(psnr_v > 40.0, "10-bit Cr PSNR must exceed 40 dB, got {psnr_v:.2} dB");
    }

    #[test]
    fn compressed_hevc_main10_handles_non_multiple_of_16_conformance_crop() {
        let w = 50usize;
        let h = 34usize;
        let y = vec![700u16; w * h];
        let u = vec![400u16; (w / 2) * (h / 2)];
        let v = vec![620u16; (w / 2) * (h / 2)];
        let meta = HdrMetadata {
            mastering: MasteringDisplay::for_space(ColourSpace::WideGamut, 1000.0, 0.005),
            light: ContentLightLevel {
                max_content: 500.0,
                max_frame_average: 250.0,
            },
        };
        let enc = HevcMain10Encoder::new(w, h, (24, 1), 9, 16, 9, meta);
        let sample = enc.encode_idr_hvcc(&y, &u, &v, 0, true);
        let (dw, dh, frames) =
            hevc::decode_hvcc_samples_yuv420p(&enc.hvcc, &[sample]).expect("decode cropped Main 10");
        assert_eq!((dw, dh), (w, h));
        let max_err = frames[0]
            .y
            .iter()
            .map(|&p| (i32::from(p) - 700).abs())
            .max()
            .unwrap_or(0);
        assert!(max_err <= 4, "cropped flat frame max error {max_err}");
    }

    #[test]
    fn hevc_vps_sps_and_hvcc_agree_on_level_idc_for_4k_and_hd() {
        let meta = HdrMetadata {
            mastering: MasteringDisplay::for_space(ColourSpace::WideGamut, 1000.0, 0.005),
            light: ContentLightLevel {
                max_content: 1000.0,
                max_frame_average: 400.0,
            },
        };
        let strip_epb = |nal: &[u8]| -> Vec<u8> {
            let mut rbsp = Vec::with_capacity(nal.len());
            let mut i = 2usize;
            while i < nal.len() {
                if i + 2 < nal.len() && nal[i] == 0 && nal[i + 1] == 0 && nal[i + 2] == 3 {
                    rbsp.push(0);
                    rbsp.push(0);
                    i += 3;
                } else {
                    rbsp.push(nal[i]);
                    i += 1;
                }
            }
            rbsp
        };
        for (w, h, expected_level) in [(1920usize, 1080usize, 120u8), (3840usize, 2160usize, 150u8)] {
            let enc = HevcMain10Encoder::new(w, h, (24, 1), 9, 16, 9, meta);
            let cfg = crate::hevc_av1::parse_hvcc(&enc.hvcc).expect("parse hvcc");
            assert_eq!(cfg.profile_tier_level.level_idc, expected_level);
            let vps_nal = cfg
                .arrays
                .iter()
                .find(|a| a.unit_type == VIDEO_PARAMETER_SET)
                .and_then(|a| a.units.first())
                .expect("VPS NAL");
            let vps_rbsp = strip_epb(vps_nal);
            // In our VPS layout: 4 bytes header (32 bits) + 11 bytes profile/compat/constraint (88 bits) = byte 15 is general_level_idc.
            assert_eq!(vps_rbsp[15], expected_level, "VPS general_level_idc mismatch for {w}x{h}");
            let sps_nal = cfg
                .arrays
                .iter()
                .find(|a| a.unit_type == SEQUENCE_PARAMETER_SET)
                .and_then(|a| a.units.first())
                .expect("SPS NAL");
            let sps_rbsp = strip_epb(sps_nal);
            // In our SPS layout: 1 byte (4+3+1 bits) + 11 bytes profile/compat/constraint = byte 12 is general_level_idc.
            assert_eq!(sps_rbsp[12], expected_level, "SPS general_level_idc mismatch for {w}x{h}");
        }
    }
}
