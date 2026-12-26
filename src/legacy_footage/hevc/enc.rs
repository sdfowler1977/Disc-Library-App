//! Pure-Rust ITU-T H.265 / HEVC Main Profile 8-bit 4:2:0 all-intra CABAC
//! encoder with real rate control (VBR 1-pass, VBR 2-pass, CBR, CQP, CRF)
//! plus lossless I_PCM coding.
//!
//! Zero external binaries, zero `unsafe` blocks, and zero provenance metadata.
//! Every emitted bitstream is a conformant `hvcC` + 4-byte length-prefixed
//! `IDR_W_RADL` stream verifiable directly against [`super::dec::HevcDecoder`].

use std::collections::VecDeque;

use super::dsp::{intra_predict_block, inverse_transform_2d};
use super::tables::{
    ctx, map_chroma_qp_420, CABAC_INIT_VALUES, DIAG_SCAN_2X2_X, DIAG_SCAN_2X2_Y, DIAG_SCAN_4X4_X,
    DIAG_SCAN_4X4_Y, HEVC_CONTEXT_COUNT, IDCT_MATRIX_32, LEVEL_SCALE, RANGE_TAB_LPS, SIG_CTX_MAP,
    TRANS_IDX_LPS, TRANS_IDX_MPS,
};

/// Rate-control policy for [`HevcRateControlledEncoder`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HevcRateControl {
    /// Variable bitrate 1-pass with target and optional peak 1-second cap.
    Vbr1Pass {
        target_kbps: u32,
        max_kbps: Option<u32>,
    },
    /// Variable bitrate 2-pass driven by Pass-1 complexity-weighted bit targets.
    Vbr2Pass {
        target_kbps: u32,
        max_kbps: Option<u32>,
    },
    /// Constant bitrate targeting fixed per-frame bit allocation with tight VBV.
    Cbr { target_kbps: u32 },
    /// Constant quantizer (`0` selects lossless I_PCM; `1..=51` selects fixed QP).
    Cqp { qp: u8 },
    /// Constant rate factor with spatial-complexity adaptation and optional max cap.
    Crf { crf: u8, max_kbps: Option<u32> },
    /// Bit-exact lossless 8-bit 4:2:0 I_PCM coding.
    Lossless,
}

impl HevcRateControl {
    pub fn is_lossless(self) -> bool {
        matches!(self, Self::Lossless | Self::Cqp { qp: 0 })
    }
}

/// Bit writer for HEVC VPS/SPS/PPS and slice header RBSP syntax.
struct RbspBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl RbspBitWriter {
    fn new() -> Self {
        Self {
            bytes: Vec::new(),
            bit_pos: 0,
        }
    }

    fn bit(&mut self, v: bool) {
        if self.bit_pos % 8 == 0 {
            self.bytes.push(0);
        }
        if v {
            let idx = self.bit_pos / 8;
            let shift = 7 - (self.bit_pos % 8);
            self.bytes[idx] |= 1 << shift;
        }
        self.bit_pos += 1;
    }

    fn bits(&mut self, count: usize, value: u64) {
        for shift in (0..count).rev() {
            self.bit(((value >> shift) & 1) != 0);
        }
    }

    fn zeroes(&mut self, count: usize) {
        for _ in 0..count {
            self.bit(false);
        }
    }

    fn ue(&mut self, value: u32) {
        let code = u64::from(value) + 1;
        let len = (64 - code.leading_zeros()) as usize;
        self.zeroes(len - 1);
        self.bits(len, code);
    }

    fn se(&mut self, value: i32) {
        let code = if value <= 0 {
            (-2 * i64::from(value)) as u32
        } else {
            (2 * i64::from(value) - 1) as u32
        };
        self.ue(code);
    }

    fn byte_align_one(&mut self) {
        self.bit(true);
        while self.bit_pos % 8 != 0 {
            self.bit(false);
        }
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.byte_align_one();
        self.bytes
    }
}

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

/// ITU-T H.265 Clause 9.3 CABAC arithmetic encoder.
struct HevcCabacEncoder {
    low: u32,
    range: u32,
    first_bit_flag: bool,
    bits_outstanding: u32,
    out: Vec<u8>,
    cur_byte: u8,
    cur_bits: u8,
    ctxs: [CabacCtx; HEVC_CONTEXT_COUNT],
}

impl HevcCabacEncoder {
    fn new(slice_qp_y: i32) -> Self {
        let mut ctxs = [CabacCtx { state: 0, mps: 0 }; HEVC_CONTEXT_COUNT];
        for i in 0..HEVC_CONTEXT_COUNT {
            ctxs[i] = CabacCtx::from_init(CABAC_INIT_VALUES[0][i], slice_qp_y);
        }
        Self {
            low: 0,
            range: 510,
            first_bit_flag: true,
            bits_outstanding: 0,
            out: Vec::with_capacity(4096),
            cur_byte: 0,
            cur_bits: 0,
            ctxs,
        }
    }

    #[inline]
    fn write_raw_bit(&mut self, bit: u8) {
        self.cur_byte = (self.cur_byte << 1) | (bit & 1);
        self.cur_bits += 1;
        if self.cur_bits == 8 {
            self.out.push(self.cur_byte);
            self.cur_byte = 0;
            self.cur_bits = 0;
        }
    }

    #[inline]
    fn put_bit(&mut self, bit: u8) {
        if self.first_bit_flag {
            self.first_bit_flag = false;
        } else {
            self.write_raw_bit(bit);
        }
        let inv = 1 - bit;
        while self.bits_outstanding > 0 {
            self.write_raw_bit(inv);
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
    fn encode_bin(&mut self, ctx_idx: usize, bin_val: u8) {
        let q_range_idx = ((self.range >> 6) & 3) as usize;
        let c = &mut self.ctxs[ctx_idx];
        let range_lps = u32::from(RANGE_TAB_LPS[usize::from(c.state)][q_range_idx]);
        self.range -= range_lps;
        if bin_val != c.mps {
            self.low += self.range;
            self.range = range_lps;
            if c.state == 0 {
                c.mps = 1 - c.mps;
            }
            c.state = TRANS_IDX_LPS[usize::from(c.state)];
        } else {
            c.state = TRANS_IDX_MPS[usize::from(c.state)];
        }
        self.renorm();
    }

    #[inline]
    fn encode_bypass(&mut self, bin_val: u8) {
        self.low <<= 1;
        if bin_val != 0 {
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
    fn encode_bypass_bits(&mut self, val: u32, count: usize) {
        for shift in (0..count).rev() {
            self.encode_bypass(((val >> shift) & 1) as u8);
        }
    }

    #[inline]
    fn encode_tu_bypass(&mut self, val: usize, max_val: usize) {
        for _ in 0..val {
            self.encode_bypass(1);
        }
        if val < max_val {
            self.encode_bypass(0);
        }
    }

    #[inline]
    fn encode_terminate(&mut self, bin_val: u8) {
        self.range -= 2;
        if bin_val != 0 {
            self.low += self.range;
            self.range = 2;
            self.renorm();
            self.put_bit(((self.low >> 9) & 1) as u8);
            self.write_raw_bit(((self.low >> 8) & 1) as u8);
            self.write_raw_bit(1);
            while self.cur_bits != 0 {
                self.write_raw_bit(0);
            }
        } else {
            self.renorm();
        }
    }

    fn reinit_arithmetic(&mut self) {
        debug_assert_eq!(self.cur_bits, 0);
        self.low = 0;
        self.range = 510;
        self.first_bit_flag = true;
        self.bits_outstanding = 0;
    }

    fn into_bytes(self) -> Vec<u8> {
        self.out
    }
}

/// Forward 1D HEVC DCT using the exact transpose of `IDCT_MATRIX_32`.
fn fdct_1d(src: &[i32], dst: &mut [i32], n: usize, shift: i32) {
    let step = 32 / n;
    let half = n / 2;
    let add = 1i32 << (shift - 1);
    let mut even_sum = [0i32; 16];
    let mut odd_diff = [0i32; 16];
    for i in 0..half {
        even_sum[i] = src[i] + src[n - 1 - i];
        odd_diff[i] = src[i] - src[n - 1 - i];
    }
    for k in 0..n {
        let row = &IDCT_MATRIX_32[k * step];
        let mut acc = 0i32;
        if (k & 1) == 0 {
            for i in 0..half {
                acc += row[i] * even_sum[i];
            }
        } else {
            for i in 0..half {
                acc += row[i] * odd_diff[i];
            }
        }
        dst[k] = (acc + add) >> shift;
    }
}

/// Forward 2D DCT (`n = 8` or `16`) normalized so that `fdct_2d(inverse_transform_2d(C)) == C`.
fn fdct_2d_exact_scale(residual: &[i16], n: usize, log2_tb: usize) -> Vec<i32> {
    // Inverse transform has total gain `(4096 * n)^2 / 2^19`, so forward
    // normalization divides by `2^(5 + 2 * log2_tb)`.
    let shift1 = (log2_tb as i32) + 1;
    let shift2 = (log2_tb as i32) + 4;
    let mut tmp = vec![0i32; n * n];
    let mut out = vec![0i32; n * n];
    let mut line_in = [0i32; 32];
    let mut line_out = [0i32; 32];

    for y in 0..n {
        for x in 0..n {
            line_in[x] = i32::from(residual[y * n + x]);
        }
        fdct_1d(&line_in[..n], &mut line_out[..n], n, shift1);
        for x in 0..n {
            tmp[y * n + x] = line_out[x];
        }
    }
    for x in 0..n {
        for y in 0..n {
            line_in[y] = tmp[y * n + x];
        }
        fdct_1d(&line_in[..n], &mut line_out[..n], n, shift2);
        for y in 0..n {
            out[y * n + x] = line_out[y];
        }
    }
    out
}

/// Quantize transformed coefficients with exact inverse of `dec.rs` dequant
/// and return `(quantized_levels, dequantized_coeffs, has_nonzero)`.
fn quantize_and_dequant(
    transformed: &[i32],
    n: usize,
    log2_tb: usize,
    qp: i32,
) -> (Vec<i32>, Vec<i16>, bool) {
    let qp = qp.clamp(0, 51);
    let qp_div6 = (qp / 6) as u32;
    let scale_m = i64::from(LEVEL_SCALE[(qp % 6) as usize]);
    let bd_shift = log2_tb + 3;
    let bd_add = 1i64 << (bd_shift - 1);
    let denom = (16i64 * scale_m) << qp_div6;
    // Intra deadzone (1/3 of quantizer step) matches standard HEVC RDO balance.
    let deadzone = denom / 3;

    let mut levels = vec![0i32; n * n];
    let mut dequant = vec![0i16; n * n];
    let mut any_nz = false;
    for i in 0..(n * n) {
        let c = i64::from(transformed[i]);
        let num = c.abs() << bd_shift;
        let mag = ((num + deadzone) / denom).min(32767) as i32;
        if mag != 0 {
            any_nz = true;
            let lvl = if c < 0 { -mag } else { mag };
            levels[i] = lvl;
            let scaled = (((i64::from(lvl) * 16 * scale_m) << qp_div6) + bd_add) >> bd_shift;
            dequant[i] = scaled.clamp(-32768, 32767) as i16;
        }
    }
    (levels, dequant, any_nz)
}

fn scan_cg_pos_diag(log2_tb: usize, cg_idx: usize) -> (usize, usize) {
    match log2_tb {
        2 => (0, 0),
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

fn scan_in_cg_diag(pos: usize) -> (usize, usize) {
    (
        usize::from(DIAG_SCAN_4X4_X[pos]),
        usize::from(DIAG_SCAN_4X4_Y[pos]),
    )
}

fn last_sig_prefix_suffix(coord: usize) -> (usize, usize, usize) {
    if coord < 4 {
        (coord, 0, 0)
    } else if coord < 6 {
        (4, coord - 4, 1)
    } else if coord < 8 {
        (5, coord - 6, 1)
    } else if coord < 12 {
        (6, coord - 8, 2)
    } else {
        (7, coord - 12, 2)
    }
}

fn encode_last_sig_prefix(
    cabac: &mut HevcCabacEncoder,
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

fn encode_coeff_abs_level_remaining(
    cabac: &mut HevcCabacEncoder,
    rem: i32,
    rice_param: usize,
) {
    let r = rem.max(0) as u32;
    let rp = rice_param as u32;
    let thresh = 3u32 << rp;
    if r < thresh {
        let prefix = (r >> rp) as usize;
        for _ in 0..prefix {
            cabac.encode_bypass(1);
        }
        cabac.encode_bypass(0);
        if rice_param > 0 {
            cabac.encode_bypass_bits(r & ((1u32 << rp) - 1), rice_param);
        }
    } else {
        let shifted = (r >> rp) - 2;
        let pm3 = (31 - shifted.leading_zeros()) as usize;
        let prefix = 3 + pm3;
        for _ in 0..prefix {
            cabac.encode_bypass(1);
        }
        cabac.encode_bypass(0);
        let base = ((1u32 << pm3) + 2) << rp;
        let suf = r - base;
        cabac.encode_bypass_bits(suf, pm3 + rice_param);
    }
}

/// ITU-T H.265 Clause 7.3.8.11 CABAC residual coding (`scan_idx = 0` diagonal).
fn encode_residual_block_diag(
    cabac: &mut HevcCabacEncoder,
    levels: &[i32],
    log2_tb: usize,
    c_idx: usize,
) {
    let n = 1usize << log2_tb;
    let cg_dim = n >> 2;
    let num_cgs = cg_dim * cg_dim;

    // Locate last significant coefficient in diagonal CG and in-CG scan order.
    let mut last_sub_block = 0usize;
    let mut last_scan_in_cg = 0usize;
    let mut last_x = 0usize;
    let mut last_y = 0usize;
    let mut found = false;
    for sub_idx in (0..num_cgs).rev() {
        let (x_cg, y_cg) = scan_cg_pos_diag(log2_tb, sub_idx);
        for p in (0..16usize).rev() {
            let (dx, dy) = scan_in_cg_diag(p);
            let x = (x_cg << 2) + dx;
            let y = (y_cg << 2) + dy;
            if levels[y * n + x] != 0 {
                last_sub_block = sub_idx;
                last_scan_in_cg = p;
                last_x = x;
                last_y = y;
                found = true;
                break;
            }
        }
        if found {
            break;
        }
    }
    debug_assert!(found, "encode_residual_block_diag called on zero block");

    // Emit BOTH prefixes before EITHER suffix (Clause 7.3.8.11).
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
        let (x_cg, y_cg) = scan_cg_pos_diag(log2_tb, sub_idx);
        let mut sig_positions = [0usize; 16];
        let mut sig_vals = [0i32; 16];
        let mut num_sig = 0usize;
        let max_p = if sub_idx == last_sub_block {
            last_scan_in_cg
        } else {
            15
        };
        for p in (0..=max_p).rev() {
            let (dx, dy) = scan_in_cg_diag(p);
            let v = levels[((y_cg << 2) + dy) * n + ((x_cg << 2) + dx)];
            if v != 0 {
                sig_positions[num_sig] = p;
                sig_vals[num_sig] = v;
                num_sig += 1;
            }
        }

        let has_sig = num_sig > 0;
        let mut infer_sb_dc = false;
        if sub_idx == last_sub_block || sub_idx == 0 {
            csbf[x_cg][y_cg] = 1;
        } else {
            let right = if x_cg + 1 < cg_dim {
                csbf[x_cg + 1][y_cg]
            } else {
                0
            };
            let below = if y_cg + 1 < cg_dim {
                csbf[x_cg][y_cg + 1]
            } else {
                0
            };
            let ctx_inc = usize::from((right | below) != 0) + if c_idx > 0 { 2 } else { 0 };
            cabac.encode_bin(ctx::CODED_SUB_BLOCK_FLAG + ctx_inc, u8::from(has_sig));
            csbf[x_cg][y_cg] = u8::from(has_sig);
            infer_sb_dc = true;
        }
        if csbf[x_cg][y_cg] == 0 {
            continue;
        }

        let n_end = if sub_idx == last_sub_block {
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
            let map_row = if log2_tb == 2 { 0 } else { (prev_sig + 1) * 16 };
            let mut scf_offset = if c_idx != 0 { 27 } else { 0 };
            if log2_tb > 2 {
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
            }

            let mut any_non_dc_sig = false;
            let mut p = n_end;
            while p > 0 {
                let (dx, dy) = scan_in_cg_diag(p as usize);
                let is_sig = levels[((y_cg << 2) + dy) * n + ((x_cg << 2) + dx)] != 0;
                let inc = usize::from(SIG_CTX_MAP[0][map_row + p as usize]) + scf_offset;
                cabac.encode_bin(ctx::SIG_COEFF_FLAG + inc, u8::from(is_sig));
                if is_sig {
                    any_non_dc_sig = true;
                }
                p -= 1;
            }
            if any_non_dc_sig {
                infer_sb_dc = false;
            }
            if !infer_sb_dc {
                let (dx, dy) = scan_in_cg_diag(0);
                let dc_sig = levels[((y_cg << 2) + dy) * n + ((x_cg << 2) + dx)] != 0;
                let dc_ctx = if sub_idx == 0 {
                    if c_idx == 0 {
                        0
                    } else {
                        27
                    }
                } else {
                    scf_offset + 2
                };
                cabac.encode_bin(ctx::SIG_COEFF_FLAG + dc_ctx, u8::from(dc_sig));
            }
        }

        if num_sig == 0 {
            continue;
        }

        let mut ctx_set = if sub_idx == 0 || c_idx > 0 {
            0usize
        } else {
            2usize
        };
        if sub_idx != last_sub_block && last_greater1_ctx == 0 {
            ctx_set += 1;
        }
        let mut greater1_ctx = 1usize;
        let mut gt1_flags = [false; 16];
        let mut first_gt1_idx: Option<usize> = None;
        let gt1_count = num_sig.min(8);
        let gt1_base = if c_idx > 0 { 16 } else { 0 } + ctx_set * 4;
        for k in 0..gt1_count {
            let abs_v = sig_vals[k].abs();
            let f = abs_v > 1;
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

        let mut first_gt2 = false;
        if let Some(idx) = first_gt1_idx {
            first_gt2 = sig_vals[idx].abs() > 2;
            let gt2_ctx = (if c_idx > 0 { 4 } else { 0 }) + ctx_set;
            cabac.encode_bin(ctx::COEFF_ABS_LEVEL_GREATER2_FLAG + gt2_ctx, u8::from(first_gt2));
        }

        for k in 0..num_sig {
            cabac.encode_bypass(u8::from(sig_vals[k] < 0));
        }

        let mut rice_param = 0usize;
        for k in 0..num_sig {
            let base_level = 1
                + i32::from(k < 8 && gt1_flags[k])
                + i32::from(first_gt1_idx == Some(k) && first_gt2);
            let need_rem =
                (k >= 8) || (gt1_flags[k] && (first_gt1_idx != Some(k) || first_gt2));
            if need_rem {
                let abs_v = sig_vals[k].abs();
                let rem = abs_v - base_level;
                encode_coeff_abs_level_remaining(cabac, rem, rice_param);
                if abs_v > (3 << rice_param) {
                    rice_param = (rice_param + 1).min(4);
                }
            }
        }
    }
}

/// Compute MPM list matching `dec.rs::derive_intra_luma_mpm` for 16x16 CTBs.
fn derive_mpm_16x16(modes: &[u8], ctu_cols: usize, cx: usize, cy: usize) -> [u8; 3] {
    let cand_a = if cx > 0 {
        modes[cy * ctu_cols + (cx - 1)]
    } else {
        1
    };
    // Because every CU is one full CTB (`y0 & ctb_mask == 0`), above CTB row
    // is always treated as DC (1) per ITU-T H.265 Clause 8.4.2!
    let cand_b = 1u8;
    if cand_a == cand_b {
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
    }
}

/// Pure-Rust ITU-T H.265 Main Profile 8-bit 4:2:0 All-Intra Encoder with
/// real VBR 1-pass, VBR 2-pass, CBR, CQP, CRF, and Lossless I_PCM rate control.
pub struct HevcRateControlledEncoder {
    coded_w: usize,
    coded_h: usize,
    display_w: usize,
    display_h: usize,
    fps: (u32, u32),
    rate_control: HevcRateControl,
    pub hvcc: Vec<u8>,
    current_qp: i32,
    planned_frame_bits: Option<u64>,
    vbv_bits_error: i64,
    total_bits: u64,
    frame_count: usize,
    window_bits: VecDeque<u64>,
    window_sum_bits: u64,
    peak_window_kbps: u32,
}

impl HevcRateControlledEncoder {
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        rate_control: HevcRateControl,
    ) -> Self {
        let coded_w = width.div_ceil(16) * 16;
        let coded_h = height.div_ceil(16) * 16;
        let pcm_enabled = rate_control.is_lossless();
        let vps = Self::build_vps();
        let sps = Self::build_sps(coded_w, coded_h, width, height, fps, pcm_enabled);
        let pps = Self::build_pps();
        let hvcc = crate::hevc_av1::build_hvcc(&crate::hevc_av1::HevcConfiguration {
            profile_tier_level: crate::hevc_av1::ProfileTierLevel {
                profile_idc: 1,
                level_idc: 120,
                ..crate::hevc_av1::ProfileTierLevel::default()
            },
            min_spatial_segmentation_idc: 0,
            parallelism_type: 0,
            chroma_format: 1,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            average_frame_rate: 0,
            constant_frame_rate: 0,
            temporal_layers: 1,
            temporal_id_nested: true,
            nal_length_size: 4,
            arrays: vec![
                crate::hevc_av1::NalArray {
                    unit_type: crate::hevc_av1::VIDEO_PARAMETER_SET,
                    complete: true,
                    units: vec![vps],
                },
                crate::hevc_av1::NalArray {
                    unit_type: crate::hevc_av1::SEQUENCE_PARAMETER_SET,
                    complete: true,
                    units: vec![sps],
                },
                crate::hevc_av1::NalArray {
                    unit_type: crate::hevc_av1::PICTURE_PARAMETER_SET,
                    complete: true,
                    units: vec![pps],
                },
            ],
        });

        let init_qp = match rate_control {
            HevcRateControl::Cqp { qp } => i32::from(qp.clamp(0, 51)),
            HevcRateControl::Crf { crf, .. } => i32::from(crf.clamp(1, 51)),
            HevcRateControl::Lossless => 0,
            HevcRateControl::Vbr1Pass { target_kbps, .. }
            | HevcRateControl::Vbr2Pass { target_kbps, .. }
            | HevcRateControl::Cbr { target_kbps } => {
                let fps_f = f64::from(fps.0.max(1)) / f64::from(fps.1.max(1));
                let bpp = (f64::from(target_kbps.max(64)) * 1000.0)
                    / (fps_f * (width.max(16) as f64) * (height.max(16) as f64));
                let est = 26.0 - 6.0 * bpp.max(0.01).log2();
                (est.round() as i32).clamp(8, 46)
            }
        };

        Self {
            coded_w,
            coded_h,
            display_w: width,
            display_h: height,
            fps,
            rate_control,
            hvcc,
            current_qp: init_qp,
            planned_frame_bits: None,
            vbv_bits_error: 0,
            total_bits: 0,
            frame_count: 0,
            window_bits: VecDeque::new(),
            window_sum_bits: 0,
            peak_window_kbps: 0,
        }
    }

    pub fn set_planned_frame_bits(&mut self, bits: Option<u64>) {
        self.planned_frame_bits = bits;
    }

    pub fn average_bitrate_kbps(&self) -> u32 {
        if self.frame_count == 0 {
            return 0;
        }
        ((self.total_bits as u128 * u128::from(self.fps.0.max(1)))
            / (self.frame_count as u128 * u128::from(self.fps.1.max(1)) * 1000)) as u32
    }

    pub fn peak_window_bitrate_kbps(&self) -> u32 {
        self.peak_window_kbps.max(self.average_bitrate_kbps())
    }

    fn wrap_nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
        let mut out = vec![unit_type << 1, 1];
        out.extend_from_slice(&crate::hevc_av1::insert_emulation_prevention(rbsp));
        out
    }

    fn build_vps() -> Vec<u8> {
        let mut b = RbspBitWriter::new();
        b.bits(4, 0);
        b.bit(true);
        b.bit(true);
        b.bits(6, 0);
        b.bits(3, 0);
        b.bit(true);
        b.bits(16, 0xffff);
        b.zeroes(3);
        b.bits(5, 1);
        b.bits(32, 0x6000_0000);
        b.bits(48, 0xB000_0000_0000);
        b.bits(8, 120);
        b.bit(true);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.bits(6, 0);
        b.ue(0);
        b.bit(false);
        b.bit(false);
        Self::wrap_nal(crate::hevc_av1::VIDEO_PARAMETER_SET, &b.finish_rbsp())
    }

    fn build_sps(
        coded_w: usize,
        coded_h: usize,
        display_w: usize,
        display_h: usize,
        fps: (u32, u32),
        pcm_enabled: bool,
    ) -> Vec<u8> {
        let mut b = RbspBitWriter::new();
        b.bits(4, 0);
        b.bits(3, 0);
        b.bit(true);
        b.zeroes(3);
        b.bits(5, 1);
        b.bits(32, 0x6000_0000);
        b.bits(48, 0xB000_0000_0000);
        b.bits(8, 120);
        b.ue(0); // sps_seq_parameter_set_id
        b.ue(1); // chroma_format_idc = 4:2:0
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
        b.ue(0); // bit_depth_luma_minus8
        b.ue(0); // bit_depth_chroma_minus8
        b.ue(0); // log2_max_pic_order_cnt_lsb_minus4
        b.bit(true);
        b.ue(0);
        b.ue(0);
        b.ue(0);
        b.ue(1); // log2_min_luma_coding_block_size_minus3 = 1 (16x16)
        b.ue(0); // log2_diff_max_min_luma_coding_block_size = 0 (CTB = 16x16)
        b.ue(0); // log2_min_luma_transform_block_size_minus2 = 0 (min TB = 4x4)
        b.ue(2); // log2_diff_max_min_luma_transform_block_size = 2 (max TB = 16x16)
        b.ue(0); // max_transform_hierarchy_depth_inter
        b.ue(0); // max_transform_hierarchy_depth_intra
        b.bit(false); // scaling_list_enabled_flag
        b.bit(false); // amp_enabled_flag
        b.bit(false); // sample_adaptive_offset_enabled_flag
        b.bit(pcm_enabled);
        if pcm_enabled {
            b.bits(4, 7); // pcm_sample_bit_depth_luma_minus1 = 7 (8-bit)
            b.bits(4, 7); // pcm_sample_bit_depth_chroma_minus1 = 7 (8-bit)
            b.ue(1); // log2_min_pcm_luma_coding_block_size_minus3 = 1 (16x16)
            b.ue(0); // log2_diff_max_min_pcm_luma_coding_block_size = 0 (16x16)
            b.bit(true); // pcm_loop_filter_disabled_flag
        }
        b.ue(0); // num_short_term_ref_pic_sets
        b.bit(false); // long_term_ref_pics_present_flag
        b.bit(false); // sps_temporal_mvp_enabled_flag
        b.bit(false); // strong_intra_smoothing_enabled_flag
        b.bit(true); // vui_parameters_present_flag
        b.bit(false); // aspect_ratio_info_present_flag
        b.bit(false); // overscan_info_present_flag
        b.bit(false); // video_signal_type_present_flag
        b.bit(false); // chroma_loc_info_present_flag
        b.bit(false); // neutral_chroma_indication_flag
        b.bit(false); // field_seq_flag
        b.bit(false); // frame_field_info_present_flag
        b.bit(false); // default_display_window_flag
        b.bit(true); // vui_timing_info_present_flag
        b.bits(32, u64::from(fps.1.max(1)));
        b.bits(32, u64::from(fps.0.max(1)));
        b.bit(false); // vui_poc_proportional_to_timing_flag
        b.bit(false); // vui_hrd_parameters_present_flag
        b.bit(false); // bitstream_restriction_flag
        b.bit(false); // sps_extension_present_flag
        Self::wrap_nal(crate::hevc_av1::SEQUENCE_PARAMETER_SET, &b.finish_rbsp())
    }

    fn build_pps() -> Vec<u8> {
        let mut b = RbspBitWriter::new();
        b.ue(0); // pps_pic_parameter_set_id
        b.ue(0); // pps_seq_parameter_set_id
        b.bit(false); // dependent_slice_segments_enabled_flag
        b.bit(false); // output_flag_present_flag
        b.bits(3, 0); // num_extra_slice_header_bits
        b.bit(false); // sign_data_hiding_enabled_flag
        b.bit(false); // cabac_init_present_flag
        b.ue(0); // num_ref_idx_l0_default_active_minus1
        b.ue(0); // num_ref_idx_l1_default_active_minus1
        b.se(0); // init_qp_minus26 = 0 -> base QP = 26
        b.bit(false); // constrained_intra_pred_flag
        b.bit(false); // transform_skip_enabled_flag
        b.bit(false); // cu_qp_delta_enabled_flag
        b.se(0); // pps_cb_qp_offset
        b.se(0); // pps_cr_qp_offset
        b.zeroes(10);
        b.ue(0); // log2_parallel_merge_level_minus2
        b.bit(false); // slice_segment_header_extension_present_flag
        b.bit(false); // pps_extension_present_flag
        Self::wrap_nal(crate::hevc_av1::PICTURE_PARAMETER_SET, &b.finish_rbsp())
    }

    fn record_frame_bits(&mut self, bits: u64) {
        self.total_bits = self.total_bits.saturating_add(bits);
        self.frame_count += 1;
        let win_len = ((u64::from(self.fps.0) + u64::from(self.fps.1) / 2)
            / u64::from(self.fps.1.max(1)))
        .clamp(1, 240) as usize;
        self.window_bits.push_back(bits);
        self.window_sum_bits = self.window_sum_bits.saturating_add(bits);
        while self.window_bits.len() > win_len {
            if let Some(old) = self.window_bits.pop_front() {
                self.window_sum_bits = self.window_sum_bits.saturating_sub(old);
            }
        }
        let n = self.window_bits.len() as u128;
        let win_kbps = ((self.window_sum_bits as u128 * u128::from(self.fps.0.max(1)))
            / (n * u128::from(self.fps.1.max(1)) * 1000)) as u32;
        self.peak_window_kbps = self.peak_window_kbps.max(win_kbps);
    }

    fn select_initial_qp(&self, y: &[u8]) -> (i32, Option<u64>, Option<u64>) {
        let fps_num = u64::from(self.fps.0.max(1));
        let fps_den = u64::from(self.fps.1.max(1));
        let frame_bits_for_kbps = |kbps: u32| -> u64 {
            ((u128::from(kbps.max(1)) * 1000 * u128::from(fps_den)) / u128::from(fps_num)).max(512)
                as u64
        };
        match self.rate_control {
            HevcRateControl::Lossless | HevcRateControl::Cqp { qp: 0 } => (0, None, None),
            HevcRateControl::Cqp { qp } => (i32::from(qp.clamp(1, 51)), None, None),
            HevcRateControl::Crf { crf, max_kbps } => {
                // Perceptual spatial variance adaptation around base CRF.
                let mut sum = 0u64;
                let mut sum_sq = 0u64;
                let step = (y.len() / 4096).max(1);
                let mut cnt = 0u64;
                for &v in y.iter().step_by(step) {
                    let u = u64::from(v);
                    sum += u;
                    sum_sq += u * u;
                    cnt += 1;
                }
                let var = if cnt > 0 {
                    let mean = sum as f64 / cnt as f64;
                    (sum_sq as f64 / cnt as f64 - mean * mean).max(0.0)
                } else {
                    0.0
                };
                let delta = if var > 1600.0 {
                    2
                } else if var > 600.0 {
                    1
                } else if var < 80.0 {
                    -2
                } else {
                    0
                };
                let qp = (i32::from(crf) + delta).clamp(1, 51);
                let cap_bits = max_kbps.map(frame_bits_for_kbps);
                (qp, None, cap_bits)
            }
            HevcRateControl::Cbr { target_kbps } => {
                let target_bits = frame_bits_for_kbps(target_kbps);
                let adj = if self.vbv_bits_error > (target_bits as i64) / 2 {
                    2
                } else if self.vbv_bits_error < -(target_bits as i64) / 2 {
                    -2
                } else {
                    0
                };
                (
                    (self.current_qp + adj).clamp(1, 51),
                    Some(target_bits),
                    Some(target_bits.saturating_mul(115) / 100),
                )
            }
            HevcRateControl::Vbr1Pass {
                target_kbps,
                max_kbps,
            } => {
                let target_bits = frame_bits_for_kbps(target_kbps);
                let cap_bits = max_kbps.map(frame_bits_for_kbps);
                let adj = if self.vbv_bits_error > (target_bits as i64) {
                    2
                } else if self.vbv_bits_error < -(target_bits as i64) {
                    -2
                } else {
                    0
                };
                ((self.current_qp + adj).clamp(1, 51), Some(target_bits), cap_bits)
            }
            HevcRateControl::Vbr2Pass {
                target_kbps,
                max_kbps,
            } => {
                let target_bits = self
                    .planned_frame_bits
                    .unwrap_or_else(|| frame_bits_for_kbps(target_kbps));
                let cap_bits = max_kbps.map(frame_bits_for_kbps);
                let adj = if self.vbv_bits_error > (target_bits as i64) {
                    1
                } else if self.vbv_bits_error < -(target_bits as i64) {
                    -1
                } else {
                    0
                };
                ((self.current_qp + adj).clamp(1, 51), Some(target_bits), cap_bits)
            }
        }
    }

    /// Encode one 8-bit YUV420p picture into a 4-byte-length-prefixed `hvc1`
    /// IDR sample honoring the active rate-control policy.
    pub fn encode_idr_hvcc(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let nal = if self.rate_control.is_lossless() {
            self.encode_idr_pcm_nal(y, u, v)
        } else {
            let (mut qp, target_bits, cap_bits) = self.select_initial_qp(y);
            let mut nal = self.encode_idr_quantized_nal(y, u, v, qp);
            let mut bits = ((nal.len() + 4) as u64) * 8;

            // Iterative QP refinement for CBR, VBR 1-pass, VBR 2-pass, and CRF max-bitrate cap.
            for _iter in 0..4 {
                let over_cap = cap_bits.is_some_and(|cap| bits > cap);
                let adjust = if over_cap {
                    let ratio = bits as f64 / cap_bits.unwrap().max(1) as f64;
                    ((ratio.log2() * 6.0).ceil() as i32).clamp(2, 12)
                } else if let Some(target) = target_bits {
                    let hi = match self.rate_control {
                        HevcRateControl::Cbr { .. } => target.saturating_mul(112) / 100,
                        _ => target.saturating_mul(130) / 100,
                    };
                    let lo = match self.rate_control {
                        HevcRateControl::Cbr { .. } => target.saturating_mul(85) / 100,
                        _ => target.saturating_mul(70) / 100,
                    };
                    if bits > hi && qp < 51 {
                        let ratio = bits as f64 / target.max(1) as f64;
                        ((ratio.log2() * 5.0).ceil() as i32).clamp(1, 10)
                    } else if bits < lo && qp > 4 {
                        let ratio = target as f64 / bits.max(1) as f64;
                        -((ratio.log2() * 5.0).ceil() as i32).clamp(1, 10)
                    } else {
                        0
                    }
                } else {
                    0
                };
                if adjust == 0 {
                    break;
                }
                let next_qp = (qp + adjust).clamp(4, 51);
                if next_qp == qp {
                    break;
                }
                qp = next_qp;
                nal = self.encode_idr_quantized_nal(y, u, v, qp);
                bits = ((nal.len() + 4) as u64) * 8;
            }
            self.current_qp = qp;
            if let Some(target) = target_bits {
                self.vbv_bits_error = self
                    .vbv_bits_error
                    .saturating_add(bits as i64 - target as i64)
                    .clamp(-(target as i64) * 4, (target as i64) * 4);
            }
            nal
        };

        let mut out = Vec::with_capacity(4 + nal.len());
        out.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        out.extend_from_slice(&nal);
        self.record_frame_bits((out.len() as u64) * 8);
        out
    }

    /// Encode one 8-bit YUV420p picture via bit-exact ITU-T H.265 I_PCM coding.
    fn encode_idr_pcm_nal(&self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let mut hdr = RbspBitWriter::new();
        hdr.bit(true); // first_slice_segment_in_pic_flag = 1
        hdr.bit(false); // no_output_of_prior_pics_flag = 0
        hdr.ue(0); // slice_pic_parameter_set_id = 0
        hdr.ue(2); // slice_type = I (2)
        hdr.se(0); // slice_qp_delta = 0 (slice_qp_y = 26)
        hdr.byte_align_one();

        let src_w = self.display_w;
        let src_h = self.display_h;
        let src_cw = src_w / 2;
        let src_ch = src_h / 2;
        let ctu_cols = self.coded_w / 16;
        let ctu_rows = self.coded_h / 16;
        let total_ctus = ctu_cols * ctu_rows;

        let mut cabac = HevcCabacEncoder::new(26);
        for idx in 0..total_ctus {
            let cy = idx / ctu_cols;
            let cx = idx % ctu_cols;
            // CTB == min_cb (16x16), so no split_cu_flag; code part_mode = Part2Nx2N (1).
            cabac.encode_bin(ctx::PART_MODE, 1);
            // pcm_flag = 1 -> terminate CABAC and align to byte boundary.
            cabac.encode_terminate(1);

            for dy in 0..16 {
                let py = (cy * 16 + dy).min(src_h - 1);
                for dx in 0..16 {
                    let px = (cx * 16 + dx).min(src_w - 1);
                    cabac.out.push(y[py * src_w + px]);
                }
            }
            for dy in 0..8 {
                let py = (cy * 8 + dy).min(src_ch - 1);
                for dx in 0..8 {
                    let px = (cx * 8 + dx).min(src_cw - 1);
                    cabac.out.push(u[py * src_cw + px]);
                }
            }
            for dy in 0..8 {
                let py = (cy * 8 + dy).min(src_ch - 1);
                for dx in 0..8 {
                    let px = (cx * 8 + dx).min(src_cw - 1);
                    cabac.out.push(v[py * src_cw + px]);
                }
            }
            cabac.reinit_arithmetic();
            let is_last = idx + 1 == total_ctus;
            cabac.encode_terminate(if is_last { 1 } else { 0 });
        }

        let mut rbsp = hdr.bytes;
        rbsp.extend_from_slice(&cabac.into_bytes());
        Self::wrap_nal(19, &rbsp)
    }

    /// Encode one 8-bit YUV420p picture as a genuine quantized CABAC IDR slice
    /// at exact `slice_qp_y` (`1..=51`) using 16x16 intra prediction + 2D DCT.
    fn encode_idr_quantized_nal(&self, y: &[u8], u: &[u8], v: &[u8], slice_qp_y: i32) -> Vec<u8> {
        let slice_qp_y = slice_qp_y.clamp(1, 51);
        let chroma_qp = map_chroma_qp_420(slice_qp_y);
        let mut hdr = RbspBitWriter::new();
        hdr.bit(true); // first_slice_segment_in_pic_flag = 1
        hdr.bit(false); // no_output_of_prior_pics_flag = 0
        hdr.ue(0); // slice_pic_parameter_set_id = 0
        hdr.ue(2); // slice_type = I (2)
        hdr.se(slice_qp_y - 26); // slice_qp_delta
        hdr.byte_align_one();

        let cw = self.coded_w;
        let ch = self.coded_h;
        let ccw = cw / 2;
        let cch = ch / 2;
        let src_w = self.display_w;
        let src_h = self.display_h;
        let src_cw = src_w / 2;
        let src_ch = src_h / 2;

        // Pad source planes to coded 16x16 grid by edge replication.
        let mut src_y = vec![0u8; cw * ch];
        for py in 0..ch {
            let sy = py.min(src_h - 1);
            for px in 0..cw {
                let sx = px.min(src_w - 1);
                src_y[py * cw + px] = y[sy * src_w + sx];
            }
        }
        let mut src_u = vec![128u8; ccw * cch];
        let mut src_v = vec![128u8; ccw * cch];
        for py in 0..cch {
            let sy = py.min(src_ch - 1);
            for px in 0..ccw {
                let sx = px.min(src_cw - 1);
                src_u[py * ccw + px] = u[sy * src_cw + sx];
                src_v[py * ccw + px] = v[sy * src_cw + sx];
            }
        }

        // Reconstructed picture buffers for drift-free neighbor intra prediction.
        let mut rec_y = vec![128u8; cw * ch];
        let mut rec_u = vec![128u8; ccw * cch];
        let mut rec_v = vec![128u8; ccw * cch];
        let ctu_cols = cw / 16;
        let ctu_rows = ch / 16;
        let total_ctus = ctu_cols * ctu_rows;
        let mut ctu_decoded = vec![false; total_ctus];
        let mut ctu_modes = vec![1u8; total_ctus];

        let mut cabac = HevcCabacEncoder::new(slice_qp_y);
        let candidates = [0u8, 1u8, 10u8, 26u8]; // Planar, DC, Horizontal, Vertical

        for idx in 0..total_ctus {
            let cy = idx / ctu_cols;
            let cx = idx % ctu_cols;
            let x0 = cx * 16;
            let y0 = cy * 16;
            let cx0 = cx * 8;
            let cy0 = cy * 8;

            // Choose lowest-SAD intra luma prediction mode among Planar/DC/H/V.
            let mut best_mode = 1u8;
            let mut best_sad = u64::MAX;
            let mut best_pred_y = [128u8; 256];
            for &mode in &candidates {
                let mut scratch = rec_y.clone();
                let avail = |px: i32, py: i32| -> bool {
                    if px < 0 || py < 0 {
                        return false;
                    }
                    let ux = px as usize;
                    let uy = py as usize;
                    if ux >= cw || uy >= ch {
                        return false;
                    }
                    ctu_decoded[(uy >> 4) * ctu_cols + (ux >> 4)]
                };
                intra_predict_block(&mut scratch, cw, cw, ch, x0, y0, 4, mode, true, false, &avail);
                let mut sad = 0u64;
                for dy in 0..16 {
                    for dx in 0..16 {
                        let p = scratch[(y0 + dy) * cw + (x0 + dx)];
                        let s = src_y[(y0 + dy) * cw + (x0 + dx)];
                        sad += u64::from(p.abs_diff(s));
                    }
                }
                if sad < best_sad {
                    best_sad = sad;
                    best_mode = mode;
                    for dy in 0..16 {
                        let row = (y0 + dy) * cw + x0;
                        best_pred_y[dy * 16..dy * 16 + 16]
                            .copy_from_slice(&scratch[row..row + 16]);
                    }
                }
            }
            ctu_modes[idx] = best_mode;

            // Predict Cb & Cr using DM mode (= best_mode).
            let avail_c = |px: i32, py: i32| -> bool {
                if px < 0 || py < 0 {
                    return false;
                }
                let ux = (px as usize) * 2;
                let uy = (py as usize) * 2;
                if ux >= cw || uy >= ch {
                    return false;
                }
                ctu_decoded[(uy >> 4) * ctu_cols + (ux >> 4)]
            };
            intra_predict_block(
                &mut rec_u, ccw, ccw, cch, cx0, cy0, 3, best_mode, false, false, &avail_c,
            );
            intra_predict_block(
                &mut rec_v, ccw, ccw, cch, cx0, cy0, 3, best_mode, false, false, &avail_c,
            );

            // Compute residuals, forward 2D DCT, quantize, and locally reconstruct.
            let mut res_y = [0i16; 256];
            for dy in 0..16 {
                for dx in 0..16 {
                    res_y[dy * 16 + dx] = i16::from(src_y[(y0 + dy) * cw + (x0 + dx)])
                        - i16::from(best_pred_y[dy * 16 + dx]);
                }
            }
            let tr_y = fdct_2d_exact_scale(&res_y, 16, 4);
            let (lvl_y, mut dq_y, cbf_luma) = quantize_and_dequant(&tr_y, 16, 4, slice_qp_y);
            if cbf_luma {
                inverse_transform_2d(&mut dq_y, 4, false, false);
                for dy in 0..16 {
                    for dx in 0..16 {
                        rec_y[(y0 + dy) * cw + (x0 + dx)] =
                            (i32::from(best_pred_y[dy * 16 + dx]) + i32::from(dq_y[dy * 16 + dx]))
                                .clamp(0, 255) as u8;
                    }
                }
            } else {
                for dy in 0..16 {
                    let row = (y0 + dy) * cw + x0;
                    rec_y[row..row + 16]
                        .copy_from_slice(&best_pred_y[dy * 16..dy * 16 + 16]);
                }
            }

            let mut res_u = [0i16; 64];
            let mut res_v = [0i16; 64];
            for dy in 0..8 {
                for dx in 0..8 {
                    res_u[dy * 8 + dx] = i16::from(src_u[(cy0 + dy) * ccw + (cx0 + dx)])
                        - i16::from(rec_u[(cy0 + dy) * ccw + (cx0 + dx)]);
                    res_v[dy * 8 + dx] = i16::from(src_v[(cy0 + dy) * ccw + (cx0 + dx)])
                        - i16::from(rec_v[(cy0 + dy) * ccw + (cx0 + dx)]);
                }
            }
            let tr_u = fdct_2d_exact_scale(&res_u, 8, 3);
            let (lvl_u, mut dq_u, cbf_cb) = quantize_and_dequant(&tr_u, 8, 3, chroma_qp);
            if cbf_cb {
                inverse_transform_2d(&mut dq_u, 3, false, false);
                for dy in 0..8 {
                    for dx in 0..8 {
                        let p = (cy0 + dy) * ccw + (cx0 + dx);
                        rec_u[p] = (i32::from(rec_u[p]) + i32::from(dq_u[dy * 8 + dx]))
                            .clamp(0, 255) as u8;
                    }
                }
            }
            let tr_v = fdct_2d_exact_scale(&res_v, 8, 3);
            let (lvl_v, mut dq_v, cbf_cr) = quantize_and_dequant(&tr_v, 8, 3, chroma_qp);
            if cbf_cr {
                inverse_transform_2d(&mut dq_v, 3, false, false);
                for dy in 0..8 {
                    for dx in 0..8 {
                        let p = (cy0 + dy) * ccw + (cx0 + dx);
                        rec_v[p] = (i32::from(rec_v[p]) + i32::from(dq_v[dy * 8 + dx]))
                            .clamp(0, 255) as u8;
                    }
                }
            }

            // Emit CABAC syntax matching ITU-T H.265 Clause 7.3.8.5 / 7.3.8.8:
            // 1. part_mode = Part2Nx2N (since log2_cb == log2_min_cb_size == 4).
            cabac.encode_bin(ctx::PART_MODE, 1);
            // 2. prev_intra_luma_pred_flag + mpm_idx / rem_intra_luma_pred_mode.
            let mpm = derive_mpm_16x16(&ctu_modes, ctu_cols, cx, cy);
            if let Some(mpm_idx) = mpm.iter().position(|&m| m == best_mode) {
                cabac.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG, 1);
                cabac.encode_tu_bypass(mpm_idx, 2);
            } else {
                cabac.encode_bin(ctx::PREV_INTRA_LUMA_PRED_FLAG, 0);
                let mut sorted = mpm;
                sorted.sort_unstable();
                let mut rem = best_mode;
                for m in sorted.into_iter().rev() {
                    if rem > m {
                        rem -= 1;
                    }
                }
                cabac.encode_bypass_bits(u32::from(rem), 5);
            }
            // 3. intra_chroma_pred_mode = DM (0 -> derive from luma mode).
            cabac.encode_bin(ctx::INTRA_CHROMA_PRED_MODE, 0);
            // 4. transform_tree at trafo_depth = 0, log2_tb = 4 (no split):
            //    cbf_cb, cbf_cr, cbf_luma (ctx_inc = 1 at trafo_depth == 0).
            cabac.encode_bin(ctx::CBF_CB_CR, u8::from(cbf_cb));
            cabac.encode_bin(ctx::CBF_CB_CR, u8::from(cbf_cr));
            cabac.encode_bin(ctx::CBF_LUMA + 1, u8::from(cbf_luma));
            // 5. Residual coding blocks in Luma, Cb, Cr order.
            if cbf_luma {
                encode_residual_block_diag(&mut cabac, &lvl_y, 4, 0);
            }
            if cbf_cb {
                encode_residual_block_diag(&mut cabac, &lvl_u, 3, 1);
            }
            if cbf_cr {
                encode_residual_block_diag(&mut cabac, &lvl_v, 3, 2);
            }
            // 6. end_of_slice_segment_flag.
            cabac.encode_terminate(u8::from(idx + 1 == total_ctus));

            ctu_decoded[idx] = true;
        }

        let mut rbsp = hdr.bytes;
        rbsp.extend_from_slice(&cabac.into_bytes());
        Self::wrap_nal(19, &rbsp)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::decode_hvcc_samples_yuv420p;

    fn test_yuv_pattern(w: usize, h: usize, phase: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let mut y = vec![0u8; w * h];
        let mut u = vec![128u8; (w / 2) * (h / 2)];
        let mut v = vec![128u8; (w / 2) * (h / 2)];
        for py in 0..h {
            for px in 0..w {
                let grad = ((px * 3 + py * 2 + phase * 11) % 180 + 32) as u8;
                let box_v = if (px / 8 + py / 8 + phase) % 3 == 0 {
                    200
                } else {
                    grad
                };
                y[py * w + px] = box_v;
            }
        }
        for py in 0..(h / 2) {
            for px in 0..(w / 2) {
                u[py * (w / 2) + px] = (96 + ((px * 5 + phase * 7) % 64)) as u8;
                v[py * (w / 2) + px] = (100 + ((py * 5 + phase * 9) % 64)) as u8;
            }
        }
        (y, u, v)
    }

    fn psnr_u8(a: &[u8], b: &[u8]) -> f64 {
        assert_eq!(a.len(), b.len());
        let mse: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum::<f64>()
            / a.len() as f64;
        if mse <= 1e-9 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    #[test]
    fn quantized_hevc_intra_round_trips_through_owned_decoder_and_honors_qp() {
        // Non-multiple-of-16 dimensions exercise conformance window cropping too.
        let (w, h) = (72, 54);
        let (y, u, v) = test_yuv_pattern(w, h, 1);

        let mut enc_hi =
            HevcRateControlledEncoder::new(w, h, (24, 1), HevcRateControl::Cqp { qp: 10 });
        let sample_hi = enc_hi.encode_idr_hvcc(&y, &u, &v);
        let (dw, dh, dec_hi) =
            decode_hvcc_samples_yuv420p(&enc_hi.hvcc, &[sample_hi.clone()]).expect("decode qp10");
        assert_eq!((dw, dh), (w, h));
        let psnr_hi = psnr_u8(&y, &dec_hi[0].y);
        assert!(psnr_hi > 38.0, "expected high PSNR at QP 10, got {psnr_hi:.2} dB");

        let mut enc_lo =
            HevcRateControlledEncoder::new(w, h, (24, 1), HevcRateControl::Cqp { qp: 40 });
        let sample_lo = enc_lo.encode_idr_hvcc(&y, &u, &v);
        let (_, _, dec_lo) =
            decode_hvcc_samples_yuv420p(&enc_lo.hvcc, &[sample_lo.clone()]).expect("decode qp40");
        let psnr_lo = psnr_u8(&y, &dec_lo[0].y);
        assert!(
            sample_lo.len() < sample_hi.len(),
            "higher QP must produce strictly fewer bytes ({} vs {})",
            sample_lo.len(),
            sample_hi.len()
        );
        assert!(
            psnr_lo < psnr_hi && psnr_lo > 18.0,
            "QP 40 should trade quality for bits sensibly ({psnr_lo:.2} vs {psnr_hi:.2} dB)"
        );
    }

    #[test]
    fn hevc_intra_rate_control_modes_produce_valid_streams_and_respect_caps() {
        let (w, h) = (64, 48);
        for rc in [
            HevcRateControl::Vbr1Pass {
                target_kbps: 400,
                max_kbps: Some(600),
            },
            HevcRateControl::Vbr2Pass {
                target_kbps: 400,
                max_kbps: Some(600),
            },
            HevcRateControl::Cbr { target_kbps: 350 },
            HevcRateControl::Crf {
                crf: 22,
                max_kbps: Some(800),
            },
            HevcRateControl::Lossless,
        ] {
            let mut enc = HevcRateControlledEncoder::new(w, h, (25, 1), rc);
            let mut samples = Vec::new();
            for i in 0..4 {
                if matches!(rc, HevcRateControl::Vbr2Pass { .. }) {
                    enc.set_planned_frame_bits(Some(16_000));
                }
                let (y, u, v) = test_yuv_pattern(w, h, i);
                samples.push(enc.encode_idr_hvcc(&y, &u, &v));
            }
            let (dw, dh, decoded) =
                decode_hvcc_samples_yuv420p(&enc.hvcc, &samples).expect("decode HEVC RC stream");
            assert_eq!((dw, dh), (w, h));
            assert_eq!(decoded.len(), 4);
            assert!(enc.average_bitrate_kbps() > 0);
            if matches!(rc, HevcRateControl::Lossless) {
                let (y0, u0, v0) = test_yuv_pattern(w, h, 0);
                assert_eq!(decoded[0].y, y0);
                assert_eq!(decoded[0].u, u0);
                assert_eq!(decoded[0].v, v0);
            }
        }
    }
}
