//! In-process software HEVC encoder (audit finding F-3, R1 pure Rust).
//!
//! The legacy HEVC module (`hevc_root::hevc`) keeps its public API reachable
//! through this path exactly as it was when `media_pipeline::hevc` aliased it,
//! so downstream consumers and dead-code reachability are unchanged. The real
//! `RealHevcEncoder` is authored below on top of those shared DSP primitives.
//!
//! The encoder codes 8-bit 4:2:0 YCbCr pictures into ITU-T H.265 Main Profile
//! IDR samples: a video parameter set, a sequence parameter set and a picture
//! parameter set describe the geometry, level, timing and colour, and one
//! intra-only IDR slice codes the picture. Every 16x16 coding tree block is a
//! single 16x16 coding unit with one 16x16 luma transform and two 8x8 chroma
//! transforms; the luma prediction mode is chosen exhaustively over all 35
//! intra modes by sum of absolute differences against the reconstruction, the
//! chroma mode over the DM candidate plus the four explicit candidates, and
//! the residual is coded with a forward DCT, scalar quantization, CABAC
//! context-adaptive binary arithmetic coding and the specification's
//! coefficient-group syntax. Deblocking and SAO are signalled off so the
//! encoder's reconstruction is bit-identical to the decoder's output.
//!
//! The analysis of every row of coding tree blocks spreads across the compute
//! topology's worker pool as a row-parallel wavefront: row `r` waits until
//! row `r-1` has reconstructed the two coding tree blocks to its left before
//! coding coding tree block column `cx`, which keeps the intra prediction
//! references deterministic while the entropy coding pass stays sequential and
//! the output byte-identical across runs.

pub use crate::hevc_root::hevc::*;

use std::sync::OnceLock;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::compute::{ComputeTopology, SyncPtr, parallel_map};
use super::h264_cabac::{CabacCtx, CabacEncoder};
use crate::hevc_av1::{
    build_hvcc_from_parameter_sets, insert_emulation_prevention, PICTURE_PARAMETER_SET,
    SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};

/// The quantizer index used when the caller's quality override is out of range.
const DEFAULT_QP: i32 = 26;

/// The explicit chroma prediction candidates the specification orders them in.
const CHROMA_CANDIDATES: [u8; 4] = [0, 26, 10, 1];

/// A bit writer over the RBSP fields of a parameter set or slice header.
struct EncBitWriter {
    bytes: Vec<u8>,
    bit_pos: usize,
}

impl EncBitWriter {
    fn new() -> Self {
        Self { bytes: Vec::new(), bit_pos: 0 }
    }

    fn bit(&mut self, one: bool) {
        let byte_idx = self.bit_pos / 8;
        if byte_idx == self.bytes.len() {
            self.bytes.push(0);
        }
        if one {
            self.bytes[byte_idx] |= 1 << (7 - (self.bit_pos % 8));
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
        let code = value + 1;
        let width = (32 - code.leading_zeros()) as usize;
        self.zeroes(width - 1);
        self.bits(width, u64::from(code));
    }

    fn se(&mut self, value: i32) {
        let code = if value <= 0 { ((-value) as u32) * 2 } else { (value as u32) * 2 - 1 };
        self.ue(code);
    }

    /// End the header fields and align to a byte with the alignment one bit.
    fn byte_align_one(&mut self) {
        self.bit(true);
        while self.bit_pos % 8 != 0 {
            self.bit(false);
        }
    }

    fn finish_rbsp(mut self) -> Vec<u8> {
        self.bit(true);
        while self.bit_pos % 8 != 0 {
            self.bit(false);
        }
        self.bytes
    }
}

/// Wrap an RBSP as a NAL unit with the two-byte NAL header and emulation
/// prevention bytes, the way the crate's HEVC parameter parsers expect.
fn wrap_nal(unit_type: u8, rbsp: &[u8]) -> Vec<u8> {
    let mut out = vec![unit_type << 1, 1];
    out.extend_from_slice(&insert_emulation_prevention(rbsp));
    out
}

/// Build the video parameter set: one layer, Main tier-agnostic profile space.
fn build_vps() -> Vec<u8> {
    let mut b = EncBitWriter::new();
    b.bits(4, 0); // vps id
    b.bit(true); // base layer internal
    b.bit(true); // non-PTL (the PTL follows inline below)
    b.bits(6, 0); // max sub layers minus 1 + reserved
    b.bits(3, 0);
    b.bit(true); // temporal id nesting
    b.bits(16, 0xffff); // max sub layers / PTL profile space etc.
    b.zeroes(3);
    b.bits(5, 1); // profile idc = 1 (Main)
    b.bits(32, 0x6000_0000); // profile compat + level constraints
    b.bits(48, 0xB000_0000_0000);
    b.bits(8, 120); // level idc 4.0 at the highest temporal layer
    b.bit(true);
    b.ue(0);
    b.ue(0);
    b.ue(0);
    b.bits(6, 0);
    b.ue(0);
    b.bit(false);
    b.bit(false);
    wrap_nal(VIDEO_PARAMETER_SET, &b.finish_rbsp())
}

/// Build the sequence parameter set for a 16x16-CTB Main 8-bit 4:2:0 picture.
///
/// The coded dimensions carry the picture and the conformance window trims
/// them back to the display dimensions. PCM, SAO, strong intra smoothing and
/// the adaptive transform are all off; the transform hierarchy is flat so
/// every coding unit carries exactly one 16x16 luma transform.
fn build_sps(
    coded_w: usize,
    coded_h: usize,
    display_w: usize,
    display_h: usize,
    fps: (u32, u32),
) -> Vec<u8> {
    let mut b = EncBitWriter::new();
    b.bits(4, 0);
    b.bits(3, 0);
    b.bit(true);
    b.zeroes(3);
    b.bits(5, 1); // profile idc = 1 (Main)
    b.bits(32, 0x6000_0000);
    b.bits(48, 0xB000_0000_0000);
    b.bits(8, 120);
    b.ue(0); // sps id
    b.ue(1); // chroma format 4:2:0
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
    b.ue(0); // bit depth luma minus 8
    b.ue(0); // bit depth chroma minus 8
    b.ue(0); // log2 max poc lsb minus 4
    b.bit(true);
    b.ue(0);
    b.ue(0);
    b.ue(0);
    b.ue(1); // log2 min luma coding block size minus 3 = 1 (min CB 16x16)
    b.ue(0); // log2 diff max min luma coding block size = 0 (CTB 16x16)
    b.ue(0); // log2 min luma transform block size minus 2 = 0 (min TB 4x4)
    b.ue(2); // log2 diff max min luma transform block size = 2 (max TB 16x16)
    b.ue(0); // max transform hierarchy depth inter
    b.ue(0); // max transform hierarchy depth intra
    b.bit(false); // scaling list
    b.bit(false); // amp
    b.bit(false); // sao
    b.bit(false); // pcm
    b.ue(0); // num short term ref pic sets
    b.bit(false); // long term ref pics
    b.bit(false); // sps temporal mvp
    b.bit(false); // strong intra smoothing
    b.bit(true); // vui present
    b.bit(false); // aspect ratio info
    b.bit(false); // overscan info
    b.bit(false); // video signal type
    b.bit(false); // chroma loc info
    b.bit(false); // neutral chroma indication
    b.bit(false); // field seq
    b.bit(false); // frame field info
    b.bit(false); // default display window
    b.bit(true); // vui timing info
    b.bits(32, u64::from(fps.1.max(1)));
    b.bits(32, u64::from(fps.0.max(1)));
    b.bit(false); // poc proportional to timing
    b.bit(false); // hrd
    b.bit(false); // bitstream restriction
    b.bit(false); // sps extension
    wrap_nal(SEQUENCE_PARAMETER_SET, &b.finish_rbsp())
}

/// Build the picture parameter set with deblocking disabled.
///
/// Deblocking off and SAO off make the decoder's post-filter reconstruction
/// equal the encoder's pre-filter reconstruction, which is what lets the
/// encoder's analysis be bit-identical to what the decoder reproduces.
fn build_pps() -> Vec<u8> {
    let mut b = EncBitWriter::new();
    b.ue(0); // pps id
    b.ue(0); // sps id
    b.bit(false); // dependent slice segments
    b.bit(false); // output flag present
    b.bits(3, 0); // num extra slice header bits
    b.bit(false); // sign data hiding
    b.bit(false); // cabac init present
    b.ue(0); // num ref idx l0 default active minus 1
    b.ue(0); // num ref idx l1 default active minus 1
    b.se(0); // init qp minus 26
    b.bit(false); // constrained intra pred
    b.bit(false); // transform skip
    b.bit(false); // cu qp delta
    b.se(0); // cb qp offset
    b.se(0); // cr qp offset
    // slice chroma qp offsets, weighted pred, weighted bipred, transquant
    // bypass, tiles, entropy coding sync, loop filter across slices: all off.
    b.zeroes(7);
    // Deblocking control present, override absent, deblocking disabled.
    b.bit(true);
    b.bit(false);
    b.bit(true);
    // scaling list and lists modification: off.
    b.zeroes(2);
    b.ue(0); // log2 parallel merge level minus 1
    b.bit(false); // slice header extension
    wrap_nal(PICTURE_PARAMETER_SET, &b.finish_rbsp())
}

/// Initialize the 199 HEVC CABAC contexts for an I slice at `slice_qp_y`.
///
/// This mirrors the decoder's `CabacCtx::from_init` over the I-slice
/// `initValue` table so the encoder's context models start where the
/// decoder's do.
fn init_hevc_contexts(slice_qp_y: i32) -> [CabacCtx; HEVC_CONTEXT_COUNT] {
    let qp = slice_qp_y.clamp(0, 51);
    let table = &CABAC_INIT_VALUES[0];
    let mut ctxs = [CabacCtx { state: 0, mps: 0 }; HEVC_CONTEXT_COUNT];
    for (slot, &init_val) in ctxs.iter_mut().zip(table.iter()) {
        let slope = i32::from(init_val >> 4) * 5 - 45;
        let offset = (i32::from(init_val & 15) << 3) - 16;
        let pre = (((slope * qp) >> 4) + offset).clamp(1, 126);
        *slot = if pre <= 63 {
            CabacCtx { state: (63 - pre) as u8, mps: 0 }
        } else {
            CabacCtx { state: (pre - 64) as u8, mps: 1 }
        };
    }
    ctxs
}

/// Forward `N x N` DCT-II matching the decoder's inverse transform scaling.
///
/// The fixed-point inverse of the decoder's transform matrix for one transform
/// size. `M[k][i] = IDCT_MATRIX_32[k * (32 / n)][i]` is the matrix the
/// decoder's `idct_1d` applies; entry `[k * n + i]` holds
/// `round((M⁻¹)[k][i] * 2^24)`. The inverse is a constant of the table, so it
/// is computed once per size with Gauss-Jordan over f64 and cached; f64
/// arithmetic here is deterministic across runs.
fn decoder_matrix_inverse(n: usize) -> &'static [i64] {
    static CACHE: OnceLock<(Vec<i64>, Vec<i64>)> = OnceLock::new();
    let (n16, n8) = CACHE.get_or_init(|| (inverse_at_scale(16), inverse_at_scale(8)));
    if n == 16 {
        n16
    } else {
        n8
    }
}

fn inverse_at_scale(n: usize) -> Vec<i64> {
    const SCALE: f64 = (1i64 << 24) as f64;
    let step = 32 / n;
    // Gauss-Jordan on [M | I] over f64, the identity half at column offset n.
    let mut a = vec![0f64; n * 2 * n];
    for k in 0..n {
        for i in 0..n {
            a[k * 2 * n + i] = i64::from(IDCT_MATRIX_32[k * step][i]) as f64;
            a[k * 2 * n + n + k] = 1.0;
        }
    }
    for col in 0..n {
        let mut pivot = col;
        for r in col + 1..n {
            if a[r * 2 * n + col].abs() > a[pivot * 2 * n + col].abs() {
                pivot = r;
            }
        }
        if pivot != col {
            for j in 0..2 * n {
                a.swap(col * 2 * n + j, pivot * 2 * n + j);
            }
        }
        let pv = a[col * 2 * n + col];
        for j in 0..2 * n {
            a[col * 2 * n + j] /= pv;
        }
        for r in 0..n {
            if r == col {
                continue;
            }
            let f = a[r * 2 * n + col];
            if f == 0.0 {
                continue;
            }
            for j in 0..2 * n {
                a[r * 2 * n + j] -= f * a[col * 2 * n + j];
            }
        }
    }
    let mut out = vec![0i64; n * n];
    for k in 0..n {
        for i in 0..n {
            out[k * n + i] = (a[k * 2 * n + n + i] * SCALE).round() as i64;
        }
    }
    out
}

/// The decoder synthesizes a residual as `Mᵀ · C · M >> 19` over the even-row
/// submatrix of the 32-point IDCT matrix. Those rows are not mutually
/// orthogonal, so the plain product `Mᵀ · R · M` is not the inverse of that
/// synthesis and the reconstruction shrinks the residual by roughly a tenth.
/// This computes the true inverse `2^32 · (Mᵀ)⁻¹ · R · M⁻¹` in fixed point:
/// the first pass applies `(Mᵀ)⁻¹` at scale 2^24, the second applies `M⁻¹`,
/// and the product's 2^48 rescales down to the 2^32 that the decoder's 2^19
/// shift and the quantizer/dequantizer pair's 2^13 ratio demand, so
/// dequantizing and inverse-transforming reproduces the source residual to
/// within the quantizer step.
fn fdct2d(residual: &[i32], n: usize) -> Vec<i32> {
    let inv = decoder_matrix_inverse(n);
    let mut first = vec![0i64; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0i64;
            for k in 0..n {
                acc += inv[k * n + i] * i64::from(residual[k * n + j]);
            }
            first[i * n + j] = acc;
        }
    }
    let mut out = vec![0i32; n * n];
    for i in 0..n {
        for j in 0..n {
            let mut acc = 0i64;
            for k in 0..n {
                acc += first[i * n + k] * inv[k * n + j];
            }
            out[i * n + j] = ((acc + (1i64 << 15)) >> 16) as i32;
        }
    }
    out
}

/// Quantize one transform coefficient to a level, the way the decoder's
/// dequantizer inverts: `level = round(|coeff| * 2^bs / (denom * gain))`.
fn quantize_coeff(coeff: i32, qp: i32, log2_tb: usize) -> i32 {
    let n = 1usize << log2_tb;
    let gain = 32i64 * ((n * n) as i64);
    let denom = 16i64 * i64::from(LEVEL_SCALE[qp.rem_euclid(6) as usize]) << qp.div_euclid(6);
    let num = (coeff.unsigned_abs() as i64) << (log2_tb + 3);
    let half = (denom * gain) / 2;
    let level = (num + half) / (denom * gain);
    (if coeff < 0 { -level } else { level }) as i32
}

/// Dequantize one level to a coefficient, bit-identical to the decoder.
fn dequant_coeff(level: i32, qp: i32, log2_tb: usize) -> i16 {
    let bd_shift = (log2_tb + 3) as u32;
    let bd_add = 1i64 << (bd_shift - 1);
    let scale_m = i64::from(LEVEL_SCALE[qp.rem_euclid(6) as usize]);
    let scaled =
        (((i64::from(level) * 16 * scale_m) << qp.div_euclid(6)) + bd_add) >> bd_shift;
    scaled.clamp(-32768, 32767) as i16
}

/// Encode `count` bypass bits of `value`, most significant bit first.
fn encode_bypass_bits(cabac: &mut CabacEncoder, count: usize, value: u32) {
    for shift in (0..count).rev() {
        cabac.encode_bypass(((value >> shift) & 1) as u8);
    }
}

/// Encode a truncated-unary value: `value` one-bits then, when the value has
/// not reached `max_val`, a terminating zero bit.
fn encode_tu_bypass(cabac: &mut CabacEncoder, value: usize, max_val: usize) {
    for _ in 0..value {
        cabac.encode_bypass(1);
    }
    if value < max_val {
        cabac.encode_bypass(0);
    }
}

/// The truncated-unary prefix that carries a last-significant position.
fn last_sig_prefix_for(position: usize, max_prefix: usize) -> usize {
    if position <= 3 {
        return position;
    }
    for prefix in 4..=max_prefix {
        let base = (2 + (prefix & 1)) << ((prefix - 2) >> 1);
        let width = 1usize << ((prefix - 2) >> 1);
        if position >= base && position < base + width {
            return prefix;
        }
    }
    max_prefix
}

/// Encode one last-significant-coefficient prefix bin group.
fn encode_last_sig_prefix(
    cabac: &mut CabacEncoder,
    ctxs: &mut [CabacCtx; HEVC_CONTEXT_COUNT],
    base: usize,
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
    for i in 0..prefix {
        let slot = base + ctx_off + (i >> ctx_shift);
        cabac.encode_decision(&mut ctxs[slot], 1);
    }
    if prefix < max_prefix {
        let slot = base + ctx_off + (prefix >> ctx_shift);
        cabac.encode_decision(&mut ctxs[slot], 0);
    }
}

/// Encode the bypass suffix that completes a last-significant position.
fn encode_last_sig_suffix(cabac: &mut CabacEncoder, prefix: usize, position: usize) {
    if prefix > 3 {
        let suf_bits = (prefix - 2) >> 1;
        let base = (2 + (prefix & 1)) << ((prefix - 2) >> 1);
        encode_bypass_bits(cabac, suf_bits, (position - base) as u32);
    }
}

/// Encode the remaining magnitude of a coefficient level, the inverse of the
/// decoder's exp-Golomb rice reader with the adaptive rice parameter.
fn encode_coeff_abs_level_remaining(
    cabac: &mut CabacEncoder,
    rem: u32,
    rice_param: usize,
) {
    let rp = rice_param as u32;
    let mut prefix = 0usize;
    loop {
        let upper = if prefix < 3 {
            ((prefix + 1) as u32) << rp
        } else {
            ((1u32 << (prefix - 2)) + 2) << rp
        };
        if rem < upper {
            break;
        }
        prefix += 1;
    }
    for _ in 0..prefix {
        cabac.encode_bypass(1);
    }
    if prefix < 31 {
        cabac.encode_bypass(0);
    }
    let base_val = if prefix < 3 {
        (prefix as u32) << rp
    } else {
        ((1u32 << (prefix - 3)) + 2) << rp
    };
    let suf = rem - base_val;
    let suf_bits = if prefix < 3 { rice_param } else { (prefix - 3 + rice_param).min(24) };
    encode_bypass_bits(cabac, suf_bits, suf);
}

/// The coded result of one coding tree block: the syntax the entropy pass
/// needs to reproduce the block's prediction and residual bit-identically.
#[derive(Clone)]
struct CtuDecision {
    luma_mode: u8,
    prev_flag: bool,
    mpm_idx: u8,
    rem: u8,
    chroma_bin: bool,
    chroma_idx: u8,
    cbf_luma: bool,
    cbf_cb: bool,
    cbf_cr: bool,
    luma_levels: Vec<i16>,
    cb_levels: Vec<i16>,
    cr_levels: Vec<i16>,
}

/// The shared state of the row-parallel analysis wavefront.
struct Wavefront<'a> {
    src_y: &'a [u8],
    src_u: &'a [u8],
    src_v: &'a [u8],
    rec_y: SyncPtr<u16>,
    rec_u: SyncPtr<u16>,
    rec_v: SyncPtr<u16>,
    coded_w: usize,
    coded_h: usize,
    coded_cw: usize,
    coded_ch: usize,
    ctb_w: usize,
    qp_luma: i32,
    qp_chroma: i32,
    row_progress: &'a [AtomicUsize],
}

/// Analyse one row of coding tree blocks: choose every block's prediction
/// modes, quantize its residual and write its reconstruction, waiting on the
/// row above so the intra prediction references are the decoder's.
fn encode_row(row: usize, wf: &Wavefront) -> Vec<CtuDecision> {
    // Pooled workers may carry a stale sample-depth thread-local from an
    // earlier higher-bit-depth decode; this encoder codes 8-bit pictures, so
    // pin the depth before any intra prediction reads it.
    set_sample_depth(8);
    let mut decisions = Vec::with_capacity(wf.ctb_w);
    let mut prev_mode: u8 = 1;
    for cx in 0..wf.ctb_w {
        if row > 0 {
            // The block above spans this block's column and the one to its
            // left (the top-left corner sample), so two rows-above progress
            // is the safe point to start reading.
            let need = (cx + 2).min(wf.ctb_w);
            while wf.row_progress[row - 1].load(Ordering::Acquire) < need {
                std::hint::spin_loop();
            }
        }
        let decision = encode_ctu(cx, row, prev_mode, wf);
        prev_mode = decision.luma_mode;
        decisions.push(decision);
        wf.row_progress[row].fetch_add(1, Ordering::Release);
    }
    decisions
}

/// Analyse one coding tree block: the exhaustive luma and chroma mode
/// decisions, the residual quantization and the reconstruction write-back.
fn encode_ctu(cx: usize, row: usize, prev_mode: u8, wf: &Wavefront) -> CtuDecision {
    let x0 = cx * 16;
    let y0 = row * 16;
    let coded_w = wf.coded_w;
    let coded_h = wf.coded_h;

    // A luma sample is available for prediction exactly when its coding tree
    // block precedes this one in raster order, which is what the decoder's
    // decoded-4x4 map holds at this point.
    let avail_luma = |px: i32, py: i32| -> bool {
        if px < 0 || py < 0 {
            return false;
        }
        let ux = px as usize;
        let uy = py as usize;
        if ux >= coded_w || uy >= coded_h {
            return false;
        }
        (uy >> 4 < row) || (uy >> 4 == row && ux >> 4 < cx)
    };

    // The most probable mode list: the left block's mode when it exists, and
    // the vertical mode always, because every block starts on a CTB boundary.
    let mpm: [u8; 3] = if prev_mode <= 1 { [0, 1, 26] } else { [prev_mode, 1, 0] };

    let mut best_sad = u32::MAX;
    let mut best_mode = 0u8;
    let mut best_levels = vec![0i16; 256];
    let mut best_rec = [0u8; 256];

    let rec_y: &mut [u16] =
        unsafe { std::slice::from_raw_parts_mut(wf.rec_y.0, coded_w * coded_h) };

    for mode in 0u8..=34 {
        intra_predict_block(
            rec_y, coded_w, coded_w, coded_h, x0, y0, 4, mode, true, false, &avail_luma,
        );
        let mut residual = [0i32; 256];
        for j in 0..16 {
            for i in 0..16 {
                residual[j * 16 + i] = i32::from(wf.src_y[(y0 + j) * coded_w + x0 + i])
                    - i32::from(rec_y[(y0 + j) * coded_w + x0 + i]);
            }
        }
        let coeffs = fdct2d(&residual, 16);
        let mut levels = [0i16; 256];
        let mut deq = [0i16; 256];
        for k in 0..256 {
            let level = quantize_coeff(coeffs[k], wf.qp_luma, 4);
            levels[k] = level as i16;
            deq[k] = dequant_coeff(level, wf.qp_luma, 4);
        }
        inverse_transform_2d(&mut deq, 4, false, false, 8);
        let mut sad = 0u32;
        let mut rec = [0u8; 256];
        for j in 0..16 {
            for i in 0..16 {
                let pred = i32::from(rec_y[(y0 + j) * coded_w + x0 + i]);
                let value = (pred + i32::from(deq[j * 16 + i])).clamp(0, 255);
                rec[j * 16 + i] = value as u8;
                sad += (i32::from(wf.src_y[(y0 + j) * coded_w + x0 + i]) - value).unsigned_abs();
            }
        }
        if sad < best_sad {
            best_sad = sad;
            best_mode = mode;
            best_levels.copy_from_slice(&levels);
            best_rec = rec;
        }
    }
    for j in 0..16 {
        for i in 0..16 {
            rec_y[(y0 + j) * coded_w + x0 + i] = best_rec[j * 16 + i] as u16;
        }
    }

    // Chroma: the DM candidate plus the four explicit candidates, each
    // evaluated on both chroma planes by their combined sum of absolute
    // differences against the reconstruction.
    let coded_cw = wf.coded_cw;
    let coded_ch = wf.coded_ch;
    let cx0 = x0 / 2;
    let cy0 = y0 / 2;
    let avail_chroma = |px: i32, py: i32| -> bool {
        if px < 0 || py < 0 {
            return false;
        }
        let ux = px as usize;
        let uy = py as usize;
        if ux >= coded_cw || uy >= coded_ch {
            return false;
        }
        (uy >> 3 < row) || (uy >> 3 == row && ux >> 3 < cx)
    };
    let rec_u: &mut [u16] =
        unsafe { std::slice::from_raw_parts_mut(wf.rec_u.0, coded_cw * coded_ch) };
    let rec_v: &mut [u16] =
        unsafe { std::slice::from_raw_parts_mut(wf.rec_v.0, coded_cw * coded_ch) };

    let mut best_chroma_sad = u32::MAX;
    let mut best_chroma_bin = false;
    let mut best_chroma_idx = 0u8;
    let mut best_cb_levels = vec![0i16; 64];
    let mut best_cr_levels = vec![0i16; 64];
    let mut best_u_rec = [0u8; 64];
    let mut best_v_rec = [0u8; 64];

    for candidate in 0..5u8 {
        let (chroma_bin, chroma_idx, eff_mode) = if candidate == 0 {
            (false, 0u8, best_mode)
        } else {
            let idx = candidate - 1;
            let explicit = CHROMA_CANDIDATES[usize::from(idx)];
            let eff = if explicit == best_mode { 34 } else { explicit };
            (true, idx, eff)
        };
        intra_predict_block(
            rec_u, coded_cw, coded_cw, coded_ch, cx0, cy0, 3, eff_mode, false, false, &avail_chroma,
        );
        intra_predict_block(
            rec_v, coded_cw, coded_cw, coded_ch, cx0, cy0, 3, eff_mode, false, false, &avail_chroma,
        );
        let mut u_res = [0i32; 64];
        let mut v_res = [0i32; 64];
        for j in 0..8 {
            for i in 0..8 {
                let idx = (cy0 + j) * coded_cw + cx0 + i;
                u_res[j * 8 + i] =
                    i32::from(wf.src_u[idx]) - i32::from(rec_u[idx]);
                v_res[j * 8 + i] =
                    i32::from(wf.src_v[idx]) - i32::from(rec_v[idx]);
            }
        }
        let cu = fdct2d(&u_res, 8);
        let cv = fdct2d(&v_res, 8);
        let mut cb_levels = [0i16; 64];
        let mut cr_levels = [0i16; 64];
        let mut du = [0i16; 64];
        let mut dv = [0i16; 64];
        for k in 0..64 {
            let lu = quantize_coeff(cu[k], wf.qp_chroma, 3);
            cb_levels[k] = lu as i16;
            du[k] = dequant_coeff(lu, wf.qp_chroma, 3);
            let lv = quantize_coeff(cv[k], wf.qp_chroma, 3);
            cr_levels[k] = lv as i16;
            dv[k] = dequant_coeff(lv, wf.qp_chroma, 3);
        }
        inverse_transform_2d(&mut du, 3, false, false, 8);
        inverse_transform_2d(&mut dv, 3, false, false, 8);
        let mut sad = 0u32;
        let mut u_rec = [0u8; 64];
        let mut v_rec = [0u8; 64];
        for j in 0..8 {
            for i in 0..8 {
                let idx = (cy0 + j) * coded_cw + cx0 + i;
                let uv = (i32::from(rec_u[idx]) + i32::from(du[j * 8 + i])).clamp(0, 255);
                u_rec[j * 8 + i] = uv as u8;
                sad += (i32::from(wf.src_u[idx]) - i32::from(uv)).unsigned_abs();
                let vv = (i32::from(rec_v[idx]) + i32::from(dv[j * 8 + i])).clamp(0, 255);
                v_rec[j * 8 + i] = vv as u8;
                sad += (i32::from(wf.src_v[idx]) - i32::from(vv)).unsigned_abs();
            }
        }
        if sad < best_chroma_sad {
            best_chroma_sad = sad;
            best_chroma_bin = chroma_bin;
            best_chroma_idx = chroma_idx;
            best_cb_levels.copy_from_slice(&cb_levels);
            best_cr_levels.copy_from_slice(&cr_levels);
            best_u_rec = u_rec;
            best_v_rec = v_rec;
        }
    }
    for j in 0..8 {
        for i in 0..8 {
            rec_u[(cy0 + j) * coded_cw + cx0 + i] = best_u_rec[j * 8 + i] as u16;
            rec_v[(cy0 + j) * coded_cw + cx0 + i] = best_v_rec[j * 8 + i] as u16;
        }
    }

    // The syntax that carries the chosen modes: the MPM index when the mode is
    // in the list, otherwise the remapped residual that is not.
    let (prev_flag, mpm_idx, rem) = match mpm.iter().position(|&m| m == best_mode) {
        Some(pos) => (true, pos as u8, 0u8),
        None => {
            let mut sorted = mpm;
            sorted.sort_unstable();
            let mut rem_out = 0u8;
            for r in 0..32u8 {
                let mut value = i32::from(r);
                for &m in &sorted {
                    if value >= i32::from(m) {
                        value += 1;
                    }
                }
                if value == i32::from(best_mode) {
                    rem_out = r;
                    break;
                }
            }
            (false, 0u8, rem_out)
        }
    };

    CtuDecision {
        luma_mode: best_mode,
        prev_flag,
        mpm_idx,
        rem,
        chroma_bin: best_chroma_bin,
        chroma_idx: best_chroma_idx,
        cbf_luma: best_levels.iter().any(|&v| v != 0),
        cbf_cb: best_cb_levels.iter().any(|&v| v != 0),
        cbf_cr: best_cr_levels.iter().any(|&v| v != 0),
        luma_levels: best_levels,
        cb_levels: best_cb_levels,
        cr_levels: best_cr_levels,
    }
}

/// Encode one residual block's coefficient syntax, mirroring the decoder's
/// coefficient-group loop exactly so the levels come back bit-identical.
fn encode_residual_block(
    cabac: &mut CabacEncoder,
    ctxs: &mut [CabacCtx; HEVC_CONTEXT_COUNT],
    log2_tb: usize,
    c_idx: usize,
    levels: &[i16],
) {
    let n = 1usize << log2_tb;
    let cg_dim = n >> 2;
    let num_cgs = cg_dim * cg_dim;

    // Scan-position lookup: the coefficient-group order and the within-group
    // order are both the diagonal scan for the sizes this encoder uses.
    let (scan_x, scan_y): (&[u8], &[u8]) = if cg_dim == 4 {
        (&DIAG_SCAN_4X4_X, &DIAG_SCAN_4X4_Y)
    } else {
        (&DIAG_SCAN_2X2_X, &DIAG_SCAN_2X2_Y)
    };
    let mut cg_of = vec![0usize; num_cgs];
    for sub in 0..num_cgs {
        let gx = usize::from(scan_x[sub]);
        let gy = usize::from(scan_y[sub]);
        cg_of[gy * cg_dim + gx] = sub;
    }
    let mut incg_of = [0usize; 16];
    for p in 0..16 {
        let dx = usize::from(DIAG_SCAN_4X4_X[p]);
        let dy = usize::from(DIAG_SCAN_4X4_Y[p]);
        incg_of[dy * 4 + dx] = p;
    }
    let mut pos_of = vec![0usize; n * n];
    for y in 0..n {
        for x in 0..n {
            pos_of[y * n + x] =
                cg_of[(y >> 2) * cg_dim + (x >> 2)] * 16 + incg_of[(y & 3) * 4 + (x & 3)];
        }
    }

    // The last significant coefficient in scan order.
    let mut last_pos = 0usize;
    let mut last_x = 0usize;
    let mut last_y = 0usize;
    let mut found = false;
    for y in 0..n {
        for x in 0..n {
            if levels[y * n + x] != 0 {
                let pos = pos_of[y * n + x];
                if !found || pos > last_pos {
                    last_pos = pos;
                    last_x = x;
                    last_y = y;
                    found = true;
                }
            }
        }
    }
    let max_prefix = (log2_tb << 1) - 1;
    let x_pre = last_sig_prefix_for(last_x, max_prefix);
    let y_pre = last_sig_prefix_for(last_y, max_prefix);
    encode_last_sig_prefix(cabac, ctxs, ctx::LAST_SIG_COEFF_X_PREFIX, c_idx, log2_tb, x_pre);
    encode_last_sig_prefix(cabac, ctxs, ctx::LAST_SIG_COEFF_Y_PREFIX, c_idx, log2_tb, y_pre);
    encode_last_sig_suffix(cabac, x_pre, last_x);
    encode_last_sig_suffix(cabac, y_pre, last_y);

    let last_x_cg = last_x >> 2;
    let last_y_cg = last_y >> 2;
    let mut last_sub_block = 0usize;
    for idx in 0..num_cgs {
        if usize::from(scan_x[idx]) == last_x_cg && usize::from(scan_y[idx]) == last_y_cg {
            last_sub_block = idx;
            break;
        }
    }
    let lx_in = last_x & 3;
    let ly_in = last_y & 3;
    let mut last_scan_in_cg = 0usize;
    for p in 0..16usize {
        if usize::from(DIAG_SCAN_4X4_X[p]) == lx_in && usize::from(DIAG_SCAN_4X4_Y[p]) == ly_in {
            last_scan_in_cg = p;
            break;
        }
    }

    let mut csbf = [[0u8; 8]; 8];
    let mut last_greater1_ctx = 1usize;

    for sub_idx in (0..=last_sub_block).rev() {
        let x_cg = usize::from(scan_x[sub_idx]);
        let y_cg = usize::from(scan_y[sub_idx]);
        let mut infer_sb_dc = false;

        if sub_idx == last_sub_block || sub_idx == 0 {
            csbf[x_cg][y_cg] = 1;
        } else {
            let right = if x_cg + 1 < cg_dim { csbf[x_cg + 1][y_cg] } else { 0 };
            let below = if y_cg + 1 < cg_dim { csbf[x_cg][y_cg + 1] } else { 0 };
            let ctx_inc = usize::from((right | below) != 0) + if c_idx > 0 { 2 } else { 0 };
            // A middle group is only signalled present when it carries at
            // least one nonzero coefficient; an empty group codes absent so
            // the decoder's inferred-DC path never fires on it.
            let has_nz = levels
                .iter()
                .enumerate()
                .any(|(idx, &v)| {
                    v != 0
                        && pos_of[idx] / 16 == sub_idx
                });
            let value = u8::from(has_nz);
            cabac.encode_decision(&mut ctxs[ctx::CODED_SUB_BLOCK_FLAG + ctx_inc], value);
            csbf[x_cg][y_cg] = value;
            infer_sb_dc = true;
        }
        if csbf[x_cg][y_cg] == 0 {
            continue;
        }

        let mut sig_positions = [0usize; 16];
        let mut num_sig = 0usize;
        // The level at one within-group diagonal-scan position of this group.
        let coef_at = |pos: usize| -> i32 {
            let dx = usize::from(DIAG_SCAN_4X4_X[pos]);
            let dy = usize::from(DIAG_SCAN_4X4_Y[pos]);
            i32::from(levels[(y_cg * 4 + dy) * n + (x_cg * 4 + dx)])
        };
        let n_end = if sub_idx == last_sub_block {
            sig_positions[0] = last_scan_in_cg;
            num_sig = 1;
            last_scan_in_cg as i32 - 1
        } else {
            15i32
        };

        if n_end >= 0 {
            let right =
                if x_cg + 1 < cg_dim { usize::from(csbf[x_cg + 1][y_cg] != 0) } else { 0 };
            let below =
                if y_cg + 1 < cg_dim { usize::from(csbf[x_cg][y_cg + 1] != 0) } else { 0 };
            let prev_sig = right + (below << 1);
            let map_row = (prev_sig + 1) * 16;
            let mut scf_offset = if c_idx != 0 { 27 } else { 0 };
            if log2_tb > 2 {
                if c_idx == 0 {
                    if x_cg > 0 || y_cg > 0 {
                        scf_offset += 3;
                    }
                    scf_offset += 21;
                } else if log2_tb == 3 {
                    scf_offset += 9;
                } else {
                    scf_offset += 12;
                }
            }

            let sig_before = num_sig;
            let mut p = n_end;
            while p > 0 {
                let inc = usize::from(SIG_CTX_MAP[0][map_row + p as usize]) + scf_offset;
                let sig = coef_at(p as usize) != 0;
                cabac.encode_decision(&mut ctxs[ctx::SIG_COEFF_FLAG + inc], u8::from(sig));
                if sig {
                    sig_positions[num_sig] = p as usize;
                    num_sig += 1;
                }
                p -= 1;
            }
            if num_sig != sig_before {
                infer_sb_dc = false;
            }
            if infer_sb_dc {
                sig_positions[num_sig] = 0;
                num_sig += 1;
            } else {
                let dc_ctx = if sub_idx == 0 {
                    if c_idx == 0 { 0 } else { 27 }
                } else {
                    scf_offset + 2
                };
                let dc_sig = coef_at(0) != 0;
                cabac.encode_decision(&mut ctxs[ctx::SIG_COEFF_FLAG + dc_ctx], u8::from(dc_sig));
                if dc_sig {
                    sig_positions[num_sig] = 0;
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
            let abs = coef_at(sig_positions[k]).unsigned_abs() as i32;
            let flag = abs > 1;
            cabac.encode_decision(
                &mut ctxs[ctx::COEFF_ABS_LEVEL_GREATER1_FLAG + gt1_base + greater1_ctx],
                u8::from(flag),
            );
            gt1_flags[k] = flag;
            if flag {
                if first_gt1_idx.is_none() {
                    first_gt1_idx = Some(k);
                }
                greater1_ctx = 0;
            } else if greater1_ctx > 0 && greater1_ctx < 3 {
                greater1_ctx += 1;
            }
        }
        last_greater1_ctx = greater1_ctx;

        let first_gt2 = if first_gt1_idx.is_some() {
            let k = first_gt1_idx.unwrap();
            let abs = coef_at(sig_positions[k]).unsigned_abs() as i32;
            let gt2_ctx = (if c_idx > 0 { 4 } else { 0 }) + ctx_set;
            let flag = abs > 2;
            cabac.encode_decision(&mut ctxs[ctx::COEFF_ABS_LEVEL_GREATER2_FLAG + gt2_ctx], u8::from(flag));
            flag
        } else {
            false
        };

        // Sign data hiding is off in this picture, so every sign is explicit.
        for k in 0..num_sig {
            let neg = coef_at(sig_positions[k]) < 0;
            cabac.encode_bypass(u8::from(neg));
        }

        let mut rice_param = 0usize;
        for k in 0..num_sig {
            let abs = coef_at(sig_positions[k]).unsigned_abs() as i32;
            let base_level = 1
                + i32::from(k < 8 && gt1_flags[k])
                + i32::from(first_gt1_idx == Some(k) && first_gt2);
            let need_rem =
                (k >= 8) || (gt1_flags[k] && (first_gt1_idx != Some(k) || first_gt2));
            if need_rem {
                let rem = (abs - base_level).max(0) as u32;
                encode_coeff_abs_level_remaining(cabac, rem, rice_param);
                let level = base_level + rem as i32;
                if level > (3 << rice_param) {
                    rice_param = (rice_param + 1).min(4);
                }
            }
        }
    }
}

/// Encode the whole slice's CABAC payload from the analysis decisions.
fn encode_slice_cabac(
    decisions: &[CtuDecision],
    qp_luma: i32,
    total_ctus: usize,
) -> Vec<u8> {
    let mut cabac = CabacEncoder::new();
    let mut ctxs = init_hevc_contexts(qp_luma);
    for (idx, decision) in decisions.iter().enumerate() {
        // One 2Nx2N intra coding unit per coding tree block.
        cabac.encode_decision(&mut ctxs[ctx::PART_MODE], 1);
        cabac.encode_decision(
            &mut ctxs[ctx::PREV_INTRA_LUMA_PRED_FLAG],
            u8::from(decision.prev_flag),
        );
        if decision.prev_flag {
            encode_tu_bypass(&mut cabac, usize::from(decision.mpm_idx), 2);
        } else {
            encode_bypass_bits(&mut cabac, 5, u32::from(decision.rem));
        }
        cabac.encode_decision(
            &mut ctxs[ctx::INTRA_CHROMA_PRED_MODE],
            u8::from(decision.chroma_bin),
        );
        if decision.chroma_bin {
            encode_bypass_bits(&mut cabac, 2, u32::from(decision.chroma_idx));
        }
        cabac.encode_decision(&mut ctxs[ctx::CBF_CB_CR], u8::from(decision.cbf_cb));
        cabac.encode_decision(&mut ctxs[ctx::CBF_CB_CR], u8::from(decision.cbf_cr));
        cabac.encode_decision(&mut ctxs[ctx::CBF_LUMA + 1], u8::from(decision.cbf_luma));
        if decision.cbf_luma {
            encode_residual_block(&mut cabac, &mut ctxs, 4, 0, &decision.luma_levels);
        }
        if decision.cbf_cb {
            encode_residual_block(&mut cabac, &mut ctxs, 3, 1, &decision.cb_levels);
        }
        if decision.cbf_cr {
            encode_residual_block(&mut cabac, &mut ctxs, 3, 2, &decision.cr_levels);
        }
        cabac.encode_terminate(if idx + 1 == total_ctus { 1 } else { 0 });
    }
    cabac.into_bytes()
}

/// A pure-Rust ITU-T H.265 keyframe encoder for one picture geometry.
///
/// The encoder codes 8-bit 4:2:0 YCbCr pictures into IDR samples framed the
/// way an MP4 `hvc1` track carries them: a four-byte length prefix followed by
/// one NAL unit. It starts no external program and links no external codec.
pub struct RealHevcEncoder {
    width: usize,
    height: usize,
    coded_w: usize,
    coded_h: usize,
    qp: i32,
    vps: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    hvcc: Vec<u8>,
    last_frame: Option<Vec<u8>>,
    last_rec: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>,
    topology: ComputeTopology,
}

impl RealHevcEncoder {
    /// Build an encoder for one picture geometry.
    ///
    /// `fps` is the frame rate as a tick-to-second ratio and only reaches the
    /// sequence header's timing information. `qp_crf` selects the quantizer:
    /// a value in 1..=51 is used directly, any other value falls back to the
    /// default. The topology carries the worker pool the analysis spreads
    /// across.
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        qp_crf: u8,
        topology: &ComputeTopology,
    ) -> Self {
        let width = width.max(2);
        let height = height.max(2);
        let coded_w = width.div_ceil(16) * 16;
        let coded_h = height.div_ceil(16) * 16;
        let qp = if qp_crf >= 1 && qp_crf <= 51 { i32::from(qp_crf) } else { DEFAULT_QP };
        let vps = build_vps();
        let sps = build_sps(coded_w, coded_h, width, height, fps);
        let pps = build_pps();
        let hvcc = build_hvcc_from_parameter_sets(&vps, &sps, &pps, 4)
            .expect("the encoder's own parameter sets build a configuration record");
        Self {
            width,
            height,
            coded_w,
            coded_h,
            qp,
            vps,
            sps,
            pps,
            hvcc,
            last_frame: None,
            last_rec: None,
            topology: topology.clone(),
        }
    }

    /// The video parameter set NAL this encoder's streams carry.
    pub fn vps(&self) -> &[u8] {
        &self.vps
    }

    /// The sequence parameter set NAL this encoder's streams carry.
    pub fn sps(&self) -> &[u8] {
        &self.sps
    }

    /// The picture parameter set NAL this encoder's streams carry.
    pub fn pps(&self) -> &[u8] {
        &self.pps
    }

    /// The decoder configuration record that describes this encoder's stream.
    pub fn hvcc(&self) -> Vec<u8> {
        self.hvcc.clone()
    }

    /// The most recent picture's reconstruction planes at coded resolution.
    ///
    /// These are the samples the decoder reproduces bit-identically before the
    /// conformance window trims them to the display geometry.
    pub fn last_reconstruction(&self) -> Option<(&[u8], &[u8], &[u8])> {
        self.last_rec
            .as_ref()
            .map(|(y, u, v)| (y.as_slice(), u.as_slice(), v.as_slice()))
    }

    /// The most recent IDR sample this encoder produced, for replay.
    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into an `hvc1` IDR sample.
    ///
    /// The picture arrives as three planes: luma at the encoder's resolution
    /// and two chroma planes at half resolution in both directions. The sample
    /// is a four-byte length prefix followed by one IDR NAL unit and is stored
    /// for replay through [`Self::last_frame`].
    pub fn encode_keyframe(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        let width = self.width;
        let height = self.height;
        let coded_w = self.coded_w;
        let coded_h = self.coded_h;
        let coded_cw = coded_w / 2;
        let coded_ch = coded_h / 2;
        let ctb_w = coded_w / 16;
        let ctb_h = coded_h / 16;
        let cw = width / 2;
        let ch = height / 2;

        // Edge-pad the source planes to whole coding tree blocks.
        let mut src_y = vec![0u8; coded_w * coded_h];
        for py in 0..coded_h {
            let sy = py.min(height - 1);
            let row = &y[sy * width..sy * width + width];
            for px in 0..coded_w {
                src_y[py * coded_w + px] = row[px.min(width - 1)];
            }
        }
        let mut src_u = vec![128u8; coded_cw * coded_ch];
        let mut src_v = vec![128u8; coded_cw * coded_ch];
        for py in 0..coded_ch {
            let sy = py.min(ch - 1);
            let urow = &u[sy * cw..sy * cw + cw];
            let vrow = &v[sy * cw..sy * cw + cw];
            for px in 0..coded_cw {
                let sx = px.min(cw - 1);
                src_u[py * coded_cw + px] = urow[sx];
                src_v[py * coded_cw + px] = vrow[sx];
            }
        }

        let mut rec_y = vec![0u16; coded_w * coded_h];
        let mut rec_u = vec![128u16; coded_cw * coded_ch];
        let mut rec_v = vec![128u16; coded_cw * coded_ch];
        let row_progress: Vec<AtomicUsize> =
            (0..ctb_h).map(|_| AtomicUsize::new(0)).collect();
        let wf = Wavefront {
            src_y: &src_y,
            src_u: &src_u,
            src_v: &src_v,
            rec_y: SyncPtr(rec_y.as_mut_ptr()),
            rec_u: SyncPtr(rec_u.as_mut_ptr()),
            rec_v: SyncPtr(rec_v.as_mut_ptr()),
            coded_w,
            coded_h,
            coded_cw,
            coded_ch,
            ctb_w,
            qp_luma: self.qp,
            qp_chroma: map_chroma_qp_420(self.qp),
            row_progress: &row_progress,
        };

        // The analysis pass: rows of coding tree blocks spread across the
        // worker pool as a wavefront; the output order stays deterministic.
        let jobs: Vec<usize> = (0..ctb_h).collect();
        let (row_decisions, _receipt) =
            parallel_map(&self.topology, "hevc_intra_analysis", &jobs, |&row| {
                encode_row(row, &wf)
            });
        let decisions: Vec<CtuDecision> = row_decisions.into_iter().flatten().collect();

        // The entropy coding pass: one sequential CABAC stream over every
        // block's syntax, so the output is byte-identical across runs.
        let cabac = encode_slice_cabac(&decisions, self.qp, ctb_w * ctb_h);

        // Assemble the slice header and the IDR NAL unit.
        let mut b = EncBitWriter::new();
        b.bit(true); // first_slice_segment_in_pic_flag
        b.bit(false); // no_output_of_prior_pics_flag
        b.ue(0); // slice_pic_parameter_set_id
        b.ue(2); // slice_type = I
        b.se(self.qp - 26); // slice_qp_delta
        b.byte_align_one();
        b.bytes.extend_from_slice(&cabac);
        let nal = wrap_nal(19, &b.bytes);

        let mut sample = Vec::with_capacity(4 + nal.len());
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);

        self.last_frame = Some(sample.clone());
        self.last_rec = Some((
            rec_y.iter().map(|&v| v as u8).collect(),
            rec_u.iter().map(|&v| v as u8).collect(),
            rec_v.iter().map(|&v| v as u8).collect(),
        ));
        sample
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::types::MemoryPolicy;

    /// Build a deterministic test picture at `width x height`.
    fn test_picture(width: usize, height: usize) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let cw = width / 2;
        let ch = height / 2;
        let y: Vec<u8> = (0..width * height)
            .map(|i| ((i * 37 + (i / width) * 11) % 235 + 10) as u8)
            .collect();
        let u: Vec<u8> = (0..cw * ch).map(|i| ((i * 53) % 200 + 28) as u8).collect();
        let v: Vec<u8> = (0..cw * ch).map(|i| ((i * 71) % 180 + 40) as u8).collect();
        (y, u, v)
    }

    #[test]
    fn the_parameter_sets_describe_the_geometry() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let encoder = RealHevcEncoder::new(64, 48, (30, 1), 26, &topology);
        // The VPS, SPS and PPS are non-empty NAL units with the right headers.
        assert_eq!(encoder.vps()[0] >> 1, VIDEO_PARAMETER_SET);
        assert_eq!(encoder.sps()[0] >> 1, SEQUENCE_PARAMETER_SET);
        assert_eq!(encoder.pps()[0] >> 1, PICTURE_PARAMETER_SET);
        // The configuration record parses and carries the three arrays.
        let record = encoder.hvcc();
        let config = crate::hevc_av1::parse_hvcc(&record).expect("the record reads");
        assert_eq!(config.arrays.len(), 3);
        assert_eq!(config.nal_length_size, 4);
        assert_eq!(config.arrays[0].units[0], encoder.vps());
        assert_eq!(config.arrays[1].units[0], encoder.sps());
        assert_eq!(config.arrays[2].units[0], encoder.pps());
    }

    #[test]
    fn the_roundtrip_reproduces_the_reconstruction_bit_exactly() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealHevcEncoder::new(64, 48, (30, 1), 26, &topology);
        let (y, u, v) = test_picture(64, 48);
        let sample = encoder.encode_keyframe(&y, &u, &v);

        let record = encoder.hvcc();
        let (_w, _h, frames) = crate::hevc_root::hevc::dec::decode_hvcc_samples_yuv420p(
            &record,
            &[sample],
        )
        .expect("the sample decodes");
        assert_eq!(frames.len(), 1);
        let frame = &frames[0];
        assert_eq!(frame.width, 64);
        assert_eq!(frame.height, 48);

        // The decoder's output equals the encoder's reconstruction exactly:
        // deblocking and SAO are off, so nothing sits between the two.
        let (rec_y, rec_u, rec_v) = encoder.last_reconstruction().expect("the reconstruction");
        assert_eq!(frame.y, rec_y);
        assert_eq!(frame.u, rec_u);
        assert_eq!(frame.v, rec_v);

        // The reconstruction tracks the source within the quantizer step.
        let max_err = frame
            .y
            .iter()
            .zip(y.iter())
            .map(|(a, b)| u32::from(a.abs_diff(*b)))
            .max()
            .unwrap_or(0);
        assert!(max_err <= 48, "reconstruction error {max_err} exceeds the quantizer bound");
    }

    #[test]
    fn the_roundtrip_holds_at_another_quantizer_and_geometry() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealHevcEncoder::new(96, 64, (25, 1), 38, &topology);
        let (y, u, v) = test_picture(96, 64);
        let sample = encoder.encode_keyframe(&y, &u, &v);
        let record = encoder.hvcc();
        let (_w, _h, frames) = crate::hevc_root::hevc::dec::decode_hvcc_samples_yuv420p(
            &record,
            &[sample],
        )
        .expect("the sample decodes");
        let frame = &frames[0];
        assert_eq!(frame.width, 96);
        assert_eq!(frame.height, 64);
        let (rec_y, rec_u, rec_v) = encoder.last_reconstruction().expect("the reconstruction");
        assert_eq!(frame.y, rec_y);
        assert_eq!(frame.u, rec_u);
        assert_eq!(frame.v, rec_v);
    }

    #[test]
    fn the_coded_sample_is_deterministic() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = test_picture(64, 48);
        let mut first = RealHevcEncoder::new(64, 48, (30, 1), 26, &topology);
        let mut second = RealHevcEncoder::new(64, 48, (30, 1), 26, &topology);
        let a = first.encode_keyframe(&y, &u, &v);
        let b = second.encode_keyframe(&y, &u, &v);
        assert_eq!(a, b);
        assert_eq!(first.last_frame(), Some(a.as_slice()));
    }

    #[test]
    fn a_flat_picture_codes_to_a_smaller_sample_than_a_textured_one() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let u = vec![128u8; 32 * 24];
        let v = vec![128u8; 32 * 24];
        let mut flat = RealHevcEncoder::new(64, 48, (30, 1), 26, &topology);
        let flat_sample = flat.encode_keyframe(&vec![128u8; 64 * 48], &u, &v);
        let (y, _, _) = test_picture(64, 48);
        let mut textured = RealHevcEncoder::new(64, 48, (30, 1), 26, &topology);
        let textured_sample = textured.encode_keyframe(&y, &u, &v);
        assert!(
            textured_sample.len() > flat_sample.len(),
            "the textured picture must carry more coded data"
        );
        // Both still decode to their reconstruction.
        for (enc, sample) in [
            (&mut flat, flat_sample.clone()),
            (&mut textured, textured_sample.clone()),
        ] {
            let record = enc.hvcc();
            let frames = crate::hevc_root::hevc::dec::decode_hvcc_samples_yuv420p(
                &record,
                &[sample],
            )
            .expect("the sample decodes");
            assert_eq!(frames.2.len(), 1);
        }
    }

}