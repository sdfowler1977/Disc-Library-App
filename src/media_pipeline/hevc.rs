//! In-process software HEVC encoder (pure Rust).
//!
//! The legacy HEVC module (`hevc_root::hevc`) keeps its public API reachable
//! through this path exactly as it was when `media_pipeline::hevc` aliased it,
//! so downstream consumers and dead-code reachability are unchanged. The
//! `HevcSoftwareEncoder` is authored below on top of those shared DSP
//! primitives.
//!
//! The encoder codes 8-bit 4:2:0 YCbCr pictures into ITU-T H.265 Main Profile
//! samples: a video parameter set, a sequence parameter set and a picture
//! parameter set describe the geometry, level, timing and colour, and one
//! intra slice codes each picture. Keyframes (first picture, periodic
//! `keyframe_interval` boundaries, and explicit `force_keyframe` requests) are
//! emitted as `IDR_W_RADL` (NAL unit type 19) access units; intermediate
//! pictures within the GOP are emitted as non-IDR `TRAIL_R` (NAL unit type 1)
//! intra slices carrying their `slice_pic_order_cnt_lsb` and an empty
//! short-term reference picture set. Every 16x16 coding tree block is a
//! single 16x16 coding unit with one 16x16 luma transform and two 8x8 chroma
//! transforms; the luma prediction mode is selected over all 35 intra modes by
//! prediction sum of absolute differences, the chroma mode over the DM
//! candidate plus the four explicit candidates, and the residual is coded with
//! a forward DCT, scalar quantization, CABAC context-adaptive binary arithmetic
//! coding and the specification's coefficient-group syntax. Deblocking and SAO
//! are signalled off so the encoder's reconstruction is bit-identical to the
//! decoder's output.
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
use super::h264::RateControlMode;
use super::h264_cabac::{CabacCtx, CabacEncoder};
use crate::hevc_av1::{
    build_hvcc_from_parameter_sets, insert_emulation_prevention, PICTURE_PARAMETER_SET,
    SEQUENCE_PARAMETER_SET, VIDEO_PARAMETER_SET,
};

/// The quantizer index used when the caller's quality override is out of range.
const DEFAULT_QP: i32 = 26;

/// The explicit chroma prediction candidates the specification orders them in.
const CHROMA_CANDIDATES: [u8; 4] = [0, 26, 10, 1];

/// Rate-control parameters shared by the software HEVC, AV1, and VP9 encoders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SoftwareRateControlConfig {
    pub mode: RateControlMode,
    pub target_bitrate_kbps: u32,
    pub max_bitrate_kbps: Option<u32>,
    pub qp_crf: u8,
    pub keyframe_interval: u32,
}

impl SoftwareRateControlConfig {
    /// Fixed-quality CRF configuration for direct unit construction.
    pub fn crf(qp_crf: u8) -> Self {
        let clamped = if (1..=51).contains(&qp_crf) {
            qp_crf
        } else {
            DEFAULT_QP as u8
        };
        Self {
            mode: RateControlMode::Crf { crf: clamped },
            target_bitrate_kbps: 0,
            max_bitrate_kbps: None,
            qp_crf: clamped,
            keyframe_interval: 60,
        }
    }
}

/// Deterministic per-frame quantizer controller honoring CBR, VBR, CRF, CQP,
/// and Lossless rate-control modes, target bitrate, max-bitrate VBV ceiling,
/// frame rate, and keyframe interval.
#[derive(Clone, Debug)]
pub(crate) struct SoftwareRateController {
    config: SoftwareRateControlConfig,
    base_qp: f64,
    current_qp: f64,
    target_bits_per_frame: f64,
    max_bits_per_frame: Option<f64>,
    vbv_error_bits: f64,
    frames_encoded: u64,
}

impl SoftwareRateController {
    pub(crate) fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        config: SoftwareRateControlConfig,
    ) -> Self {
        let pixels = (width.max(2) as f64) * (height.max(2) as f64);
        let fps_f = if fps.0 > 0 && fps.1 > 0 {
            (f64::from(fps.0) / f64::from(fps.1)).clamp(1.0, 1000.0)
        } else {
            30.0
        };
        let raw_target_kbps = f64::from(config.target_bitrate_kbps.max(1));
        let max_bits_per_frame = config
            .max_bitrate_kbps
            .filter(|&m| m > 0)
            .map(|m| (f64::from(m) * 1000.0 / fps_f).max(64.0));
        let eff_target_kbps = match config.max_bitrate_kbps.filter(|&m| m > 0) {
            Some(m) => raw_target_kbps.min(f64::from(m)),
            None => raw_target_kbps,
        };
        let target_bits_per_frame = (eff_target_kbps * 1000.0 / fps_f).max(64.0);
        let fallback_qp = if (1..=51).contains(&config.qp_crf) {
            f64::from(config.qp_crf)
        } else {
            f64::from(DEFAULT_QP)
        };
        let base_qp = match config.mode {
            RateControlMode::Lossless => 0.0,
            RateControlMode::Cqp { qp } => f64::from(qp.clamp(1, 51)),
            RateControlMode::Crf { crf } => {
                if (1..=51).contains(&crf) {
                    f64::from(crf)
                } else {
                    fallback_qp
                }
            }
            RateControlMode::CrfTenths { crf_tenths } => {
                (f64::from(crf_tenths) / 10.0).clamp(1.0, 51.0)
            }
            RateControlMode::Cbr | RateControlMode::Vbr | RateControlMode::Vbr2Pass => {
                let bpp = target_bits_per_frame / pixels;
                (28.0 - 5.5 * (bpp / 0.12).max(1e-4).log2()).clamp(8.0, 48.0)
            }
        };
        Self {
            config,
            base_qp,
            current_qp: base_qp,
            target_bits_per_frame,
            max_bits_per_frame,
            vbv_error_bits: 0.0,
            frames_encoded: 0,
        }
    }

    pub(crate) fn is_lossless(&self) -> bool {
        self.config.mode == RateControlMode::Lossless
    }

    pub(crate) fn keyframe_interval(&self) -> u32 {
        self.config.keyframe_interval.max(1)
    }

    pub(crate) fn max_bits_per_frame(&self) -> Option<f64> {
        match self.config.mode {
            RateControlMode::Lossless | RateControlMode::Cqp { .. } => None,
            _ => self.max_bits_per_frame,
        }
    }

    /// Select the QP (1..=51, or 0 for lossless) for the upcoming frame.
    pub(crate) fn next_qp(&self, is_keyframe: bool) -> i32 {
        if self.is_lossless() {
            return 0;
        }
        let qp = match self.config.mode {
            RateControlMode::Cqp { .. } => self.base_qp,
            RateControlMode::Crf { .. } | RateControlMode::CrfTenths { .. } => self.current_qp,
            RateControlMode::Cbr | RateControlMode::Vbr | RateControlMode::Vbr2Pass => {
                let kf_bias = if is_keyframe && self.frames_encoded > 0 {
                    -1.0
                } else {
                    0.0
                };
                (self.current_qp + kf_bias).clamp(4.0, 51.0)
            }
            RateControlMode::Lossless => 0.0,
        };
        qp.round().clamp(1.0, 51.0) as i32
    }

    /// Map the current frame's QP onto an AV1/VP9 8-bit `base_q_idx`.
    pub(crate) fn next_q_index(&self, is_keyframe: bool, allow_zero_lossless: bool) -> u8 {
        if self.is_lossless() {
            return if allow_zero_lossless { 0 } else { 1 };
        }
        let qp = self.next_qp(is_keyframe) as u16;
        match self.config.mode {
            RateControlMode::Cqp { .. }
            | RateControlMode::Crf { .. }
            | RateControlMode::CrfTenths { .. } => ((qp * 127) / 63).clamp(4, 110) as u8,
            RateControlMode::Cbr | RateControlMode::Vbr | RateControlMode::Vbr2Pass => {
                ((qp * 220) / 51).clamp(4, 225) as u8
            }
            RateControlMode::Lossless => {
                if allow_zero_lossless {
                    0
                } else {
                    1
                }
            }
        }
    }

    /// Feed back the actual encoded frame size in bytes and the QP that was
    /// required to satisfy any hard `max_bits_per_frame` ceiling.
    pub(crate) fn record_frame_bytes_at_qp(&mut self, bytes: usize, actual_qp: i32) {
        if !matches!(
            self.config.mode,
            RateControlMode::Lossless | RateControlMode::Cqp { .. }
        ) && f64::from(actual_qp) > self.current_qp
        {
            self.current_qp = f64::from(actual_qp).clamp(4.0, 51.0);
        }
        self.record_frame_bytes(bytes);
    }

    /// Feed back the actual encoded frame size in bytes so subsequent frames
    /// converge toward the configured target/max bitrate.
    pub(crate) fn record_frame_bytes(&mut self, bytes: usize) {
        self.frames_encoded = self.frames_encoded.saturating_add(1);
        let bits = (bytes as f64) * 8.0;
        match self.config.mode {
            RateControlMode::Lossless | RateControlMode::Cqp { .. } => {}
            RateControlMode::Crf { .. } | RateControlMode::CrfTenths { .. } => {
                if let Some(max_bits) = self.max_bits_per_frame {
                    if bits > max_bits {
                        let ratio = (bits / max_bits).max(1.0);
                        let delta = (ratio.log2() * 3.0).clamp(0.5, 4.0);
                        self.current_qp = (self.current_qp + delta).clamp(self.base_qp, 51.0);
                    } else if self.current_qp > self.base_qp {
                        self.current_qp = (self.current_qp - 0.5).max(self.base_qp);
                    }
                }
            }
            RateControlMode::Cbr => {
                let err = bits - self.target_bits_per_frame;
                let cap = self.target_bits_per_frame * 4.0;
                self.vbv_error_bits = (self.vbv_error_bits + err).clamp(-cap, cap);
                let ratio = (bits / self.target_bits_per_frame).clamp(0.25, 4.0);
                let prop = ratio.log2() * 2.5;
                let integ = (self.vbv_error_bits / self.target_bits_per_frame) * 0.75;
                let mut step = (prop + integ).clamp(-4.0, 4.0);
                if let Some(max_bits) = self.max_bits_per_frame {
                    if bits > max_bits {
                        step = step.max(((bits / max_bits).log2() * 3.0).clamp(1.0, 5.0));
                    }
                }
                self.current_qp = (self.current_qp + step).clamp(4.0, 51.0);
            }
            RateControlMode::Vbr | RateControlMode::Vbr2Pass => {
                let err = bits - self.target_bits_per_frame;
                let cap = self.target_bits_per_frame * 8.0;
                self.vbv_error_bits = (self.vbv_error_bits + err).clamp(-cap, cap);
                let ratio = (bits / self.target_bits_per_frame).clamp(0.25, 4.0);
                let mut step = (ratio.log2() * 1.5
                    + (self.vbv_error_bits / self.target_bits_per_frame) * 0.35)
                    .clamp(-2.5, 2.5);
                if let Some(max_bits) = self.max_bits_per_frame {
                    if bits > max_bits {
                        step = step.max(((bits / max_bits).log2() * 3.0).clamp(1.0, 5.0));
                    }
                }
                self.current_qp = (self.current_qp + step).clamp(4.0, 51.0);
            }
        }
    }
}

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

/// Cached inverse transform matrices `(inv, inv_transposed)` for 16x16 and 8x8.
struct InvMatrices {
    inv16: [i64; 256],
    inv16_t: [i64; 256],
    inv8: [i64; 64],
    inv8_t: [i64; 64],
}

fn decoder_matrices() -> &'static InvMatrices {
    static CACHE: OnceLock<InvMatrices> = OnceLock::new();
    CACHE.get_or_init(|| {
        let v16 = inverse_at_scale(16);
        let v8 = inverse_at_scale(8);
        let mut inv16 = [0i64; 256];
        let mut inv16_t = [0i64; 256];
        for r in 0..16 {
            for c in 0..16 {
                let val = v16[r * 16 + c];
                inv16[r * 16 + c] = val;
                inv16_t[c * 16 + r] = val;
            }
        }
        let mut inv8 = [0i64; 64];
        let mut inv8_t = [0i64; 64];
        for r in 0..8 {
            for c in 0..8 {
                let val = v8[r * 8 + c];
                inv8[r * 8 + c] = val;
                inv8_t[c * 8 + r] = val;
            }
        }
        InvMatrices {
            inv16,
            inv16_t,
            inv8,
            inv8_t,
        }
    })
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

/// Stack-allocated 16x16 forward transform matching the decoder's synthesis.
fn fdct2d_16(residual: &[i32; 256]) -> [i32; 256] {
    let mats = decoder_matrices();
    let inv = &mats.inv16;
    let inv_t = &mats.inv16_t;
    let mut first = [0i64; 256];
    for i in 0..16 {
        let row_inv_t = &inv_t[i * 16..i * 16 + 16];
        let row_first = &mut first[i * 16..i * 16 + 16];
        for k in 0..16 {
            let factor = row_inv_t[k];
            let res_row = &residual[k * 16..k * 16 + 16];
            for j in 0..16 {
                row_first[j] += factor * i64::from(res_row[j]);
            }
        }
    }
    let mut out = [0i32; 256];
    for i in 0..16 {
        let row_first = &first[i * 16..i * 16 + 16];
        let mut acc_row = [0i64; 16];
        for k in 0..16 {
            let f = row_first[k];
            let inv_row = &inv[k * 16..k * 16 + 16];
            for j in 0..16 {
                acc_row[j] += f * inv_row[j];
            }
        }
        let out_row = &mut out[i * 16..i * 16 + 16];
        for j in 0..16 {
            out_row[j] = ((acc_row[j] + (1i64 << 15)) >> 16) as i32;
        }
    }
    out
}

/// Stack-allocated 8x8 forward transform matching the decoder's synthesis.
fn fdct2d_8(residual: &[i32; 64]) -> [i32; 64] {
    let mats = decoder_matrices();
    let inv = &mats.inv8;
    let inv_t = &mats.inv8_t;
    let mut first = [0i64; 64];
    for i in 0..8 {
        let row_inv_t = &inv_t[i * 8..i * 8 + 8];
        let row_first = &mut first[i * 8..i * 8 + 8];
        for k in 0..8 {
            let factor = row_inv_t[k];
            let res_row = &residual[k * 8..k * 8 + 8];
            for j in 0..8 {
                row_first[j] += factor * i64::from(res_row[j]);
            }
        }
    }
    let mut out = [0i32; 64];
    for i in 0..8 {
        let row_first = &first[i * 8..i * 8 + 8];
        let mut acc_row = [0i64; 8];
        for k in 0..8 {
            let f = row_first[k];
            let inv_row = &inv[k * 8..k * 8 + 8];
            for j in 0..8 {
                acc_row[j] += f * inv_row[j];
            }
        }
        let out_row = &mut out[i * 8..i * 8 + 8];
        for j in 0..8 {
            out_row[j] = ((acc_row[j] + (1i64 << 15)) >> 16) as i32;
        }
    }
    out
}

/// Precomputed quantizer/dequantizer constants for one `(qp, log2_tb)` pair.
#[derive(Clone, Copy)]
struct QuantParams {
    bd_shift: u32,
    bd_add: i64,
    denom_gain: i64,
    half: i64,
    scale_16: i64,
    qp_div: i32,
}

impl QuantParams {
    fn new(qp: i32, log2_tb: usize) -> Self {
        let n = 1usize << log2_tb;
        let gain = 32i64 * ((n * n) as i64);
        let scale_m = i64::from(LEVEL_SCALE[qp.rem_euclid(6) as usize]);
        let qp_div = qp.div_euclid(6);
        let denom = (16i64 * scale_m) << qp_div;
        let denom_gain = denom * gain;
        let bd_shift = (log2_tb + 3) as u32;
        Self {
            bd_shift,
            bd_add: 1i64 << (bd_shift - 1),
            denom_gain,
            half: denom_gain / 2,
            scale_16: 16 * scale_m,
            qp_div,
        }
    }

    #[inline]
    fn quantize_and_dequant(&self, coeff: i32) -> (i16, i16) {
        let num = (coeff.unsigned_abs() as i64) << self.bd_shift;
        let mag = (num + self.half) / self.denom_gain;
        let level = if coeff < 0 { -mag } else { mag };
        let scaled = (((level * self.scale_16) << self.qp_div) + self.bd_add) >> self.bd_shift;
        (level as i16, scaled.clamp(-32768, 32767) as i16)
    }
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
    luma_levels: [i16; 256],
    cb_levels: [i16; 64],
    cr_levels: [i16; 64],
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
    luma_quant: QuantParams,
    chroma_quant: QuantParams,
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
            let mut spins = 0u32;
            while wf.row_progress[row - 1].load(Ordering::Acquire) < need {
                if spins < 64 {
                    std::hint::spin_loop();
                    spins += 1;
                } else {
                    std::thread::yield_now();
                }
            }
        }
        let decision = encode_ctu(cx, row, prev_mode, wf);
        prev_mode = decision.luma_mode;
        decisions.push(decision);
        wf.row_progress[row].fetch_add(1, Ordering::Release);
    }
    decisions
}

/// Analyse one coding tree block: fast prediction-SAD mode selection over all
/// 35 luma modes and 5 chroma candidates, followed by a single forward DCT,
/// quantization, inverse transform, and bit-exact reconstruction write-back.
fn encode_ctu(cx: usize, row: usize, prev_mode: u8, wf: &Wavefront) -> CtuDecision {
    let x0 = cx * 16;
    let y0 = row * 16;
    let coded_w = wf.coded_w;
    let coded_h = wf.coded_h;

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

    let mpm: [u8; 3] = if prev_mode <= 1 { [0, 1, 26] } else { [prev_mode, 1, 0] };

    let rec_y: &mut [u16] =
        unsafe { std::slice::from_raw_parts_mut(wf.rec_y.0, coded_w * coded_h) };

    let mut best_sad = u32::MAX;
    let mut best_mode = 0u8;
    let mut best_pred = [0u16; 256];

    for mode in 0u8..=34 {
        intra_predict_block(
            rec_y, coded_w, coded_w, coded_h, x0, y0, 4, mode, true, false, &avail_luma,
        );
        let mut sad = 0u32;
        for j in 0..16 {
            let off = (y0 + j) * coded_w + x0;
            let src_row = &wf.src_y[off..off + 16];
            let pred_row = &rec_y[off..off + 16];
            for i in 0..16 {
                sad += u32::from(src_row[i].abs_diff(pred_row[i] as u8));
            }
            if sad >= best_sad {
                break;
            }
        }
        if sad < best_sad {
            best_sad = sad;
            best_mode = mode;
            for j in 0..16 {
                let off = (y0 + j) * coded_w + x0;
                best_pred[j * 16..j * 16 + 16].copy_from_slice(&rec_y[off..off + 16]);
            }
            if best_sad == 0 {
                break;
            }
        }
    }

    let mut residual = [0i32; 256];
    for j in 0..16 {
        let off = (y0 + j) * coded_w + x0;
        let src_row = &wf.src_y[off..off + 16];
        let pred_row = &best_pred[j * 16..j * 16 + 16];
        let res_row = &mut residual[j * 16..j * 16 + 16];
        for i in 0..16 {
            res_row[i] = i32::from(src_row[i]) - i32::from(pred_row[i]);
        }
    }
    let coeffs = fdct2d_16(&residual);
    let mut best_levels = [0i16; 256];
    let mut deq = [0i16; 256];
    let mut cbf_luma = false;
    for k in 0..256 {
        let (lvl, dq) = wf.luma_quant.quantize_and_dequant(coeffs[k]);
        best_levels[k] = lvl;
        deq[k] = dq;
        cbf_luma |= lvl != 0;
    }
    if cbf_luma {
        inverse_transform_2d(&mut deq, 4, false, false, 8);
        for j in 0..16 {
            let off = (y0 + j) * coded_w + x0;
            let dst_row = &mut rec_y[off..off + 16];
            let pred_row = &best_pred[j * 16..j * 16 + 16];
            let dq_row = &deq[j * 16..j * 16 + 16];
            for i in 0..16 {
                dst_row[i] = (i32::from(pred_row[i]) + i32::from(dq_row[i])).clamp(0, 255) as u16;
            }
        }
    } else {
        for j in 0..16 {
            let off = (y0 + j) * coded_w + x0;
            rec_y[off..off + 16].copy_from_slice(&best_pred[j * 16..j * 16 + 16]);
        }
    }

    // Chroma: the DM candidate plus the four explicit candidates, evaluated by
    // combined U+V prediction SAD, then transformed once for the winner.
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
    let mut best_u_pred = [0u16; 64];
    let mut best_v_pred = [0u16; 64];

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
        let mut sad = 0u32;
        for j in 0..8 {
            let off = (cy0 + j) * coded_cw + cx0;
            for i in 0..8 {
                sad += u32::from(wf.src_u[off + i].abs_diff(rec_u[off + i] as u8));
                sad += u32::from(wf.src_v[off + i].abs_diff(rec_v[off + i] as u8));
            }
            if sad >= best_chroma_sad {
                break;
            }
        }
        if sad < best_chroma_sad {
            best_chroma_sad = sad;
            best_chroma_bin = chroma_bin;
            best_chroma_idx = chroma_idx;
            for j in 0..8 {
                let off = (cy0 + j) * coded_cw + cx0;
                best_u_pred[j * 8..j * 8 + 8].copy_from_slice(&rec_u[off..off + 8]);
                best_v_pred[j * 8..j * 8 + 8].copy_from_slice(&rec_v[off..off + 8]);
            }
            if best_chroma_sad == 0 {
                break;
            }
        }
    }

    let mut u_res = [0i32; 64];
    let mut v_res = [0i32; 64];
    for j in 0..8 {
        let off = (cy0 + j) * coded_cw + cx0;
        for i in 0..8 {
            u_res[j * 8 + i] = i32::from(wf.src_u[off + i]) - i32::from(best_u_pred[j * 8 + i]);
            v_res[j * 8 + i] = i32::from(wf.src_v[off + i]) - i32::from(best_v_pred[j * 8 + i]);
        }
    }
    let cu = fdct2d_8(&u_res);
    let cv = fdct2d_8(&v_res);
    let mut best_cb_levels = [0i16; 64];
    let mut best_cr_levels = [0i16; 64];
    let mut du = [0i16; 64];
    let mut dv = [0i16; 64];
    let mut cbf_cb = false;
    let mut cbf_cr = false;
    for k in 0..64 {
        let (lu, dqu) = wf.chroma_quant.quantize_and_dequant(cu[k]);
        best_cb_levels[k] = lu;
        du[k] = dqu;
        cbf_cb |= lu != 0;
        let (lv, dqv) = wf.chroma_quant.quantize_and_dequant(cv[k]);
        best_cr_levels[k] = lv;
        dv[k] = dqv;
        cbf_cr |= lv != 0;
    }
    if cbf_cb {
        inverse_transform_2d(&mut du, 3, false, false, 8);
        for j in 0..8 {
            let off = (cy0 + j) * coded_cw + cx0;
            for i in 0..8 {
                rec_u[off + i] =
                    (i32::from(best_u_pred[j * 8 + i]) + i32::from(du[j * 8 + i])).clamp(0, 255)
                        as u16;
            }
        }
    } else {
        for j in 0..8 {
            let off = (cy0 + j) * coded_cw + cx0;
            rec_u[off..off + 8].copy_from_slice(&best_u_pred[j * 8..j * 8 + 8]);
        }
    }
    if cbf_cr {
        inverse_transform_2d(&mut dv, 3, false, false, 8);
        for j in 0..8 {
            let off = (cy0 + j) * coded_cw + cx0;
            for i in 0..8 {
                rec_v[off + i] =
                    (i32::from(best_v_pred[j * 8 + i]) + i32::from(dv[j * 8 + i])).clamp(0, 255)
                        as u16;
            }
        }
    } else {
        for j in 0..8 {
            let off = (cy0 + j) * coded_cw + cx0;
            rec_v[off..off + 8].copy_from_slice(&best_v_pred[j * 8..j * 8 + 8]);
        }
    }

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
        cbf_luma,
        cbf_cb,
        cbf_cr,
        luma_levels: best_levels,
        cb_levels: best_cb_levels,
        cr_levels: best_cr_levels,
    }
}

struct ScanTables {
    pos16: [usize; 256],
    pos8: [usize; 64],
}

fn scan_tables() -> &'static ScanTables {
    static CACHE: OnceLock<ScanTables> = OnceLock::new();
    CACHE.get_or_init(|| {
        let build = |n: usize, scan_x: &[u8], scan_y: &[u8]| -> Vec<usize> {
            let cg_dim = n >> 2;
            let num_cgs = cg_dim * cg_dim;
            let mut cg_of = vec![0usize; num_cgs];
            for sub in 0..num_cgs {
                cg_of[usize::from(scan_y[sub]) * cg_dim + usize::from(scan_x[sub])] = sub;
            }
            let mut incg_of = [0usize; 16];
            for p in 0..16 {
                incg_of[usize::from(DIAG_SCAN_4X4_Y[p]) * 4 + usize::from(DIAG_SCAN_4X4_X[p])] = p;
            }
            let mut pos_of = vec![0usize; n * n];
            for y in 0..n {
                for x in 0..n {
                    pos_of[y * n + x] =
                        cg_of[(y >> 2) * cg_dim + (x >> 2)] * 16 + incg_of[(y & 3) * 4 + (x & 3)];
                }
            }
            pos_of
        };
        let p16 = build(16, &DIAG_SCAN_4X4_X, &DIAG_SCAN_4X4_Y);
        let p8 = build(8, &DIAG_SCAN_2X2_X, &DIAG_SCAN_2X2_Y);
        let mut pos16 = [0usize; 256];
        pos16.copy_from_slice(&p16);
        let mut pos8 = [0usize; 64];
        pos8.copy_from_slice(&p8);
        ScanTables { pos16, pos8 }
    })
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

    let tables = scan_tables();
    let (scan_x, scan_y, pos_of): (&[u8], &[u8], &[usize]) = if cg_dim == 4 {
        (&DIAG_SCAN_4X4_X, &DIAG_SCAN_4X4_Y, &tables.pos16)
    } else {
        (&DIAG_SCAN_2X2_X, &DIAG_SCAN_2X2_Y, &tables.pos8)
    };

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

/// A pure-Rust ITU-T H.265 software encoder for one picture geometry.
///
/// The encoder codes 8-bit 4:2:0 YCbCr pictures into length-prefixed `hvc1`
/// samples: keyframes (first frame, configured `keyframe_interval` cadence,
/// and forced-keyframe requests) are coded as `IDR_W_RADL` (NAL type 19),
/// while non-keyframe pictures within a GOP are coded as `TRAIL_R` (NAL type 1)
/// intra slices with monotonically advancing `slice_pic_order_cnt_lsb`. It
/// honors configured rate-control modes (CBR, VBR, CRF, CQP) via per-frame
/// adaptive `slice_qp_delta` and runs row-parallel wavefront analysis across
/// the supplied `ComputeTopology`.
pub struct HevcSoftwareEncoder {
    width: usize,
    height: usize,
    coded_w: usize,
    coded_h: usize,
    rate_control: SoftwareRateController,
    last_qp: i32,
    frame_index: u64,
    frames_since_keyframe: u64,
    poc_in_gop: u32,
    last_was_keyframe: bool,
    vps: Vec<u8>,
    sps: Vec<u8>,
    pps: Vec<u8>,
    hvcc: Vec<u8>,
    last_frame: Option<Vec<u8>>,
    last_rec: Option<(Vec<u8>, Vec<u8>, Vec<u8>)>,
    topology: ComputeTopology,
}

impl HevcSoftwareEncoder {
    /// Build a software HEVC encoder using CRF rate control at `qp_crf`.
    pub fn new(
        width: usize,
        height: usize,
        fps: (u32, u32),
        qp_crf: u8,
        topology: &ComputeTopology,
    ) -> Self {
        Self::with_rate_control(
            width,
            height,
            fps,
            SoftwareRateControlConfig::crf(qp_crf),
            topology,
        )
        .expect("valid default HEVC encoder configuration")
    }

    /// Build a software HEVC encoder honoring the complete rate-control surface
    /// (mode, target bitrate, max bitrate, QP/CRF, and keyframe interval).
    pub fn with_rate_control(
        width: usize,
        height: usize,
        fps: (u32, u32),
        rc_config: SoftwareRateControlConfig,
        topology: &ComputeTopology,
    ) -> Result<Self, String> {
        if width < 2 || height < 2 {
            return Err(format!(
                "HEVC software encoder requires dimensions >= 2x2 (got {width}x{height})"
            ));
        }
        let coded_w = width.div_ceil(16) * 16;
        let coded_h = height.div_ceil(16) * 16;
        let rate_control = SoftwareRateController::new(width, height, fps, rc_config);
        let initial_qp = rate_control.next_qp(true).clamp(1, 51);
        let vps = build_vps();
        let sps = build_sps(coded_w, coded_h, width, height, fps);
        let pps = build_pps();
        let hvcc = build_hvcc_from_parameter_sets(&vps, &sps, &pps, 4)?;
        Ok(Self {
            width,
            height,
            coded_w,
            coded_h,
            rate_control,
            last_qp: initial_qp,
            frame_index: 0,
            frames_since_keyframe: 0,
            poc_in_gop: 0,
            last_was_keyframe: false,
            vps,
            sps,
            pps,
            hvcc,
            last_frame: None,
            last_rec: None,
            topology: topology.clone(),
        })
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

    /// The quantizer parameter used for the most recently encoded frame.
    pub fn last_qp(&self) -> i32 {
        self.last_qp
    }

    /// The configured keyframe interval in frames (>= 1).
    pub fn keyframe_interval(&self) -> u32 {
        self.rate_control.keyframe_interval()
    }

    /// Whether the most recently produced frame was an IDR keyframe.
    pub fn last_was_keyframe(&self) -> bool {
        self.last_was_keyframe
    }

    /// The most recent picture's reconstruction planes at coded resolution.
    pub fn last_reconstruction(&self) -> Option<(&[u8], &[u8], &[u8])> {
        self.last_rec
            .as_ref()
            .map(|(y, u, v)| (y.as_slice(), u.as_slice(), v.as_slice()))
    }

    /// The most recent sample this encoder produced.
    pub fn last_frame(&self) -> Option<&[u8]> {
        self.last_frame.as_deref()
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into a length-prefixed `hvc1`
    /// sample, honoring `force_keyframe`, the configured `keyframe_interval`,
    /// input validation, and rate-control feedback. Returns `(sample, is_keyframe)`.
    pub fn encode_frame(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        force_keyframe: bool,
    ) -> Result<(Vec<u8>, bool), String> {
        let interval = u64::from(self.rate_control.keyframe_interval());
        let is_keyframe = force_keyframe
            || self.frame_index == 0
            || self.frames_since_keyframe >= interval;
        let sample = self.encode_picture_checked(y, u, v, is_keyframe)?;
        Ok((sample, is_keyframe))
    }

    /// Encode a duplicate frame holding the most recent reconstructed picture
    /// while advancing POC and honoring the configured keyframe cadence.
    pub fn encode_duplicate_frame(&mut self) -> Result<(Vec<u8>, bool), String> {
        let Some((rec_y, rec_u, rec_v)) = self.last_rec.as_ref() else {
            return Err("No encoded HEVC picture available to hold".into());
        };
        let width = self.width;
        let height = self.height;
        let coded_w = self.coded_w;
        let cw = width / 2;
        let ch = height / 2;
        let coded_cw = coded_w / 2;
        let mut y = Vec::with_capacity(width * height);
        for row in 0..height {
            y.extend_from_slice(&rec_y[row * coded_w..row * coded_w + width]);
        }
        let mut u = Vec::with_capacity(cw * ch);
        let mut v = Vec::with_capacity(cw * ch);
        for row in 0..ch {
            u.extend_from_slice(&rec_u[row * coded_cw..row * coded_cw + cw]);
            v.extend_from_slice(&rec_v[row * coded_cw..row * coded_cw + cw]);
        }
        self.encode_frame(&y, &u, &v, false)
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into an `hvc1` IDR sample, returning
    /// an error on invalid plane sizes instead of panicking or returning empty bytes.
    pub fn encode_keyframe_checked(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
    ) -> Result<Vec<u8>, String> {
        self.encode_frame(y, u, v, true).map(|(sample, _)| sample)
    }

    /// Encode pre-padded YCbCr planes at a specific `frame_qp`, returning the
    /// length-prefixed `hvc1` sample and reconstructed coded planes.
    fn encode_coded_planes_at_qp(
        &self,
        src_y: &[u8],
        src_u: &[u8],
        src_v: &[u8],
        frame_qp: i32,
        is_keyframe: bool,
        poc_lsb: u32,
    ) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
        let coded_w = self.coded_w;
        let coded_h = self.coded_h;
        let coded_cw = coded_w / 2;
        let coded_ch = coded_h / 2;
        let ctb_w = coded_w / 16;
        let ctb_h = coded_h / 16;
        let qp_chroma = map_chroma_qp_420(frame_qp);

        let mut rec_y = vec![0u16; coded_w * coded_h];
        let mut rec_u = vec![128u16; coded_cw * coded_ch];
        let mut rec_v = vec![128u16; coded_cw * coded_ch];
        let row_progress: Vec<AtomicUsize> =
            (0..ctb_h).map(|_| AtomicUsize::new(0)).collect();
        let wf = Wavefront {
            src_y,
            src_u,
            src_v,
            rec_y: SyncPtr(rec_y.as_mut_ptr()),
            rec_u: SyncPtr(rec_u.as_mut_ptr()),
            rec_v: SyncPtr(rec_v.as_mut_ptr()),
            coded_w,
            coded_h,
            coded_cw,
            coded_ch,
            ctb_w,
            luma_quant: QuantParams::new(frame_qp, 4),
            chroma_quant: QuantParams::new(qp_chroma, 3),
            row_progress: &row_progress,
        };

        let jobs: Vec<usize> = (0..ctb_h).collect();
        let (row_decisions, _receipt) =
            parallel_map(&self.topology, "hevc_intra_analysis", &jobs, |&row| {
                encode_row(row, &wf)
            });
        let decisions: Vec<CtuDecision> = row_decisions.into_iter().flatten().collect();

        let cabac = encode_slice_cabac(&decisions, frame_qp, ctb_w * ctb_h);

        let mut b = EncBitWriter::new();
        b.bit(true); // first_slice_segment_in_pic_flag
        if is_keyframe {
            b.bit(false); // no_output_of_prior_pics_flag (IRAP only)
        }
        b.ue(0); // slice_pic_parameter_set_id
        b.ue(2); // slice_type = I
        if !is_keyframe {
            // Non-IDR slice header fields per ITU-T H.265 Clause 7.3.6.1 for
            // log2_max_pic_order_cnt_lsb_minus4 == 0 and num_short_term_ref_pic_sets == 0.
            b.bits(4, u64::from(poc_lsb & 0x0F)); // slice_pic_order_cnt_lsb
            b.bit(false); // short_term_ref_pic_set_sps_flag
            b.ue(0); // num_negative_pics
            b.ue(0); // num_positive_pics
        }
        b.se(frame_qp - 26); // slice_qp_delta
        b.byte_align_one();
        b.bytes.extend_from_slice(&cabac);
        let nal_unit_type = if is_keyframe { 19 } else { 1 };
        let nal = wrap_nal(nal_unit_type, &b.bytes);

        let mut sample = Vec::with_capacity(4 + nal.len());
        sample.extend_from_slice(&(nal.len() as u32).to_be_bytes());
        sample.extend_from_slice(&nal);

        (
            sample,
            rec_y.iter().map(|&v| v as u8).collect(),
            rec_u.iter().map(|&v| v as u8).collect(),
            rec_v.iter().map(|&v| v as u8).collect(),
        )
    }

    fn encode_picture_checked(
        &mut self,
        y: &[u8],
        u: &[u8],
        v: &[u8],
        is_keyframe: bool,
    ) -> Result<Vec<u8>, String> {
        let width = self.width;
        let height = self.height;
        let cw = width / 2;
        let ch = height / 2;
        let expected_y = width
            .checked_mul(height)
            .ok_or_else(|| "HEVC luma plane size overflow".to_string())?;
        let expected_c = cw
            .checked_mul(ch)
            .ok_or_else(|| "HEVC chroma plane size overflow".to_string())?;
        if y.len() < expected_y || u.len() < expected_c || v.len() < expected_c {
            return Err(format!(
                "HEVC software encoder plane size mismatch for {width}x{height}: got Y={}, U={}, V={} (need >= {expected_y}/{expected_c}/{expected_c})",
                y.len(),
                u.len(),
                v.len()
            ));
        }

        let coded_w = self.coded_w;
        let coded_h = self.coded_h;
        let coded_cw = coded_w / 2;
        let coded_ch = coded_h / 2;

        // Edge-pad the source planes to whole coding tree blocks.
        let mut src_y = vec![0u8; coded_w * coded_h];
        for py in 0..coded_h {
            let sy = py.min(height - 1);
            let row = &y[sy * width..sy * width + width];
            let dst = &mut src_y[py * coded_w..py * coded_w + coded_w];
            dst[..width].copy_from_slice(row);
            let edge = row[width - 1];
            for px in width..coded_w {
                dst[px] = edge;
            }
        }
        let mut src_u = vec![128u8; coded_cw * coded_ch];
        let mut src_v = vec![128u8; coded_cw * coded_ch];
        for py in 0..coded_ch {
            let sy = py.min(ch - 1);
            let urow = &u[sy * cw..sy * cw + cw];
            let vrow = &v[sy * cw..sy * cw + cw];
            let udst = &mut src_u[py * coded_cw..py * coded_cw + coded_cw];
            let vdst = &mut src_v[py * coded_cw..py * coded_cw + coded_cw];
            udst[..cw].copy_from_slice(urow);
            vdst[..cw].copy_from_slice(vrow);
            let uedge = urow[cw - 1];
            let vedge = vrow[cw - 1];
            for px in cw..coded_cw {
                udst[px] = uedge;
                vdst[px] = vedge;
            }
        }

        let poc_lsb = if is_keyframe { 0 } else { self.poc_in_gop & 0x0F };
        let mut frame_qp = self.rate_control.next_qp(is_keyframe).clamp(1, 51);
        let (mut sample, mut rec_y, mut rec_u, mut rec_v) = self.encode_coded_planes_at_qp(
            &src_y,
            &src_u,
            &src_v,
            frame_qp,
            is_keyframe,
            poc_lsb,
        );

        if let Some(max_bits) = self.rate_control.max_bits_per_frame() {
            if ((sample.len() as f64) * 8.0) > max_bits && frame_qp < 51 {
                let mut lo = (frame_qp + 1).min(51);
                let mut hi = 51i32;
                let mut best: Option<(i32, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> = None;
                let mut highest_tried: Option<(i32, Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>)> = None;
                while lo <= hi {
                    let mid = lo + (hi - lo) / 2;
                    let (cand_s, cand_y, cand_u, cand_v) = self.encode_coded_planes_at_qp(
                        &src_y,
                        &src_u,
                        &src_v,
                        mid,
                        is_keyframe,
                        poc_lsb,
                    );
                    let cand_bits = (cand_s.len() as f64) * 8.0;
                    if cand_bits <= max_bits {
                        best = Some((mid, cand_s, cand_y, cand_u, cand_v));
                        if mid == lo {
                            break;
                        }
                        hi = mid - 1;
                    } else {
                        if highest_tried.as_ref().is_none_or(|(q, ..)| mid > *q) {
                            highest_tried = Some((mid, cand_s, cand_y, cand_u, cand_v));
                        }
                        if mid == 51 {
                            break;
                        }
                        lo = mid + 1;
                    }
                }
                if let Some((qp, s, ry, ru, rv)) = best.or(highest_tried) {
                    frame_qp = qp;
                    sample = s;
                    rec_y = ry;
                    rec_u = ru;
                    rec_v = rv;
                }
            }
        }

        self.rate_control
            .record_frame_bytes_at_qp(sample.len(), frame_qp);
        self.last_qp = frame_qp;
        self.frame_index = self.frame_index.saturating_add(1);
        if is_keyframe {
            self.frames_since_keyframe = 1;
            self.poc_in_gop = 1;
        } else {
            self.frames_since_keyframe = self.frames_since_keyframe.saturating_add(1);
            self.poc_in_gop = self.poc_in_gop.wrapping_add(1);
        }
        self.last_was_keyframe = is_keyframe;
        self.last_frame = Some(sample.clone());
        self.last_rec = Some((rec_y, rec_u, rec_v));
        Ok(sample)
    }

    /// Encode one 8-bit 4:2:0 YCbCr picture into an `hvc1` IDR sample.
    pub fn encode_keyframe(&mut self, y: &[u8], u: &[u8], v: &[u8]) -> Vec<u8> {
        self.encode_keyframe_checked(y, u, v)
            .expect("valid YUV420p plane slices for HEVC keyframe")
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
        let encoder = HevcSoftwareEncoder::new(64, 48, (30, 1), 26, &topology);
        assert_eq!(encoder.vps()[0] >> 1, VIDEO_PARAMETER_SET);
        assert_eq!(encoder.sps()[0] >> 1, SEQUENCE_PARAMETER_SET);
        assert_eq!(encoder.pps()[0] >> 1, PICTURE_PARAMETER_SET);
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
        let mut encoder = HevcSoftwareEncoder::new(64, 48, (30, 1), 26, &topology);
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

        let (rec_y, rec_u, rec_v) = encoder.last_reconstruction().expect("the reconstruction");
        assert_eq!(frame.y, rec_y);
        assert_eq!(frame.u, rec_u);
        assert_eq!(frame.v, rec_v);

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
        let mut encoder = HevcSoftwareEncoder::new(96, 64, (25, 1), 38, &topology);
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
        let mut first = HevcSoftwareEncoder::new(64, 48, (30, 1), 26, &topology);
        let mut second = HevcSoftwareEncoder::new(64, 48, (30, 1), 26, &topology);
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
        let mut flat = HevcSoftwareEncoder::new(64, 48, (30, 1), 26, &topology);
        let flat_sample = flat.encode_keyframe(&vec![128u8; 64 * 48], &u, &v);
        let (y, _, _) = test_picture(64, 48);
        let mut textured = HevcSoftwareEncoder::new(64, 48, (30, 1), 26, &topology);
        let textured_sample = textured.encode_keyframe(&y, &u, &v);
        assert!(
            textured_sample.len() > flat_sample.len(),
            "the textured picture must carry more coded data"
        );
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

    #[test]
    fn rate_control_bitrate_and_error_propagation_are_honored() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = test_picture(96, 64);

        let mut low_br = HevcSoftwareEncoder::with_rate_control(
            96,
            64,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Cbr,
                target_bitrate_kbps: 40,
                max_bitrate_kbps: Some(60),
                qp_crf: 26,
                keyframe_interval: 30,
            },
            &topology,
        )
        .expect("low bitrate encoder");
        let mut high_br = HevcSoftwareEncoder::with_rate_control(
            96,
            64,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Cbr,
                target_bitrate_kbps: 1_500,
                max_bitrate_kbps: Some(2_000),
                qp_crf: 26,
                keyframe_interval: 30,
            },
            &topology,
        )
        .expect("high bitrate encoder");

        let mut low_total = 0usize;
        let mut high_total = 0usize;
        for _ in 0..6 {
            low_total += low_br.encode_frame(&y, &u, &v, false).unwrap().0.len();
            high_total += high_br.encode_frame(&y, &u, &v, false).unwrap().0.len();
        }
        assert!(
            high_total > low_total,
            "higher target bitrate must produce larger HEVC stream ({high_total} vs {low_total})"
        );
        assert!(
            low_br.last_qp() > high_br.last_qp(),
            "lower target bitrate must drive a higher QP ({} vs {})",
            low_br.last_qp(),
            high_br.last_qp()
        );

        // Short plane slices must return an explicit error rather than panicking or returning empty bytes.
        let err = low_br.encode_frame(&y[..16], &u, &v, false);
        assert!(err.is_err(), "short luma plane must fail truthfully");
    }

    #[test]
    fn live_throughput_codes_15_frames_well_under_realtime_budget() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = test_picture(96, 64);
        let mut enc = HevcSoftwareEncoder::new(96, 64, (30, 1), 26, &topology);
        let start = std::time::Instant::now();
        let mut samples = Vec::with_capacity(15);
        for _ in 0..15 {
            samples.push(enc.encode_frame(&y, &u, &v, false).unwrap().0);
        }
        let elapsed = start.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(3),
            "15 frames of 96x64 HEVC took {:?}, too slow for live recording",
            elapsed
        );
        let (_w, _h, frames) =
            crate::hevc_root::hevc::dec::decode_hvcc_samples_yuv420p(&enc.hvcc(), &samples)
                .expect("all 15 samples decode");
        assert_eq!(frames.len(), 15);
    }

    fn first_nal_type(sample: &[u8]) -> u8 {
        assert!(sample.len() >= 6, "hvc1 sample too short");
        (sample[4] >> 1) & 0x3F
    }

    #[test]
    fn keyframe_interval_and_forced_keyframes_are_honored_and_decode_cleanly() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (w, h) = (32usize, 32usize);
        let mut enc = HevcSoftwareEncoder::with_rate_control(
            w,
            h,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Crf { crf: 26 },
                target_bitrate_kbps: 0,
                max_bitrate_kbps: None,
                qp_crf: 26,
                keyframe_interval: 4,
            },
            &topology,
        )
        .expect("HEVC encoder with keyframe_interval=4");
        assert_eq!(enc.keyframe_interval(), 4);

        let mut samples = Vec::new();
        let mut expected_recons = Vec::new();
        let mut flags = Vec::new();
        let mut nal_types = Vec::new();
        for idx in 0..10usize {
            let (mut y, u, v) = test_picture(w, h);
            for p in &mut y {
                *p = p.wrapping_add((idx * 17) as u8);
            }
            // Force a mid-GOP keyframe on frame 2; GOP must reset so next periodic IDR is frame 6.
            let force = idx == 2;
            let (sample, is_kf) = enc
                .encode_frame(&y, &u, &v, force)
                .expect("encode frame");
            assert_eq!(enc.last_was_keyframe(), is_kf);
            nal_types.push(first_nal_type(&sample));
            flags.push(is_kf);
            let (ry, ru, rv) = enc.last_reconstruction().expect("reconstruction");
            expected_recons.push((ry.to_vec(), ru.to_vec(), rv.to_vec()));
            samples.push(sample);

            // A rejected plane-size error mid-stream must not perturb GOP counters.
            if idx == 4 {
                assert!(enc.encode_frame(&y[..8], &u, &v, false).is_err());
            }
        }

        assert_eq!(
            flags,
            vec![true, false, true, false, false, false, true, false, false, false],
            "HEVC must emit IDR on frame 0, forced frame 2, and periodic frame 6"
        );
        assert_eq!(
            nal_types,
            vec![19, 1, 19, 1, 1, 1, 19, 1, 1, 1],
            "keyframes must use IDR_W_RADL (19) and non-keyframes must use TRAIL_R (1)"
        );

        let (_dw, _dh, decoded) =
            crate::hevc_root::hevc::dec::decode_hvcc_samples_yuv420p(&enc.hvcc(), &samples)
                .expect("mixed IDR + TRAIL_R stream must decode cleanly");
        assert_eq!(decoded.len(), samples.len());
        for (idx, (frame, (ry, ru, rv))) in decoded.iter().zip(expected_recons.iter()).enumerate() {
            assert_eq!((frame.width, frame.height), (w, h));
            assert_eq!(&frame.y, ry, "luma mismatch at frame {idx}");
            assert_eq!(&frame.u, ru, "Cb mismatch at frame {idx}");
            assert_eq!(&frame.v, rv, "Cr mismatch at frame {idx}");
        }

        // Duplicate frame encoding must advance POC and follow the active GOP interval.
        // Currently frames_since_keyframe == 4 (frames 6,7,8,9), so the next duplicate frame is IDR,
        // and the one after that is non-IDR TRAIL_R.
        let (dup_idr, dup_idr_kf) = enc.encode_duplicate_frame().expect("duplicate IDR");
        assert!(dup_idr_kf);
        assert_eq!(first_nal_type(&dup_idr), 19);
        let (dup_trail, dup_trail_kf) = enc.encode_duplicate_frame().expect("duplicate TRAIL_R");
        assert!(!dup_trail_kf);
        assert_eq!(first_nal_type(&dup_trail), 1);

        // Long GOP (> 16 frames) verifies 4-bit slice_pic_order_cnt_lsb wrap-around.
        let mut long_gop = HevcSoftwareEncoder::with_rate_control(
            w,
            h,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Crf { crf: 28 },
                target_bitrate_kbps: 0,
                max_bitrate_kbps: None,
                qp_crf: 28,
                keyframe_interval: 22,
            },
            &topology,
        )
        .expect("long GOP encoder");
        let mut long_samples = Vec::with_capacity(24);
        let mut long_recons = Vec::with_capacity(24);
        for idx in 0..24usize {
            let (mut y, u, v) = test_picture(w, h);
            for p in &mut y {
                *p = p.wrapping_add((idx * 9) as u8);
            }
            let (s, is_kf) = long_gop.encode_frame(&y, &u, &v, false).unwrap();
            let expect_kf = idx == 0 || idx == 22;
            assert_eq!(is_kf, expect_kf, "unexpected keyframe flag at frame {idx}");
            assert_eq!(first_nal_type(&s), if expect_kf { 19 } else { 1 });
            let (ry, _, _) = long_gop.last_reconstruction().unwrap();
            long_recons.push(ry.to_vec());
            long_samples.push(s);
        }
        let (_lw, _lh, long_dec) = crate::hevc_root::hevc::dec::decode_hvcc_samples_yuv420p(
            &long_gop.hvcc(),
            &long_samples,
        )
        .expect("24-frame long-GOP stream with POC LSB wrap must decode cleanly");
        assert_eq!(long_dec.len(), 24);
        for (idx, (dec_f, exp_y)) in long_dec.iter().zip(long_recons.iter()).enumerate() {
            assert_eq!(&dec_f.y, exp_y, "long-GOP decode order mismatch at frame {idx}");
        }

        // keyframe_interval == 1 must emit every frame as an IDR keyframe.
        let mut all_idr = HevcSoftwareEncoder::with_rate_control(
            w,
            h,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Crf { crf: 26 },
                target_bitrate_kbps: 0,
                max_bitrate_kbps: None,
                qp_crf: 26,
                keyframe_interval: 1,
            },
            &topology,
        )
        .expect("all-IDR encoder");
        let (y, u, v) = test_picture(w, h);
        for _ in 0..4 {
            let (s, is_kf) = all_idr.encode_frame(&y, &u, &v, false).unwrap();
            assert!(is_kf);
            assert_eq!(first_nal_type(&s), 19);
        }
    }

    #[test]
    fn max_bitrate_ceiling_is_honored_even_below_target_and_in_cbr() {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (y, u, v) = test_picture(32, 32);

        let mut uncapped = HevcSoftwareEncoder::with_rate_control(
            32,
            32,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Cbr,
                target_bitrate_kbps: 2_000,
                max_bitrate_kbps: None,
                qp_crf: 26,
                keyframe_interval: 10,
            },
            &topology,
        )
        .expect("uncapped CBR encoder");
        // Intentionally specify max_bitrate_kbps strictly below target_bitrate_kbps.
        let mut capped = HevcSoftwareEncoder::with_rate_control(
            32,
            32,
            (30, 1),
            SoftwareRateControlConfig {
                mode: RateControlMode::Cbr,
                target_bitrate_kbps: 2_000,
                max_bitrate_kbps: Some(160),
                qp_crf: 26,
                keyframe_interval: 10,
            },
            &topology,
        )
        .expect("capped CBR encoder");

        let max_bits_per_frame = (160.0 * 1000.0) / 30.0;
        let mut uncapped_bytes = 0usize;
        let mut capped_bytes = 0usize;
        let mut capped_samples = Vec::new();
        for _ in 0..4 {
            let (su, _) = uncapped.encode_frame(&y, &u, &v, false).unwrap();
            let (sc, _) = capped.encode_frame(&y, &u, &v, false).unwrap();
            assert!(
                ((sc.len() as f64) * 8.0) <= max_bits_per_frame,
                "capped CBR frame ({} bits) exceeded configured max ceiling ({max_bits_per_frame} bits)",
                sc.len() * 8
            );
            uncapped_bytes += su.len();
            capped_bytes += sc.len();
            capped_samples.push(sc);
        }
        assert!(
            capped_bytes < uncapped_bytes,
            "max_bitrate_kbps below target must constrain output ({capped_bytes} vs {uncapped_bytes})"
        );
        assert!(
            capped.last_qp() > uncapped.last_qp(),
            "capped CBR must drive higher QP ({} vs {})",
            capped.last_qp(),
            uncapped.last_qp()
        );
        let (_w, _h, dec) = crate::hevc_root::hevc::dec::decode_hvcc_samples_yuv420p(
            &capped.hvcc(),
            &capped_samples,
        )
        .expect("capped HEVC samples decode");
        assert_eq!(dec.len(), 4);
    }
}