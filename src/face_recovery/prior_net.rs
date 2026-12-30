//! Self-owned pure-Rust Degradation-Conditioned One-Step Neural Face-Prior
//! Restoration Network.
//!
//! Architecture integrates:
//! - Canonical 128x128 similarity-aligned facial frame via 5-point landmarks.
//! - Selective semantic region guidance masks (eyes/brows, nose, mouth, face oval).
//! - Degradation-conditioned FiLM modulation balancing restoration strength
//!   against native identity fidelity.
//! - Learned 64-prototype facial structure codebook cross-attention at the
//!   16x16 bottleneck.
//! - Ephemeral visual representation embedding (VRE) identity channel gate and
//!   cosine identity-consistency verification (never persisted).

use super::neural::{
    concat_channels, cosine_similarity_f32, make_semantic_region_maps, sigmoid_f32, silu_f32,
    upsample2x_bilinear, Conv2dLayer, LinearLayer, ModelReader, Similarity2D, Tensor3,
    CANONICAL_LMK_NORM,
};
use super::{FaceBox, FaceQualityMetrics};
use std::sync::OnceLock;

pub const PRIOR_SIZE: usize = 128;
const PRIOR_MAGIC: &[u8; 8] = b"DLFPMODL";
const PRIOR_MODEL_BYTES: &[u8] = include_bytes!("face_prior_model.bin");

struct ResFilmBlock {
    dw: Conv2dLayer,
    pw1: Conv2dLayer,
    film: LinearLayer,
    pw2: Conv2dLayer,
}

impl ResFilmBlock {
    fn read(r: &mut ModelReader<'_>) -> Result<Self, String> {
        Ok(Self {
            dw: r.read_conv2d()?,
            pw1: r.read_conv2d()?,
            film: r.read_linear()?,
            pw2: r.read_conv2d()?,
        })
    }

    fn forward(&self, x: &Tensor3, cond: &[f32], allow_simd: bool) -> (Tensor3, &'static str) {
        let (mut h, _) = self.dw.forward(x, 1, 1, allow_simd);
        h.silu_inplace();
        let (mut h, _) = self.pw1.forward(&h, 1, 0, allow_simd);
        let (gb, _) = self.film.forward(cond, allow_simd);
        let c = h.c;
        let plane = h.h * h.w;
        for ch in 0..c {
            let gamma = 1.0 + gb[ch];
            let beta = gb[c + ch];
            let slice = &mut h.data[ch * plane..(ch + 1) * plane];
            for v in slice {
                *v = silu_f32(*v * gamma + beta);
            }
        }
        let (mut out, backend) = self.pw2.forward(&h, 1, 0, allow_simd);
        for (o, &xi) in out.data.iter_mut().zip(x.data.iter()) {
            *o += xi;
        }
        (out, backend)
    }
}

pub struct FacePriorModel {
    cond_fc1: LinearLayer,
    cond_fc2: LinearLayer,
    e0_in: Conv2dLayer,
    e0_blk: ResFilmBlock,
    e1_down: Conv2dLayer,
    e1_blk: ResFilmBlock,
    e2_down: Conv2dLayer,
    e2_blk: ResFilmBlock,
    e3_down: Conv2dLayer,
    e3_blk: ResFilmBlock,
    codebook_k: usize,
    codebook_d: usize,
    codebook: Vec<f32>,
    cb_q: Conv2dLayer,
    cb_proj: Conv2dLayer,
    cb_gate: LinearLayer,
    vre_fc: LinearLayer,
    mid_blk: ResFilmBlock,
    d2_fuse: Conv2dLayer,
    d2_blk: ResFilmBlock,
    d1_fuse: Conv2dLayer,
    d1_blk: ResFilmBlock,
    d0_fuse: Conv2dLayer,
    d0_blk: ResFilmBlock,
    out_conv1: Conv2dLayer,
    out_conv2: Conv2dLayer,
    semantic_maps: Vec<f32>,
}

static LOADED_PRIOR: OnceLock<FacePriorModel> = OnceLock::new();

pub fn prior_model() -> &'static FacePriorModel {
    LOADED_PRIOR.get_or_init(|| {
        FacePriorModel::from_bytes(PRIOR_MODEL_BYTES)
            .expect("embedded face prior model must decode cleanly")
    })
}

/// Output of one deterministic forward pass of the neural face-prior engine.
pub struct PriorInferenceOutput {
    /// Restored RGB pixels `[PRIOR_SIZE * PRIOR_SIZE]` in `[0.0, 1.0]`.
    pub restored_rgb: Vec<[f64; 3]>,
    /// Cosine similarity between ephemeral source and restored VRE features in `[0, 1]`.
    pub identity_consistency: f64,
    /// Measured degradation conditioning vector `[noise, blockiness, blur, denoise, deblock, deblur]`.
    #[allow(dead_code)]
    pub degradation_vec: [f32; 6],
    /// Exact CPU SIMD backend executed.
    pub backend: &'static str,
}

impl FacePriorModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = ModelReader::new(bytes);
        r.expect_magic(PRIOR_MAGIC)?;
        let cond_fc1 = r.read_linear()?;
        let cond_fc2 = r.read_linear()?;
        let e0_in = r.read_conv2d()?;
        let e0_blk = ResFilmBlock::read(&mut r)?;
        let e1_down = r.read_conv2d()?;
        let e1_blk = ResFilmBlock::read(&mut r)?;
        let e2_down = r.read_conv2d()?;
        let e2_blk = ResFilmBlock::read(&mut r)?;
        let e3_down = r.read_conv2d()?;
        let e3_blk = ResFilmBlock::read(&mut r)?;
        let (codebook_k, codebook_d, codebook) = r.read_matrix()?;
        let cb_q = r.read_conv2d()?;
        let cb_proj = r.read_conv2d()?;
        let cb_gate = r.read_linear()?;
        let vre_fc = r.read_linear()?;
        let mid_blk = ResFilmBlock::read(&mut r)?;
        let d2_fuse = r.read_conv2d()?;
        let d2_blk = ResFilmBlock::read(&mut r)?;
        let d1_fuse = r.read_conv2d()?;
        let d1_blk = ResFilmBlock::read(&mut r)?;
        let d0_fuse = r.read_conv2d()?;
        let d0_blk = ResFilmBlock::read(&mut r)?;
        let out_conv1 = r.read_conv2d()?;
        let out_conv2 = r.read_conv2d()?;
        let semantic_maps = make_semantic_region_maps(PRIOR_SIZE, &CANONICAL_LMK_NORM);
        Ok(Self {
            cond_fc1,
            cond_fc2,
            e0_in,
            e0_blk,
            e1_down,
            e1_blk,
            e2_down,
            e2_blk,
            e3_down,
            e3_blk,
            codebook_k,
            codebook_d,
            codebook,
            cb_q,
            cb_proj,
            cb_gate,
            vre_fc,
            mid_blk,
            d2_fuse,
            d2_blk,
            d1_fuse,
            d1_blk,
            d0_fuse,
            d0_blk,
            out_conv1,
            out_conv2,
            semantic_maps,
        })
    }

    /// Extract ephemeral VRE bottleneck embedding for an aligned 128x128 RGB patch
    /// (used only to verify identity consistency before/after restoration; dropped immediately).
    fn encode_vre(&self, aligned_rgb: &[[f64; 3]], deg: &[f32; 6], allow_simd: bool) -> Vec<f32> {
        let inp = self.build_input_tensor(aligned_rgb);
        let cond = self.encode_cond(deg, allow_simd);
        let (mut s0, _) = self.e0_in.forward(&inp, 1, 1, allow_simd);
        s0.silu_inplace();
        let (s0, _) = self.e0_blk.forward(&s0, &cond, allow_simd);
        let (mut s1, _) = self.e1_down.forward(&s0, 2, 1, allow_simd);
        s1.silu_inplace();
        let (s1, _) = self.e1_blk.forward(&s1, &cond, allow_simd);
        let (mut s2, _) = self.e2_down.forward(&s1, 2, 1, allow_simd);
        s2.silu_inplace();
        let (s2, _) = self.e2_blk.forward(&s2, &cond, allow_simd);
        let (mut z, _) = self.e3_down.forward(&s2, 2, 1, allow_simd);
        z.silu_inplace();
        let (z, _) = self.e3_blk.forward(&z, &cond, allow_simd);
        let plane = z.h * z.w;
        let inv = 1.0 / plane as f32;
        let mut vre = vec![0.0f32; z.c];
        for c in 0..z.c {
            let sum: f32 = z.data[c * plane..(c + 1) * plane].iter().sum();
            vre[c] = sum * inv;
        }
        vre
    }

    fn build_input_tensor(&self, aligned_rgb: &[[f64; 3]]) -> Tensor3 {
        let plane = PRIOR_SIZE * PRIOR_SIZE;
        let mut data = vec![0.0f32; 7 * plane];
        for (idx, rgb) in aligned_rgb.iter().enumerate().take(plane) {
            data[idx] = (rgb[0] as f32) * 2.0 - 1.0;
            data[plane + idx] = (rgb[1] as f32) * 2.0 - 1.0;
            data[2 * plane + idx] = (rgb[2] as f32) * 2.0 - 1.0;
        }
        data[3 * plane..7 * plane].copy_from_slice(&self.semantic_maps);
        Tensor3 {
            c: 7,
            h: PRIOR_SIZE,
            w: PRIOR_SIZE,
            data,
        }
    }

    fn encode_cond(&self, deg: &[f32; 6], allow_simd: bool) -> Vec<f32> {
        let (mut c1, _) = self.cond_fc1.forward(deg, allow_simd);
        for v in &mut c1 {
            *v = silu_f32(*v);
        }
        let (mut c2, _) = self.cond_fc2.forward(&c1, allow_simd);
        for v in &mut c2 {
            *v = silu_f32(*v);
        }
        c2
    }

    /// Execute one deterministic pass of the degradation-conditioned face prior.
    pub fn restore_canonical(
        &self,
        aligned_rgb: &[[f64; 3]],
        metrics: FaceQualityMetrics,
        denoise: f64,
        deblock: f64,
        deblur: f64,
        allow_simd: bool,
    ) -> PriorInferenceOutput {
        let deg = [
            (metrics.noise_sigma as f32 / 0.12).clamp(0.0, 1.0),
            (metrics.blockiness as f32 / 0.06).clamp(0.0, 1.0),
            (1.0 - metrics.sharpness as f32 / 0.09).clamp(0.0, 1.0),
            denoise as f32,
            deblock as f32,
            deblur as f32,
        ];
        let inp = self.build_input_tensor(aligned_rgb);
        let cond = self.encode_cond(&deg, allow_simd);

        let (mut s0, _) = self.e0_in.forward(&inp, 1, 1, allow_simd);
        s0.silu_inplace();
        let (s0, _) = self.e0_blk.forward(&s0, &cond, allow_simd);

        let (mut s1, _) = self.e1_down.forward(&s0, 2, 1, allow_simd);
        s1.silu_inplace();
        let (s1, _) = self.e1_blk.forward(&s1, &cond, allow_simd);

        let (mut s2, _) = self.e2_down.forward(&s1, 2, 1, allow_simd);
        s2.silu_inplace();
        let (s2, _) = self.e2_blk.forward(&s2, &cond, allow_simd);

        let (mut z, _) = self.e3_down.forward(&s2, 2, 1, allow_simd);
        z.silu_inplace();
        let (z, _) = self.e3_blk.forward(&z, &cond, allow_simd);

        // Source ephemeral VRE embedding before codebook synthesis.
        let z_plane = z.h * z.w;
        let inv_zp = 1.0 / z_plane as f32;
        let mut vre_src = vec![0.0f32; z.c];
        for c in 0..z.c {
            let sum: f32 = z.data[c * z_plane..(c + 1) * z_plane].iter().sum();
            vre_src[c] = sum * inv_zp;
        }

        // Learned 64-prototype facial structure codebook cross-attention at 16x16.
        let (q_tensor, _) = self.cb_q.forward(&z, 1, 0, allow_simd);
        let mut prior_tensor = Tensor3::zeros(z.c, z.h, z.w);
        let scale = 1.0 / (self.codebook_d as f32).sqrt();
        let mut q_tok = vec![0.0f32; self.codebook_d];
        let mut logits = vec![0.0f32; self.codebook_k];
        let mut p_tok = vec![0.0f32; self.codebook_d];
        for pos in 0..z_plane {
            for c in 0..self.codebook_d {
                q_tok[c] = q_tensor.data[c * z_plane + pos];
            }
            let mut max_l = f32::NEG_INFINITY;
            for k in 0..self.codebook_k {
                let row = &self.codebook[k * self.codebook_d..(k + 1) * self.codebook_d];
                let (dot, _) = disc_os_ffi::simd_kernels::face_dot_f32(&q_tok, row, allow_simd);
                let l = dot * scale;
                logits[k] = l;
                if l > max_l {
                    max_l = l;
                }
            }
            let mut sum_exp = 0.0f32;
            for l in &mut logits {
                *l = (*l - max_l).exp();
                sum_exp += *l;
            }
            let inv_sum = 1.0 / sum_exp.max(1e-12);
            p_tok.fill(0.0);
            for k in 0..self.codebook_k {
                let w = logits[k] * inv_sum;
                let row = &self.codebook[k * self.codebook_d..(k + 1) * self.codebook_d];
                let _ = disc_os_ffi::simd_kernels::face_axpy_f32(&mut p_tok, row, w, allow_simd);
            }
            for c in 0..self.codebook_d {
                prior_tensor.data[c * z_plane + pos] = p_tok[c];
            }
        }
        let (prior_proj, _) = self.cb_proj.forward(&prior_tensor, 1, 0, allow_simd);
        let (gate_raw, _) = self.cb_gate.forward(&cond, allow_simd);
        let mut z_prior = z.clone();
        for c in 0..z.c {
            let g = sigmoid_f32(gate_raw[c]);
            let dst = &mut z_prior.data[c * z_plane..(c + 1) * z_plane];
            let src = &prior_proj.data[c * z_plane..(c + 1) * z_plane];
            let _ = disc_os_ffi::simd_kernels::face_axpy_f32(dst, src, g, allow_simd);
        }

        // Ephemeral VRE global identity channel modulation (OSDFace principle).
        let mut vre = vec![0.0f32; z.c];
        for c in 0..z.c {
            let sum: f32 = z_prior.data[c * z_plane..(c + 1) * z_plane].iter().sum();
            vre[c] = sum * inv_zp;
        }
        let (vre_mod, _) = self.vre_fc.forward(&vre, allow_simd);
        for c in 0..z.c {
            let m = 1.0 + 0.5 * vre_mod[c].tanh();
            let slice = &mut z_prior.data[c * z_plane..(c + 1) * z_plane];
            for v in slice {
                *v *= m;
            }
        }
        let (z_mid, _) = self.mid_blk.forward(&z_prior, &cond, allow_simd);

        // Multi-scale FiLM decoder with skip fusion.
        let u2 = upsample2x_bilinear(&z_mid);
        let c2 = concat_channels(&u2, &s2);
        let (mut d2, _) = self.d2_fuse.forward(&c2, 1, 0, allow_simd);
        d2.silu_inplace();
        let (d2, _) = self.d2_blk.forward(&d2, &cond, allow_simd);

        let u1 = upsample2x_bilinear(&d2);
        let c1 = concat_channels(&u1, &s1);
        let (mut d1, _) = self.d1_fuse.forward(&c1, 1, 0, allow_simd);
        d1.silu_inplace();
        let (d1, _) = self.d1_blk.forward(&d1, &cond, allow_simd);

        let u0 = upsample2x_bilinear(&d1);
        let c0 = concat_channels(&u0, &s0);
        let (mut d0, _) = self.d0_fuse.forward(&c0, 1, 0, allow_simd);
        d0.silu_inplace();
        let (d0, _) = self.d0_blk.forward(&d0, &cond, allow_simd);

        let (mut out_h, _) = self.out_conv1.forward(&d0, 1, 1, allow_simd);
        out_h.silu_inplace();
        let (delta, backend) = self.out_conv2.forward(&out_h, 1, 0, allow_simd);

        let plane = PRIOR_SIZE * PRIOR_SIZE;
        let mut restored_rgb = Vec::with_capacity(plane);
        for i in 0..plane {
            let src = aligned_rgb[i];
            let r = (src[0] + 0.5 * f64::from(delta.data[i])).clamp(0.0, 1.0);
            let g = (src[1] + 0.5 * f64::from(delta.data[plane + i])).clamp(0.0, 1.0);
            let b = (src[2] + 0.5 * f64::from(delta.data[2 * plane + i])).clamp(0.0, 1.0);
            restored_rgb.push([r, g, b]);
        }

        // Measure ephemeral identity structural consistency between source & restored VRE.
        let vre_rest = self.encode_vre(&restored_rgb, &deg, allow_simd);
        let identity_consistency = cosine_similarity_f32(&vre_src, &vre_rest).clamp(0.0, 1.0);

        PriorInferenceOutput {
            restored_rgb,
            identity_consistency,
            degradation_vec: deg,
            backend,
        }
    }
}

/// Build the similarity transform mapping ROI-local coordinates `(px, py)` ->
/// canonical `PRIOR_SIZE x PRIOR_SIZE` face coordinates using the 5 predicted
/// landmarks (falling back cleanly to box-aligned scaling for manual boxes).
pub fn build_roi_to_canonical(
    bounds: FaceBox,
    rx0: usize,
    ry0: usize,
    landmarks_5pt: Option<[[f64; 2]; 5]>,
) -> Similarity2D {
    let s = PRIOR_SIZE as f64;
    if let Some(lm) = landmarks_5pt {
        let mut src_roi = [[0.0f64; 2]; 5];
        let mut dst_can = [[0.0f64; 2]; 5];
        for i in 0..5 {
            src_roi[i] = [lm[i][0] - rx0 as f64, lm[i][1] - ry0 as f64];
            dst_can[i] = [
                f64::from(CANONICAL_LMK_NORM[i][0]) * s,
                f64::from(CANONICAL_LMK_NORM[i][1]) * s,
            ];
        }
        // Validate eye separation sanity before fitting similarity transform.
        let eye_dx = src_roi[1][0] - src_roi[0][0];
        let eye_dy = src_roi[1][1] - src_roi[0][1];
        let eye_dist = eye_dx.hypot(eye_dy);
        if eye_dx > 0.0 && eye_dist >= (bounds.width as f64) * 0.16 && eye_dist <= (bounds.width as f64) * 0.85 {
            if let Some(sim) = Similarity2D::fit(&src_roi, &dst_can) {
                return sim;
            }
        }
    }
    // Box-aligned fallback mapping face bounds onto canonical face oval [0.10..0.90].
    let side = (bounds.width.max(bounds.height) as f64).max(8.0);
    let scale = (s * 0.80) / side;
    let cx = (bounds.x - rx0) as f64 + bounds.width as f64 * 0.5;
    let cy = (bounds.y - ry0) as f64 + bounds.height as f64 * 0.5;
    Similarity2D {
        a: scale,
        b: 0.0,
        tx: s * 0.5 - scale * cx,
        ty: s * 0.52 - scale * cy,
    }
}

/// Bilinearly sample an RGB patch at fractional `(x, y)` with edge clamping.
#[inline]
pub fn sample_rgb_bilinear(src: &[[f64; 3]], w: usize, h: usize, x: f64, y: f64) -> [f64; 3] {
    let cx = (x - 0.5).clamp(0.0, (w.saturating_sub(1)) as f64);
    let cy = (y - 0.5).clamp(0.0, (h.saturating_sub(1)) as f64);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - x0 as f64;
    let fy = cy - y0 as f64;
    let p00 = src[y0 * w + x0];
    let p10 = src[y0 * w + x1];
    let p01 = src[y1 * w + x0];
    let p11 = src[y1 * w + x1];
    let mut out = [0.0f64; 3];
    for ch in 0..3 {
        let top = p00[ch] * (1.0 - fx) + p10[ch] * fx;
        let bot = p01[ch] * (1.0 - fx) + p11[ch] * fx;
        out[ch] = top * (1.0 - fy) + bot * fy;
    }
    out
}

/// Warp ROI patch into canonical 128x128 space using inverse similarity transform.
pub fn warp_roi_to_canonical(
    roi_rgb: &[[f64; 3]],
    rw: usize,
    rh: usize,
    roi_to_can: Similarity2D,
) -> Option<Vec<[f64; 3]>> {
    let can_to_roi = roi_to_can.inverse()?;
    let mut out = Vec::with_capacity(PRIOR_SIZE * PRIOR_SIZE);
    for cy in 0..PRIOR_SIZE {
        let y = cy as f64 + 0.5;
        for cx in 0..PRIOR_SIZE {
            let x = cx as f64 + 0.5;
            let (rx, ry) = can_to_roi.apply(x, y);
            out.push(sample_rgb_bilinear(roi_rgb, rw, rh, rx, ry));
        }
    }
    Some(out)
}
