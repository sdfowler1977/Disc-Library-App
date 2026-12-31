//! Self-owned pure-Rust 2-stage neural face detector and 5-point facial
//! landmark localizer (P-Net multi-scale FCN proposal network + R-Net 48x48
//! refinement, bounding-box regression, and 5-point landmark network).
//!
//! All weights are embedded in `face_detector_model.bin` and decoded on first
//! use via `OnceLock`, executing completely offline in pure Rust with
//! runtime-dispatched CPU SIMD kernels and deterministic multicore scheduling.

use super::neural::{sigmoid_f32, silu_f32, Conv2dLayer, LinearLayer, ModelReader, Tensor3};
use super::FaceBox;
use std::sync::OnceLock;

const DETECTOR_MAGIC: &[u8; 8] = b"DLFDMODL";
const DETECTOR_MODEL_BYTES: &[u8] = include_bytes!("face_detector_model.bin");

/// One neural face detection with calibrated confidence and 5-point facial
/// landmarks `[left_eye, right_eye, nose_tip, left_mouth, right_mouth]` in
/// full-frame pixel coordinates.
#[derive(Clone, Copy, Debug)]
pub struct NeuralDetection {
    pub bounds: FaceBox,
    pub confidence: f64,
    pub landmarks_5pt: [[f64; 2]; 5],
}

struct PNetWeights {
    c1: Conv2dLayer,
    c2: Conv2dLayer,
    c3: Conv2dLayer,
    c4: Conv2dLayer,
    head: Conv2dLayer,
}

struct RNetWeights {
    c1: Conv2dLayer,
    dw2: Conv2dLayer,
    pw2: Conv2dLayer,
    dw3: Conv2dLayer,
    pw3: Conv2dLayer,
    dw4: Conv2dLayer,
    pw4: Conv2dLayer,
    dw5: Conv2dLayer,
    pw5: Conv2dLayer,
    fc: LinearLayer,
    cls_head: LinearLayer,
    box_head: LinearLayer,
    lmk_head: LinearLayer,
}

pub struct FaceDetectorModel {
    pnet: PNetWeights,
    rnet: RNetWeights,
}

static LOADED_DETECTOR: OnceLock<FaceDetectorModel> = OnceLock::new();

pub fn detector_model() -> &'static FaceDetectorModel {
    LOADED_DETECTOR.get_or_init(|| {
        FaceDetectorModel::from_bytes(DETECTOR_MODEL_BYTES)
            .expect("embedded face detector model must decode cleanly")
    })
}

impl FaceDetectorModel {
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut r = ModelReader::new(bytes);
        r.expect_magic(DETECTOR_MAGIC)?;
        let pnet = PNetWeights {
            c1: r.read_conv2d()?,
            c2: r.read_conv2d()?,
            c3: r.read_conv2d()?,
            c4: r.read_conv2d()?,
            head: r.read_conv2d()?,
        };
        let rnet = RNetWeights {
            c1: r.read_conv2d()?,
            dw2: r.read_conv2d()?,
            pw2: r.read_conv2d()?,
            dw3: r.read_conv2d()?,
            pw3: r.read_conv2d()?,
            dw4: r.read_conv2d()?,
            pw4: r.read_conv2d()?,
            dw5: r.read_conv2d()?,
            pw5: r.read_conv2d()?,
            fc: r.read_linear()?,
            cls_head: r.read_linear()?,
            box_head: r.read_linear()?,
            lmk_head: r.read_linear()?,
        };
        Ok(Self { pnet, rnet })
    }

    fn run_pnet(&self, img: &Tensor3, allow_simd: bool) -> (Tensor3, &'static str) {
        let (mut x, _) = self.pnet.c1.forward(img, 2, 1, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.pnet.c2.forward(&x, 2, 1, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.pnet.c3.forward(&x, 2, 1, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.pnet.c4.forward(&x, 1, 0, allow_simd);
        x.silu_inplace();
        self.pnet.head.forward(&x, 1, 0, allow_simd)
    }

    fn run_rnet(&self, crop: &Tensor3, allow_simd: bool) -> (f32, [f32; 4], [f32; 10], &'static str) {
        let (mut x, _) = self.rnet.c1.forward(crop, 2, 1, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.rnet.dw2.forward(&x, 2, 1, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.rnet.pw2.forward(&x, 1, 0, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.rnet.dw3.forward(&x, 1, 1, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.rnet.pw3.forward(&x, 1, 0, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.rnet.dw4.forward(&x, 2, 1, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.rnet.pw4.forward(&x, 1, 0, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.rnet.dw5.forward(&x, 2, 1, allow_simd);
        x.silu_inplace();
        let (mut x, _) = self.rnet.pw5.forward(&x, 1, 0, allow_simd);
        x.silu_inplace();

        let (mut h, _) = self.rnet.fc.forward(&x.data, allow_simd);
        for v in &mut h {
            *v = silu_f32(*v);
        }
        let (cls_v, _) = self.rnet.cls_head.forward(&h, allow_simd);
        let (box_v, _) = self.rnet.box_head.forward(&h, allow_simd);
        let (lmk_v, backend) = self.rnet.lmk_head.forward(&h, allow_simd);

        let prob = sigmoid_f32(cls_v[0]);
        let b = [box_v[0], box_v[1], box_v[2], box_v[3]];
        let mut lm = [0.0f32; 10];
        lm.copy_from_slice(&lmk_v[..10]);
        (prob, b, lm, backend)
    }
}

/// Bilinearly resize planar RGB `[0, 1]` grid `(gw, gh)` into normalized `[-1, 1]` CHW tensor `(tw, th)`.
fn resize_rgb_to_tensor(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    gw: usize,
    gh: usize,
    tw: usize,
    th: usize,
) -> Tensor3 {
    let mut t = Tensor3::zeros(3, th, tw);
    let plane = th * tw;
    let sx = gw as f32 / tw as f32;
    let sy = gh as f32 / th as f32;
    for y in 0..th {
        let fy_full = ((y as f32 + 0.5) * sy - 0.5).clamp(0.0, (gh.saturating_sub(1)) as f32);
        let y0 = fy_full.floor() as usize;
        let y1 = (y0 + 1).min(gh - 1);
        let fy = fy_full - y0 as f32;
        for x in 0..tw {
            let fx_full = ((x as f32 + 0.5) * sx - 0.5).clamp(0.0, (gw.saturating_sub(1)) as f32);
            let x0 = fx_full.floor() as usize;
            let x1 = (x0 + 1).min(gw - 1);
            let fx = fx_full - x0 as f32;
            let i00 = y0 * gw + x0;
            let i10 = y0 * gw + x1;
            let i01 = y1 * gw + x0;
            let i11 = y1 * gw + x1;
            let dst = y * tw + x;
            for (ch, src) in [r, g, b].into_iter().enumerate() {
                let top = src[i00] * (1.0 - fx) + src[i10] * fx;
                let bot = src[i01] * (1.0 - fx) + src[i11] * fx;
                let val = top * (1.0 - fy) + bot * fy;
                t.data[ch * plane + dst] = val * 2.0 - 1.0;
            }
        }
    }
    t
}

/// Bilinearly crop square extent `[x0, y0, x0+side, y0+side]` from planar RGB `[0, 1]`
/// into normalized `[-1, 1]` CHW tensor `out_size x out_size` with edge clamping.
fn crop_extent_to_tensor(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    gw: usize,
    gh: usize,
    x0: f32,
    y0: f32,
    side: f32,
    out_size: usize,
) -> Tensor3 {
    let mut t = Tensor3::zeros(3, out_size, out_size);
    let plane = out_size * out_size;
    let step = side / out_size as f32;
    let max_x = (gw.saturating_sub(1)) as f32;
    let max_y = (gh.saturating_sub(1)) as f32;
    for oy in 0..out_size {
        let sy = (y0 + (oy as f32 + 0.5) * step - 0.5).clamp(0.0, max_y);
        let iy0 = sy.floor() as usize;
        let iy1 = (iy0 + 1).min(gh - 1);
        let fy = sy - iy0 as f32;
        for ox in 0..out_size {
            let sx = (x0 + (ox as f32 + 0.5) * step - 0.5).clamp(0.0, max_x);
            let ix0 = sx.floor() as usize;
            let ix1 = (ix0 + 1).min(gw - 1);
            let fx = sx - ix0 as f32;
            let i00 = iy0 * gw + ix0;
            let i10 = iy0 * gw + ix1;
            let i01 = iy1 * gw + ix0;
            let i11 = iy1 * gw + ix1;
            let dst = oy * out_size + ox;
            for (ch, src) in [r, g, b].into_iter().enumerate() {
                let top = src[i00] * (1.0 - fx) + src[i10] * fx;
                let bot = src[i01] * (1.0 - fx) + src[i11] * fx;
                let val = top * (1.0 - fy) + bot * fy;
                t.data[ch * plane + dst] = val * 2.0 - 1.0;
            }
        }
    }
    t
}

#[inline]
fn iou_f32(a: [f32; 4], b: [f32; 4]) -> f32 {
    let x0 = a[0].max(b[0]);
    let y0 = a[1].max(b[1]);
    let x1 = a[2].min(b[2]);
    let y1 = a[3].min(b[3]);
    if x1 <= x0 || y1 <= y0 {
        return 0.0;
    }
    let inter = (x1 - x0) * (y1 - y0);
    let ua = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter;
    if ua <= 1e-6 {
        0.0
    } else {
        inter / ua
    }
}

/// A detector stage gate: the caller's detection threshold scaled by a ratio
/// the user configures. No clamp is applied, so a requested sensitivity is
/// honoured exactly instead of being folded into a fixed window.
pub fn stage_gate(threshold: f64, ratio: f64) -> f32 {
    (threshold as f32) * (ratio as f32)
}

/// Run the 2-stage pure-Rust neural face detector + 5-point landmark localizer
/// on the analysis grid `(gw, gh)` with deterministic multicore scheduling.
///
/// `proposal_gate_ratio`, `refine_gate_ratio`, `proposal_nms_iou` and
/// `max_proposals` are runtime settings supplied by the caller; they replace
/// constants that used to be fixed inside this function.
pub fn detect_faces_neural(
    r: &[f32],
    g: &[f32],
    b: &[f32],
    gw: usize,
    gh: usize,
    src_w: usize,
    src_h: usize,
    scale_x: f64,
    scale_y: f64,
    min_face_size: u32,
    threshold: f64,
    proposal_gate_ratio: f64,
    refine_gate_ratio: f64,
    proposal_nms_iou: f64,
    max_proposals: u32,
    max_faces: u32,
    workers: usize,
    allow_simd: bool,
) -> Result<(Vec<NeuralDetection>, &'static str), String> {
    let model = detector_model();
    let mut backend = disc_os_ffi::simd_kernels::face_recovery_vector_backend(allow_simd);
    let min_dim = gw.min(gh);
    if min_dim < 24 {
        return Ok((Vec::new(), backend));
    }

    let min_face_grid = ((min_face_size as f64) / scale_x.min(scale_y)).max(18.0) as f32;
    let max_face_grid = (min_dim as f32) * 0.92;
    if min_face_grid > max_face_grid {
        return Ok((Vec::new(), backend));
    }

    // Build geometric scale pyramid levels (each level maps target face size -> ~20px in P-Net).
    let mut levels: Vec<(usize, usize, f32)> = Vec::new();
    let mut face_s = min_face_grid;
    while face_s <= max_face_grid {
        let scale = 20.0 / face_s;
        let sw = ((gw as f32 * scale).round() as usize).max(24);
        let sh = ((gh as f32 * scale).round() as usize).max(24);
        if sw >= 24 && sh >= 24 {
            if levels.last().map(|&(lw, lh, _)| (lw, lh)) != Some((sw, sh)) {
                levels.push((sw, sh, scale));
            }
        }
        face_s *= 1.22;
    }
    if levels.is_empty() {
        return Ok((Vec::new(), backend));
    }

    let p_thresh = stage_gate(threshold, proposal_gate_ratio);

    // Stage 1: Multi-scale P-Net proposals (parallelized deterministically across pyramid levels).
    let scan_level = |sw: usize, sh: usize, scale: f32| -> (Vec<(f32, [f32; 4])>, &'static str) {
        let inp = resize_rgb_to_tensor(r, g, b, gw, gh, sw, sh);
        let (out, mut b_used) = model.run_pnet(&inp, allow_simd);
        let plane = out.h * out.w;
        let mut local = Vec::new();
        let mut collect = |feat: &Tensor3, ox: f32, oy: f32| {
            let p = feat.h * feat.w;
            for gy in 0..feat.h {
                let wy0 = gy as f32 * 8.0 + oy;
                for gx in 0..feat.w {
                    let idx = gy * feat.w + gx;
                    let prob = sigmoid_f32(feat.data[idx]);
                    if prob >= p_thresh {
                        let wx0 = gx as f32 * 8.0 + ox;
                        let bx0 = feat.data[p + idx];
                        let by0 = feat.data[2 * p + idx];
                        let bx1 = feat.data[3 * p + idx];
                        let by1 = feat.data[4 * p + idx];
                        let px0 = (wx0 + bx0 * 24.0) / scale;
                        let py0 = (wy0 + by0 * 24.0) / scale;
                        let px1 = (wx0 + bx1 * 24.0) / scale;
                        let py1 = (wy0 + by1 * 24.0) / scale;
                        if px1 - px0 >= 10.0 && py1 - py0 >= 10.0 {
                            local.push((prob, [px0, py0, px1, py1]));
                        }
                    }
                }
            }
        };
        let _ = plane;
        collect(&out, 0.0, 0.0);
        // On coarse pyramid levels where stride 8 represents large image steps,
        // also evaluate the half-stride (4, 4) shifted grid to avoid off-center misses.
        if sw <= 128 && sh <= 128 && sw >= 28 && sh >= 28 {
            let sh_w = sw - 4;
            let sh_h = sh - 4;
            let mut shifted = Tensor3::zeros(3, sh_h, sh_w);
            let src_p = sw * sh;
            let dst_p = sh_w * sh_h;
            for c in 0..3 {
                for y in 0..sh_h {
                    let s_off = c * src_p + (y + 4) * sw + 4;
                    let d_off = c * dst_p + y * sh_w;
                    shifted.data[d_off..d_off + sh_w].copy_from_slice(&inp.data[s_off..s_off + sh_w]);
                }
            }
            let (out_s, bs) = model.run_pnet(&shifted, allow_simd);
            b_used = bs;
            collect(&out_s, 4.0, 4.0);
        }
        (local, b_used)
    };

    let mut proposals: Vec<(f32, [f32; 4])> = Vec::new();
    let eff_w = workers.max(1).min(levels.len());
    if eff_w == 1 {
        for &(sw, sh, sc) in &levels {
            let (local, b_used) = scan_level(sw, sh, sc);
            backend = b_used;
            proposals.extend(local);
        }
    } else {
        let chunk = levels.len().div_ceil(eff_w);
        let mut parts: Vec<(Vec<(f32, [f32; 4])>, &'static str)> = Vec::with_capacity(eff_w);
        let mut err_msg: Option<String> = None;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (idx, slice) in levels.chunks(chunk).enumerate() {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut loc = Vec::new();
                    let mut b_last = disc_os_ffi::simd_kernels::face_recovery_vector_backend(allow_simd);
                    for &(sw, sh, sc) in slice {
                        let (l, bu) = scan_level(sw, sh, sc);
                        b_last = bu;
                        loc.extend(l);
                    }
                    (loc, b_last)
                }) {
                    Ok(h) => handles.push((idx, h)),
                    Err(e) => {
                        err_msg.get_or_insert_with(|| {
                            format!("Face detector P-Net worker {} failed to start: {e}", idx + 1)
                        });
                        break;
                    }
                }
            }
            for (idx, h) in handles {
                match h.join() {
                    Ok(res) => parts.push(res),
                    Err(_) => {
                        err_msg.get_or_insert_with(|| {
                            format!("Face detector P-Net worker {} panicked", idx + 1)
                        });
                    }
                }
            }
        });
        if let Some(e) = err_msg {
            return Err(e);
        }
        for (loc, b_used) in parts {
            backend = b_used;
            proposals.extend(loc);
        }
    }

    // Deterministic coarse NMS on P-Net proposals. The overlap ceiling and the
    // number of proposals handed to R-Net refinement are runtime settings; a
    // `max_proposals` of zero refines every surviving proposal.
    proposals.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1[1].total_cmp(&b.1[1]))
            .then_with(|| a.1[0].total_cmp(&b.1[0]))
    });
    let proposal_ceiling = usize::try_from(max_proposals).unwrap_or(usize::MAX);
    let mut kept_p: Vec<[f32; 4]> = Vec::new();
    for (_, pbox) in proposals {
        if kept_p.iter().all(|&k| iou_f32(pbox, k) < proposal_nms_iou as f32) {
            kept_p.push(pbox);
            if proposal_ceiling != usize::MAX && kept_p.len() >= proposal_ceiling {
                break;
            }
        }
    }
    if kept_p.is_empty() {
        return Ok((Vec::new(), backend));
    }

    // Stage 2: R-Net 48x48 refinement + centered re-refinement + 5-point landmark regression.
    let recenter_gate = stage_gate(threshold, refine_gate_ratio);
    let eval_proposal = |pbox: [f32; 4]| -> (Option<(f32, [f32; 4], [f32; 10])>, &'static str) {
        let cx = 0.5 * (pbox[0] + pbox[2]);
        let cy = 0.5 * (pbox[1] + pbox[3]);
        let side = (pbox[2] - pbox[0]).max(pbox[3] - pbox[1]) * 1.28;
        let sx0 = cx - side * 0.5;
        let sy0 = cy - side * 0.5;
        let crop = crop_extent_to_tensor(r, g, b, gw, gh, sx0, sy0, side, 48);
        let (mut prob, mut rb, mut rlm, mut b_used) = model.run_rnet(&crop, allow_simd);
        if prob < recenter_gate {
            return (None, b_used);
        }
        let mut cur_sx0 = sx0;
        let mut cur_sy0 = sy0;
        let mut cur_side = side;

        // Re-center 48x48 crop onto pass-1 predicted face box for tight landmark alignment
        // and robust confidence on heavily degraded faces.
        let p1_x0 = (cur_sx0 + rb[0] * cur_side).clamp(0.0, gw as f32);
        let p1_y0 = (cur_sy0 + rb[1] * cur_side).clamp(0.0, gh as f32);
        let p1_x1 = (cur_sx0 + rb[2] * cur_side).clamp(0.0, gw as f32);
        let p1_y1 = (cur_sy0 + rb[3] * cur_side).clamp(0.0, gh as f32);
        if p1_x1 - p1_x0 >= 10.0 && p1_y1 - p1_y0 >= 10.0 {
            let cx2 = 0.5 * (p1_x0 + p1_x1);
            let cy2 = 0.5 * (p1_y0 + p1_y1);
            let side2 = (p1_x1 - p1_x0).max(p1_y1 - p1_y0) * 1.26;
            let sx2 = cx2 - side2 * 0.5;
            let sy2 = cy2 - side2 * 0.5;
            let crop2 = crop_extent_to_tensor(r, g, b, gw, gh, sx2, sy2, side2, 48);
            let (prob2, rb2, rlm2, b2) = model.run_rnet(&crop2, allow_simd);
            b_used = b2;
            if prob2 >= prob || f64::from(prob2) >= threshold {
                prob = prob2;
                rb = rb2;
                rlm = rlm2;
                cur_sx0 = sx2;
                cur_sy0 = sy2;
                cur_side = side2;
            }
        }
        if f64::from(prob) < threshold {
            return (None, b_used);
        }
        let fx0 = (cur_sx0 + rb[0] * cur_side).clamp(0.0, gw as f32);
        let fy0 = (cur_sy0 + rb[1] * cur_side).clamp(0.0, gh as f32);
        let fx1 = (cur_sx0 + rb[2] * cur_side).clamp(0.0, gw as f32);
        let fy1 = (cur_sy0 + rb[3] * cur_side).clamp(0.0, gh as f32);
        if fx1 - fx0 < 10.0 || fy1 - fy0 < 10.0 {
            return (None, b_used);
        }
        let mut lm = [0.0f32; 10];
        for k in 0..5 {
            lm[2 * k] = (cur_sx0 + rlm[2 * k] * cur_side).clamp(0.0, gw as f32);
            lm[2 * k + 1] = (cur_sy0 + rlm[2 * k + 1] * cur_side).clamp(0.0, gh as f32);
        }
        (Some((prob, [fx0, fy0, fx1, fy1], lm)), b_used)
    };

    let mut refined: Vec<(f32, [f32; 4], [f32; 10])> = Vec::new();
    let r_workers = workers.max(1).min(kept_p.len());
    if r_workers == 1 {
        for &pb in &kept_p {
            let (opt, b_used) = eval_proposal(pb);
            backend = b_used;
            if let Some(hit) = opt {
                refined.push(hit);
            }
        }
    } else {
        let chunk = kept_p.len().div_ceil(r_workers);
        let mut parts: Vec<(Vec<(f32, [f32; 4], [f32; 10])>, &'static str)> =
            Vec::with_capacity(r_workers);
        let mut err_msg: Option<String> = None;
        std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for (idx, slice) in kept_p.chunks(chunk).enumerate() {
                match std::thread::Builder::new().spawn_scoped(scope, move || {
                    let mut loc = Vec::new();
                    let mut b_last =
                        disc_os_ffi::simd_kernels::face_recovery_vector_backend(allow_simd);
                    for &pb in slice {
                        let (opt, bu) = eval_proposal(pb);
                        b_last = bu;
                        if let Some(hit) = opt {
                            loc.push(hit);
                        }
                    }
                    (loc, b_last)
                }) {
                    Ok(h) => handles.push((idx, h)),
                    Err(e) => {
                        err_msg.get_or_insert_with(|| {
                            format!("Face detector R-Net worker {} failed to start: {e}", idx + 1)
                        });
                        break;
                    }
                }
            }
            for (idx, h) in handles {
                match h.join() {
                    Ok(res) => parts.push(res),
                    Err(_) => {
                        err_msg.get_or_insert_with(|| {
                            format!("Face detector R-Net worker {} panicked", idx + 1)
                        });
                    }
                }
            }
        });
        if let Some(e) = err_msg {
            return Err(e);
        }
        for (loc, b_used) in parts {
            backend = b_used;
            refined.extend(loc);
        }
    }

    // Deterministic NMS (IoU >= 0.25 or mutual center containment).
    refined.sort_by(|a, b| {
        b.0.total_cmp(&a.0)
            .then_with(|| a.1[1].total_cmp(&b.1[1]))
            .then_with(|| a.1[0].total_cmp(&b.1[0]))
    });
    let mut kept: Vec<(f32, [f32; 4], [f32; 10])> = Vec::new();
    for cand in refined {
        let dcx = 0.5 * (cand.1[0] + cand.1[2]);
        let dcy = 0.5 * (cand.1[1] + cand.1[3]);
        let suppressed = kept.iter().any(|ex| {
            if iou_f32(cand.1, ex.1) >= 0.25 {
                return true;
            }
            if dcx >= ex.1[0] && dcx <= ex.1[2] && dcy >= ex.1[1] && dcy <= ex.1[3] {
                return true;
            }
            let ecx = 0.5 * (ex.1[0] + ex.1[2]);
            let ecy = 0.5 * (ex.1[1] + ex.1[3]);
            if ecx >= cand.1[0] && ecx <= cand.1[2] && ecy >= cand.1[1] && ecy <= cand.1[3] {
                return true;
            }
            false
        });
        if !suppressed {
            kept.push(cand);
        }
    }

    if max_faces > 0 && kept.len() > max_faces as usize {
        kept.truncate(max_faces as usize);
    }

    // Project boxes and 5-point landmarks back to full-resolution frame coordinates.
    let mut out: Vec<NeuralDetection> = kept
        .into_iter()
        .filter_map(|(prob, bx, lm)| {
            let fx = (f64::from(bx[0]) * scale_x).round().max(0.0) as usize;
            let fy = (f64::from(bx[1]) * scale_y).round().max(0.0) as usize;
            let fw = ((f64::from(bx[2] - bx[0])) * scale_x).round().max(4.0) as usize;
            let fh = ((f64::from(bx[3] - bx[1])) * scale_y).round().max(4.0) as usize;
            let bounds = FaceBox {
                x: fx,
                y: fy,
                width: fw,
                height: fh,
            }
            .clamp_to_frame(src_w, src_h)?;
            if bounds.width < min_face_size as usize && bounds.height < min_face_size as usize {
                return None;
            }
            let landmarks_5pt = [
                [f64::from(lm[0]) * scale_x, f64::from(lm[1]) * scale_y],
                [f64::from(lm[2]) * scale_x, f64::from(lm[3]) * scale_y],
                [f64::from(lm[4]) * scale_x, f64::from(lm[5]) * scale_y],
                [f64::from(lm[6]) * scale_x, f64::from(lm[7]) * scale_y],
                [f64::from(lm[8]) * scale_x, f64::from(lm[9]) * scale_y],
            ];
            Some(NeuralDetection {
                bounds,
                confidence: f64::from(prob),
                landmarks_5pt,
            })
        })
        .collect();

    // Reading order: top-to-bottom row bands, left-to-right.
    out.sort_by(|a, b| {
        let row_a = a.bounds.y / a.bounds.height.max(1);
        let row_b = b.bounds.y / b.bounds.height.max(1);
        row_a
            .cmp(&row_b)
            .then_with(|| a.bounds.x.cmp(&b.bounds.x))
            .then_with(|| a.bounds.y.cmp(&b.bounds.y))
    });

    Ok((out, backend))
}
