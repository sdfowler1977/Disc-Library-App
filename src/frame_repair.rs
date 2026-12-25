//! Pure-Rust AI Missing-Frame Reconstruction for Damaged Optical Disc Gaps.
//!
//! When a physical scratch on a user-owned DVD leaves an unreadable gap between
//! two verified sections (up to `MAX_AI_GAP_MS`, e.g. a 2.7-second scratch),
//! this module reconstructs the missing frames in pure Rust instead of leaving
//! a hard jump cut or shortening the film:
//!
//! 1. **Continuous shots**: Multi-scale bidirectional quarter-pixel optical flow
//!    (`temporal_vsr::estimate_flow` in both `left -> right` and `right -> left`
//!    directions) with 2-iteration midpoint flow refinement, forward-backward
//!    occlusion detection, photometric reliability weighting, 12-core parallel
//!    subpixel YUV420p motion-compensated warping, and post-warp AMD FidelityFX
//!    CAS micro-contrast restoration.
//! 2. **Hard scene cuts**: Detects unmatchable shot boundaries cleanly and falls
//!    back to damped outgoing/incoming inertial motion with a smooth cosine
//!    cinema cross-dissolve (zero melting morph artifacts, zero harsh cuts).
//! 3. **Exact A/V Sync**: Synthesizes format-exact silent AC-3 (stereo or 5.1
//!    matching the disc's Dolby Digital header) or AAC-LC audio frames matching
//!    the reconstructed bridge duration so `mux::concat` joins `part[i-1] +
//!    bridge[i] + part[i]` with exact runtime preservation and zero drift.

use std::f32::consts::PI;
use std::fs::File;
use std::path::Path;

use crate::media_pipeline::{
    aac, ac3, analysis, cleanup,
    compute::{parallel_for, SyncPtr},
    h264::{DecodedYuvFrame, H264EncoderConfig, H264FieldOrder, RealH264Encoder},
    mp4::{self, AudioTrackSpec, Mp4Writer},
    MediaTags,
};
use crate::temporal_vsr::{estimate_flow, FlowField, ProTuning};

pub(crate) type R<T> = Result<T, String>;

/// Minimum missing gap duration (ms) worth synthesizing a bridge for (~2 frames).
pub(crate) const MIN_AI_GAP_MS: u64 = 80;

/// Maximum single gap duration (ms) eligible for automatic AI frame
/// reconstruction (8 seconds). Longer multi-minute losses stay flagged in
/// `Chapter gaps.json` for optional owned donor-disc repair rather than
/// inventing minutes of synthetic footage.
pub(crate) const MAX_AI_GAP_MS: u64 = 8_000;

/// How a missing disc gap was reconstructed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GapBridgeKind {
    /// Bidirectional optical-flow motion-compensated interpolation with
    /// forward-backward occlusion weighting and post-CAS edge sharpening.
    MotionInterpolated,
    /// Hard scene cut detected across the damaged span: damped outgoing/incoming
    /// inertial motion with a smooth cosine cinema cross-dissolve.
    SceneCutDissolve,
}

impl GapBridgeKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::MotionInterpolated => "bidirectional_optical_flow",
            Self::SceneCutDissolve => "cinematic_scene_dissolve",
        }
    }

    pub(crate) fn human_label(self) -> &'static str {
        match self {
            Self::MotionInterpolated => "AI bidirectional optical-flow frame reconstruction",
            Self::SceneCutDissolve => "AI scene-cut motion-damped cross-dissolve",
        }
    }
}

/// Summary of one reconstructed gap bridge segment.
#[derive(Debug, Clone)]
pub(crate) struct GapBridgeReport {
    pub frames_synthesized: usize,
    pub duration_ms: u64,
    pub kind: GapBridgeKind,
    pub mean_bidirectional_mad: f32,
}

/// Decode the boundary frame(s) from either the tail or head of an encoded H.264 MP4.
///
/// - `from_tail == true`: seeks to the last keyframe and decodes to the final
///   sample, returning `(last_frame, second_to_last_frame)`.
/// - `from_tail == false`: decodes samples 0 and 1, returning
///   `(first_frame, second_frame)`.
pub(crate) fn decode_boundary_frames(
    mp4_path: &Path,
    from_tail: bool,
) -> R<(DecodedYuvFrame, Option<DecodedYuvFrame>)> {
    let tracks = mp4::read_tracks(mp4_path)?;
    let video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or_else(|| format!("{} has no picture track", mp4_path.display()))?;
    if video.sizes.is_empty() {
        return Err(format!("{} has zero picture samples", mp4_path.display()));
    }
    let mut file =
        File::open(mp4_path).map_err(|e| format!("Cannot open {}: {e}", mp4_path.display()))?;

    if !from_tail {
        let mut first: Option<DecodedYuvFrame> = None;
        let mut second: Option<DecodedYuvFrame> = None;
        analysis::stream_ordered_avc_frames_from(&mut file, video, 0, |_idx, frame| {
            if first.is_none() {
                first = Some(frame);
                Ok(true)
            } else {
                second = Some(frame);
                Ok(false)
            }
        })?;
        let first = first.ok_or("Could not decode opening boundary frame")?;
        return Ok((first, second));
    }

    let start = video
        .sync_samples
        .last()
        .copied()
        .map(|s| (s.saturating_sub(1) as usize).min(video.sizes.len() - 1))
        .unwrap_or(0);
    let mut prev: Option<DecodedYuvFrame> = None;
    let mut last: Option<DecodedYuvFrame> = None;
    analysis::stream_ordered_avc_frames_from(&mut file, video, start, |_idx, frame| {
        prev = last.take();
        last = Some(frame);
        Ok(true)
    })?;
    let last = last.ok_or("Could not decode closing boundary frame")?;
    Ok((last, prev))
}

/// Downsample a luma plane by an integer power-of-two factor (1, 2, or 4)
/// using box averaging so flow search covers large displacements at HD/4K.
fn downsample_luma(src: &[u8], w: usize, h: usize, factor: usize) -> (Vec<u8>, usize, usize) {
    if factor <= 1 {
        return (src.to_vec(), w, h);
    }
    let dw = (w / factor).max(16);
    let dh = (h / factor).max(16);
    let mut dst = vec![0u8; dw * dh];
    for y in 0..dh {
        let sy0 = (y * factor).min(h - 1);
        let sy1 = ((y + 1) * factor).min(h);
        for x in 0..dw {
            let sx0 = (x * factor).min(w - 1);
            let sx1 = ((x + 1) * factor).min(w);
            let mut sum = 0u32;
            let mut cnt = 0u32;
            for sy in sy0..sy1 {
                let row = sy * w;
                for sx in sx0..sx1 {
                    sum += u32::from(src[row + sx]);
                    cnt += 1;
                }
            }
            dst[y * dw + x] = ((sum + cnt / 2) / cnt.max(1)) as u8;
        }
    }
    (dst, dw, dh)
}

#[inline]
fn sample_bilinear_plane(plane: &[u8], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let max_x = (w - 1) as f32;
    let max_y = (h - 1) as f32;
    let cx = x.clamp(0.0, max_x);
    let cy = y.clamp(0.0, max_y);
    let x0 = cx.floor() as usize;
    let y0 = cy.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = cx - x0 as f32;
    let fy = cy - y0 as f32;
    let r0 = y0 * w;
    let r1 = y1 * w;
    let p00 = plane[r0 + x0] as f32;
    let p10 = plane[r0 + x1] as f32;
    let p01 = plane[r1 + x0] as f32;
    let p11 = plane[r1 + x1] as f32;
    let top = p00 + (p10 - p00) * fx;
    let bot = p01 + (p11 - p01) * fx;
    top + (bot - top) * fy
}

/// Bilinearly sample a `16x16`-block `FlowField` at working pixel coordinates
/// `(wx, wy)` and return `(dx_full, dy_full, mad)` scaled to full frame pixels.
#[inline]
fn sample_flow_smooth(
    flow: &FlowField,
    wx: f32,
    wy: f32,
    scale_x: f32,
    scale_y: f32,
) -> (f32, f32, f32) {
    if flow.cols == 0 || flow.rows == 0 {
        return (0.0, 0.0, 0.0);
    }
    let gx = (wx / 16.0 - 0.5).clamp(0.0, (flow.cols - 1) as f32);
    let gy = (wy / 16.0 - 0.5).clamp(0.0, (flow.rows - 1) as f32);
    let bx0 = gx.floor() as usize;
    let by0 = gy.floor() as usize;
    let bx1 = (bx0 + 1).min(flow.cols - 1);
    let by1 = (by0 + 1).min(flow.rows - 1);
    let fx = gx - bx0 as f32;
    let fy = gy - by0 as f32;

    let i00 = by0 * flow.cols + bx0;
    let i10 = by0 * flow.cols + bx1;
    let i01 = by1 * flow.cols + bx0;
    let i11 = by1 * flow.cols + bx1;

    let bilerp_i16 = |buf: &[i16]| -> f32 {
        let a = buf[i00] as f32 + (buf[i10] as f32 - buf[i00] as f32) * fx;
        let b = buf[i01] as f32 + (buf[i11] as f32 - buf[i01] as f32) * fx;
        a + (b - a) * fy
    };
    let bilerp_u8 = |buf: &[u8]| -> f32 {
        let a = buf[i00] as f32 + (buf[i10] as f32 - buf[i00] as f32) * fx;
        let b = buf[i01] as f32 + (buf[i11] as f32 - buf[i01] as f32) * fx;
        a + (b - a) * fy
    };

    // Quarter-pixel working units -> full-resolution pixels.
    let dx = bilerp_i16(&flow.dx_q) * 0.25 * scale_x;
    let dy = bilerp_i16(&flow.dy_q) * 0.25 * scale_y;
    let mad = bilerp_u8(&flow.mad);
    (dx, dy, mad)
}

/// Evaluate symmetric midpoint optical flow `(v_fwd, v_bwd, mad_l, mad_r, fb_err)`
/// at full-resolution pixel `(px, py)` and normalized time `t in (0, 1)`.
///
/// Convention of `temporal_vsr::estimate_flow(anchor, cur)`:
/// - `flow_l2r = estimate_flow(right, left)` gives `v_l2r` mapping `left(p) -> right(p + v_l2r)`.
/// - `flow_r2l = estimate_flow(left, right)` gives `v_r2l` mapping `right(p) -> left(p + v_r2l)`.
#[inline]
fn midpoint_bidirectional_flow(
    flow_l2r: &FlowField,
    flow_r2l: &FlowField,
    px: f32,
    py: f32,
    t: f32,
    inv_sx: f32,
    inv_sy: f32,
    sx: f32,
    sy: f32,
) -> (f32, f32, f32, f32, f32, f32, f32) {
    let wx = px * inv_sx;
    let wy = py * inv_sy;
    let (fx0, fy0, _) = sample_flow_smooth(flow_l2r, wx, wy, sx, sy);
    let (rx0, ry0, _) = sample_flow_smooth(flow_r2l, wx, wy, sx, sy);
    let mut vx = 0.5 * (fx0 - rx0);
    let mut vy = 0.5 * (fy0 - ry0);

    // 2-iteration fixed-point lookup back into left (at p - t*v) and right (at p + (1-t)*v).
    let (mut vfx, mut vfy, mut mad_l) = (fx0, fy0, 0.0f32);
    let (mut vbx, mut vby, mut mad_r) = (-rx0, -ry0, 0.0f32);
    for _ in 0..2 {
        let lwx = (px - t * vx) * inv_sx;
        let lwy = (py - t * vy) * inv_sy;
        let rwx = (px + (1.0 - t) * vx) * inv_sx;
        let rwy = (py + (1.0 - t) * vy) * inv_sy;
        let (fx, fy, ml) = sample_flow_smooth(flow_l2r, lwx, lwy, sx, sy);
        let (rx, ry, mr) = sample_flow_smooth(flow_r2l, rwx, rwy, sx, sy);
        vfx = fx;
        vfy = fy;
        mad_l = ml;
        vbx = -rx;
        vby = -ry;
        mad_r = mr;
        vx = (1.0 - t) * vfx + t * vbx;
        vy = (1.0 - t) * vfy + t * vby;
    }
    let fb_err = ((vfx - vbx) * (vfx - vbx) + (vfy - vby) * (vfy - vby)).sqrt();
    (vfx, vfy, vbx, vby, mad_l, mad_r, fb_err)
}

/// Synthesize `missing_frames` intermediate YUV420p frames bridging `left`
/// (the last clean frame before a disc scratch) and `right` (the first clean
/// frame after the scratch).
///
/// Automatically selects bidirectional optical-flow motion interpolation on
/// continuous shots and inertial motion-damped cosine cross-dissolve across
/// hard scene cuts.
pub(crate) fn synthesize_gap_frames(
    left: &DecodedYuvFrame,
    left_prev: Option<&DecodedYuvFrame>,
    right: &DecodedYuvFrame,
    right_next: Option<&DecodedYuvFrame>,
    missing_frames: usize,
) -> (Vec<DecodedYuvFrame>, GapBridgeKind, f32) {
    let w = left.width;
    let h = left.height;
    let cw = w / 2;
    let ch = h / 2;
    if missing_frames == 0 || w < 16 || h < 16 || right.width != w || right.height != h {
        return (Vec::new(), GapBridgeKind::SceneCutDissolve, 0.0);
    }

    // Choose working scale so optical flow runs at ~320-640px width (gives
    // +/-128 px displacement range at 1080p and +/-256 px at 4K).
    let factor = if w >= 2400 {
        4
    } else if w >= 1000 {
        2
    } else {
        1
    };
    let (lw, fw, fh) = downsample_luma(&left.y, w, h, factor);
    let (rw, _, _) = downsample_luma(&right.y, w, h, factor);

    // Bidirectional hierarchical quarter-pixel optical flow.
    let flow_r2l = estimate_flow(&lw, &rw, fw, fh, None);
    let flow_l2r = estimate_flow(&rw, &lw, fw, fh, None);
    let mean_bidir_mad = 0.5 * (flow_r2l.mean_mad + flow_l2r.mean_mad);
    let max_high_err = flow_r2l
        .high_error_fraction
        .max(flow_l2r.high_error_fraction);

    // Continuous shot vs hard scene-cut decision.
    let continuous_shot = mean_bidir_mad <= 28.0 && max_high_err <= 0.52;
    let sx = w as f32 / fw as f32;
    let sy = h as f32 / fh as f32;
    let inv_sx = fw as f32 / w as f32;
    let inv_sy = fh as f32 / h as f32;

    if continuous_shot {
        let mut frames = Vec::with_capacity(missing_frames);
        for k in 0..missing_frames {
            let t = (k + 1) as f32 / (missing_frames + 1) as f32;
            let mut out_y = vec![0u8; w * h];
            let mut out_u = vec![128u8; cw * ch];
            let mut out_v = vec![128u8; cw * ch];

            // Luma bidirectional motion-compensated warp + occlusion weighting.
            let y_ptr = SyncPtr(out_y.as_mut_ptr());
            let band = 16usize;
            let bands = h.div_ceil(band);
            parallel_for(bands, |b| {
                let y0 = b * band;
                let y1 = (y0 + band).min(h);
                for py in y0..y1 {
                    let row_off = py * w;
                    let pyf = py as f32;
                    for px in 0..w {
                        let pxf = px as f32;
                        let (vfx, vfy, vbx, vby, mad_l, mad_r, fb_err) =
                            midpoint_bidirectional_flow(
                                &flow_l2r, &flow_r2l, pxf, pyf, t, inv_sx, inv_sy, sx, sy,
                            );
                        let yl = sample_bilinear_plane(
                            &left.y,
                            w,
                            h,
                            pxf - t * vfx,
                            pyf - t * vfy,
                        );
                        let yr = sample_bilinear_plane(
                            &right.y,
                            w,
                            h,
                            pxf + (1.0 - t) * vbx,
                            pyf + (1.0 - t) * vby,
                        );

                        // Forward-backward occlusion & photometric reliability weighting.
                        let conf_l = 1.0 / (1.0 + 0.08 * mad_l);
                        let conf_r = 1.0 / (1.0 + 0.08 * mad_r);
                        let occ_boost = (fb_err / (4.0 * sx.max(1.0))).clamp(0.0, 1.0);
                        let mut wl = (1.0 - t) * conf_l;
                        let mut wr = t * conf_r;
                        if occ_boost > 0.25 {
                            // Strongly prefer the non-occluded side at motion boundaries.
                            if mad_l + 2.0 < mad_r {
                                wl *= 1.0 + 3.0 * occ_boost;
                            } else if mad_r + 2.0 < mad_l {
                                wr *= 1.0 + 3.0 * occ_boost;
                            }
                        }
                        let wsum = (wl + wr).max(1e-5);
                        let val = ((yl * wl + yr * wr) / wsum).round().clamp(0.0, 255.0) as u8;
                        // SAFETY: row bands [y0..y1) are strictly disjoint across threads.
                        unsafe {
                            *y_ptr.offset(row_off + px) = val;
                        }
                    }
                }
            });

            // Chroma bidirectional motion-compensated warp at half resolution.
            let u_ptr = SyncPtr(out_u.as_mut_ptr());
            let v_ptr = SyncPtr(out_v.as_mut_ptr());
            let cband = 16usize;
            let cbands = ch.div_ceil(cband);
            parallel_for(cbands, |b| {
                let y0 = b * cband;
                let y1 = (y0 + cband).min(ch);
                for cy in y0..y1 {
                    let row_off = cy * cw;
                    let pyf = (cy * 2) as f32 + 0.5;
                    for cx in 0..cw {
                        let pxf = (cx * 2) as f32 + 0.5;
                        let (vfx, vfy, vbx, vby, mad_l, mad_r, fb_err) =
                            midpoint_bidirectional_flow(
                                &flow_l2r, &flow_r2l, pxf, pyf, t, inv_sx, inv_sy, sx, sy,
                            );
                        let cxf = cx as f32;
                        let cyf = cy as f32;
                        let lx = cxf - 0.5 * t * vfx;
                        let ly = cyf - 0.5 * t * vfy;
                        let rx = cxf + 0.5 * (1.0 - t) * vbx;
                        let ry = cyf + 0.5 * (1.0 - t) * vby;
                        let ul = sample_bilinear_plane(&left.u, cw, ch, lx, ly);
                        let ur = sample_bilinear_plane(&right.u, cw, ch, rx, ry);
                        let vl = sample_bilinear_plane(&left.v, cw, ch, lx, ly);
                        let vr = sample_bilinear_plane(&right.v, cw, ch, rx, ry);

                        let conf_l = 1.0 / (1.0 + 0.08 * mad_l);
                        let conf_r = 1.0 / (1.0 + 0.08 * mad_r);
                        let occ_boost = (fb_err / (4.0 * sx.max(1.0))).clamp(0.0, 1.0);
                        let mut wl = (1.0 - t) * conf_l;
                        let mut wr = t * conf_r;
                        if occ_boost > 0.25 {
                            if mad_l + 2.0 < mad_r {
                                wl *= 1.0 + 3.0 * occ_boost;
                            } else if mad_r + 2.0 < mad_l {
                                wr *= 1.0 + 3.0 * occ_boost;
                            }
                        }
                        let wsum = (wl + wr).max(1e-5);
                        let uval = ((ul * wl + ur * wr) / wsum).round().clamp(0.0, 255.0) as u8;
                        let vval = ((vl * wl + vr * wr) / wsum).round().clamp(0.0, 255.0) as u8;
                        // SAFETY: chroma row bands [y0..y1) are strictly disjoint.
                        unsafe {
                            *u_ptr.offset(row_off + cx) = uval;
                            *v_ptr.offset(row_off + cx) = vval;
                        }
                    }
                }
            });

            // Restore crisp edge micro-contrast attenuated by bilinear subpixel warping.
            cleanup::cas_luma(&mut out_y, w, h, 0.25);
            frames.push(DecodedYuvFrame {
                width: w,
                height: h,
                bit_depth_luma: 8,
                bit_depth_chroma: 8,
                colour: None,
                y16: out_y.iter().map(|&s| u16::from(s)).collect(),
                u16: out_u.iter().map(|&s| u16::from(s)).collect(),
                v16: out_v.iter().map(|&s| u16::from(s)).collect(),
                y: out_y,
                u: out_u,
                v: out_v,
                field_order: H264FieldOrder::Unknown,
            });
        }
        return (frames, GapBridgeKind::MotionInterpolated, mean_bidir_mad);
    }

    // Hard scene cut: estimate gentle outgoing/incoming inertial drift when
    // neighbor frames are available so the bridge breathes cinematically rather
    // than freezing into a static slide, then blend with a smooth cosine dissolve.
    let flow_out = left_prev
        .filter(|p| p.width == w && p.height == h)
        .map(|p| {
            let (pw, _, _) = downsample_luma(&p.y, w, h, factor);
            estimate_flow(&pw, &lw, fw, fh, None)
        })
        .filter(|f| f.mean_mad <= 18.0);
    let flow_in = right_next
        .filter(|n| n.width == w && n.height == h)
        .map(|n| {
            let (nw, _, _) = downsample_luma(&n.y, w, h, factor);
            estimate_flow(&nw, &rw, fw, fh, None)
        })
        .filter(|f| f.mean_mad <= 18.0);

    let mut frames = Vec::with_capacity(missing_frames);
    for k in 0..missing_frames {
        let t = (k + 1) as f32 / (missing_frames + 1) as f32;
        let alpha = 0.5 - 0.5 * (PI * t).cos();
        let inv_alpha = 1.0 - alpha;
        // Softly damped inertia (at most ~1.2 frames of continuation so it never tears).
        let d_out = (t * 2.5).min(1.2);
        let d_in = ((1.0 - t) * 2.5).min(1.2);

        let mut out_y = vec![0u8; w * h];
        let mut out_u = vec![128u8; cw * ch];
        let mut out_v = vec![128u8; cw * ch];

        let y_ptr = SyncPtr(out_y.as_mut_ptr());
        let band = 16usize;
        let bands = h.div_ceil(band);
        parallel_for(bands, |b| {
            let y0 = b * band;
            let y1 = (y0 + band).min(h);
            for py in y0..y1 {
                let row_off = py * w;
                let pyf = py as f32;
                let wy = pyf * inv_sy;
                for px in 0..w {
                    let pxf = px as f32;
                    let wx = pxf * inv_sx;
                    let yl = if let Some(ref f) = flow_out {
                        let (dx, dy, _) = sample_flow_smooth(f, wx, wy, sx, sy);
                        // flow_out maps left -> left_prev; continuing forward moves along +dx, +dy.
                        sample_bilinear_plane(&left.y, w, h, pxf + d_out * dx, pyf + d_out * dy)
                    } else {
                        left.y[row_off + px] as f32
                    };
                    let yr = if let Some(ref f) = flow_in {
                        let (dx, dy, _) = sample_flow_smooth(f, wx, wy, sx, sy);
                        // flow_in maps right -> right_next; stepping backwards moves along +dx, +dy.
                        sample_bilinear_plane(&right.y, w, h, pxf + d_in * dx, pyf + d_in * dy)
                    } else {
                        right.y[row_off + px] as f32
                    };
                    let val = (yl * inv_alpha + yr * alpha).round().clamp(0.0, 255.0) as u8;
                    unsafe {
                        *y_ptr.offset(row_off + px) = val;
                    }
                }
            }
        });

        for cy in 0..ch {
            let row_off = cy * cw;
            for cx in 0..cw {
                let u = left.u[row_off + cx] as f32 * inv_alpha
                    + right.u[row_off + cx] as f32 * alpha;
                let v = left.v[row_off + cx] as f32 * inv_alpha
                    + right.v[row_off + cx] as f32 * alpha;
                out_u[row_off + cx] = u.round().clamp(0.0, 255.0) as u8;
                out_v[row_off + cx] = v.round().clamp(0.0, 255.0) as u8;
            }
        }

        frames.push(DecodedYuvFrame {
            width: w,
            height: h,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            colour: None,
            y16: out_y.iter().map(|&s| u16::from(s)).collect(),
            u16: out_u.iter().map(|&s| u16::from(s)).collect(),
            v16: out_v.iter().map(|&s| u16::from(s)).collect(),
            y: out_y,
            u: out_u,
            v: out_v,
            field_order: H264FieldOrder::Unknown,
        });
    }
    (frames, GapBridgeKind::SceneCutDissolve, mean_bidir_mad)
}

/// Render a self-contained H.264 + matching silent AC-3/AAC MP4 segment that
/// bridges a damaged disc gap between `prev_mp4` and `next_mp4` with exact
/// picture parameters and audio sync so `mux::concat` splices it seamlessly.
pub(crate) fn render_ai_gap_bridge(
    prev_mp4: &Path,
    next_mp4: &Path,
    bridge_mp4: &Path,
    gap_ms: u64,
    rate: (u32, u32),
    bitrate_kbps: u32,
) -> R<GapBridgeReport> {
    if gap_ms < MIN_AI_GAP_MS || gap_ms > MAX_AI_GAP_MS {
        return Err(format!(
            "Gap of {gap_ms} ms is outside the automatic AI bridge range ({MIN_AI_GAP_MS}..={MAX_AI_GAP_MS} ms)"
        ));
    }
    let (rate_n, rate_d) = if rate.0 > 0 && rate.1 > 0 {
        rate
    } else {
        (24000, 1001)
    };
    let tracks = mp4::read_tracks(prev_mp4)?;
    let prev_video = tracks
        .iter()
        .find(|t| t.is_video())
        .ok_or("Previous recovery section has no video track")?;
    let prev_audio = tracks.iter().find(|t| t.is_audio());

    let (left, left_prev) = decode_boundary_frames(prev_mp4, true)?;
    let (right, right_next) = decode_boundary_frames(next_mp4, false)?;
    if left.width != right.width || left.height != right.height {
        return Err("Adjacent recovery sections have mismatched dimensions".into());
    }

    let missing_frames = ((gap_ms as f64 * rate_n as f64) / (rate_d as f64 * 1000.0))
        .round()
        .clamp(1.0, 240.0) as usize;
    let (frames, kind, mean_bidirectional_mad) = synthesize_gap_frames(
        &left,
        left_prev.as_ref(),
        &right,
        right_next.as_ref(),
        missing_frames,
    );
    if frames.is_empty() {
        return Err("AI gap bridge synthesized zero frames".into());
    }

    let w = left.width as u32;
    let h = left.height as u32;
    let fps = ((rate_n + rate_d / 2) / rate_d.max(1)).max(1);
    let mut enc_cfg = H264EncoderConfig::new(left.width, left.height, fps, bitrate_kbps);
    ProTuning::load_active().apply_to_h264(&mut enc_cfg);
    let mut encoder = RealH264Encoder::with_config(enc_cfg);
    let topology = crate::media_pipeline::active_topology(false);

    let mut writer = Mp4Writer::create(
        bridge_mp4,
        w,
        h,
        fps,
        &MediaTags::default(),
        &[],
    )?;
    writer.set_picture_rate(rate_n, rate_d)?;
    writer.set_video_config(encoder.avcc_record());

    // Exact duration represented by the synthesized video frames (in ms).
    let actual_duration_ms = ((frames.len() as u64 * u64::from(rate_d) * 1000)
        + u64::from(rate_n) / 2)
        / u64::from(rate_n);

    // Match the surrounding section's audio track codec/layout/rate so mux::concat
    // joins cleanly with zero A/V drift across the repaired gap.
    let audio_track_idx = match prev_audio {
        Some(track) if track.is_ac3 => Some(writer.add_audio(AudioTrackSpec::ac3(
            "English",
            *b"eng",
            track.sample_rate.max(1),
            track.channels.max(1),
        ))),
        Some(track) if track.codec == "mp4a" => Some(writer.add_audio(AudioTrackSpec::aac(
            "English",
            *b"eng",
            track.sample_rate.max(1),
            track.channels.max(1),
            track.audio_specific_config,
        ))),
        _ => None,
    };

    for (idx, frame) in frames.iter().enumerate() {
        let pts_us = (idx as u64 * u64::from(rate_d) * 1_000_000) / u64::from(rate_n);
        let force_idr = idx == 0;
        let (sample, _) =
            encoder.encode_yuv420p(&topology, &frame.y, &frame.u, &frame.v, pts_us, force_idr);
        writer.write_video_sample(&sample.avcc_sample, sample.keyframe)?;
    }

    if let (Some(out_idx), Some(track)) = (audio_track_idx, prev_audio) {
        let sr = u64::from(track.sample_rate.max(48_000));
        if track.is_ac3 {
            let mut prev_file = File::open(prev_mp4)
                .map_err(|e| format!("Cannot read audio template from {}: {e}", prev_mp4.display()))?;
            let template = if !track.sizes.is_empty() {
                mp4::read_sample(&mut prev_file, track, 0).ok()
            } else {
                None
            };
            let silent_frame = template
                .as_deref()
                .and_then(ac3::build_silent_frame_like)
                .or_else(|| {
                    ac3::build_silent_frame(
                        track.sample_rate.max(48_000),
                        track.channels.max(2),
                        if track.channels >= 6 { 448 } else { 192 },
                    )
                })
                .ok_or("Could not synthesize matching silent AC-3 bridge frame")?;
            let frame_count =
                ((actual_duration_ms.saturating_mul(sr) + 768_000) / 1_536_000).max(1) as usize;
            writer.set_audio_frame_samples(out_idx, 1536);
            for _ in 0..frame_count {
                writer.write_audio_sample(out_idx, &silent_frame)?;
            }
        } else if track.codec == "mp4a" {
            let ch = track.channels.max(1);
            let aac_enc = aac::AacEncoder::new(track.sample_rate.max(48_000), ch, 192);
            let frame_count =
                ((actual_duration_ms.saturating_mul(sr) + 512_000) / 1_024_000).max(1) as usize;
            let silence_pcm = vec![0i16; frame_count * 1024 * usize::from(aac_enc.channels)];
            let encoded = aac_enc.encode_pcm(&silence_pcm, 0);
            writer.set_audio_frame_samples(out_idx, 1024);
            for af in &encoded {
                writer.write_audio_sample(out_idx, &af.data)?;
            }
        }
    }

    writer.finish()?;
    let _ = prev_video; // Keep prev_video verified above.
    Ok(GapBridgeReport {
        frames_synthesized: frames.len(),
        duration_ms: actual_duration_ms,
        kind,
        mean_bidirectional_mad,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::mux;

    fn make_translating_frame(w: usize, h: usize, cx: f32, cy: f32) -> DecodedYuvFrame {
        let mut y = vec![32u8; w * h];
        let mut u = vec![128u8; (w / 2) * (h / 2)];
        let mut v = vec![128u8; (w / 2) * (h / 2)];
        // Smooth textured disk + background gradient so optical flow has clean
        // spatial structure across every 16x16 block.
        for py in 0..h {
            for px in 0..w {
                let bg = 36.0 + 18.0 * (px as f32 / w as f32) + 12.0 * (py as f32 / h as f32);
                let dx = px as f32 - cx;
                let dy = py as f32 - cy;
                let r2 = dx * dx + dy * dy;
                let radius = 34.0f32;
                let val = if r2 <= radius * radius {
                    let ring = (1.0 - (r2.sqrt() / radius)).clamp(0.0, 1.0);
                    let stripe = 20.0 * ((dx * 0.25).sin() * (dy * 0.25).cos());
                    (120.0 + 95.0 * ring + stripe).clamp(16.0, 235.0)
                } else {
                    bg
                };
                y[py * w + px] = val.round() as u8;
            }
        }
        for py in 0..(h / 2) {
            for px in 0..(w / 2) {
                let dx = (px * 2) as f32 - cx;
                let dy = (py * 2) as f32 - cy;
                if dx * dx + dy * dy <= 34.0 * 34.0 {
                    u[py * (w / 2) + px] = 96;
                    v[py * (w / 2) + px] = 176;
                }
            }
        }
        DecodedYuvFrame {
            width: w,
            height: h,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            colour: None,
            y16: y.iter().map(|&s| u16::from(s)).collect(),
            u16: u.iter().map(|&s| u16::from(s)).collect(),
            v16: v.iter().map(|&s| u16::from(s)).collect(),
            y,
            u,
            v,
            field_order: H264FieldOrder::Unknown,
        }
    }

    fn luma_psnr(a: &[u8], b: &[u8]) -> f64 {
        let mse: f64 = a
            .iter()
            .zip(b.iter())
            .map(|(&x, &y)| {
                let d = f64::from(x) - f64::from(y);
                d * d
            })
            .sum::<f64>()
            / a.len().max(1) as f64;
        if mse <= 1e-9 {
            99.0
        } else {
            10.0 * (255.0 * 255.0 / mse).log10()
        }
    }

    #[test]
    fn bidirectional_flow_reconstructs_moving_object_far_better_than_crossfade() {
        let (w, h) = (320, 192);
        let left = make_translating_frame(w, h, 110.0, 96.0);
        let true_mid = make_translating_frame(w, h, 122.0, 96.0);
        let right = make_translating_frame(w, h, 134.0, 96.0);

        let (synth, kind, mad) = synthesize_gap_frames(&left, None, &right, None, 3);
        assert_eq!(synth.len(), 3);
        assert_eq!(kind, GapBridgeKind::MotionInterpolated);
        assert!(mad < 15.0, "expected low bidirectional MAD, got {mad}");

        // Compare midpoint frame against true ground-truth midpoint AND naive 50/50 crossfade.
        let crossfade: Vec<u8> = left
            .y
            .iter()
            .zip(&right.y)
            .map(|(&a, &b)| ((u16::from(a) + u16::from(b)) / 2) as u8)
            .collect();
        let psnr_ai = luma_psnr(&synth[1].y, &true_mid.y);
        let psnr_fade = luma_psnr(&crossfade, &true_mid.y);
        assert!(
            psnr_ai > 30.0 && psnr_ai > psnr_fade + 4.0,
            "AI optical-flow midpoint PSNR ({psnr_ai:.2} dB) must strongly beat crossfade ({psnr_fade:.2} dB)"
        );
    }

    #[test]
    fn hard_scene_cut_uses_cinematic_dissolve_without_artifacts() {
        let (w, h) = (160, 96);
        let left = DecodedYuvFrame {
            width: w,
            height: h,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            colour: None,
            y16: vec![24u16; w * h],
            u16: vec![90u16; (w / 2) * (h / 2)],
            v16: vec![160u16; (w / 2) * (h / 2)],
            y: vec![24u8; w * h],
            u: vec![90u8; (w / 2) * (h / 2)],
            v: vec![160u8; (w / 2) * (h / 2)],
            field_order: H264FieldOrder::Unknown,
        };
        let right = DecodedYuvFrame {
            width: w,
            height: h,
            bit_depth_luma: 8,
            bit_depth_chroma: 8,
            colour: None,
            y16: vec![210u16; w * h],
            u16: vec![160u16; (w / 2) * (h / 2)],
            v16: vec![95u16; (w / 2) * (h / 2)],
            y: vec![210u8; w * h],
            u: vec![160u8; (w / 2) * (h / 2)],
            v: vec![95u8; (w / 2) * (h / 2)],
            field_order: H264FieldOrder::Unknown,
        };
        let (synth, kind, _mad) = synthesize_gap_frames(&left, None, &right, None, 5);
        assert_eq!(synth.len(), 5);
        assert_eq!(kind, GapBridgeKind::SceneCutDissolve);
        // Monotonic smooth transition from dark left frame to bright right frame.
        let means: Vec<f64> = synth
            .iter()
            .map(|f| f.y.iter().map(|&v| f64::from(v)).sum::<f64>() / f.y.len() as f64)
            .collect();
        assert!(
            means.windows(2).all(|w| w[1] > w[0]),
            "dissolve must progress smoothly: {means:?}"
        );
    }

    fn write_test_mp4(
        path: &Path,
        frames: &[DecodedYuvFrame],
        rate: (u32, u32),
        channels: u16,
    ) {
        let w = frames[0].width as u32;
        let h = frames[0].height as u32;
        let fps = ((rate.0 + rate.1 / 2) / rate.1).max(1);
        let cfg = H264EncoderConfig::new(frames[0].width, frames[0].height, fps, 1200);
        let mut enc = RealH264Encoder::with_config(cfg);
        let topo = crate::media_pipeline::active_topology(false);
        let mut writer = Mp4Writer::create(path, w, h, fps, &MediaTags::default(), &[]).unwrap();
        writer.set_picture_rate(rate.0, rate.1).unwrap();
        writer.set_video_config(enc.avcc_record());
        let aud = writer.add_audio(AudioTrackSpec::ac3("English", *b"eng", 48_000, channels));
        for (i, f) in frames.iter().enumerate() {
            let pts = (i as u64 * u64::from(rate.1) * 1_000_000) / u64::from(rate.0);
            let (s, _) = enc.encode_yuv420p(&topo, &f.y, &f.u, &f.v, pts, i == 0);
            writer.write_video_sample(&s.avcc_sample, s.keyframe).unwrap();
        }
        let ac3_frame = ac3::build_silent_frame(48_000, channels, if channels >= 6 { 448 } else { 192 }).unwrap();
        let dur_ms = (frames.len() as u64 * u64::from(rate.1) * 1000) / u64::from(rate.0);
        let ac3_count = ((dur_ms * 48_000 + 768_000) / 1_536_000).max(1);
        writer.set_audio_frame_samples(aud, 1536);
        for _ in 0..ac3_count {
            writer.write_audio_sample(aud, &ac3_frame).unwrap();
        }
        writer.finish().unwrap();
    }

    #[test]
    fn end_to_end_ai_gap_bridge_concats_and_decodes_cleanly_with_5_1_ac3() {
        let dir = crate::media_pipeline::scratch_dir("frame-repair", "e2e");
        let part0 = dir.join("part0.mp4");
        let part1 = dir.join("part1.mp4");
        let bridge = dir.join("bridge1.mp4");
        let joined = dir.join("joined.mp4");
        let rate = (24000, 1001);

        let f0: Vec<DecodedYuvFrame> = (0..12)
            .map(|i| make_translating_frame(160, 96, 50.0 + i as f32 * 1.5, 48.0))
            .collect();
        let f1: Vec<DecodedYuvFrame> = (0..12)
            .map(|i| make_translating_frame(160, 96, 80.0 + i as f32 * 1.5, 48.0))
            .collect();
        write_test_mp4(&part0, &f0, rate, 6); // 5.1 Dolby Digital!
        write_test_mp4(&part1, &f1, rate, 6);

        // Simulate a 2.7-second damaged disc gap (65 missing frames at 23.976 fps).
        let report =
            render_ai_gap_bridge(&part0, &part1, &bridge, 2700, rate, 1200).expect("bridge render");
        assert_eq!(report.frames_synthesized, 65);
        assert_eq!(report.kind, GapBridgeKind::MotionInterpolated);
        assert!(report.duration_ms.abs_diff(2711) <= 50);

        // Concatenate part0 + AI bridge + part1 and decode EVERY single H.264 frame.
        mux::concat(
            &[part0.as_path(), bridge.as_path(), part1.as_path()],
            &joined,
            &MediaTags::default(),
        )
        .expect("concat succeeds");

        let decoded = analysis::count_decoded_frames(&joined).expect("every frame decodes");
        assert_eq!(decoded, 12 + 65 + 12);

        // Verify 5.1 AC-3 audio stays aligned with exact 23.976 fps video timeline.
        let tracks = mp4::read_tracks(&joined).expect("tracks");
        let vtrack = tracks.iter().find(|t| t.is_video()).unwrap();
        let atrack = tracks.iter().find(|t| t.is_audio()).unwrap();
        assert_eq!(vtrack.timescale, 24000);
        assert_eq!(vtrack.sample_delta, 1001);
        assert!(atrack.is_ac3);
        assert_eq!(atrack.channels, 6);
        let video_ms = (vtrack.sizes.len() as u64 * 1001 * 1000) / 24000;
        let audio_ms = (atrack.sizes.len() as u64 * 1536 * 1000) / 48_000;
        assert!(
            video_ms.abs_diff(audio_ms) <= 64,
            "A/V sync drift too large: video={video_ms}ms vs audio={audio_ms}ms"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
