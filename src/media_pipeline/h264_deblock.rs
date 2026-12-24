//! ITU-T H.264 §8.7 in-loop deblocking filter for YUV 4:2:0 frames.
//!
//! Used inside BOTH the encoder reconstruction loop (so reference frames match
//! compliant decoders bit-for-bit) and the owned H.264 decoder.
//!
//! The module also extracts the codec side data of a coded picture — the
//! macroblock quantization map and the motion vector field — which the
//! clean-up stage reads to modulate the strength of its deblocking pass.
//! The extraction is codec-neutral: an H.264 macroblock and an HEVC coding
//! tree unit are both a per-block record on the block grid of the picture.

// Parts of this module are building blocks of the engine. The paths that
// do not reach them yet are still being moved over, so the unused parts
// stay quiet rather than hiding the ones that matter.
#![allow(dead_code)]

/// Table 8-16: indexA -> alpha
const ALPHA_TABLE: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    4, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 17, 20, 22, 25, 28,
    32, 36, 40, 45, 50, 56, 63, 71, 80, 90, 101, 113, 127, 144, 162, 182,
    203, 226, 255, 255,
];

/// Table 8-16: indexB -> beta
const BETA_TABLE: [i32; 52] = [
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 6, 6, 7, 7, 8, 8,
    9, 9, 10, 10, 11, 11, 12, 12, 13, 13, 14, 14, 15, 15, 16, 16,
    17, 17, 18, 18,
];

/// Table 8-16: (indexA, bS - 1) -> tC0
const TC0_TABLE: [[i32; 3]; 52] = [
    [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
    [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0],
    [0, 0, 0], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 0, 1], [0, 1, 1], [0, 1, 1], [1, 1, 1],
    [1, 1, 1], [1, 1, 1], [1, 1, 1], [1, 1, 2], [1, 1, 2], [1, 1, 2], [1, 1, 2], [1, 2, 3],
    [1, 2, 3], [2, 2, 3], [2, 2, 4], [2, 3, 4], [2, 3, 4], [3, 3, 5], [3, 4, 6], [3, 4, 6],
    [4, 5, 7], [4, 5, 8], [4, 6, 9], [5, 7, 10], [6, 8, 11], [6, 8, 13], [7, 10, 14], [8, 11, 16],
    [9, 12, 18], [10, 13, 20], [11, 15, 23], [13, 17, 25],
];

/// Table 8-15: QPy -> QPc
const QPC_TABLE: [u8; 52] = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15,
    16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 29, 30,
    31, 32, 32, 33, 34, 34, 35, 35, 36, 36, 37, 37, 37, 38, 38, 38,
    39, 39, 39, 39,
];

/// Per-macroblock metadata needed for exact ITU-T H.264 §8.7.2.1 boundary strength (bS).
#[derive(Debug, Clone, Copy, Default)]
pub struct MbDeblockInfo {
    pub is_intra: bool,
    pub qp: u8,
    /// Bitmask of 16 4x4 luma blocks (in raster order y*4+x) that have non-zero transform coeffs.
    pub nz_luma_mask: u16,
    /// Motion vector L0 in quarter-pel units (dx, dy) and reference frame ID (-1 if unused).
    pub mv_l0: (i16, i16),
    pub ref_l0: i8,
    /// Motion vector L1 in quarter-pel units (dx, dy) and reference frame ID (-1 if unused).
    pub mv_l1: (i16, i16),
    pub ref_l1: i8,
    /// True when MB uses 8x8 transform (internal 4x4 edges at x=4,12 / y=4,12 are skipped per §8.7.1).
    pub transform_8x8: bool,
}

/// The codec side data of a coded picture: the quantization map and the
/// motion vector field, one entry per coded block, in raster order.
///
/// H.264 codes a picture in 16x16 macroblocks; HEVC codes it in coding tree
/// units of 16, 32 or 64 samples. The block size is carried so a consumer
/// can map a sample of the picture to the block that covers it.
#[derive(Debug, Clone, Default)]
pub struct CodecSideData {
    /// The width of one coded block in samples.
    pub block_w: usize,
    /// The height of one coded block in samples.
    pub block_h: usize,
    /// The width of the picture in coded blocks.
    pub across: usize,
    /// The height of the picture in coded blocks.
    pub down: usize,
    /// The quantization map: one quantizer value per block, in raster order.
    pub qp: Vec<u8>,
    /// The motion vector field: one motion vector per block in quarter-sample
    /// units, from the primary reference list, in raster order.
    pub mv: Vec<(i16, i16)>,
    /// One flag per block, in raster order: whether the block is coded from
    /// inside the picture.
    pub intra: Vec<bool>,
}

impl CodecSideData {
    /// The index of the entry that covers the sample at (x, y). Samples past
    /// the grid take the entry of the nearest block.
    fn index_at(&self, x: usize, y: usize) -> usize {
        let bx = (x / self.block_w.max(1)).min(self.across.saturating_sub(1));
        let by = (y / self.block_h.max(1)).min(self.down.saturating_sub(1));
        by * self.across + bx
    }

    /// The quantizer value of the coded block that covers the sample at
    /// (x, y).
    pub fn qp_at(&self, x: usize, y: usize) -> u8 {
        self.qp.get(self.index_at(x, y)).copied().unwrap_or(0)
    }

    /// The motion vector of the coded block that covers the sample at
    /// (x, y), in quarter-sample units.
    pub fn mv_at(&self, x: usize, y: usize) -> (i16, i16) {
        *self.mv.get(self.index_at(x, y)).unwrap_or(&(0, 0))
    }

    /// Whether the coded block that covers the sample at (x, y) is coded
    /// from inside the picture.
    pub fn intra_at(&self, x: usize, y: usize) -> bool {
        *self.intra.get(self.index_at(x, y)).unwrap_or(&false)
    }
}

/// Extract the codec side data of a picture from its per-block records.
///
/// The records arrive in raster order, one per coded block: an H.264
/// macroblock at 16x16, or an HEVC coding tree unit at the size of the
/// picture's coding tree. `width` and `height` give the size of the picture
/// in samples and `block_w` and `block_h` the size of one coded block. A
/// picture whose size is not a multiple of the block size has a last row and
/// column of blocks that reach past the picture edge, and the records cover
/// them the same way. Blocks past the end of the record list take the empty
/// record.
pub fn extract_side_data(
    width: usize,
    height: usize,
    block_w: usize,
    block_h: usize,
    blocks: &[MbDeblockInfo],
) -> CodecSideData {
    let across = width.div_ceil(block_w.max(1));
    let down = height.div_ceil(block_h.max(1));
    let count = across * down;
    let mut qp = Vec::with_capacity(count);
    let mut mv = Vec::with_capacity(count);
    let mut intra = Vec::with_capacity(count);
    for index in 0..count {
        let block = blocks.get(index).copied().unwrap_or_default();
        qp.push(block.qp);
        mv.push(block.mv_l0);
        intra.push(block.is_intra);
    }
    CodecSideData {
        block_w,
        block_h,
        across,
        down,
        qp,
        mv,
        intra,
    }
}

#[inline]
fn clip3(lo: i32, hi: i32, v: i32) -> i32 {
    v.clamp(lo, hi)
}

#[inline]
fn clip_u8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

#[inline]
fn compute_bs(
    p_mb: &MbDeblockInfo,
    q_mb: &MbDeblockInfo,
    p_blk_idx: usize,
    q_blk_idx: usize,
    is_mb_edge: bool,
) -> u8 {
    if p_mb.is_intra || q_mb.is_intra {
        return if is_mb_edge { 4 } else { 3 };
    }
    let p_nz = (p_mb.nz_luma_mask >> p_blk_idx) & 1 != 0;
    let q_nz = (q_mb.nz_luma_mask >> q_blk_idx) & 1 != 0;
    if p_nz || q_nz {
        return 2;
    }
    if !is_mb_edge {
        return 0;
    }
    let same_direct = p_mb.ref_l0 == q_mb.ref_l0
        && p_mb.ref_l1 == q_mb.ref_l1
        && (p_mb.ref_l0 < 0
            || ((p_mb.mv_l0.0 - q_mb.mv_l0.0).abs() < 4 && (p_mb.mv_l0.1 - q_mb.mv_l0.1).abs() < 4))
        && (p_mb.ref_l1 < 0
            || ((p_mb.mv_l1.0 - q_mb.mv_l1.0).abs() < 4 && (p_mb.mv_l1.1 - q_mb.mv_l1.1).abs() < 4));
    if same_direct {
        return 0;
    }
    let same_swapped = p_mb.ref_l0 == q_mb.ref_l1
        && p_mb.ref_l1 == q_mb.ref_l0
        && p_mb.ref_l0 != p_mb.ref_l1
        && (p_mb.ref_l0 < 0
            || ((p_mb.mv_l0.0 - q_mb.mv_l1.0).abs() < 4 && (p_mb.mv_l0.1 - q_mb.mv_l1.1).abs() < 4))
        && (p_mb.ref_l1 < 0
            || ((p_mb.mv_l1.0 - q_mb.mv_l0.0).abs() < 4 && (p_mb.mv_l1.1 - q_mb.mv_l0.1).abs() < 4));
    if same_swapped { 0 } else { 1 }
}

#[inline]
fn filter_luma_edge_sample(
    p: &mut [u8; 4],
    q: &mut [u8; 4],
    bs: u8,
    alpha: i32,
    beta: i32,
    tc0: i32,
) {
    let p0 = i32::from(p[0]);
    let p1 = i32::from(p[1]);
    let p2 = i32::from(p[2]);
    let p3 = i32::from(p[3]);
    let q0 = i32::from(q[0]);
    let q1 = i32::from(q[1]);
    let q2 = i32::from(q[2]);
    let q3 = i32::from(q[3]);

    if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
        return;
    }

    let ap = (p2 - p0).abs();
    let aq = (q2 - q0).abs();

    if bs == 4 {
        let small_gap = (p0 - q0).abs() < ((alpha >> 2) + 2);
        if ap < beta && small_gap {
            p[0] = clip_u8((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            p[1] = clip_u8((p2 + p1 + p0 + q0 + 2) >> 2);
            p[2] = clip_u8((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
        } else {
            p[0] = clip_u8((2 * p1 + p0 + q1 + 2) >> 2);
        }
        if aq < beta && small_gap {
            q[0] = clip_u8((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
            q[1] = clip_u8((p0 + q0 + q1 + q2 + 2) >> 2);
            q[2] = clip_u8((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
        } else {
            q[0] = clip_u8((2 * q1 + q0 + p1 + 2) >> 2);
        }
    } else {
        let mut tc = tc0;
        if ap < beta {
            tc += 1;
        }
        if aq < beta {
            tc += 1;
        }
        let delta = clip3(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3);
        p[0] = clip_u8(p0 + delta);
        q[0] = clip_u8(q0 - delta);
        if ap < beta && tc0 > 0 {
            let dp1 = clip3(-tc0, tc0, (p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1);
            p[1] = clip_u8(p1 + dp1);
        }
        if aq < beta && tc0 > 0 {
            let dq1 = clip3(-tc0, tc0, (q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1);
            q[1] = clip_u8(q1 + dq1);
        }
    }
}

#[inline]
fn filter_chroma_edge_sample(
    p0_in: &mut u8,
    p1_in: u8,
    q0_in: &mut u8,
    q1_in: u8,
    bs: u8,
    alpha: i32,
    beta: i32,
    tc0: i32,
) {
    let p0 = i32::from(*p0_in);
    let p1 = i32::from(p1_in);
    let q0 = i32::from(*q0_in);
    let q1 = i32::from(q1_in);
    if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
        return;
    }
    if bs == 4 {
        *p0_in = clip_u8((2 * p1 + p0 + q1 + 2) >> 2);
        *q0_in = clip_u8((2 * q1 + q0 + p1 + 2) >> 2);
    } else {
        let tc = tc0 + 1;
        let delta = clip3(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3);
        *p0_in = clip_u8(p0 + delta);
        *q0_in = clip_u8(q0 - delta);
    }
}

/// Apply ITU-T H.264 §8.7 in-loop deblocking filter in-place to a reconstructed YUV 4:2:0 frame.
/// mb_info must have length mb_w * mb_h in raster order.
#[allow(clippy::too_many_arguments)]
pub fn deblock_frame_yuv420p(
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    w: usize,
    h: usize,
    mb_info: &[MbDeblockInfo],
    alpha_offset: i32,
    beta_offset: i32,
) {
    let mb_w = w / 16;
    let mb_h = h / 16;
    let cw = w / 2;
    if mb_info.len() < mb_w * mb_h {
        return;
    }

    for mby in 0..mb_h {
        for mbx in 0..mb_w {
            let q_mb = &mb_info[mby * mb_w + mbx];

            // 1. Vertical edges (x = 0, 4, 8, 12 inside MB)
            for edge in 0..4usize {
                if edge == 0 && mbx == 0 {
                    continue;
                }
                if q_mb.transform_8x8 && (edge == 1 || edge == 3) {
                    continue;
                }
                let is_mb_edge = edge == 0;
                let p_mb = if is_mb_edge {
                    &mb_info[mby * mb_w + mbx - 1]
                } else {
                    q_mb
                };
                let qp_av = ((i32::from(p_mb.qp) + i32::from(q_mb.qp) + 1) >> 1).clamp(0, 51);
                let idx_a = (qp_av + alpha_offset).clamp(0, 51) as usize;
                let idx_b = (qp_av + beta_offset).clamp(0, 51) as usize;
                let alpha = ALPHA_TABLE[idx_a];
                let beta = BETA_TABLE[idx_b];

                let x_edge = mbx * 16 + edge * 4;
                for blk_y in 0..4usize {
                    let p_bx = if is_mb_edge { 3 } else { edge - 1 };
                    let bs = compute_bs(p_mb, q_mb, blk_y * 4 + p_bx, blk_y * 4 + edge, is_mb_edge);
                    if bs == 0 {
                        continue;
                    }
                    let tc0 = if bs < 4 { TC0_TABLE[idx_a][(bs - 1) as usize] } else { 0 };
                    for dy in 0..4usize {
                        let py = mby * 16 + blk_y * 4 + dy;
                        let row = py * w;
                        let mut p = [y[row + x_edge - 1], y[row + x_edge - 2], y[row + x_edge - 3], y[row + x_edge - 4]];
                        let mut q = [y[row + x_edge], y[row + x_edge + 1], y[row + x_edge + 2], y[row + x_edge + 3]];
                        filter_luma_edge_sample(&mut p, &mut q, bs, alpha, beta, tc0);
                        y[row + x_edge - 1] = p[0];
                        y[row + x_edge - 2] = p[1];
                        y[row + x_edge - 3] = p[2];
                        y[row + x_edge - 4] = p[3];
                        y[row + x_edge] = q[0];
                        y[row + x_edge + 1] = q[1];
                        y[row + x_edge + 2] = q[2];
                        y[row + x_edge + 3] = q[3];
                    }
                }

                if edge == 0 || edge == 2 {
                    let qpc_p = i32::from(QPC_TABLE[usize::from(p_mb.qp.min(51))]);
                    let qpc_q = i32::from(QPC_TABLE[usize::from(q_mb.qp.min(51))]);
                    let qpc_av = ((qpc_p + qpc_q + 1) >> 1).clamp(0, 51);
                    let c_idx_a = (qpc_av + alpha_offset).clamp(0, 51) as usize;
                    let c_idx_b = (qpc_av + beta_offset).clamp(0, 51) as usize;
                    let c_alpha = ALPHA_TABLE[c_idx_a];
                    let c_beta = BETA_TABLE[c_idx_b];
                    let cx_edge = mbx * 8 + (edge / 2) * 4;
                    for blk_y in 0..4usize {
                        let p_bx = if is_mb_edge { 3 } else { edge - 1 };
                        let bs = compute_bs(p_mb, q_mb, blk_y * 4 + p_bx, blk_y * 4 + edge, is_mb_edge);
                        if bs == 0 {
                            continue;
                        }
                        let c_tc0 = if bs < 4 { TC0_TABLE[c_idx_a][(bs - 1) as usize] } else { 0 };
                        for dy in 0..2usize {
                            let cy = mby * 8 + blk_y * 2 + dy;
                            let crow = cy * cw;
                            let (mut up0, up1, mut uq0, uq1) = (u[crow + cx_edge - 1], u[crow + cx_edge - 2], u[crow + cx_edge], u[crow + cx_edge + 1]);
                            filter_chroma_edge_sample(&mut up0, up1, &mut uq0, uq1, bs, c_alpha, c_beta, c_tc0);
                            u[crow + cx_edge - 1] = up0;
                            u[crow + cx_edge] = uq0;

                            let (mut vp0, vp1, mut vq0, vq1) = (v[crow + cx_edge - 1], v[crow + cx_edge - 2], v[crow + cx_edge], v[crow + cx_edge + 1]);
                            filter_chroma_edge_sample(&mut vp0, vp1, &mut vq0, vq1, bs, c_alpha, c_beta, c_tc0);
                            v[crow + cx_edge - 1] = vp0;
                            v[crow + cx_edge] = vq0;
                        }
                    }
                }
            }

            // 2. Horizontal edges (y = 0, 4, 8, 12 inside MB)
            for edge in 0..4usize {
                if edge == 0 && mby == 0 {
                    continue;
                }
                if q_mb.transform_8x8 && (edge == 1 || edge == 3) {
                    continue;
                }
                let is_mb_edge = edge == 0;
                let p_mb = if is_mb_edge {
                    &mb_info[(mby - 1) * mb_w + mbx]
                } else {
                    q_mb
                };
                let qp_av = ((i32::from(p_mb.qp) + i32::from(q_mb.qp) + 1) >> 1).clamp(0, 51);
                let idx_a = (qp_av + alpha_offset).clamp(0, 51) as usize;
                let idx_b = (qp_av + beta_offset).clamp(0, 51) as usize;
                let alpha = ALPHA_TABLE[idx_a];
                let beta = BETA_TABLE[idx_b];

                let y_edge = mby * 16 + edge * 4;
                for blk_x in 0..4usize {
                    let p_by = if is_mb_edge { 3 } else { edge - 1 };
                    let bs = compute_bs(p_mb, q_mb, p_by * 4 + blk_x, edge * 4 + blk_x, is_mb_edge);
                    if bs == 0 {
                        continue;
                    }
                    let tc0 = if bs < 4 { TC0_TABLE[idx_a][(bs - 1) as usize] } else { 0 };
                    for dx in 0..4usize {
                        let px = mbx * 16 + blk_x * 4 + dx;
                        let mut p = [
                            y[(y_edge - 1) * w + px],
                            y[(y_edge - 2) * w + px],
                            y[(y_edge - 3) * w + px],
                            y[(y_edge - 4) * w + px],
                        ];
                        let mut q = [
                            y[y_edge * w + px],
                            y[(y_edge + 1) * w + px],
                            y[(y_edge + 2) * w + px],
                            y[(y_edge + 3) * w + px],
                        ];
                        filter_luma_edge_sample(&mut p, &mut q, bs, alpha, beta, tc0);
                        y[(y_edge - 1) * w + px] = p[0];
                        y[(y_edge - 2) * w + px] = p[1];
                        y[(y_edge - 3) * w + px] = p[2];
                        y[(y_edge - 4) * w + px] = p[3];
                        y[y_edge * w + px] = q[0];
                        y[(y_edge + 1) * w + px] = q[1];
                        y[(y_edge + 2) * w + px] = q[2];
                        y[(y_edge + 3) * w + px] = q[3];
                    }
                }

                if edge == 0 || edge == 2 {
                    let qpc_p = i32::from(QPC_TABLE[usize::from(p_mb.qp.min(51))]);
                    let qpc_q = i32::from(QPC_TABLE[usize::from(q_mb.qp.min(51))]);
                    let qpc_av = ((qpc_p + qpc_q + 1) >> 1).clamp(0, 51);
                    let c_idx_a = (qpc_av + alpha_offset).clamp(0, 51) as usize;
                    let c_idx_b = (qpc_av + beta_offset).clamp(0, 51) as usize;
                    let c_alpha = ALPHA_TABLE[c_idx_a];
                    let c_beta = BETA_TABLE[c_idx_b];
                    let cy_edge = mby * 8 + (edge / 2) * 4;
                    for blk_x in 0..4usize {
                        let p_by = if is_mb_edge { 3 } else { edge - 1 };
                        let bs = compute_bs(p_mb, q_mb, p_by * 4 + blk_x, edge * 4 + blk_x, is_mb_edge);
                        if bs == 0 {
                            continue;
                        }
                        let c_tc0 = if bs < 4 { TC0_TABLE[c_idx_a][(bs - 1) as usize] } else { 0 };
                        for dx in 0..2usize {
                            let cx = mbx * 8 + blk_x * 2 + dx;
                            let (mut up0, up1, mut uq0, uq1) = (
                                u[(cy_edge - 1) * cw + cx],
                                u[(cy_edge - 2) * cw + cx],
                                u[cy_edge * cw + cx],
                                u[(cy_edge + 1) * cw + cx],
                            );
                            filter_chroma_edge_sample(&mut up0, up1, &mut uq0, uq1, bs, c_alpha, c_beta, c_tc0);
                            u[(cy_edge - 1) * cw + cx] = up0;
                            u[cy_edge * cw + cx] = uq0;

                            let (mut vp0, vp1, mut vq0, vq1) = (
                                v[(cy_edge - 1) * cw + cx],
                                v[(cy_edge - 2) * cw + cx],
                                v[cy_edge * cw + cx],
                                v[(cy_edge + 1) * cw + cx],
                            );
                            filter_chroma_edge_sample(&mut vp0, vp1, &mut vq0, vq1, bs, c_alpha, c_beta, c_tc0);
                            v[(cy_edge - 1) * cw + cx] = vp0;
                            v[cy_edge * cw + cx] = vq0;
                        }
                    }
                }
            }
        }
    }
}

/// Per-macroblock metadata with per-4x4-subblock motion & reference picture identity
/// for general progressive, multi-slice, B-frame, PAFF, and MBAFF deblocking.
#[derive(Debug, Clone)]
pub struct DecodedMbDeblock {
    pub is_intra: bool,
    pub is_field: bool,
    pub qp: u8,
    pub chroma_qp_offset_u: i32,
    pub chroma_qp_offset_v: i32,
    pub disable_deblock: u32,
    pub alpha_offset: i32,
    pub beta_offset: i32,
    pub slice_id: u32,
    pub transform_8x8: bool,
    pub nz_luma_mask: u16,
    pub mv_l0: [(i16, i16); 16],
    pub ref_id_l0: [i32; 16],
    pub mv_l1: [(i16, i16); 16],
    pub ref_id_l1: [i32; 16],
}

impl Default for DecodedMbDeblock {
    fn default() -> Self {
        Self {
            is_intra: false,
            is_field: false,
            qp: 26,
            chroma_qp_offset_u: 0,
            chroma_qp_offset_v: 0,
            disable_deblock: 0,
            alpha_offset: 0,
            beta_offset: 0,
            slice_id: 0,
            transform_8x8: false,
            nz_luma_mask: 0,
            mv_l0: [(0, 0); 16],
            ref_id_l0: [-1; 16],
            mv_l1: [(0, 0); 16],
            ref_id_l1: [-1; 16],
        }
    }
}

#[inline]
fn compute_bs_subblock(
    p_mb: &DecodedMbDeblock,
    q_mb: &DecodedMbDeblock,
    p_blk: usize,
    q_blk: usize,
    is_mb_edge: bool,
    strong_intra_edge: bool,
) -> u8 {
    if p_mb.is_intra || q_mb.is_intra {
        return if is_mb_edge && strong_intra_edge { 4 } else { 3 };
    }
    let p_nz = (p_mb.nz_luma_mask >> p_blk) & 1 != 0;
    let q_nz = (q_mb.nz_luma_mask >> q_blk) & 1 != 0;
    if p_nz || q_nz {
        return 2;
    }
    let pr0 = p_mb.ref_id_l0[p_blk];
    let qr0 = q_mb.ref_id_l0[q_blk];
    let pr1 = p_mb.ref_id_l1[p_blk];
    let qr1 = q_mb.ref_id_l1[q_blk];
    let pm0 = p_mb.mv_l0[p_blk];
    let qm0 = q_mb.mv_l0[q_blk];
    let pm1 = p_mb.mv_l1[p_blk];
    let qm1 = q_mb.mv_l1[q_blk];

    let mv_close = |a: (i16, i16), b: (i16, i16)| -> bool {
        (i32::from(a.0) - i32::from(b.0)).abs() < 4 && (i32::from(a.1) - i32::from(b.1)).abs() < 4
    };

    let same_direct = pr0 == qr0
        && pr1 == qr1
        && (pr0 < 0 || mv_close(pm0, qm0))
        && (pr1 < 0 || mv_close(pm1, qm1));
    if same_direct {
        return 0;
    }
    let same_swapped = pr0 == qr1
        && pr1 == qr0
        && pr0 >= 0
        && pr1 >= 0
        && mv_close(pm0, qm1)
        && mv_close(pm1, qm0);
    if same_swapped { 0 } else { 1 }
}

/// Apply ITU-T H.264 §8.7 deblocking to a decoded frame or field picture, including MBAFF pairs.
#[allow(clippy::too_many_arguments)]
pub fn deblock_decoded_picture(
    y: &mut [u8],
    u: &mut [u8],
    v: &mut [u8],
    w: usize,
    h: usize,
    mbs: &[DecodedMbDeblock],
    mbaff: bool,
    is_field_pic: bool,
) {
    let mb_w = w / 16;
    let cw = w / 2;
    let ch = h / 2;
    if mb_w == 0 || h < 16 {
        return;
    }

    let chroma_qpc = |qp: u8, off: i32| -> i32 {
        i32::from(QPC_TABLE[(i32::from(qp) + off).clamp(0, 51) as usize])
    };

    if !mbaff {
        let mb_h = h / 16;
        if mbs.len() < mb_w * mb_h {
            return;
        }
        for mby in 0..mb_h {
            for mbx in 0..mb_w {
                let q_idx = mby * mb_w + mbx;
                let q_mb = &mbs[q_idx];
                if q_mb.disable_deblock == 1 {
                    continue;
                }
                let alpha_offset = q_mb.alpha_offset;
                let beta_offset = q_mb.beta_offset;

                for edge in 0..4usize {
                    if edge == 0 && mbx == 0 {
                        continue;
                    }
                    if q_mb.transform_8x8 && (edge == 1 || edge == 3) {
                        continue;
                    }
                    let is_mb_edge = edge == 0;
                    let p_mb = if is_mb_edge { &mbs[q_idx - 1] } else { q_mb };
                    if is_mb_edge && q_mb.disable_deblock == 2 && p_mb.slice_id != q_mb.slice_id {
                        continue;
                    }
                    let qp_av = ((i32::from(p_mb.qp) + i32::from(q_mb.qp) + 1) >> 1).clamp(0, 51);
                    let idx_a = (qp_av + alpha_offset).clamp(0, 51) as usize;
                    let idx_b = (qp_av + beta_offset).clamp(0, 51) as usize;
                    let alpha = ALPHA_TABLE[idx_a];
                    let beta = BETA_TABLE[idx_b];
                    let x_edge = mbx * 16 + edge * 4;

                    for blk_y in 0..4usize {
                        let p_bx = if is_mb_edge { 3 } else { edge - 1 };
                        let bs = compute_bs_subblock(
                            p_mb,
                            q_mb,
                            blk_y * 4 + p_bx,
                            blk_y * 4 + edge,
                            is_mb_edge,
                            true,
                        );
                        if bs == 0 {
                            continue;
                        }
                        let tc0 = if bs < 4 { TC0_TABLE[idx_a][(bs - 1) as usize] } else { 0 };
                        for dy in 0..4usize {
                            let py = mby * 16 + blk_y * 4 + dy;
                            let row = py * w;
                            let mut p = [
                                y[row + x_edge - 1],
                                y[row + x_edge - 2],
                                y[row + x_edge - 3],
                                y[row + x_edge - 4],
                            ];
                            let mut q = [
                                y[row + x_edge],
                                y[row + x_edge + 1],
                                y[row + x_edge + 2],
                                y[row + x_edge + 3],
                            ];
                            filter_luma_edge_sample(&mut p, &mut q, bs, alpha, beta, tc0);
                            y[row + x_edge - 1] = p[0];
                            y[row + x_edge - 2] = p[1];
                            y[row + x_edge - 3] = p[2];
                            y[row + x_edge - 4] = p[3];
                            y[row + x_edge] = q[0];
                            y[row + x_edge + 1] = q[1];
                            y[row + x_edge + 2] = q[2];
                            y[row + x_edge + 3] = q[3];
                        }
                    }

                    if edge == 0 || edge == 2 {
                        let qpc_u = ((chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_u)
                            + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_u)
                            + 1)
                            >> 1)
                            .clamp(0, 51);
                        let qpc_v = ((chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_v)
                            + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_v)
                            + 1)
                            >> 1)
                            .clamp(0, 51);
                        let u_ia = (qpc_u + alpha_offset).clamp(0, 51) as usize;
                        let u_ib = (qpc_u + beta_offset).clamp(0, 51) as usize;
                        let v_ia = (qpc_v + alpha_offset).clamp(0, 51) as usize;
                        let v_ib = (qpc_v + beta_offset).clamp(0, 51) as usize;
                        let cx_edge = mbx * 8 + (edge / 2) * 4;
                        for blk_y in 0..4usize {
                            let p_bx = if is_mb_edge { 3 } else { edge - 1 };
                            let bs = compute_bs_subblock(
                                p_mb,
                                q_mb,
                                blk_y * 4 + p_bx,
                                blk_y * 4 + edge,
                                is_mb_edge,
                                true,
                            );
                            if bs == 0 {
                                continue;
                            }
                            let u_tc0 = if bs < 4 { TC0_TABLE[u_ia][(bs - 1) as usize] } else { 0 };
                            let v_tc0 = if bs < 4 { TC0_TABLE[v_ia][(bs - 1) as usize] } else { 0 };
                            for dy in 0..2usize {
                                let cy = mby * 8 + blk_y * 2 + dy;
                                let crow = cy * cw;
                                let (mut up0, up1, mut uq0, uq1) = (
                                    u[crow + cx_edge - 1],
                                    u[crow + cx_edge - 2],
                                    u[crow + cx_edge],
                                    u[crow + cx_edge + 1],
                                );
                                filter_chroma_edge_sample(
                                    &mut up0,
                                    up1,
                                    &mut uq0,
                                    uq1,
                                    bs,
                                    ALPHA_TABLE[u_ia],
                                    BETA_TABLE[u_ib],
                                    u_tc0,
                                );
                                u[crow + cx_edge - 1] = up0;
                                u[crow + cx_edge] = uq0;

                                let (mut vp0, vp1, mut vq0, vq1) = (
                                    v[crow + cx_edge - 1],
                                    v[crow + cx_edge - 2],
                                    v[crow + cx_edge],
                                    v[crow + cx_edge + 1],
                                );
                                filter_chroma_edge_sample(
                                    &mut vp0,
                                    vp1,
                                    &mut vq0,
                                    vq1,
                                    bs,
                                    ALPHA_TABLE[v_ia],
                                    BETA_TABLE[v_ib],
                                    v_tc0,
                                );
                                v[crow + cx_edge - 1] = vp0;
                                v[crow + cx_edge] = vq0;
                            }
                        }
                    }
                }

                for edge in 0..4usize {
                    if edge == 0 && mby == 0 {
                        continue;
                    }
                    if q_mb.transform_8x8 && (edge == 1 || edge == 3) {
                        continue;
                    }
                    let is_mb_edge = edge == 0;
                    let p_mb = if is_mb_edge { &mbs[q_idx - mb_w] } else { q_mb };
                    if is_mb_edge && q_mb.disable_deblock == 2 && p_mb.slice_id != q_mb.slice_id {
                        continue;
                    }
                    let qp_av = ((i32::from(p_mb.qp) + i32::from(q_mb.qp) + 1) >> 1).clamp(0, 51);
                    let idx_a = (qp_av + alpha_offset).clamp(0, 51) as usize;
                    let idx_b = (qp_av + beta_offset).clamp(0, 51) as usize;
                    let alpha = ALPHA_TABLE[idx_a];
                    let beta = BETA_TABLE[idx_b];
                    let y_edge = mby * 16 + edge * 4;
                    let strong = !is_field_pic;

                    for blk_x in 0..4usize {
                        let p_by = if is_mb_edge { 3 } else { edge - 1 };
                        let bs = compute_bs_subblock(
                            p_mb,
                            q_mb,
                            p_by * 4 + blk_x,
                            edge * 4 + blk_x,
                            is_mb_edge,
                            strong,
                        );
                        if bs == 0 {
                            continue;
                        }
                        let tc0 = if bs < 4 { TC0_TABLE[idx_a][(bs - 1) as usize] } else { 0 };
                        for dx in 0..4usize {
                            let px = mbx * 16 + blk_x * 4 + dx;
                            let mut p = [
                                y[(y_edge - 1) * w + px],
                                y[(y_edge - 2) * w + px],
                                y[(y_edge - 3) * w + px],
                                y[(y_edge - 4) * w + px],
                            ];
                            let mut q = [
                                y[y_edge * w + px],
                                y[(y_edge + 1) * w + px],
                                y[(y_edge + 2) * w + px],
                                y[(y_edge + 3) * w + px],
                            ];
                            filter_luma_edge_sample(&mut p, &mut q, bs, alpha, beta, tc0);
                            y[(y_edge - 1) * w + px] = p[0];
                            y[(y_edge - 2) * w + px] = p[1];
                            y[(y_edge - 3) * w + px] = p[2];
                            y[(y_edge - 4) * w + px] = p[3];
                            y[y_edge * w + px] = q[0];
                            y[(y_edge + 1) * w + px] = q[1];
                            y[(y_edge + 2) * w + px] = q[2];
                            y[(y_edge + 3) * w + px] = q[3];
                        }
                    }

                    if edge == 0 || edge == 2 {
                        let qpc_u = ((chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_u)
                            + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_u)
                            + 1)
                            >> 1)
                            .clamp(0, 51);
                        let qpc_v = ((chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_v)
                            + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_v)
                            + 1)
                            >> 1)
                            .clamp(0, 51);
                        let u_ia = (qpc_u + alpha_offset).clamp(0, 51) as usize;
                        let u_ib = (qpc_u + beta_offset).clamp(0, 51) as usize;
                        let v_ia = (qpc_v + alpha_offset).clamp(0, 51) as usize;
                        let v_ib = (qpc_v + beta_offset).clamp(0, 51) as usize;
                        let cy_edge = mby * 8 + (edge / 2) * 4;
                        for blk_x in 0..4usize {
                            let p_by = if is_mb_edge { 3 } else { edge - 1 };
                            let bs = compute_bs_subblock(
                                p_mb,
                                q_mb,
                                p_by * 4 + blk_x,
                                edge * 4 + blk_x,
                                is_mb_edge,
                                strong,
                            );
                            if bs == 0 {
                                continue;
                            }
                            let u_tc0 = if bs < 4 { TC0_TABLE[u_ia][(bs - 1) as usize] } else { 0 };
                            let v_tc0 = if bs < 4 { TC0_TABLE[v_ia][(bs - 1) as usize] } else { 0 };
                            for dx in 0..2usize {
                                let cx = mbx * 8 + blk_x * 2 + dx;
                                let (mut up0, up1, mut uq0, uq1) = (
                                    u[(cy_edge - 1) * cw + cx],
                                    u[(cy_edge - 2) * cw + cx],
                                    u[cy_edge * cw + cx],
                                    u[(cy_edge + 1) * cw + cx],
                                );
                                filter_chroma_edge_sample(
                                    &mut up0,
                                    up1,
                                    &mut uq0,
                                    uq1,
                                    bs,
                                    ALPHA_TABLE[u_ia],
                                    BETA_TABLE[u_ib],
                                    u_tc0,
                                );
                                u[(cy_edge - 1) * cw + cx] = up0;
                                u[cy_edge * cw + cx] = uq0;

                                let (mut vp0, vp1, mut vq0, vq1) = (
                                    v[(cy_edge - 1) * cw + cx],
                                    v[(cy_edge - 2) * cw + cx],
                                    v[cy_edge * cw + cx],
                                    v[(cy_edge + 1) * cw + cx],
                                );
                                filter_chroma_edge_sample(
                                    &mut vp0,
                                    vp1,
                                    &mut vq0,
                                    vq1,
                                    bs,
                                    ALPHA_TABLE[v_ia],
                                    BETA_TABLE[v_ib],
                                    v_tc0,
                                );
                                v[(cy_edge - 1) * cw + cx] = vp0;
                                v[cy_edge * cw + cx] = vq0;
                            }
                        }
                    }
                }
            }
        }
        return;
    }

    // MBAFF pair-order deblocking: preserves field scanline separation on field-coded pairs.
    let pair_h = h / 32;
    if mbs.len() < mb_w * pair_h * 2 {
        return;
    }
    let locate_mbaff = |px_pair: usize, py_pair: usize, frame_y_in_pair: usize| -> (usize, usize) {
        let base_addr = 2 * (py_pair * mb_w + px_pair);
        if mbs[base_addr].is_field {
            let bot = frame_y_in_pair & 1;
            let local_y = frame_y_in_pair / 2;
            (base_addr + bot, local_y / 4)
        } else if frame_y_in_pair < 16 {
            (base_addr, frame_y_in_pair / 4)
        } else {
            (base_addr + 1, (frame_y_in_pair - 16) / 4)
        }
    };

    for py_pair in 0..pair_h {
        for px_pair in 0..mb_w {
            let base_addr = 2 * (py_pair * mb_w + px_pair);
            for bot in 0..2usize {
                let q_addr = base_addr + bot;
                let q_mb = &mbs[q_addr];
                if q_mb.disable_deblock == 1 {
                    continue;
                }
                let alpha_offset = q_mb.alpha_offset;
                let beta_offset = q_mb.beta_offset;
                let is_field = q_mb.is_field;
                let row_step = if is_field { 2 } else { 1 };

                // Vertical edges
                for edge in 0..4usize {
                    if edge == 0 && px_pair == 0 {
                        continue;
                    }
                    if q_mb.transform_8x8 && (edge == 1 || edge == 3) {
                        continue;
                    }
                    let is_mb_edge = edge == 0;
                    let x_edge = px_pair * 16 + edge * 4;
                    for dy in 0..16usize {
                        let y_in_pair = if is_field { 2 * dy + bot } else { bot * 16 + dy };
                        let fy = py_pair * 32 + y_in_pair;
                        if fy >= h {
                            continue;
                        }
                        let (p_addr, p_by) = if is_mb_edge {
                            locate_mbaff(px_pair - 1, py_pair, y_in_pair)
                        } else {
                            (q_addr, dy / 4)
                        };
                        let p_mb = &mbs[p_addr];
                        if is_mb_edge && q_mb.disable_deblock == 2 && p_mb.slice_id != q_mb.slice_id {
                            continue;
                        }
                        let p_bx = if is_mb_edge { 3 } else { edge - 1 };
                        let bs = compute_bs_subblock(
                            p_mb,
                            q_mb,
                            p_by * 4 + p_bx,
                            (dy / 4) * 4 + edge,
                            is_mb_edge,
                            true,
                        );
                        if bs == 0 {
                            continue;
                        }
                        let qp_av =
                            ((i32::from(p_mb.qp) + i32::from(q_mb.qp) + 1) >> 1).clamp(0, 51);
                        let idx_a = (qp_av + alpha_offset).clamp(0, 51) as usize;
                        let idx_b = (qp_av + beta_offset).clamp(0, 51) as usize;
                        let tc0 = if bs < 4 { TC0_TABLE[idx_a][(bs - 1) as usize] } else { 0 };
                        let row = fy * w;
                        let mut p = [
                            y[row + x_edge - 1],
                            y[row + x_edge - 2],
                            y[row + x_edge - 3],
                            y[row + x_edge - 4],
                        ];
                        let mut q = [
                            y[row + x_edge],
                            y[row + x_edge + 1],
                            y[row + x_edge + 2],
                            y[row + x_edge + 3],
                        ];
                        filter_luma_edge_sample(
                            &mut p,
                            &mut q,
                            bs,
                            ALPHA_TABLE[idx_a],
                            BETA_TABLE[idx_b],
                            tc0,
                        );
                        y[row + x_edge - 1] = p[0];
                        y[row + x_edge - 2] = p[1];
                        y[row + x_edge - 3] = p[2];
                        y[row + x_edge - 4] = p[3];
                        y[row + x_edge] = q[0];
                        y[row + x_edge + 1] = q[1];
                        y[row + x_edge + 2] = q[2];
                        y[row + x_edge + 3] = q[3];
                    }

                    if edge == 0 || edge == 2 {
                        let cx_edge = px_pair * 8 + (edge / 2) * 4;
                        for cdy in 0..8usize {
                            let cy_in_pair = if is_field { 2 * cdy + bot } else { bot * 8 + cdy };
                            let fcy = py_pair * 16 + cy_in_pair;
                            if fcy >= ch {
                                continue;
                            }
                            let y_in_pair = cy_in_pair * 2;
                            let (p_addr, p_by) = if is_mb_edge {
                                locate_mbaff(px_pair - 1, py_pair, y_in_pair)
                            } else {
                                (q_addr, cdy / 2)
                            };
                            let p_mb = &mbs[p_addr];
                            if is_mb_edge
                                && q_mb.disable_deblock == 2
                                && p_mb.slice_id != q_mb.slice_id
                            {
                                continue;
                            }
                            let p_bx = if is_mb_edge { 3 } else { edge - 1 };
                            let bs = compute_bs_subblock(
                                p_mb,
                                q_mb,
                                p_by * 4 + p_bx,
                                (cdy / 2) * 4 + edge,
                                is_mb_edge,
                                true,
                            );
                            if bs == 0 {
                                continue;
                            }
                            let qpc_u = ((chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_u)
                                + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_u)
                                + 1)
                                >> 1)
                                .clamp(0, 51);
                            let qpc_v = ((chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_v)
                                + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_v)
                                + 1)
                                >> 1)
                                .clamp(0, 51);
                            let u_ia = (qpc_u + alpha_offset).clamp(0, 51) as usize;
                            let u_ib = (qpc_u + beta_offset).clamp(0, 51) as usize;
                            let v_ia = (qpc_v + alpha_offset).clamp(0, 51) as usize;
                            let v_ib = (qpc_v + beta_offset).clamp(0, 51) as usize;
                            let u_tc0 = if bs < 4 { TC0_TABLE[u_ia][(bs - 1) as usize] } else { 0 };
                            let v_tc0 = if bs < 4 { TC0_TABLE[v_ia][(bs - 1) as usize] } else { 0 };
                            let crow = fcy * cw;
                            let (mut up0, up1, mut uq0, uq1) = (
                                u[crow + cx_edge - 1],
                                u[crow + cx_edge - 2],
                                u[crow + cx_edge],
                                u[crow + cx_edge + 1],
                            );
                            filter_chroma_edge_sample(
                                &mut up0,
                                up1,
                                &mut uq0,
                                uq1,
                                bs,
                                ALPHA_TABLE[u_ia],
                                BETA_TABLE[u_ib],
                                u_tc0,
                            );
                            u[crow + cx_edge - 1] = up0;
                            u[crow + cx_edge] = uq0;

                            let (mut vp0, vp1, mut vq0, vq1) = (
                                v[crow + cx_edge - 1],
                                v[crow + cx_edge - 2],
                                v[crow + cx_edge],
                                v[crow + cx_edge + 1],
                            );
                            filter_chroma_edge_sample(
                                &mut vp0,
                                vp1,
                                &mut vq0,
                                vq1,
                                bs,
                                ALPHA_TABLE[v_ia],
                                BETA_TABLE[v_ib],
                                v_tc0,
                            );
                            v[crow + cx_edge - 1] = vp0;
                            v[crow + cx_edge] = vq0;
                        }
                    }
                }

                // Horizontal edges (stepping by row_step = 2 for field MBs, 1 for frame MBs)
                for edge in 0..4usize {
                    if q_mb.transform_8x8 && (edge == 1 || edge == 3) {
                        continue;
                    }
                    let is_mb_edge = edge == 0;
                    let q_fy0 = py_pair * 32
                        + if is_field {
                            2 * (edge * 4) + bot
                        } else {
                            bot * 16 + edge * 4
                        };
                    if q_fy0 < 4 * row_step || q_fy0 + 3 * row_step >= h {
                        continue;
                    }
                    let p_fy = q_fy0 - row_step;
                    let (p_addr, p_by) = if is_mb_edge {
                        locate_mbaff(px_pair, p_fy / 32, p_fy % 32)
                    } else {
                        (q_addr, edge - 1)
                    };
                    let p_mb = &mbs[p_addr];
                    if is_mb_edge && q_mb.disable_deblock == 2 && p_mb.slice_id != q_mb.slice_id {
                        continue;
                    }
                    let strong = !is_field && !p_mb.is_field;
                    let qp_av = ((i32::from(p_mb.qp) + i32::from(q_mb.qp) + 1) >> 1).clamp(0, 51);
                    let idx_a = (qp_av + alpha_offset).clamp(0, 51) as usize;
                    let idx_b = (qp_av + beta_offset).clamp(0, 51) as usize;

                    for blk_x in 0..4usize {
                        let bs = compute_bs_subblock(
                            p_mb,
                            q_mb,
                            p_by * 4 + blk_x,
                            edge * 4 + blk_x,
                            is_mb_edge,
                            strong,
                        );
                        if bs == 0 {
                            continue;
                        }
                        let tc0 = if bs < 4 { TC0_TABLE[idx_a][(bs - 1) as usize] } else { 0 };
                        for dx in 0..4usize {
                            let px = px_pair * 16 + blk_x * 4 + dx;
                            let mut p = [
                                y[(q_fy0 - row_step) * w + px],
                                y[(q_fy0 - 2 * row_step) * w + px],
                                y[(q_fy0 - 3 * row_step) * w + px],
                                y[(q_fy0 - 4 * row_step) * w + px],
                            ];
                            let mut q = [
                                y[q_fy0 * w + px],
                                y[(q_fy0 + row_step) * w + px],
                                y[(q_fy0 + 2 * row_step) * w + px],
                                y[(q_fy0 + 3 * row_step) * w + px],
                            ];
                            filter_luma_edge_sample(
                                &mut p,
                                &mut q,
                                bs,
                                ALPHA_TABLE[idx_a],
                                BETA_TABLE[idx_b],
                                tc0,
                            );
                            y[(q_fy0 - row_step) * w + px] = p[0];
                            y[(q_fy0 - 2 * row_step) * w + px] = p[1];
                            y[(q_fy0 - 3 * row_step) * w + px] = p[2];
                            y[(q_fy0 - 4 * row_step) * w + px] = p[3];
                            y[q_fy0 * w + px] = q[0];
                            y[(q_fy0 + row_step) * w + px] = q[1];
                            y[(q_fy0 + 2 * row_step) * w + px] = q[2];
                            y[(q_fy0 + 3 * row_step) * w + px] = q[3];
                        }
                    }

                    if edge == 0 || edge == 2 {
                        let q_fcy0 = py_pair * 16
                            + if is_field {
                                2 * ((edge / 2) * 4) + bot
                            } else {
                                bot * 8 + (edge / 2) * 4
                            };
                        if q_fcy0 >= 2 * row_step && q_fcy0 + row_step < ch {
                            let qpc_u = ((chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_u)
                                + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_u)
                                + 1)
                                >> 1)
                                .clamp(0, 51);
                            let qpc_v = ((chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_v)
                                + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_v)
                                + 1)
                                >> 1)
                                .clamp(0, 51);
                            let u_ia = (qpc_u + alpha_offset).clamp(0, 51) as usize;
                            let u_ib = (qpc_u + beta_offset).clamp(0, 51) as usize;
                            let v_ia = (qpc_v + alpha_offset).clamp(0, 51) as usize;
                            let v_ib = (qpc_v + beta_offset).clamp(0, 51) as usize;
                            for blk_x in 0..4usize {
                                let bs = compute_bs_subblock(
                                    p_mb,
                                    q_mb,
                                    p_by * 4 + blk_x,
                                    edge * 4 + blk_x,
                                    is_mb_edge,
                                    strong,
                                );
                                if bs == 0 {
                                    continue;
                                }
                                let u_tc0 =
                                    if bs < 4 { TC0_TABLE[u_ia][(bs - 1) as usize] } else { 0 };
                                let v_tc0 =
                                    if bs < 4 { TC0_TABLE[v_ia][(bs - 1) as usize] } else { 0 };
                                for dx in 0..2usize {
                                    let cx = px_pair * 8 + blk_x * 2 + dx;
                                    let (mut up0, up1, mut uq0, uq1) = (
                                        u[(q_fcy0 - row_step) * cw + cx],
                                        u[(q_fcy0 - 2 * row_step) * cw + cx],
                                        u[q_fcy0 * cw + cx],
                                        u[(q_fcy0 + row_step) * cw + cx],
                                    );
                                    filter_chroma_edge_sample(
                                        &mut up0,
                                        up1,
                                        &mut uq0,
                                        uq1,
                                        bs,
                                        ALPHA_TABLE[u_ia],
                                        BETA_TABLE[u_ib],
                                        u_tc0,
                                    );
                                    u[(q_fcy0 - row_step) * cw + cx] = up0;
                                    u[q_fcy0 * cw + cx] = uq0;

                                    let (mut vp0, vp1, mut vq0, vq1) = (
                                        v[(q_fcy0 - row_step) * cw + cx],
                                        v[(q_fcy0 - 2 * row_step) * cw + cx],
                                        v[q_fcy0 * cw + cx],
                                        v[(q_fcy0 + row_step) * cw + cx],
                                    );
                                    filter_chroma_edge_sample(
                                        &mut vp0,
                                        vp1,
                                        &mut vq0,
                                        vq1,
                                        bs,
                                        ALPHA_TABLE[v_ia],
                                        BETA_TABLE[v_ib],
                                        v_tc0,
                                    );
                                    v[(q_fcy0 - row_step) * cw + cx] = vp0;
                                    v[q_fcy0 * cw + cx] = vq0;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn filter_luma_edge_sample_u16(
    p: &mut [u16; 4],
    q: &mut [u16; 4],
    bs: u8,
    alpha: i32,
    beta: i32,
    tc0_prime: i32,
    bd_shift: u8,
    max_sample: i32,
) {
    let p0 = i32::from(p[0]);
    let p1 = i32::from(p[1]);
    let p2 = i32::from(p[2]);
    let p3 = i32::from(p[3]);
    let q0 = i32::from(q[0]);
    let q1 = i32::from(q[1]);
    let q2 = i32::from(q[2]);
    let q3 = i32::from(q[3]);

    if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
        return;
    }

    let ap = (p2 - p0).abs();
    let aq = (q2 - q0).abs();
    let clip = |v: i32| v.clamp(0, max_sample) as u16;

    if bs == 4 {
        let small_gap = (p0 - q0).abs() < ((alpha >> 2) + 2);
        if ap < beta && small_gap {
            p[0] = clip((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3);
            p[1] = clip((p2 + p1 + p0 + q0 + 2) >> 2);
            p[2] = clip((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3);
        } else {
            p[0] = clip((2 * p1 + p0 + q1 + 2) >> 2);
        }
        if aq < beta && small_gap {
            q[0] = clip((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3);
            q[1] = clip((p0 + q0 + q1 + q2 + 2) >> 2);
            q[2] = clip((2 * q3 + 3 * q2 + q1 + q0 + p0 + 4) >> 3);
        } else {
            q[0] = clip((2 * q1 + q0 + p1 + 2) >> 2);
        }
    } else {
        let tc0 = tc0_prime << bd_shift;
        let tc = (tc0_prime + i32::from(ap < beta) + i32::from(aq < beta)) << bd_shift;
        let delta = clip3(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3);
        p[0] = clip(p0 + delta);
        q[0] = clip(q0 - delta);
        if ap < beta && tc0 > 0 {
            let dp1 = clip3(-tc0, tc0, (p2 + ((p0 + q0 + 1) >> 1) - (p1 << 1)) >> 1);
            p[1] = clip(p1 + dp1);
        }
        if aq < beta && tc0 > 0 {
            let dq1 = clip3(-tc0, tc0, (q2 + ((p0 + q0 + 1) >> 1) - (q1 << 1)) >> 1);
            q[1] = clip(q1 + dq1);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn filter_chroma_edge_sample_u16(
    p0_in: &mut u16,
    p1_in: u16,
    q0_in: &mut u16,
    q1_in: u16,
    bs: u8,
    alpha: i32,
    beta: i32,
    tc0_prime: i32,
    bd_shift: u8,
    max_sample: i32,
) {
    let p0 = i32::from(*p0_in);
    let p1 = i32::from(p1_in);
    let q0 = i32::from(*q0_in);
    let q1 = i32::from(q1_in);
    if (p0 - q0).abs() >= alpha || (p1 - p0).abs() >= beta || (q1 - q0).abs() >= beta {
        return;
    }
    let clip = |v: i32| v.clamp(0, max_sample) as u16;
    if bs == 4 {
        *p0_in = clip((2 * p1 + p0 + q1 + 2) >> 2);
        *q0_in = clip((2 * q1 + q0 + p1 + 2) >> 2);
    } else {
        let tc = (tc0_prime + 1) << bd_shift;
        let delta = clip3(-tc, tc, (((q0 - p0) << 2) + (p1 - q1) + 4) >> 3);
        *p0_in = clip(p0 + delta);
        *q0_in = clip(q0 - delta);
    }
}

/// Apply ITU-T H.264 §8.7 deblocking to a high-bit-depth (`8..=12`-bit) decoded picture.
#[allow(clippy::too_many_arguments)]
pub fn deblock_high_bit_depth_picture(
    y: &mut [u16],
    u: &mut [u16],
    v: &mut [u16],
    w: usize,
    h: usize,
    mbs: &[DecodedMbDeblock],
    is_field_pic: bool,
    bit_depth_luma: u8,
    bit_depth_chroma: u8,
) {
    let mb_w = w / 16;
    let mb_h = h / 16;
    let cw = w / 2;
    if mb_w == 0 || mb_h == 0 || mbs.len() < mb_w * mb_h {
        return;
    }
    let shift_y = bit_depth_luma.saturating_sub(8);
    let shift_c = bit_depth_chroma.saturating_sub(8);
    let qp_bd_off_y = 6 * i32::from(shift_y);
    let qp_bd_off_c = 6 * i32::from(shift_c);
    let max_y = (1i32 << bit_depth_luma) - 1;
    let max_c = (1i32 << bit_depth_chroma) - 1;

    let luma_qpy = |qp_prime: u8| -> i32 { i32::from(qp_prime) - qp_bd_off_y };
    let chroma_qpc = |qp_prime: u8, off: i32| -> i32 {
        let qpi = (luma_qpy(qp_prime) + off).clamp(-qp_bd_off_c, 51);
        if qpi < 30 {
            qpi
        } else {
            i32::from(QPC_TABLE[qpi.clamp(0, 51) as usize])
        }
    };

    for mby in 0..mb_h {
        for mbx in 0..mb_w {
            let q_idx = mby * mb_w + mbx;
            let q_mb = &mbs[q_idx];
            if q_mb.disable_deblock == 1 {
                continue;
            }
            let alpha_offset = q_mb.alpha_offset;
            let beta_offset = q_mb.beta_offset;

            for edge in 0..4usize {
                if edge == 0 && mbx == 0 {
                    continue;
                }
                if q_mb.transform_8x8 && (edge == 1 || edge == 3) {
                    continue;
                }
                let is_mb_edge = edge == 0;
                let p_mb = if is_mb_edge { &mbs[q_idx - 1] } else { q_mb };
                if is_mb_edge && q_mb.disable_deblock == 2 && p_mb.slice_id != q_mb.slice_id {
                    continue;
                }
                let qp_av = (luma_qpy(p_mb.qp) + luma_qpy(q_mb.qp) + 1) >> 1;
                let idx_a = (qp_av + alpha_offset).clamp(0, 51) as usize;
                let idx_b = (qp_av + beta_offset).clamp(0, 51) as usize;
                let alpha = ALPHA_TABLE[idx_a] << shift_y;
                let beta = BETA_TABLE[idx_b] << shift_y;
                let x_edge = mbx * 16 + edge * 4;

                for blk_y in 0..4usize {
                    let p_bx = if is_mb_edge { 3 } else { edge - 1 };
                    let bs = compute_bs_subblock(
                        p_mb,
                        q_mb,
                        blk_y * 4 + p_bx,
                        blk_y * 4 + edge,
                        is_mb_edge,
                        true,
                    );
                    if bs == 0 {
                        continue;
                    }
                    let tc0_p = if bs < 4 { TC0_TABLE[idx_a][(bs - 1) as usize] } else { 0 };
                    for dy in 0..4usize {
                        let py = mby * 16 + blk_y * 4 + dy;
                        let row = py * w;
                        let mut p = [
                            y[row + x_edge - 1],
                            y[row + x_edge - 2],
                            y[row + x_edge - 3],
                            y[row + x_edge - 4],
                        ];
                        let mut q = [
                            y[row + x_edge],
                            y[row + x_edge + 1],
                            y[row + x_edge + 2],
                            y[row + x_edge + 3],
                        ];
                        filter_luma_edge_sample_u16(
                            &mut p, &mut q, bs, alpha, beta, tc0_p, shift_y, max_y,
                        );
                        y[row + x_edge - 1] = p[0];
                        y[row + x_edge - 2] = p[1];
                        y[row + x_edge - 3] = p[2];
                        y[row + x_edge - 4] = p[3];
                        y[row + x_edge] = q[0];
                        y[row + x_edge + 1] = q[1];
                        y[row + x_edge + 2] = q[2];
                        y[row + x_edge + 3] = q[3];
                    }
                }

                if edge == 0 || edge == 2 {
                    let qpc_u = (chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_u)
                        + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_u)
                        + 1)
                        >> 1;
                    let qpc_v = (chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_v)
                        + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_v)
                        + 1)
                        >> 1;
                    let u_ia = (qpc_u + alpha_offset).clamp(0, 51) as usize;
                    let u_ib = (qpc_u + beta_offset).clamp(0, 51) as usize;
                    let v_ia = (qpc_v + alpha_offset).clamp(0, 51) as usize;
                    let v_ib = (qpc_v + beta_offset).clamp(0, 51) as usize;
                    let cx_edge = mbx * 8 + (edge / 2) * 4;
                    for blk_y in 0..4usize {
                        let p_bx = if is_mb_edge { 3 } else { edge - 1 };
                        let bs = compute_bs_subblock(
                            p_mb,
                            q_mb,
                            blk_y * 4 + p_bx,
                            blk_y * 4 + edge,
                            is_mb_edge,
                            true,
                        );
                        if bs == 0 {
                            continue;
                        }
                        let u_tc0 = if bs < 4 { TC0_TABLE[u_ia][(bs - 1) as usize] } else { 0 };
                        let v_tc0 = if bs < 4 { TC0_TABLE[v_ia][(bs - 1) as usize] } else { 0 };
                        for dy in 0..2usize {
                            let cy = mby * 8 + blk_y * 2 + dy;
                            let crow = cy * cw;
                            let (mut up0, up1, mut uq0, uq1) = (
                                u[crow + cx_edge - 1],
                                u[crow + cx_edge - 2],
                                u[crow + cx_edge],
                                u[crow + cx_edge + 1],
                            );
                            filter_chroma_edge_sample_u16(
                                &mut up0,
                                up1,
                                &mut uq0,
                                uq1,
                                bs,
                                ALPHA_TABLE[u_ia] << shift_c,
                                BETA_TABLE[u_ib] << shift_c,
                                u_tc0,
                                shift_c,
                                max_c,
                            );
                            u[crow + cx_edge - 1] = up0;
                            u[crow + cx_edge] = uq0;

                            let (mut vp0, vp1, mut vq0, vq1) = (
                                v[crow + cx_edge - 1],
                                v[crow + cx_edge - 2],
                                v[crow + cx_edge],
                                v[crow + cx_edge + 1],
                            );
                            filter_chroma_edge_sample_u16(
                                &mut vp0,
                                vp1,
                                &mut vq0,
                                vq1,
                                bs,
                                ALPHA_TABLE[v_ia] << shift_c,
                                BETA_TABLE[v_ib] << shift_c,
                                v_tc0,
                                shift_c,
                                max_c,
                            );
                            v[crow + cx_edge - 1] = vp0;
                            v[crow + cx_edge] = vq0;
                        }
                    }
                }
            }

            for edge in 0..4usize {
                if edge == 0 && mby == 0 {
                    continue;
                }
                if q_mb.transform_8x8 && (edge == 1 || edge == 3) {
                    continue;
                }
                let is_mb_edge = edge == 0;
                let p_mb = if is_mb_edge { &mbs[q_idx - mb_w] } else { q_mb };
                if is_mb_edge && q_mb.disable_deblock == 2 && p_mb.slice_id != q_mb.slice_id {
                    continue;
                }
                let qp_av = (luma_qpy(p_mb.qp) + luma_qpy(q_mb.qp) + 1) >> 1;
                let idx_a = (qp_av + alpha_offset).clamp(0, 51) as usize;
                let idx_b = (qp_av + beta_offset).clamp(0, 51) as usize;
                let alpha = ALPHA_TABLE[idx_a] << shift_y;
                let beta = BETA_TABLE[idx_b] << shift_y;
                let y_edge = mby * 16 + edge * 4;
                let strong = !is_field_pic;

                for blk_x in 0..4usize {
                    let p_by = if is_mb_edge { 3 } else { edge - 1 };
                    let bs = compute_bs_subblock(
                        p_mb,
                        q_mb,
                        p_by * 4 + blk_x,
                        edge * 4 + blk_x,
                        is_mb_edge,
                        strong,
                    );
                    if bs == 0 {
                        continue;
                    }
                    let tc0_p = if bs < 4 { TC0_TABLE[idx_a][(bs - 1) as usize] } else { 0 };
                    for dx in 0..4usize {
                        let px = mbx * 16 + blk_x * 4 + dx;
                        let mut p = [
                            y[(y_edge - 1) * w + px],
                            y[(y_edge - 2) * w + px],
                            y[(y_edge - 3) * w + px],
                            y[(y_edge - 4) * w + px],
                        ];
                        let mut q = [
                            y[y_edge * w + px],
                            y[(y_edge + 1) * w + px],
                            y[(y_edge + 2) * w + px],
                            y[(y_edge + 3) * w + px],
                        ];
                        filter_luma_edge_sample_u16(
                            &mut p, &mut q, bs, alpha, beta, tc0_p, shift_y, max_y,
                        );
                        y[(y_edge - 1) * w + px] = p[0];
                        y[(y_edge - 2) * w + px] = p[1];
                        y[(y_edge - 3) * w + px] = p[2];
                        y[(y_edge - 4) * w + px] = p[3];
                        y[y_edge * w + px] = q[0];
                        y[(y_edge + 1) * w + px] = q[1];
                        y[(y_edge + 2) * w + px] = q[2];
                        y[(y_edge + 3) * w + px] = q[3];
                    }
                }

                if edge == 0 || edge == 2 {
                    let qpc_u = (chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_u)
                        + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_u)
                        + 1)
                        >> 1;
                    let qpc_v = (chroma_qpc(p_mb.qp, p_mb.chroma_qp_offset_v)
                        + chroma_qpc(q_mb.qp, q_mb.chroma_qp_offset_v)
                        + 1)
                        >> 1;
                    let u_ia = (qpc_u + alpha_offset).clamp(0, 51) as usize;
                    let u_ib = (qpc_u + beta_offset).clamp(0, 51) as usize;
                    let v_ia = (qpc_v + alpha_offset).clamp(0, 51) as usize;
                    let v_ib = (qpc_v + beta_offset).clamp(0, 51) as usize;
                    let cy_edge = mby * 8 + (edge / 2) * 4;
                    for blk_x in 0..4usize {
                        let p_by = if is_mb_edge { 3 } else { edge - 1 };
                        let bs = compute_bs_subblock(
                            p_mb,
                            q_mb,
                            p_by * 4 + blk_x,
                            edge * 4 + blk_x,
                            is_mb_edge,
                            strong,
                        );
                        if bs == 0 {
                            continue;
                        }
                        let u_tc0 = if bs < 4 { TC0_TABLE[u_ia][(bs - 1) as usize] } else { 0 };
                        let v_tc0 = if bs < 4 { TC0_TABLE[v_ia][(bs - 1) as usize] } else { 0 };
                        for dx in 0..2usize {
                            let cx = mbx * 8 + blk_x * 2 + dx;
                            let (mut up0, up1, mut uq0, uq1) = (
                                u[(cy_edge - 1) * cw + cx],
                                u[(cy_edge - 2) * cw + cx],
                                u[cy_edge * cw + cx],
                                u[(cy_edge + 1) * cw + cx],
                            );
                            filter_chroma_edge_sample_u16(
                                &mut up0,
                                up1,
                                &mut uq0,
                                uq1,
                                bs,
                                ALPHA_TABLE[u_ia] << shift_c,
                                BETA_TABLE[u_ib] << shift_c,
                                u_tc0,
                                shift_c,
                                max_c,
                            );
                            u[(cy_edge - 1) * cw + cx] = up0;
                            u[cy_edge * cw + cx] = uq0;

                            let (mut vp0, vp1, mut vq0, vq1) = (
                                v[(cy_edge - 1) * cw + cx],
                                v[(cy_edge - 2) * cw + cx],
                                v[cy_edge * cw + cx],
                                v[(cy_edge + 1) * cw + cx],
                            );
                            filter_chroma_edge_sample_u16(
                                &mut vp0,
                                vp1,
                                &mut vq0,
                                vq1,
                                bs,
                                ALPHA_TABLE[v_ia] << shift_c,
                                BETA_TABLE[v_ib] << shift_c,
                                v_tc0,
                                shift_c,
                                max_c,
                            );
                            v[(cy_edge - 1) * cw + cx] = vp0;
                            v[cy_edge * cw + cx] = vq0;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deblock_smooths_blocking_artifact_across_intra_mb_boundary() {
        let (w, h) = (32, 16);
        let mut y = vec![100u8; w * h];
        let mut u = vec![128u8; (w / 2) * (h / 2)];
        let mut v = vec![128u8; (w / 2) * (h / 2)];
        for row in 0..h {
            for col in 16..32 {
                y[row * w + col] = 112;
            }
        }
        let info = vec![
            MbDeblockInfo { is_intra: true, qp: 30, ..MbDeblockInfo::default() },
            MbDeblockInfo { is_intra: true, qp: 30, ..MbDeblockInfo::default() },
        ];
        deblock_frame_yuv420p(&mut y, &mut u, &mut v, w, h, &info, 0, 0);
        assert!(y[15] > 100, "p0 should increase: {}", y[15]);
        assert!(y[16] < 112, "q0 should decrease: {}", y[16]);
        assert!((i32::from(y[16]) - i32::from(y[15])).abs() < 12);
    }

    #[test]
    fn the_side_data_extraction_maps_the_qp_map_and_the_motion_field() {
        let blocks = [
            MbDeblockInfo { is_intra: true, qp: 28, ..MbDeblockInfo::default() },
            MbDeblockInfo { is_intra: false, qp: 34, mv_l0: (12, -8), ref_l0: 0, ..MbDeblockInfo::default() },
            MbDeblockInfo { is_intra: false, qp: 31, mv_l0: (0, 0), ref_l0: 1, ..MbDeblockInfo::default() },
            MbDeblockInfo { is_intra: true, qp: 22, ..MbDeblockInfo::default() },
        ];
        let side = extract_side_data(32, 32, 16, 16, &blocks);
        assert_eq!((side.block_w, side.block_h), (16, 16));
        assert_eq!((side.across, side.down), (2, 2));
        assert_eq!(side.qp, vec![28, 34, 31, 22]);
        assert_eq!(side.mv, vec![(0, 0), (12, -8), (0, 0), (0, 0)]);
        assert_eq!(side.intra, vec![true, false, false, true]);
        // The sample-to-block mapping lands on the block that covers it.
        assert_eq!(side.qp_at(0, 0), 28);
        assert_eq!(side.qp_at(31, 15), 34);
        assert_eq!(side.mv_at(17, 4), (12, -8));
        assert!(side.intra_at(0, 0));
        assert!(!side.intra_at(4, 20));
        assert!(side.intra_at(20, 20));
        // A sample past the grid takes the entry of the nearest block.
        assert_eq!(side.qp_at(40, 40), 22);
    }

    #[test]
    fn the_side_data_extraction_covers_a_larger_coded_block() {
        // A coding tree unit grid: the records cover the units that reach
        // past the picture edge the same way, and the blocks past the end
        // of the record list take the empty record.
        let blocks = [
            MbDeblockInfo { is_intra: false, qp: 30, mv_l0: (4, 4), ..MbDeblockInfo::default() },
            MbDeblockInfo { is_intra: true, qp: 26, ..MbDeblockInfo::default() },
            MbDeblockInfo { is_intra: false, qp: 33, mv_l0: (-4, 0), ..MbDeblockInfo::default() },
            MbDeblockInfo::default(),
        ];
        let side = extract_side_data(80, 48, 32, 32, &blocks);
        assert_eq!((side.across, side.down), (3, 2));
        assert_eq!(side.qp, vec![30, 26, 33, 0, 0, 0]);
        assert_eq!(side.mv_at(31, 0), (4, 4));
        assert_eq!(side.qp_at(65, 0), 33);
        assert_eq!(side.qp_at(79, 47), 0, "the missing record fills the last block");
        assert!(side.intra_at(32, 0));
    }
}
