//! ITU-T H.265 DSP primitives: inverse DCT/DST transforms, 35-mode intra prediction,
//! 8-tap/4-tap motion compensation, weighted prediction, deblocking filter, and SAO filter.

use super::syntax::{HevcPps, HevcSps, PredWeightTable};
use super::tables::{
    map_chroma_qp_420, CHROMA_EPEL_FILTER, DEBLOCK_BETA_TABLE, DEBLOCK_TC_TABLE, IDCT_MATRIX_32,
    INTRA_INV_ANGLE, INTRA_PRED_ANGLE, LUMA_QPEL_FILTER,
};

thread_local! { static SAMPLE_DEPTH: std::cell::Cell<u8> = const { std::cell::Cell::new(8) }; }
pub(super) fn set_sample_depth(depth: u8) {
    SAMPLE_DEPTH.with(|cell| cell.set(depth));
}
#[inline]
fn clip_u8(v: i32) -> u16 {
    SAMPLE_DEPTH.with(|cell| v.clamp(0, (1 << cell.get()) - 1) as u16)
}

#[inline]
fn clip_i16(v: i32) -> i16 {
    v.clamp(-32768, 32767) as i16
}

// ---------------------------------------------------------------------------
// Inverse Transforms (ITU-T H.265 Clause 8.6.4)
// ---------------------------------------------------------------------------

fn idst_4_1d(src: &[i32; 4], shift: i32) -> [i16; 4] {
    let add = 1 << (shift - 1);
    let c0 = src[0] + src[2];
    let c1 = src[2] + src[3];
    let c2 = src[0] - src[3];
    let c3 = 74 * src[1];
    [
        clip_i16((29 * c0 + 55 * c1 + c3 + add) >> shift),
        clip_i16((55 * c2 - 29 * c1 + c3 + add) >> shift),
        clip_i16((74 * (src[0] - src[2] + src[3]) + add) >> shift),
        clip_i16((55 * c0 + 29 * c2 - c3 + add) >> shift),
    ]
}

fn idct_1d(src: &[i32], dst: &mut [i16], n: usize, shift: i32) {
    let step = 32 / n;
    let add = 1 << (shift - 1);
    let half = n / 2;
    let mut even = [0i32; 16];
    let mut odd = [0i32; 16];
    for i in 0..half {
        let mut e = 0i32;
        let mut o = 0i32;
        for k in (0..n).step_by(2) {
            e += IDCT_MATRIX_32[k * step][i] * src[k];
        }
        for k in (1..n).step_by(2) {
            o += IDCT_MATRIX_32[k * step][i] * src[k];
        }
        even[i] = e;
        odd[i] = o;
    }
    for i in 0..half {
        dst[i] = clip_i16((even[i] + odd[i] + add) >> shift);
        dst[n - 1 - i] = clip_i16((even[i] - odd[i] + add) >> shift);
    }
}

/// Perform 2D inverse transform (or transform-skip scaling) in-place on an `n x n` residual block.
///
/// For 8-bit HEVC:
/// - Vertical 1D pass shifts right by 7 (`+ 64`).
/// - Horizontal 1D pass shifts right by `20 - 8 = 12` (`+ 2048`).
pub(super) fn inverse_transform_2d(
    coeffs: &mut [i16],
    log2_size: usize,
    use_dst4: bool,
    transform_skip: bool,
    depth: u8,
) {
    let n = 1usize << log2_size;
    if transform_skip {
        let shift = 15 - i32::from(depth) - log2_size as i32;
        let add = 1 << (shift - 1);
        for c in coeffs.iter_mut().take(n * n) {
            *c = ((i32::from(*c) + add) >> shift) as i16;
        }
        return;
    }

    if use_dst4 && n == 4 {
        let mut tmp = [0i16; 16];
        // Vertical pass (columns)
        for x in 0..4 {
            let col = [
                i32::from(coeffs[x]),
                i32::from(coeffs[4 + x]),
                i32::from(coeffs[8 + x]),
                i32::from(coeffs[12 + x]),
            ];
            let out = idst_4_1d(&col, 7);
            for y in 0..4 {
                tmp[y * 4 + x] = out[y];
            }
        }
        // Horizontal pass (rows)
        for y in 0..4 {
            let row = [
                i32::from(tmp[y * 4]),
                i32::from(tmp[y * 4 + 1]),
                i32::from(tmp[y * 4 + 2]),
                i32::from(tmp[y * 4 + 3]),
            ];
            let out = idst_4_1d(&row, 20 - i32::from(depth));
            coeffs[y * 4..y * 4 + 4].copy_from_slice(&out);
        }
        return;
    }

    let mut tmp = [0i16; 32 * 32];
    let mut line_in = [0i32; 32];
    let mut line_out = [0i16; 32];

    // Vertical pass (columns)
    for x in 0..n {
        for y in 0..n {
            line_in[y] = i32::from(coeffs[y * n + x]);
        }
        idct_1d(&line_in[..n], &mut line_out[..n], n, 7);
        for y in 0..n {
            tmp[y * n + x] = line_out[y];
        }
    }
    // Horizontal pass (rows)
    for y in 0..n {
        for x in 0..n {
            line_in[x] = i32::from(tmp[y * n + x]);
        }
        idct_1d(
            &line_in[..n],
            &mut coeffs[y * n..y * n + n],
            n,
            20 - i32::from(depth),
        );
    }
}

// ---------------------------------------------------------------------------
// 35-Mode Intra Prediction (ITU-T H.265 Clause 8.4.4.2)
// ---------------------------------------------------------------------------

/// Build reference arrays (`top[0..2*n]`, `left[0..2*n]`, `top_left`) and predict an `n x n`
/// block into `plane` at `(x0, y0)` with stride `stride`.
#[allow(clippy::too_many_arguments)]
pub(super) fn intra_predict_block(
    plane: &mut [u16],
    stride: usize,
    pic_w: usize,
    pic_h: usize,
    x0: usize,
    y0: usize,
    log2_size: usize,
    mode: u8,
    is_luma: bool,
    strong_smoothing: bool,
    is_avail: &dyn Fn(i32, i32) -> bool,
) {
    let n = 1usize << log2_size;
    let total_ref = 4 * n + 1;
    let mid = SAMPLE_DEPTH.with(|cell| 1u16 << (cell.get() - 1));
    // Linearized reference ring in H.265 substitution order:
    //   0 .. 2*n - 1 : left[2*n - 1] down to left[0]   (x = -1, y = 2*n-1 .. 0)
    //   2*n          : top_left                         (x = -1, y = -1)
    //   2*n + 1 .. 4*n : top[0] .. top[2*n - 1]        (x = 0 .. 2*n-1, y = -1)
    let mut ring_val = [mid; 4 * 32 + 1];
    let mut ring_avail = [false; 4 * 32 + 1];
    let ix0 = x0 as i32;
    let iy0 = y0 as i32;

    let mut first_avail: Option<usize> = None;
    // Bottom-left to top-left (left column)
    for i in 0..(2 * n) {
        let y = (2 * n - 1 - i) as i32;
        let px = ix0 - 1;
        let py = iy0 + y;
        if px >= 0 && py >= 0 && (px as usize) < pic_w && (py as usize) < pic_h && is_avail(px, py)
        {
            ring_val[i] = plane[py as usize * stride + px as usize];
            ring_avail[i] = true;
            if first_avail.is_none() {
                first_avail = Some(i);
            }
        }
    }
    // Top-left corner
    {
        let px = ix0 - 1;
        let py = iy0 - 1;
        if px >= 0 && py >= 0 && (px as usize) < pic_w && (py as usize) < pic_h && is_avail(px, py)
        {
            ring_val[2 * n] = plane[py as usize * stride + px as usize];
            ring_avail[2 * n] = true;
            if first_avail.is_none() {
                first_avail = Some(2 * n);
            }
        }
    }
    // Top to top-right
    for x in 0..(2 * n) {
        let px = ix0 + x as i32;
        let py = iy0 - 1;
        let idx = 2 * n + 1 + x;
        if px >= 0 && py >= 0 && (px as usize) < pic_w && (py as usize) < pic_h && is_avail(px, py)
        {
            ring_val[idx] = plane[py as usize * stride + px as usize];
            ring_avail[idx] = true;
            if first_avail.is_none() {
                first_avail = Some(idx);
            }
        }
    }

    // Reference sample substitution (Clause 8.4.4.2.2)
    if let Some(first) = first_avail {
        let seed = ring_val[first];
        for i in 0..first {
            ring_val[i] = seed;
        }
        for i in (first + 1)..total_ref {
            if !ring_avail[i] {
                ring_val[i] = ring_val[i - 1];
            }
        }
    }

    // Extract top[-1..2*n] and left[-1..2*n] where index 0 is (-1, -1)
    let mut top = [mid; 65];
    let mut left = [mid; 65];
    top[0] = ring_val[2 * n];
    left[0] = ring_val[2 * n];
    for i in 0..(2 * n) {
        left[1 + i] = ring_val[2 * n - 1 - i];
        top[1 + i] = ring_val[2 * n + 1 + i];
    }

    // Reference sample smoothing (Clause 8.4.4.2.3, luma only, n >= 8)
    let min_dist_ver_hor = (i32::from(mode) - 26)
        .abs()
        .min((i32::from(mode) - 10).abs());
    let filter_thresh = match log2_size {
        3 => 7,
        4 => 1,
        5 => 0,
        _ => 10,
    };
    let do_filter =
        is_luma && n >= 8 && mode != 1 && (mode == 0 || min_dist_ver_hor > filter_thresh);
    if do_filter {
        let bi_int_flag = strong_smoothing
            && n == 32
            && (i32::from(top[0]) + i32::from(top[64]) - 2 * i32::from(top[32])).abs()
                < (8 << (SAMPLE_DEPTH.with(|c| c.get()) - 8))
            && (i32::from(left[0]) + i32::from(left[64]) - 2 * i32::from(left[32])).abs()
                < (8 << (SAMPLE_DEPTH.with(|c| c.get()) - 8));
        let orig_top = top;
        let orig_left = left;
        if bi_int_flag {
            for i in 1..64 {
                left[i] = (((64 - i as i32) * i32::from(orig_left[0])
                    + (i as i32) * i32::from(orig_left[64])
                    + 32)
                    >> 6) as u16;
                top[i] = (((64 - i as i32) * i32::from(orig_top[0])
                    + (i as i32) * i32::from(orig_top[64])
                    + 32)
                    >> 6) as u16;
            }
        } else {
            let corner = ((i32::from(orig_left[1])
                + 2 * i32::from(orig_top[0])
                + i32::from(orig_top[1])
                + 2)
                >> 2) as u16;
            top[0] = corner;
            left[0] = corner;
            for i in 1..(2 * n) {
                left[i] = ((i32::from(orig_left[i - 1])
                    + 2 * i32::from(orig_left[i])
                    + i32::from(orig_left[i + 1])
                    + 2)
                    >> 2) as u16;
                top[i] = ((i32::from(orig_top[i - 1])
                    + 2 * i32::from(orig_top[i])
                    + i32::from(orig_top[i + 1])
                    + 2)
                    >> 2) as u16;
            }
        }
    }

    match mode {
        // Mode 0: Planar (Clause 8.4.4.2.4)
        0 => {
            let tr = i32::from(top[n + 1]);
            let bl = i32::from(left[n + 1]);
            let shift = log2_size + 1;
            let ni = n as i32;
            for y in 0..n {
                let row = &mut plane[(y0 + y) * stride + x0..(y0 + y) * stride + x0 + n];
                let ly = i32::from(left[1 + y]);
                for x in 0..n {
                    let h = (ni - 1 - x as i32) * ly + (x as i32 + 1) * tr;
                    let v = (ni - 1 - y as i32) * i32::from(top[1 + x]) + (y as i32 + 1) * bl;
                    row[x] = ((h + v + ni) >> shift) as u16;
                }
            }
        }
        // Mode 1: DC (Clause 8.4.4.2.5)
        1 => {
            let mut sum = n as i32;
            for i in 0..n {
                sum += i32::from(top[1 + i]) + i32::from(left[1 + i]);
            }
            let dc = sum >> (log2_size + 1);
            let dc_sample = dc as u16;
            for y in 0..n {
                plane[(y0 + y) * stride + x0..(y0 + y) * stride + x0 + n].fill(dc_sample);
            }
            if is_luma && n < 32 {
                plane[y0 * stride + x0] =
                    ((i32::from(left[1]) + 2 * dc + i32::from(top[1]) + 2) >> 2) as u16;
                for x in 1..n {
                    plane[y0 * stride + x0 + x] =
                        ((i32::from(top[1 + x]) + 3 * dc + 2) >> 2) as u16;
                }
                for y in 1..n {
                    plane[(y0 + y) * stride + x0] =
                        ((i32::from(left[1 + y]) + 3 * dc + 2) >> 2) as u16;
                }
            }
        }
        // Modes 2..=34: Angular (Clause 8.4.4.2.6)
        2..=34 => {
            let angle = INTRA_PRED_ANGLE[usize::from(mode - 2)];
            let last = (n as i32 * angle) >> 5;
            // Build `ref_main` centered at `offset = 32` so negative indices `-n..-1` are safe.
            let mut ref_main = [mid; 3 * 32 + 4];
            let base = 32usize;
            if mode >= 18 {
                for x in 0..=(2 * n) {
                    ref_main[base + x] = top[x];
                }
                if angle < 0 && last < -1 {
                    let inv = INTRA_INV_ANGLE[usize::from(mode - 11)];
                    for x in last..=-1 {
                        let li = ((x * inv + 128) >> 8) as usize;
                        ref_main[(base as i32 + x) as usize] = left[li.min(2 * n)];
                    }
                }
                for y in 0..n {
                    let delta = (y as i32 + 1) * angle;
                    let i_idx = delta >> 5;
                    let i_fact = delta & 31;
                    let row = &mut plane[(y0 + y) * stride + x0..(y0 + y) * stride + x0 + n];
                    if i_fact != 0 {
                        for x in 0..n {
                            let idx = (base as i32 + x as i32 + i_idx + 1) as usize;
                            let a = i32::from(ref_main[idx]);
                            let b = i32::from(ref_main[idx + 1]);
                            row[x] = (((32 - i_fact) * a + i_fact * b + 16) >> 5) as u16;
                        }
                    } else {
                        for x in 0..n {
                            let idx = (base as i32 + x as i32 + i_idx + 1) as usize;
                            row[x] = ref_main[idx];
                        }
                    }
                }
                if mode == 26 && is_luma && n < 32 {
                    let t0 = i32::from(top[1]);
                    let tl = i32::from(left[0]);
                    for y in 0..n {
                        plane[(y0 + y) * stride + x0] =
                            clip_u8(t0 + ((i32::from(left[1 + y]) - tl) >> 1));
                    }
                }
            } else {
                for y in 0..=(2 * n) {
                    ref_main[base + y] = left[y];
                }
                if angle < 0 && last < -1 {
                    let inv = INTRA_INV_ANGLE[usize::from(mode - 11)];
                    for x in last..=-1 {
                        let ti = ((x * inv + 128) >> 8) as usize;
                        ref_main[(base as i32 + x) as usize] = top[ti.min(2 * n)];
                    }
                }
                for x in 0..n {
                    let delta = (x as i32 + 1) * angle;
                    let i_idx = delta >> 5;
                    let i_fact = delta & 31;
                    if i_fact != 0 {
                        for y in 0..n {
                            let idx = (base as i32 + y as i32 + i_idx + 1) as usize;
                            let a = i32::from(ref_main[idx]);
                            let b = i32::from(ref_main[idx + 1]);
                            plane[(y0 + y) * stride + x0 + x] =
                                (((32 - i_fact) * a + i_fact * b + 16) >> 5) as u16;
                        }
                    } else {
                        for y in 0..n {
                            let idx = (base as i32 + y as i32 + i_idx + 1) as usize;
                            plane[(y0 + y) * stride + x0 + x] = ref_main[idx];
                        }
                    }
                }
                if mode == 10 && is_luma && n < 32 {
                    let l0 = i32::from(left[1]);
                    let tl = i32::from(top[0]);
                    for x in 0..n {
                        plane[y0 * stride + x0 + x] =
                            clip_u8(l0 + ((i32::from(top[1 + x]) - tl) >> 1));
                    }
                }
            }
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Inter Motion Compensation & Weighted Prediction (ITU-T H.265 Clause 8.5.3.3)
// ---------------------------------------------------------------------------

#[inline]
fn fetch_clamped(plane: &[u16], w: usize, h: usize, x: i32, y: i32) -> i32 {
    let cx = x.clamp(0, w as i32 - 1) as usize;
    let cy = y.clamp(0, h as i32 - 1) as usize;
    i32::from(plane[cy * w + cx])
}

/// Interpolate a `bw x bh` luma block at quarter-pel motion vector `(mv_x, mv_y)` into
/// 14-bit unsigned-scaled intermediate buffer `dst` (row stride = `bw`, scale = 64x).
#[allow(clippy::too_many_arguments)]
pub(super) fn mc_luma_pred(
    ref_y: &[u16],
    pic_w: usize,
    pic_h: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mv_x: i16,
    mv_y: i16,
    dst: &mut [i32],
) {
    let int_x = x0 as i32 + (i32::from(mv_x) >> 2);
    let depth = SAMPLE_DEPTH.with(|c| c.get());
    let shift1 = (depth - 8).min(4);
    let shift3 = (14 - depth).max(2);
    let int_y = y0 as i32 + (i32::from(mv_y) >> 2);
    let frac_x = (mv_x & 3) as usize;
    let frac_y = (mv_y & 3) as usize;

    if frac_x == 0 && frac_y == 0 {
        for y in 0..bh {
            let cy = (int_y + y as i32).clamp(0, pic_h as i32 - 1) as usize;
            let row = &ref_y[cy * pic_w..];
            for x in 0..bw {
                let cx = (int_x + x as i32).clamp(0, pic_w as i32 - 1) as usize;
                dst[y * bw + x] = i32::from(row[cx]) << shift3;
            }
        }
        return;
    }

    if frac_y == 0 {
        let f = &LUMA_QPEL_FILTER[frac_x];
        for y in 0..bh {
            let cy = (int_y + y as i32).clamp(0, pic_h as i32 - 1) as usize;
            let row = &ref_y[cy * pic_w..];
            for x in 0..bw {
                let bx = int_x + x as i32;
                let mut s = 0i32;
                for k in 0..8 {
                    let cx = (bx + k as i32 - 3).clamp(0, pic_w as i32 - 1) as usize;
                    s += i32::from(row[cx]) * f[k];
                }
                dst[y * bw + x] = s >> shift1;
            }
        }
        return;
    }

    if frac_x == 0 {
        let f = &LUMA_QPEL_FILTER[frac_y];
        for y in 0..bh {
            let by = int_y + y as i32;
            for x in 0..bw {
                let cx = (int_x + x as i32).clamp(0, pic_w as i32 - 1) as usize;
                let mut s = 0i32;
                for k in 0..8 {
                    let cy = (by + k as i32 - 3).clamp(0, pic_h as i32 - 1) as usize;
                    s += i32::from(ref_y[cy * pic_w + cx]) * f[k];
                }
                dst[y * bw + x] = s >> shift1;
            }
        }
        return;
    }

    // Separable horizontal then vertical 8-tap filter (intermediate height = bh + 7)
    let fh = &LUMA_QPEL_FILTER[frac_x];
    let fv = &LUMA_QPEL_FILTER[frac_y];
    let tmp_h = bh + 7;
    let mut tmp = [0i32; 64 * 71];
    for y in 0..tmp_h {
        let cy = (int_y + y as i32 - 3).clamp(0, pic_h as i32 - 1) as usize;
        let row = &ref_y[cy * pic_w..];
        for x in 0..bw {
            let bx = int_x + x as i32;
            let mut s = 0i32;
            for k in 0..8 {
                let cx = (bx + k as i32 - 3).clamp(0, pic_w as i32 - 1) as usize;
                s += i32::from(row[cx]) * fh[k];
            }
            tmp[y * bw + x] = s >> shift1;
        }
    }
    for y in 0..bh {
        for x in 0..bw {
            let mut s = 0i32;
            for k in 0..8 {
                s += tmp[(y + k) * bw + x] * fv[k];
            }
            dst[y * bw + x] = s >> 6;
        }
    }
}

/// Interpolate a `bw x bh` chroma block at eighth-pel motion vector `(mv_x, mv_y)` (in luma
/// quarter-pel units -> 1/8 chroma pel units for 4:2:0) into 14-bit intermediate buffer `dst`.
#[allow(clippy::too_many_arguments)]
pub(super) fn mc_chroma_pred(
    ref_c: &[u16],
    cw: usize,
    ch: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mv_x: i16,
    mv_y: i16,
    dst: &mut [i32],
) {
    let int_x = x0 as i32 + (i32::from(mv_x) >> 3);
    let depth = SAMPLE_DEPTH.with(|c| c.get());
    let shift1 = (depth - 8).min(4);
    let shift3 = (14 - depth).max(2);
    let int_y = y0 as i32 + (i32::from(mv_y) >> 3);
    let frac_x = (mv_x & 7) as usize;
    let frac_y = (mv_y & 7) as usize;

    if frac_x == 0 && frac_y == 0 {
        for y in 0..bh {
            for x in 0..bw {
                dst[y * bw + x] =
                    fetch_clamped(ref_c, cw, ch, int_x + x as i32, int_y + y as i32) << shift3;
            }
        }
        return;
    }

    if frac_y == 0 {
        let f = &CHROMA_EPEL_FILTER[frac_x];
        for y in 0..bh {
            let py = int_y + y as i32;
            for x in 0..bw {
                let bx = int_x + x as i32;
                let mut s = 0i32;
                for k in 0..4 {
                    s += fetch_clamped(ref_c, cw, ch, bx + k as i32 - 1, py) * f[k];
                }
                dst[y * bw + x] = s >> shift1;
            }
        }
        return;
    }

    if frac_x == 0 {
        let f = &CHROMA_EPEL_FILTER[frac_y];
        for y in 0..bh {
            let by = int_y + y as i32;
            for x in 0..bw {
                let px = int_x + x as i32;
                let mut s = 0i32;
                for k in 0..4 {
                    s += fetch_clamped(ref_c, cw, ch, px, by + k as i32 - 1) * f[k];
                }
                dst[y * bw + x] = s >> shift1;
            }
        }
        return;
    }

    let fh = &CHROMA_EPEL_FILTER[frac_x];
    let fv = &CHROMA_EPEL_FILTER[frac_y];
    let tmp_h = bh + 3;
    let mut tmp = [0i32; 32 * 35];
    for y in 0..tmp_h {
        let py = int_y + y as i32 - 1;
        for x in 0..bw {
            let bx = int_x + x as i32;
            let mut s = 0i32;
            for k in 0..4 {
                s += fetch_clamped(ref_c, cw, ch, bx + k as i32 - 1, py) * fh[k];
            }
            tmp[y * bw + x] = s >> shift1;
        }
    }
    for y in 0..bh {
        for x in 0..bw {
            let mut s = 0i32;
            for k in 0..4 {
                s += tmp[(y + k) * bw + x] * fv[k];
            }
            dst[y * bw + x] = s >> 6;
        }
    }
}

/// Write uni-predicted inter samples (with optional explicit weighting) into `dst`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_uni_pred(
    dst: &mut [u16],
    stride: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    pred: &[i32],
    weighted: bool,
    wt: &PredWeightTable,
    list: usize,
    ref_idx: usize,
    c_idx: usize,
) {
    let (use_w, denom, w, off) = if weighted {
        if c_idx == 0 {
            let p = wt.luma[list][ref_idx.min(15)];
            (
                p.weighted,
                usize::from(wt.luma_log2_denom),
                p.weight,
                p.offset,
            )
        } else {
            let p = wt.chroma[list][ref_idx.min(15)][c_idx - 1];
            (
                p.weighted,
                usize::from(wt.chroma_log2_denom),
                p.weight,
                p.offset,
            )
        }
    } else {
        (false, 0, 1, 0)
    };

    if use_w {
        let shift = denom + usize::from((14 - SAMPLE_DEPTH.with(|c| c.get())).max(2));
        let round = 1i32 << (shift - 1);
        for y in 0..bh {
            let row = &mut dst[(y0 + y) * stride + x0..(y0 + y) * stride + x0 + bw];
            for x in 0..bw {
                row[x] = clip_u8(
                    ((pred[y * bw + x] * w + round) >> shift)
                        + (off << (SAMPLE_DEPTH.with(|c| c.get()) - 8)),
                );
            }
        }
    } else {
        for y in 0..bh {
            let row = &mut dst[(y0 + y) * stride + x0..(y0 + y) * stride + x0 + bw];
            for x in 0..bw {
                let shift = (14 - SAMPLE_DEPTH.with(|c| c.get())).max(2);
                row[x] = clip_u8((pred[y * bw + x] + (1 << (shift - 1))) >> shift);
            }
        }
    }
}

/// Write bi-predicted inter samples (with optional explicit weighting) into `dst`.
#[allow(clippy::too_many_arguments)]
pub(super) fn write_bi_pred(
    dst: &mut [u16],
    stride: usize,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    pred0: &[i32],
    pred1: &[i32],
    weighted: bool,
    wt: &PredWeightTable,
    ref0: usize,
    ref1: usize,
    c_idx: usize,
) {
    if weighted {
        let (denom, w0, o0, w1, o1) = if c_idx == 0 {
            let p0 = wt.luma[0][ref0.min(15)];
            let p1 = wt.luma[1][ref1.min(15)];
            (
                usize::from(wt.luma_log2_denom),
                p0.weight,
                p0.offset,
                p1.weight,
                p1.offset,
            )
        } else {
            let p0 = wt.chroma[0][ref0.min(15)][c_idx - 1];
            let p1 = wt.chroma[1][ref1.min(15)][c_idx - 1];
            (
                usize::from(wt.chroma_log2_denom),
                p0.weight,
                p0.offset,
                p1.weight,
                p1.offset,
            )
        };
        let depth = SAMPLE_DEPTH.with(|c| c.get());
        let internal_shift = usize::from((14 - depth).max(2));
        let bd_shift = usize::from(depth - 8);
        let shift = denom + internal_shift + 1;
        let off_term = ((o0 << bd_shift) + (o1 << bd_shift) + 1) << (denom + internal_shift);
        for y in 0..bh {
            let row = &mut dst[(y0 + y) * stride + x0..(y0 + y) * stride + x0 + bw];
            for x in 0..bw {
                let v = (pred0[y * bw + x] * w0 + pred1[y * bw + x] * w1 + off_term) >> shift;
                row[x] = clip_u8(v);
            }
        }
    } else {
        for y in 0..bh {
            let row = &mut dst[(y0 + y) * stride + x0..(y0 + y) * stride + x0 + bw];
            for x in 0..bw {
                let shift = (14 - SAMPLE_DEPTH.with(|c| c.get())).max(2);
                row[x] =
                    clip_u8((pred0[y * bw + x] + pred1[y * bw + x] + (1 << shift)) >> (shift + 1));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// In-Loop Deblocking Filter (ITU-T H.265 Clause 8.7.2)
// ---------------------------------------------------------------------------

/// Per-4x4-block metadata needed by the deblocking filter.
#[derive(Clone, Copy, Default)]
pub(super) struct DeblockBlockInfo {
    pub(super) is_intra: bool,
    pub(super) cbf_luma: bool,
    pub(super) qp_y: i8,
    pub(super) bypass_lf: bool,
    pub(super) pred_l0: bool,
    pub(super) pred_l1: bool,
    pub(super) poc_l0: i32,
    pub(super) poc_l1: i32,
    pub(super) mv_l0: [i16; 2],
    pub(super) mv_l1: [i16; 2],
    pub(super) slice_addr: u32,
    pub(super) tile_id: u16,
    pub(super) deblock_disabled: bool,
    pub(super) beta_off_div2: i8,
    pub(super) tc_off_div2: i8,
    pub(super) lf_across_slices: bool,
}

fn compute_bs(p: &DeblockBlockInfo, q: &DeblockBlockInfo, is_tu_edge: bool) -> u8 {
    if p.is_intra || q.is_intra {
        return 2;
    }
    if is_tu_edge && (p.cbf_luma || q.cbf_luma) {
        return 1;
    }
    let p_bi = p.pred_l0 && p.pred_l1;
    let q_bi = q.pred_l0 && q.pred_l1;
    if p_bi != q_bi {
        return 1;
    }
    if !p_bi {
        let (p_poc, p_mv) = if p.pred_l0 {
            (p.poc_l0, p.mv_l0)
        } else {
            (p.poc_l1, p.mv_l1)
        };
        let (q_poc, q_mv) = if q.pred_l0 {
            (q.poc_l0, q.mv_l0)
        } else {
            (q.poc_l1, q.mv_l1)
        };
        if p_poc != q_poc
            || (i32::from(p_mv[0]) - i32::from(q_mv[0])).abs() >= 4
            || (i32::from(p_mv[1]) - i32::from(q_mv[1])).abs() >= 4
        {
            return 1;
        }
        return 0;
    }
    // Both bi-predicted
    let same_order = p.poc_l0 == q.poc_l0 && p.poc_l1 == q.poc_l1;
    let swap_order = p.poc_l0 == q.poc_l1 && p.poc_l1 == q.poc_l0;
    if !same_order && !swap_order {
        return 1;
    }
    if p.poc_l0 == p.poc_l1 {
        let diff_same = (i32::from(p.mv_l0[0]) - i32::from(q.mv_l0[0])).abs() >= 4
            || (i32::from(p.mv_l0[1]) - i32::from(q.mv_l0[1])).abs() >= 4
            || (i32::from(p.mv_l1[0]) - i32::from(q.mv_l1[0])).abs() >= 4
            || (i32::from(p.mv_l1[1]) - i32::from(q.mv_l1[1])).abs() >= 4;
        let diff_swap = (i32::from(p.mv_l0[0]) - i32::from(q.mv_l1[0])).abs() >= 4
            || (i32::from(p.mv_l0[1]) - i32::from(q.mv_l1[1])).abs() >= 4
            || (i32::from(p.mv_l1[0]) - i32::from(q.mv_l0[0])).abs() >= 4
            || (i32::from(p.mv_l1[1]) - i32::from(q.mv_l0[1])).abs() >= 4;
        if diff_same && diff_swap {
            return 1;
        }
    } else if same_order {
        if (i32::from(p.mv_l0[0]) - i32::from(q.mv_l0[0])).abs() >= 4
            || (i32::from(p.mv_l0[1]) - i32::from(q.mv_l0[1])).abs() >= 4
            || (i32::from(p.mv_l1[0]) - i32::from(q.mv_l1[0])).abs() >= 4
            || (i32::from(p.mv_l1[1]) - i32::from(q.mv_l1[1])).abs() >= 4
        {
            return 1;
        }
    } else if (i32::from(p.mv_l0[0]) - i32::from(q.mv_l1[0])).abs() >= 4
        || (i32::from(p.mv_l0[1]) - i32::from(q.mv_l1[1])).abs() >= 4
        || (i32::from(p.mv_l1[0]) - i32::from(q.mv_l0[0])).abs() >= 4
        || (i32::from(p.mv_l1[1]) - i32::from(q.mv_l0[1])).abs() >= 4
    {
        return 1;
    }
    0
}

#[allow(clippy::too_many_arguments)]
fn filter_luma_edge_4(
    plane: &mut [u16],
    base: usize,
    step_along: usize,
    step_across: isize,
    beta: i32,
    tc: i32,
    no_p: bool,
    no_q: bool,
) {
    let at = |plane: &[u16], line: usize, d: isize| -> i32 {
        i32::from(
            plane[(base as isize + line as isize * step_along as isize + d * step_across) as usize],
        )
    };
    let set = |plane: &mut [u16], line: usize, d: isize, val: u16| {
        plane[(base as isize + line as isize * step_along as isize + d * step_across) as usize] =
            val;
    };

    let dp0 = (at(plane, 0, -3) - 2 * at(plane, 0, -2) + at(plane, 0, -1)).abs();
    let dq0 = (at(plane, 0, 2) - 2 * at(plane, 0, 1) + at(plane, 0, 0)).abs();
    let dp3 = (at(plane, 3, -3) - 2 * at(plane, 3, -2) + at(plane, 3, -1)).abs();
    let dq3 = (at(plane, 3, 2) - 2 * at(plane, 3, 1) + at(plane, 3, 0)).abs();
    let dp = dp0 + dp3;
    let dq = dq0 + dq3;
    let d = dp + dq;
    if d >= beta {
        return;
    }

    let strong = 2 * (dp0 + dq0) < (beta >> 2)
        && 2 * (dp3 + dq3) < (beta >> 2)
        && (at(plane, 0, -4) - at(plane, 0, -1)).abs() + (at(plane, 0, 0) - at(plane, 0, 3)).abs()
            < (beta >> 3)
        && (at(plane, 3, -4) - at(plane, 3, -1)).abs() + (at(plane, 3, 0) - at(plane, 3, 3)).abs()
            < (beta >> 3)
        && (at(plane, 0, -1) - at(plane, 0, 0)).abs() < ((5 * tc + 1) >> 1)
        && (at(plane, 3, -1) - at(plane, 3, 0)).abs() < ((5 * tc + 1) >> 1);

    if strong {
        for line in 0..4 {
            let p3 = at(plane, line, -4);
            let p2 = at(plane, line, -3);
            let p1 = at(plane, line, -2);
            let p0 = at(plane, line, -1);
            let q0 = at(plane, line, 0);
            let q1 = at(plane, line, 1);
            let q2 = at(plane, line, 2);
            let q3 = at(plane, line, 3);
            if !no_p {
                let np0 =
                    ((p2 + 2 * p1 + 2 * p0 + 2 * q0 + q1 + 4) >> 3).clamp(p0 - 2 * tc, p0 + 2 * tc);
                let np1 = ((p2 + p1 + p0 + q0 + 2) >> 2).clamp(p1 - 2 * tc, p1 + 2 * tc);
                let np2 =
                    ((2 * p3 + 3 * p2 + p1 + p0 + q0 + 4) >> 3).clamp(p2 - 2 * tc, p2 + 2 * tc);
                set(plane, line, -1, clip_u8(np0));
                set(plane, line, -2, clip_u8(np1));
                set(plane, line, -3, clip_u8(np2));
            }
            if !no_q {
                let nq0 =
                    ((p1 + 2 * p0 + 2 * q0 + 2 * q1 + q2 + 4) >> 3).clamp(q0 - 2 * tc, q0 + 2 * tc);
                let nq1 = ((p0 + q0 + q1 + q2 + 2) >> 2).clamp(q1 - 2 * tc, q1 + 2 * tc);
                let nq2 =
                    ((p0 + q0 + q1 + 3 * q2 + 2 * q3 + 4) >> 3).clamp(q2 - 2 * tc, q2 + 2 * tc);
                set(plane, line, 0, clip_u8(nq0));
                set(plane, line, 1, clip_u8(nq1));
                set(plane, line, 2, clip_u8(nq2));
            }
        }
    } else {
        let de_p = dp < ((beta + (beta >> 1)) >> 3);
        let de_q = dq < ((beta + (beta >> 1)) >> 3);
        let tc2 = tc >> 1;
        for line in 0..4 {
            let p2 = at(plane, line, -3);
            let p1 = at(plane, line, -2);
            let p0 = at(plane, line, -1);
            let q0 = at(plane, line, 0);
            let q1 = at(plane, line, 1);
            let q2 = at(plane, line, 2);
            let delta = (9 * (q0 - p0) - 3 * (q1 - p1) + 8) >> 4;
            if delta.abs() < 10 * tc {
                let d0 = delta.clamp(-tc, tc);
                if !no_p {
                    set(plane, line, -1, clip_u8(p0 + d0));
                    if de_p {
                        let dp1 = ((((p2 + p0 + 1) >> 1) - p1 + d0) >> 1).clamp(-tc2, tc2);
                        set(plane, line, -2, clip_u8(p1 + dp1));
                    }
                }
                if !no_q {
                    set(plane, line, 0, clip_u8(q0 - d0));
                    if de_q {
                        let dq1 = ((((q2 + q0 + 1) >> 1) - q1 - d0) >> 1).clamp(-tc2, tc2);
                        set(plane, line, 1, clip_u8(q1 + dq1));
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn filter_chroma_edge_2(
    plane: &mut [u16],
    base: usize,
    step_along: usize,
    step_across: isize,
    tc: i32,
    no_p: bool,
    no_q: bool,
) {
    for line in 0..2 {
        let p1 = i32::from(
            plane[(base as isize + line as isize * step_along as isize - 2 * step_across) as usize],
        );
        let p0 = i32::from(
            plane[(base as isize + line as isize * step_along as isize - step_across) as usize],
        );
        let q0 = i32::from(plane[(base as isize + line as isize * step_along as isize) as usize]);
        let q1 = i32::from(
            plane[(base as isize + line as isize * step_along as isize + step_across) as usize],
        );
        let delta = (((q0 - p0) * 4 + p1 - q1 + 4) >> 3).clamp(-tc, tc);
        if !no_p {
            plane[(base as isize + line as isize * step_along as isize - step_across) as usize] =
                clip_u8(p0 + delta);
        }
        if !no_q {
            plane[(base as isize + line as isize * step_along as isize) as usize] =
                clip_u8(q0 - delta);
        }
    }
}

/// Apply HEVC in-loop deblocking filter (vertical edges then horizontal edges on the 8x8 grid).
#[allow(clippy::too_many_arguments)]
pub(super) fn deblock_picture(
    sps: &HevcSps,
    pps: &HevcPps,
    y_plane: &mut [u16],
    u_plane: &mut [u16],
    v_plane: &mut [u16],
    info: &[DeblockBlockInfo],
    ver_tu_edge: &[bool],
    hor_tu_edge: &[bool],
    ver_pu_edge: &[bool],
    hor_pu_edge: &[bool],
) {
    let w = sps.width;
    let h = sps.height;
    let cw = w / 2;
    let bw4 = w / 4;
    let bh4 = h / 4;

    // 1. Vertical edges (x = 8, 16, 24, ...)
    for bx in (2..bw4).step_by(2) {
        let x = bx * 4;
        for by in 0..bh4 {
            let y = by * 4;
            let qi = by * bw4 + bx;
            let pi = qi - 1;
            let p = &info[pi];
            let q = &info[qi];
            if q.deblock_disabled {
                continue;
            }
            if !q.lf_across_slices && p.slice_addr != q.slice_addr {
                continue;
            }
            if !pps.loop_filter_across_tiles_enabled && p.tile_id != q.tile_id {
                continue;
            }
            let is_tu = ver_tu_edge[qi];
            let is_pu = ver_pu_edge[qi];
            if !is_tu && !is_pu {
                continue;
            }
            let bs = compute_bs(p, q, is_tu);
            if bs == 0 {
                continue;
            }
            let qp_l = (i32::from(p.qp_y) + i32::from(q.qp_y) + 1) >> 1;
            let beta_idx = (qp_l + i32::from(q.beta_off_div2) * 2).clamp(0, 51) as usize;
            let tc_idx =
                (qp_l + 2 * i32::from(bs - 1) + i32::from(q.tc_off_div2) * 2).clamp(0, 53) as usize;
            let beta = DEBLOCK_BETA_TABLE[beta_idx] << (sps.bit_depth - 8);
            let tc = DEBLOCK_TC_TABLE[tc_idx] << (sps.bit_depth - 8);
            if tc > 0 {
                filter_luma_edge_4(y_plane, y * w + x, w, 1, beta, tc, p.bypass_lf, q.bypass_lf);
            }
            if bs == 2 && (x % 16 == 0) {
                let cx = x / 2;
                let cy = y / 2;
                let qp_cb = map_chroma_qp_420(qp_l + pps.cb_qp_offset);
                let tc_cb = DEBLOCK_TC_TABLE
                    [(qp_cb + 2 + i32::from(q.tc_off_div2) * 2).clamp(0, 53) as usize]
                    << (sps.bit_depth - 8);
                if tc_cb > 0 {
                    filter_chroma_edge_2(
                        u_plane,
                        cy * cw + cx,
                        cw,
                        1,
                        tc_cb,
                        p.bypass_lf,
                        q.bypass_lf,
                    );
                }
                let qp_cr = map_chroma_qp_420(qp_l + pps.cr_qp_offset);
                let tc_cr = DEBLOCK_TC_TABLE
                    [(qp_cr + 2 + i32::from(q.tc_off_div2) * 2).clamp(0, 53) as usize]
                    << (sps.bit_depth - 8);
                if tc_cr > 0 {
                    filter_chroma_edge_2(
                        v_plane,
                        cy * cw + cx,
                        cw,
                        1,
                        tc_cr,
                        p.bypass_lf,
                        q.bypass_lf,
                    );
                }
            }
        }
    }

    // 2. Horizontal edges (y = 8, 16, 24, ...)
    for by in (2..bh4).step_by(2) {
        let y = by * 4;
        for bx in 0..bw4 {
            let x = bx * 4;
            let qi = by * bw4 + bx;
            let pi = qi - bw4;
            let p = &info[pi];
            let q = &info[qi];
            if q.deblock_disabled {
                continue;
            }
            if !q.lf_across_slices && p.slice_addr != q.slice_addr {
                continue;
            }
            if !pps.loop_filter_across_tiles_enabled && p.tile_id != q.tile_id {
                continue;
            }
            let is_tu = hor_tu_edge[qi];
            let is_pu = hor_pu_edge[qi];
            if !is_tu && !is_pu {
                continue;
            }
            let bs = compute_bs(p, q, is_tu);
            if bs == 0 {
                continue;
            }
            let qp_l = (i32::from(p.qp_y) + i32::from(q.qp_y) + 1) >> 1;
            let beta_idx = (qp_l + i32::from(q.beta_off_div2) * 2).clamp(0, 51) as usize;
            let tc_idx =
                (qp_l + 2 * i32::from(bs - 1) + i32::from(q.tc_off_div2) * 2).clamp(0, 53) as usize;
            let beta = DEBLOCK_BETA_TABLE[beta_idx] << (sps.bit_depth - 8);
            let tc = DEBLOCK_TC_TABLE[tc_idx] << (sps.bit_depth - 8);
            if tc > 0 {
                filter_luma_edge_4(
                    y_plane,
                    y * w + x,
                    1,
                    w as isize,
                    beta,
                    tc,
                    p.bypass_lf,
                    q.bypass_lf,
                );
            }
            if bs == 2 && (y % 16 == 0) {
                let cx = x / 2;
                let cy = y / 2;
                let qp_cb = map_chroma_qp_420(qp_l + pps.cb_qp_offset);
                let tc_cb = DEBLOCK_TC_TABLE
                    [(qp_cb + 2 + i32::from(q.tc_off_div2) * 2).clamp(0, 53) as usize]
                    << (sps.bit_depth - 8);
                if tc_cb > 0 {
                    filter_chroma_edge_2(
                        u_plane,
                        cy * cw + cx,
                        1,
                        cw as isize,
                        tc_cb,
                        p.bypass_lf,
                        q.bypass_lf,
                    );
                }
                let qp_cr = map_chroma_qp_420(qp_l + pps.cr_qp_offset);
                let tc_cr = DEBLOCK_TC_TABLE
                    [(qp_cr + 2 + i32::from(q.tc_off_div2) * 2).clamp(0, 53) as usize]
                    << (sps.bit_depth - 8);
                if tc_cr > 0 {
                    filter_chroma_edge_2(
                        v_plane,
                        cy * cw + cx,
                        1,
                        cw as isize,
                        tc_cr,
                        p.bypass_lf,
                        q.bypass_lf,
                    );
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Sample Adaptive Offset Filter (ITU-T H.265 Clause 8.7.3)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Default)]
pub(super) struct SaoCompParams {
    pub(super) type_idx: u8, // 0=off, 1=BO, 2=EO
    pub(super) band_pos: u8,
    pub(super) eo_class: u8,
    pub(super) offsets: [i8; 4], // signed offsets for indices 0..4
}

#[derive(Clone, Copy, Default)]
pub(super) struct CtuSaoParams {
    pub(super) comp: [SaoCompParams; 3],
}

#[allow(clippy::too_many_arguments)]
fn apply_sao_ctb_plane(
    src: &[u16],
    dst: &mut [u16],
    w: usize,
    h: usize,
    x0: usize,
    y0: usize,
    size: usize,
    p: &SaoCompParams,
    bypass_4x4: &[bool],
    bw4: usize,
    is_luma: bool,
) {
    if p.type_idx == 0 {
        return;
    }
    let xe = (x0 + size).min(w);
    let ye = (y0 + size).min(h);
    let shift4 = if is_luma { 2 } else { 1 };

    if p.type_idx == 1 {
        let mut band_lut = [0i32; 32];
        for k in 0..4 {
            band_lut[(usize::from(p.band_pos) + k) & 31] = i32::from(p.offsets[k]);
        }
        for y in y0..ye {
            for x in x0..xe {
                if bypass_4x4[(y >> shift4) * bw4 + (x >> shift4)] {
                    continue;
                }
                let s = i32::from(src[y * w + x]);
                let band_shift = SAMPLE_DEPTH.with(|c| c.get() - 5);
                let off = band_lut[((s >> band_shift) & 31) as usize];
                if off != 0 {
                    dst[y * w + x] = clip_u8(s + off);
                }
            }
        }
    } else if p.type_idx == 2 {
        let (dx, dy): (isize, isize) = match p.eo_class {
            0 => (1, 0),
            1 => (0, 1),
            2 => (1, 1),
            _ => (1, -1),
        };
        let eo_lut: [i32; 5] = [
            i32::from(p.offsets[0]),
            i32::from(p.offsets[1]),
            0,
            i32::from(p.offsets[2]),
            i32::from(p.offsets[3]),
        ];
        for y in y0..ye {
            for x in x0..xe {
                if bypass_4x4[(y >> shift4) * bw4 + (x >> shift4)] {
                    continue;
                }
                let x1 = x as isize - dx;
                let y1 = y as isize - dy;
                let x2 = x as isize + dx;
                let y2 = y as isize + dy;
                if x1 < 0
                    || y1 < 0
                    || x2 < 0
                    || y2 < 0
                    || x1 >= w as isize
                    || y1 >= h as isize
                    || x2 >= w as isize
                    || y2 >= h as isize
                {
                    continue;
                }
                let c = i32::from(src[y * w + x]);
                let a = i32::from(src[y1 as usize * w + x1 as usize]);
                let b = i32::from(src[y2 as usize * w + x2 as usize]);
                let edge_idx = 2 + (c - a).signum() + (c - b).signum();
                let off = eo_lut[edge_idx as usize];
                if off != 0 {
                    dst[y * w + x] = clip_u8(c + off);
                }
            }
        }
    }
}

pub(super) fn apply_sao_picture(
    sps: &HevcSps,
    y_plane: &mut [u16],
    u_plane: &mut [u16],
    v_plane: &mut [u16],
    sao_ctus: &[CtuSaoParams],
    bypass_4x4: &[bool],
) {
    if !sps.sao_enabled
        || sao_ctus
            .iter()
            .all(|s| s.comp.iter().all(|c| c.type_idx == 0))
    {
        return;
    }
    let y_src = y_plane.to_vec();
    let u_src = u_plane.to_vec();
    let v_src = v_plane.to_vec();
    let ctb = 1usize << sps.log2_ctb_size;
    let ctb_c = ctb / 2;
    let cw = sps.width / 2;
    let ch = sps.height / 2;
    let bw4 = sps.width / 4;

    for cy in 0..sps.ctb_height {
        for cx in 0..sps.ctb_width {
            let p = &sao_ctus[cy * sps.ctb_width + cx];
            apply_sao_ctb_plane(
                &y_src,
                y_plane,
                sps.width,
                sps.height,
                cx * ctb,
                cy * ctb,
                ctb,
                &p.comp[0],
                bypass_4x4,
                bw4,
                true,
            );
            apply_sao_ctb_plane(
                &u_src,
                u_plane,
                cw,
                ch,
                cx * ctb_c,
                cy * ctb_c,
                ctb_c,
                &p.comp[1],
                bypass_4x4,
                bw4,
                false,
            );
            apply_sao_ctb_plane(
                &v_src,
                v_plane,
                cw,
                ch,
                cx * ctb_c,
                cy * ctb_c,
                ctb_c,
                &p.comp[2],
                bypass_4x4,
                bw4,
                false,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::syntax::WeightParam;
    use super::*;

    #[test]
    fn hevc_main10_weighted_bi_pred_matches_h265_rounding_without_offset_bias() {
        set_sample_depth(10);
        let mut wt = PredWeightTable::default();
        wt.luma_log2_denom = 6;
        wt.luma[0][0] = WeightParam {
            weighted: true,
            weight: 64,
            offset: 0,
        };
        wt.luma[1][0] = WeightParam {
            weighted: true,
            weight: 64,
            offset: 0,
        };
        // Internal 14-bit prediction for 10-bit sample 512 is 512 << 4 = 8192.
        // With w0 = w1 = 64, denom = 6, o0 = o1 = 0, H.265 Eq (8-219) yields:
        //   (8192*64 + 8192*64 + (1 << 10)) >> 11 = 512 (not 514).
        let pred = [512i32 << 4; 4];
        let mut dst = [0u16; 4];
        write_bi_pred(&mut dst, 2, 0, 0, 2, 2, &pred, &pred, true, &wt, 0, 0, 0);
        assert_eq!(dst, [512, 512, 512, 512]);

        // With non-zero offsets o0 = 1, o1 = 3:
        //   o0_scaled = 4, o1_scaled = 12, average offset = (4 + 12) / 2 = 8 -> 512 + 8 = 520.
        wt.luma[0][0].offset = 1;
        wt.luma[1][0].offset = 3;
        write_bi_pred(&mut dst, 2, 0, 0, 2, 2, &pred, &pred, true, &wt, 0, 0, 0);
        assert_eq!(dst, [520, 520, 520, 520]);
        set_sample_depth(8);
    }
}
