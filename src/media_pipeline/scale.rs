//! Owned multicore resamplers for YUV420p pictures.
//!
//! The pipeline rescales a decoded picture to the requested output height
//! before it reaches the encoder, so a rip can be produced at a different
//! resolution than the disc without leaving the process.
//!
//! Three kernels are offered, so a restoration plan can choose the one it
//! asks for. The bicubic kernel is the Catmull-Rom curve, the spline kernel
//! is the cubic B-spline, and the Lanczos kernel is the three-lobe window.

use super::compute::{parallel_for, ComputeTopology, SyncPtr};

/// The kernel a picture is rescaled with.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Resampler {
    /// The Catmull-Rom curve, which is the sharpest of the three.
    Bicubic,
    /// The cubic B-spline, which is the softest of the three.
    Spline,
    /// The three-lobe Lanczos window.
    Lanczos,
}

impl Resampler {
    /// The number of taps the kernel reaches either side of the sample.
    fn reach(self) -> usize {
        match self {
            Self::Bicubic | Self::Spline => 2,
            Self::Lanczos => 3,
        }
    }

    /// The weight the kernel gives a sample that lies the given distance
    /// away from the sample being made.
    fn weight(self, distance: f32) -> f32 {
        let x = distance.abs();
        match self {
            Self::Bicubic => {
                let (x2, x3) = (x * x, x * x * x);
                if x < 1.0 {
                    1.5 * x3 - 2.5 * x2 + 1.0
                } else if x < 2.0 {
                    -0.5 * x3 + 2.5 * x2 - 4.0 * x + 2.0
                } else {
                    0.0
                }
            }
            Self::Spline => {
                let (x2, x3) = (x * x, x * x * x);
                if x < 1.0 {
                    (4.0 - 6.0 * x2 + 3.0 * x3) / 6.0
                } else if x < 2.0 {
                    let y = 2.0 - x;
                    y * y * y / 6.0
                } else {
                    0.0
                }
            }
            Self::Lanczos => {
                if x < 3.0 {
                    let pi = std::f32::consts::PI;
                    let first = if x < 0.0001 {
                        1.0
                    } else {
                        (pi * x).sin() / (pi * x)
                    };
                    let third = x / 3.0;
                    let second = if third < 0.0001 {
                        1.0
                    } else {
                        (pi * third).sin() / (pi * third)
                    };
                    first * second
                } else {
                    0.0
                }
            }
        }
    }
}

/// The taps of one kernel for a whole plane, packed flat.
struct Taps {
    count: usize,
    idx: Vec<u32>,
    w: Vec<f32>,
}

/// Build the taps of a kernel for a rescale from one length to another.
fn build_taps(resampler: Resampler, src_len: usize, dst_len: usize) -> Taps {
    let max_i = src_len.saturating_sub(1);
    let scale = (src_len as f32) / (dst_len.max(1) as f32);
    let reach = resampler.reach();
    let count = reach * 2 + 1;
    let mut idx = vec![0u32; dst_len * count];
    let mut w = vec![0.0f32; dst_len * count];
    let mut scratch = vec![0.0f32; count];
    for d in 0..dst_len {
        let center = ((d as f32) + 0.5) * scale - 0.5;
        let base = center.floor() as isize;
        let mut total = 0.0f32;
        for (slot, step) in (-(reach as isize)..=(reach as isize)).enumerate() {
            let sample = base + step;
            let distance = (sample as f32) - center;
            let weight = resampler.weight(distance);
            idx[d * count + slot] = sample.clamp(0, max_i as isize) as u32;
            scratch[slot] = weight;
            total += weight;
        }
        // The weights of a kernel must add up to one, so a picture of a
        // flat colour stays that colour after the rescale.
        if total.abs() > 0.0001 {
            for value in scratch.iter_mut() {
                *value /= total;
            }
        } else {
            // The kernel weights degenerated at this position, so the output
            // falls back to one nearest sample with full weight.
            let nearest = center.round().clamp(0.0, max_i as f32) as u32;
            for slot in 0..count {
                idx[d * count + slot] = nearest;
            }
            for value in scratch.iter_mut() {
                *value = 0.0;
            }
            scratch[0] = 1.0;
        }
        w[d * count..(d + 1) * count].copy_from_slice(&scratch);
    }
    Taps { count, idx, w }
}

/// Cached tap sets and the horizontal working plane, reused across frames.
pub struct Scratch {
    horiz: Vec<f32>,
    taps: Vec<TapSet>,
}

struct TapSet {
    key: (usize, usize, usize, usize, Resampler),
    x: Taps,
    y: Taps,
}

impl Scratch {
    pub fn new() -> Self {
        Self {
            horiz: Vec::new(),
            taps: Vec::new(),
        }
    }

    fn tap_index(
        &mut self,
        resampler: Resampler,
        src_w: usize,
        src_h: usize,
        dst_w: usize,
        dst_h: usize,
    ) -> usize {
        let key = (src_w, src_h, dst_w, dst_h, resampler);
        if let Some(index) = self.taps.iter().position(|set| set.key == key) {
            return index;
        }
        let set = TapSet {
            key,
            x: build_taps(resampler, src_w, dst_w),
            y: build_taps(resampler, src_h, dst_h),
        };
        if self.taps.len() >= 8 {
            self.taps.remove(0);
        }
        self.taps.push(set);
        self.taps.len() - 1
    }

    /// Rescale one plane straight into a region of a larger buffer.
    ///
    /// The destination row stride and origin let the delivery picture be
    /// written directly into its padded frame, so the padding bars never have
    /// to be copied over a finished picture and the buffers keep their
    /// storage from frame to frame.
    #[allow(clippy::too_many_arguments)]
    pub fn rescale_plane_into(
        &mut self,
        resampler: Resampler,
        src: &[u8],
        src_w: usize,
        src_h: usize,
        dst_w: usize,
        dst_h: usize,
        dst: &mut [u8],
        dst_stride: usize,
        dst_x: usize,
        dst_y: usize,
    ) {
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return;
        }
        if src_w == dst_w && src_h == dst_h {
            for row in 0..dst_h {
                let from = row * src_w;
                let to = (dst_y + row) * dst_stride + dst_x;
                dst[to..to + dst_w].copy_from_slice(&src[from..from + dst_w]);
            }
            return;
        }
        let index = self.tap_index(resampler, src_w, src_h, dst_w, dst_h);
        let Scratch { horiz, taps } = self;
        let xtaps = &taps[index].x;
        let ytaps = &taps[index].y;
        let xcount = xtaps.count;
        let ycount = ytaps.count;
        let xidx: &[u32] = &xtaps.idx;
        let xw: &[f32] = &xtaps.w;
        let yidx: &[u32] = &ytaps.idx;
        let yw: &[f32] = &ytaps.w;

        // Pass 1: horizontal resample (src_h rows, each src_w -> dst_w).
        if horiz.len() < dst_w * src_h {
            horiz.resize(dst_w * src_h, 0.0);
        }
        let working: &mut [f32] = &mut horiz[..dst_w * src_h];
        {
            let dst_ptr = SyncPtr(working.as_mut_ptr());
            let source = src;
            parallel_for(src_h, move |sy| unsafe {
                let row = &source[sy * src_w..(sy + 1) * src_w];
                let out = std::slice::from_raw_parts_mut(dst_ptr.offset(sy * dst_w), dst_w);
                for x in 0..dst_w {
                    let base = x * xcount;
                    let mut value = 0.0f32;
                    for k in 0..xcount {
                        value += f32::from(row[xidx[base + k] as usize]) * xw[base + k];
                    }
                    out[x] = value;
                }
            });
        }

        // Pass 2: vertical resample straight into the padded destination.
        {
            let out_ptr = SyncPtr(dst.as_mut_ptr());
            let plane: &[f32] = &horiz[..dst_w * src_h];
            parallel_for(dst_h, move |dy| unsafe {
                let start = (dst_y + dy) * dst_stride + dst_x;
                let row_out = std::slice::from_raw_parts_mut(out_ptr.offset(start), dst_w);
                let base = dy * ycount;
                let mut rows = [0usize; 8];
                let mut weights = [0.0f32; 8];
                for k in 0..ycount {
                    rows[k] = yidx[base + k] as usize;
                    weights[k] = yw[base + k];
                }
                #[cfg(target_arch = "aarch64")]
                {
                    vertical_row_neon(plane, dst_w, &rows[..ycount], &weights[..ycount], row_out);
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    for x in 0..dst_w {
                        let mut value = 0.0f32;
                        for k in 0..ycount {
                            value += plane[rows[k] * dst_w + x] * weights[k];
                        }
                        row_out[x] = value.round().clamp(0.0, 255.0) as u8;
                    }
                }
            });
        }
    }
}

impl Scratch {
    /// Rescale luma and both chroma planes into their padded destinations
    /// with one dispatch for the horizontal pass and one for the vertical
    /// pass, instead of two dispatches per plane.
    #[allow(clippy::too_many_arguments)]
    pub fn rescale_yuv_into(
        &mut self,
        resampler: Resampler,
        luma: &[u8],
        cb: &[u8],
        cr: &[u8],
        src_w: usize,
        src_h: usize,
        dst_w: usize,
        dst_h: usize,
        out_y: &mut [u8],
        out_u: &mut [u8],
        out_v: &mut [u8],
        stride_y: usize,
        pad_y: usize,
        pad_x: usize,
        stride_c: usize,
        pad_cy: usize,
        pad_cx: usize,
    ) {
        if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
            return;
        }
        if src_w == dst_w && src_h == dst_h {
            self.rescale_plane_into(
                resampler, luma, src_w, src_h, dst_w, dst_h, out_y, stride_y, pad_x, pad_y,
            );
            self.rescale_plane_into(
                resampler,
                cb,
                src_w / 2,
                src_h / 2,
                dst_w / 2,
                dst_h / 2,
                out_u,
                stride_c,
                pad_cx,
                pad_cy,
            );
            self.rescale_plane_into(
                resampler,
                cr,
                src_w / 2,
                src_h / 2,
                dst_w / 2,
                dst_h / 2,
                out_v,
                stride_c,
                pad_cx,
                pad_cy,
            );
            return;
        }
        let src_cw = src_w / 2;
        let src_ch = src_h / 2;
        let dst_cw = dst_w / 2;
        let dst_ch = dst_h / 2;
        let li = self.tap_index(resampler, src_w, src_h, dst_w, dst_h);
        let ci = self.tap_index(resampler, src_cw, src_ch, dst_cw, dst_ch);
        let Scratch { horiz, taps } = self;
        let luma_taps = &taps[li];
        let chroma_taps = &taps[ci];
        let xidx_y: &[u32] = &luma_taps.x.idx;
        let xw_y: &[f32] = &luma_taps.x.w;
        let xcount_y = luma_taps.x.count;
        let yidx_y: &[u32] = &luma_taps.y.idx;
        let yw_y: &[f32] = &luma_taps.y.w;
        let ycount_y = luma_taps.y.count;
        let xidx_c: &[u32] = &chroma_taps.x.idx;
        let xw_c: &[f32] = &chroma_taps.x.w;
        let xcount_c = chroma_taps.x.count;
        let yidx_c: &[u32] = &chroma_taps.y.idx;
        let yw_c: &[f32] = &chroma_taps.y.w;
        let ycount_c = chroma_taps.y.count;
        let len_y = dst_w * src_h;
        let len_c = dst_cw * src_ch;
        let total = len_y + 2 * len_c;
        if horiz.len() < total {
            horiz.resize(total, 0.0);
        }
        // Pass 1: horizontal resample of every source row of all three planes.
        {
            let work = SyncPtr(horiz.as_mut_ptr());
            let lsrc = SyncPtr(luma.as_ptr() as *mut u8);
            let cbsrc = SyncPtr(cb.as_ptr() as *mut u8);
            let crsrc = SyncPtr(cr.as_ptr() as *mut u8);
            let tasks = src_h + 2 * src_ch;
            parallel_for(tasks, move |task| unsafe {
                let (work, lsrc, cbsrc, crsrc) = (work, lsrc, cbsrc, crsrc);
                if task < src_h {
                    let sy = task;
                    let row = std::slice::from_raw_parts(lsrc.0.add(sy * src_w), src_w);
                    let out = std::slice::from_raw_parts_mut(work.offset(sy * dst_w), dst_w);
                    hresample_row(row, xidx_y, xw_y, xcount_y, out);
                } else {
                    let t = task - src_h;
                    let plane = t / src_ch;
                    let sy = t % src_ch;
                    let row = std::slice::from_raw_parts(
                        if plane == 0 {
                            cbsrc.0.add(sy * src_cw)
                        } else {
                            crsrc.0.add(sy * src_cw)
                        },
                        src_cw,
                    );
                    let off = len_y + plane * len_c + sy * dst_cw;
                    let out = std::slice::from_raw_parts_mut(work.offset(off), dst_cw);
                    hresample_row(row, xidx_c, xw_c, xcount_c, out);
                }
            });
        }
        // Pass 2: vertical resample straight into the padded destinations.
        {
            let work = SyncPtr(horiz.as_ptr() as *mut f32);
            let oy = SyncPtr(out_y.as_mut_ptr());
            let ou = SyncPtr(out_u.as_mut_ptr());
            let ov = SyncPtr(out_v.as_mut_ptr());
            let tasks = dst_h + 2 * dst_ch;
            parallel_for(tasks, move |task| unsafe {
                let (work, oy, ou, ov) = (work, oy, ou, ov);
                if task < dst_h {
                    let dy = task;
                    let plane = std::slice::from_raw_parts(work.0, len_y);
                    let start = (pad_y + dy) * stride_y + pad_x;
                    let row_out = std::slice::from_raw_parts_mut(oy.offset(start), dst_w);
                    let base = dy * ycount_y;
                    let mut rows = [0usize; 8];
                    let mut weights = [0.0f32; 8];
                    for k in 0..ycount_y {
                        rows[k] = yidx_y[base + k] as usize;
                        weights[k] = yw_y[base + k];
                    }
                    vertical_row(
                        plane,
                        dst_w,
                        &rows[..ycount_y],
                        &weights[..ycount_y],
                        row_out,
                    );
                } else {
                    let t = task - dst_h;
                    let plane_id = t / dst_ch;
                    let dy = t % dst_ch;
                    let plane =
                        std::slice::from_raw_parts(work.0.add(len_y + plane_id * len_c), len_c);
                    let start = (pad_cy + dy) * stride_c + pad_cx;
                    let out_ptr = if plane_id == 0 {
                        ou.offset(start)
                    } else {
                        ov.offset(start)
                    };
                    let row_out = std::slice::from_raw_parts_mut(out_ptr, dst_cw);
                    let base = dy * ycount_c;
                    let mut rows = [0usize; 8];
                    let mut weights = [0.0f32; 8];
                    for k in 0..ycount_c {
                        rows[k] = yidx_c[base + k] as usize;
                        weights[k] = yw_c[base + k];
                    }
                    vertical_row(
                        plane,
                        dst_cw,
                        &rows[..ycount_c],
                        &weights[..ycount_c],
                        row_out,
                    );
                }
            });
        }
    }
}

/// Horizontal filter of one row. The tap count is specialised for the two
/// kernels the pipeline uses so the inner loop has no bounds or count
/// branches.
#[inline]
fn hresample_row(row: &[u8], idx: &[u32], w: &[f32], count: usize, out: &mut [f32]) {
    let n = out.len();
    match count {
        5 => {
            for x in 0..n {
                let b = x * 5;
                unsafe {
                    let mut value = 0.0f32;
                    value += f32::from(*row.get_unchecked(*idx.get_unchecked(b) as usize))
                        * *w.get_unchecked(b);
                    value += f32::from(*row.get_unchecked(*idx.get_unchecked(b + 1) as usize))
                        * *w.get_unchecked(b + 1);
                    value += f32::from(*row.get_unchecked(*idx.get_unchecked(b + 2) as usize))
                        * *w.get_unchecked(b + 2);
                    value += f32::from(*row.get_unchecked(*idx.get_unchecked(b + 3) as usize))
                        * *w.get_unchecked(b + 3);
                    value += f32::from(*row.get_unchecked(*idx.get_unchecked(b + 4) as usize))
                        * *w.get_unchecked(b + 4);
                    *out.get_unchecked_mut(x) = value;
                }
            }
        }
        7 => {
            for x in 0..n {
                let b = x * 7;
                unsafe {
                    let mut value = 0.0f32;
                    for k in 0..7 {
                        value += f32::from(*row.get_unchecked(*idx.get_unchecked(b + k) as usize))
                            * *w.get_unchecked(b + k);
                    }
                    *out.get_unchecked_mut(x) = value;
                }
            }
        }
        _ => {
            for x in 0..n {
                let base = x * count;
                let mut value = 0.0f32;
                for k in 0..count {
                    value += f32::from(row[idx[base + k] as usize]) * w[base + k];
                }
                out[x] = value;
            }
        }
    }
}

/// One output row of the vertical filter, with NEON on aarch64.
#[inline]
fn vertical_row(plane: &[f32], dst_w: usize, rows: &[usize], weights: &[f32], out: &mut [u8]) {
    #[cfg(target_arch = "aarch64")]
    {
        unsafe {
            vertical_row_neon(plane, dst_w, rows, weights, out);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        for x in 0..dst_w {
            let mut value = 0.0f32;
            for k in 0..rows.len() {
                value += plane[rows[k] * dst_w + x] * weights[k];
            }
            out[x] = value.round().clamp(0.0, 255.0) as u8;
        }
    }
}

impl Default for Scratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Vertical filter of one output row, eight samples at a time with NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn vertical_row_neon(
    plane: &[f32],
    dst_w: usize,
    rows: &[usize],
    weights: &[f32],
    out: &mut [u8],
) {
    use std::arch::aarch64::*;
    let taps = rows.len();
    let mut x = 0usize;
    let half = vdupq_n_f32(0.5);
    let zero = vdupq_n_s32(0);
    let top = vdupq_n_s32(255);
    while x + 8 <= dst_w {
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        for k in 0..taps {
            let w = vdupq_n_f32(weights[k]);
            let row = plane.as_ptr().add(rows[k] * dst_w + x);
            a0 = vfmaq_f32(a0, vld1q_f32(row), w);
            a1 = vfmaq_f32(a1, vld1q_f32(row.add(4)), w);
        }
        let i0 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vaddq_f32(a0, half)), zero), top);
        let i1 = vminq_s32(vmaxq_s32(vcvtq_s32_f32(vaddq_f32(a1, half)), zero), top);
        let narrow = vqmovn_u16(vcombine_u16(
            vmovn_u32(vreinterpretq_u32_s32(i0)),
            vmovn_u32(vreinterpretq_u32_s32(i1)),
        ));
        std::ptr::copy_nonoverlapping(
            narrow_as_bytes(&narrow).as_ptr(),
            out.as_mut_ptr().add(x),
            8,
        );
        x += 8;
    }
    while x < dst_w {
        let mut value = 0.0f32;
        for k in 0..taps {
            value += plane[rows[k] * dst_w + x] * weights[k];
        }
        out[x] = value.round().clamp(0.0, 255.0) as u8;
        x += 1;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn narrow_as_bytes(v: &std::arch::aarch64::uint8x8_t) -> [u8; 8] {
    let mut out = [0u8; 8];
    std::arch::aarch64::vst1_u8(out.as_mut_ptr(), *v);
    out
}

/// Rescale one plane with the chosen kernel, parallelized across rows.
fn rescale_plane(
    _topo: &ComputeTopology,
    resampler: Resampler,
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h && src.len() >= src_w * src_h {
        return src[..src_w * src_h].to_vec();
    }
    if src_w == 0 || src_h == 0 || dst_w == 0 || dst_h == 0 {
        return Vec::new();
    }
    let mut out = vec![0u8; dst_w * dst_h];
    let mut scratch = Scratch::new();
    scratch.rescale_plane_into(
        resampler, src, src_w, src_h, dst_w, dst_h, &mut out, dst_w, 0, 0,
    );
    out
}

/// Rescale one plane with the Catmull-Rom curve, parallelized across rows.
pub fn upscale_plane_bicubic(
    topo: &ComputeTopology,
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    rescale_plane(topo, Resampler::Bicubic, src, src_w, src_h, dst_w, dst_h)
}

/// Rescale one plane with the chosen kernel.
pub fn rescale_plane_with(
    topo: &ComputeTopology,
    resampler: Resampler,
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    rescale_plane(topo, resampler, src, src_w, src_h, dst_w, dst_h)
}

fn chroma_dims(plane_len: usize, luma_w: usize, luma_h: usize) -> (usize, usize) {
    let ceil_w = luma_w.div_ceil(2).max(1);
    let ceil_h = luma_h.div_ceil(2).max(1);
    if plane_len == ceil_w * ceil_h {
        (ceil_w, ceil_h)
    } else {
        ((luma_w / 2).max(1), (luma_h / 2).max(1))
    }
}

/// Upscale a full YUV420p frame from (src_w, src_h) to (dst_w, dst_h) using Catmull-Rom bicubic.
pub fn upscale_yuv420p(
    topo: &ComputeTopology,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (scw_u, sch_u) = chroma_dims(u.len(), src_w, src_h);
    let (scw_v, sch_v) = chroma_dims(v.len(), src_w, src_h);
    let dcw = (dst_w / 2).max(1);
    let dch = (dst_h / 2).max(1);
    let dy = upscale_plane_bicubic(topo, y, src_w, src_h, dst_w, dst_h);
    let du = upscale_plane_bicubic(topo, u, scw_u, sch_u, dcw, dch);
    let dv = upscale_plane_bicubic(topo, v, scw_v, sch_v, dcw, dch);
    (dy, du, dv)
}

/// Upscale a full YUV420p frame with the chosen kernel.
pub fn rescale_yuv420p(
    topo: &ComputeTopology,
    resampler: Resampler,
    y: &[u8],
    u: &[u8],
    v: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
    let (scw_u, sch_u) = chroma_dims(u.len(), src_w, src_h);
    let (scw_v, sch_v) = chroma_dims(v.len(), src_w, src_h);
    let dcw = (dst_w / 2).max(1);
    let dch = (dst_h / 2).max(1);
    let dy = rescale_plane_with(topo, resampler, y, src_w, src_h, dst_w, dst_h);
    let du = rescale_plane_with(topo, resampler, u, scw_u, sch_u, dcw, dch);
    let dv = rescale_plane_with(topo, resampler, v, scw_v, sch_v, dcw, dch);
    (dy, du, dv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::types::MemoryPolicy;

    #[test]
    fn bicubic_upscales_480p_to_1080p_preserving_luma() {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (sw, sh) = (720usize, 480usize);
        let y = vec![140u8; sw * sh];
        let u = vec![128u8; (sw / 2) * (sh / 2)];
        let v = vec![128u8; (sw / 2) * (sh / 2)];
        let (oy, ou, ov) = upscale_yuv420p(&topo, &y, &u, &v, sw, sh, 1920, 1080);
        assert_eq!(oy.len(), 1920 * 1080);
        assert_eq!(ou.len(), 960 * 540);
        assert_eq!(ov.len(), 960 * 540);
        assert!(oy.iter().all(|&p| p == 140));
    }

    #[test]
    fn every_kernel_keeps_a_flat_picture_flat() {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (sw, sh) = (64usize, 48usize);
        let y = vec![90u8; sw * sh];
        let u = vec![128u8; (sw / 2) * (sh / 2)];
        let v = vec![128u8; (sw / 2) * (sh / 2)];
        for resampler in [Resampler::Bicubic, Resampler::Spline, Resampler::Lanczos] {
            let (oy, ou, ov) = rescale_yuv420p(&topo, resampler, &y, &u, &v, sw, sh, 128, 96);
            assert_eq!(oy.len(), 128 * 96);
            assert_eq!(ou.len(), 64 * 48);
            assert_eq!(ov.len(), 64 * 48);
            assert!(
                oy.iter().all(|&p| p == 90),
                "{resampler:?} changed a flat picture"
            );
            assert!(ou.iter().all(|&p| p == 128));
        }
    }

    #[test]
    fn the_kernels_are_told_apart_by_a_stepped_picture() {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let (sw, sh) = (16usize, 16usize);
        // A hard edge across the picture.
        let mut y = vec![0u8; sw * sh];
        for row in 0..sh {
            for column in 0..sw {
                y[row * sw + column] = if column >= sw / 2 { 255 } else { 0 };
            }
        }
        let u = vec![128u8; (sw / 2) * (sh / 2)];
        let v = vec![128u8; (sw / 2) * (sh / 2)];
        let mut outputs = Vec::new();
        for resampler in [Resampler::Bicubic, Resampler::Spline, Resampler::Lanczos] {
            let (oy, _, _) = rescale_yuv420p(&topo, resampler, &y, &u, &v, sw, sh, 32, 32);
            outputs.push(oy);
        }
        assert_ne!(outputs[0], outputs[1], "the spline matched the bicubic");
        assert_ne!(outputs[0], outputs[2], "the lanczos matched the bicubic");
        assert_ne!(outputs[1], outputs[2], "the lanczos matched the spline");
    }

    #[test]
    fn bicubic_single_axis_rescale_preserves_luma_and_chroma_energy() {
        let topo = ComputeTopology::discover(MemoryPolicy::Standard, false);
        for (sw, sh, dw, dh) in [
            (640, 480, 720, 480),
            (854, 480, 720, 480),
            (480, 480, 720, 480),
            (720, 400, 720, 480),
            (1440, 480, 480, 480),
        ] {
            let mut y = vec![0u8; sw * sh];
            for r in 0..sh {
                for c in 0..sw {
                    y[r * sw + c] =
                        (32 + ((c * 180) / sw.max(1)) + ((r * 20) / sh.max(1))).min(235) as u8;
                }
            }
            let u = vec![96u8; (sw / 2) * (sh / 2)];
            let v = vec![164u8; (sw / 2) * (sh / 2)];
            let (oy, ou, ov) =
                rescale_yuv420p(&topo, Resampler::Bicubic, &y, &u, &v, sw, sh, dw, dh);
            assert_eq!(oy.len(), dw * dh);
            let min_y = *oy.iter().min().unwrap();
            let max_y = *oy.iter().max().unwrap();
            assert!(
                max_y > 200 && min_y >= 24 && max_y - min_y > 140,
                "single-axis bicubic {sw}x{sh} -> {dw}x{dh} corrupted luma: min={min_y}, max={max_y}"
            );
            assert!(
                ou.iter().all(|&c| c == 96),
                "chroma U corrupted on {sw}x{sh}"
            );
            assert!(
                ov.iter().all(|&c| c == 164),
                "chroma V corrupted on {sw}x{sh}"
            );
        }
    }
}
