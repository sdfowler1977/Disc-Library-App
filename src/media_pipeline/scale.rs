//! Owned multicore resamplers for YUV420p pictures.
//!
//! The pipeline rescales a decoded picture to the requested output height
//! before it reaches the encoder, so a rip can be produced at a different
//! resolution than the disc without leaving the process.
//!
//! Three kernels are offered, so a restoration plan can choose the one it
//! asks for. The bicubic kernel is the Catmull-Rom curve, the spline kernel
//! is the cubic B-spline, and the Lanczos kernel is the three-lobe window.

use super::compute::{parallel_map, ComputeTopology};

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

/// The taps of one kernel at one sub-pixel position.
struct Tap {
    idx: Vec<usize>,
    w: Vec<f32>,
}

/// Build the taps of a kernel for a rescale from one length to another.
fn build_taps(resampler: Resampler, src_len: usize, dst_len: usize) -> Vec<Tap> {
    let max_i = (src_len.saturating_sub(1)) as isize;
    let scale = (src_len as f32) / (dst_len.max(1) as f32);
    let reach = resampler.reach();
    (0..dst_len)
        .map(|d| {
            let center = ((d as f32) + 0.5) * scale - 0.5;
            let base = center.floor() as isize;
            let mut idx = Vec::with_capacity(reach * 2);
            let mut w = Vec::with_capacity(reach * 2);
            let mut total = 0.0f32;
            for step in -(reach as isize)..=(reach as isize) {
                let sample = base + step;
                let distance = (sample as f32) - center;
                let weight = resampler.weight(distance);
                idx.push(sample.clamp(0, max_i) as usize);
                w.push(weight);
                total += weight;
            }
            // The weights of a kernel must add up to one, so a picture of a
            // flat colour stays that colour after the rescale.
            if total.abs() > 0.0001 {
                for weight in w.iter_mut() {
                    *weight /= total;
                }
            } else {
                idx.clear();
                w.clear();
                idx.push(center.round().clamp(0.0, max_i as f32) as usize);
                w.push(1.0);
            }
            Tap { idx, w }
        })
        .collect()
}

/// Rescale one plane with the chosen kernel, parallelized across rows.
fn rescale_plane(
    topo: &ComputeTopology,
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
    let xtaps = build_taps(resampler, src_w, dst_w);
    let ytaps = build_taps(resampler, src_h, dst_h);

    // Pass 1: horizontal resample (src_h rows, each src_w -> dst_w)
    let src_rows: Vec<usize> = (0..src_h).collect();
    let (horiz_rows, _) = parallel_map(topo, "resample_h", &src_rows, |&sy| {
        let row = &src[sy * src_w..(sy + 1) * src_w];
        let mut out_row = Vec::with_capacity(dst_w);
        for tap in &xtaps {
            let mut value = 0.0f32;
            for (index, weight) in tap.idx.iter().zip(tap.w.iter()) {
                value += f32::from(row[*index]) * *weight;
            }
            out_row.push(value);
        }
        out_row
    });

    // Pass 2: vertical resample (dst_h rows, each dst_w)
    let dst_rows: Vec<usize> = (0..dst_h).collect();
    let (vert_rows, _) = parallel_map(topo, "resample_v", &dst_rows, |&dy| {
        let tap = &ytaps[dy];
        let mut out = Vec::with_capacity(dst_w);
        for x in 0..dst_w {
            let mut value = 0.0f32;
            for (offset, weight) in tap.w.iter().enumerate() {
                value += horiz_rows[tap.idx[offset]][x] * *weight;
            }
            out.push(value.round().clamp(0.0, 255.0) as u8);
        }
        out
    });

    let mut out = Vec::with_capacity(dst_w * dst_h);
    for row in vert_rows {
        out.extend_from_slice(&row);
    }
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
    rescale_plane(
        topo,
        Resampler::Bicubic,
        src,
        src_w,
        src_h,
        dst_w,
        dst_h,
    )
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
                    y[r * sw + c] = (32 + ((c * 180) / sw.max(1)) + ((r * 20) / sh.max(1))).min(235) as u8;
                }
            }
            let u = vec![96u8; (sw / 2) * (sh / 2)];
            let v = vec![164u8; (sw / 2) * (sh / 2)];
            let (oy, ou, ov) = rescale_yuv420p(&topo, Resampler::Bicubic, &y, &u, &v, sw, sh, dw, dh);
            assert_eq!(oy.len(), dw * dh);
            let min_y = *oy.iter().min().unwrap();
            let max_y = *oy.iter().max().unwrap();
            assert!(
                max_y > 200 && min_y >= 24 && max_y - min_y > 140,
                "single-axis bicubic {sw}x{sh} -> {dw}x{dh} corrupted luma: min={min_y}, max={max_y}"
            );
            assert!(ou.iter().all(|&c| c == 96), "chroma U corrupted on {sw}x{sh}");
            assert!(ov.iter().all(|&c| c == 164), "chroma V corrupted on {sw}x{sh}");
        }
    }
}
