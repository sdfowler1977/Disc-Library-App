//! Owned multicore Catmull-Rom bicubic YUV420p scaler.
//!
//! The pipeline rescales a decoded picture to the requested output height
//! before it reaches the encoder, so a rip can be produced at a different
//! resolution than the disc without leaving the process.

use super::compute::{parallel_map, ComputeTopology};

/// The four Catmull-Rom weights for one sub-pixel position.
#[inline]
fn cubic_weights(t: f32) -> [f32; 4] {
    // Catmull-Rom (a = -0.5)
    let t2 = t * t;
    let t3 = t2 * t;
    [
        -0.5 * t3 + t2 - 0.5 * t,
        1.5 * t3 - 2.5 * t2 + 1.0,
        -1.5 * t3 + 2.0 * t2 + 0.5 * t,
        0.5 * t3 - 0.5 * t2,
    ]
}

struct Tap4 {
    idx: [usize; 4],
    w: [f32; 4],
}

fn build_taps(src_len: usize, dst_len: usize) -> Vec<Tap4> {
    let max_i = (src_len.saturating_sub(1)) as isize;
    let scale = (src_len as f32) / (dst_len.max(1) as f32);
    (0..dst_len)
        .map(|d| {
            let center = ((d as f32) + 0.5) * scale - 0.5;
            let base = center.floor() as isize;
            let frac = center - (base as f32);
            let clamp = |v: isize| v.clamp(0, max_i) as usize;
            Tap4 {
                idx: [clamp(base - 1), clamp(base), clamp(base + 1), clamp(base + 2)],
                w: cubic_weights(frac),
            }
        })
        .collect()
}

/// Separable 2-pass Catmull-Rom bicubic plane scaler, parallelized across rows via `topo`.
pub fn upscale_plane_bicubic(
    topo: &ComputeTopology,
    src: &[u8],
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
) -> Vec<u8> {
    if src_w == dst_w && src_h == dst_h && src.len() >= dst_w * dst_h {
        return src[..dst_w * dst_h].to_vec();
    }
    let xtaps = build_taps(src_w, dst_w);
    let ytaps = build_taps(src_h, dst_h);

    // Pass 1: horizontal resample (src_h rows, each src_w -> dst_w)
    let src_rows: Vec<usize> = (0..src_h).collect();
    let (horiz_rows, _) = parallel_map(topo, "bicubic_h", &src_rows, |&sy| {
        let row = &src[sy * src_w..(sy + 1) * src_w];
        let mut out_row = Vec::with_capacity(dst_w);
        for tap in &xtaps {
            let v = f32::from(row[tap.idx[0]]) * tap.w[0]
                + f32::from(row[tap.idx[1]]) * tap.w[1]
                + f32::from(row[tap.idx[2]]) * tap.w[2]
                + f32::from(row[tap.idx[3]]) * tap.w[3];
            out_row.push(v);
        }
        out_row
    });

    // Pass 2: vertical resample (dst_h rows, each dst_w)
    let dst_rows: Vec<usize> = (0..dst_h).collect();
    let (vert_rows, _) = parallel_map(topo, "bicubic_v", &dst_rows, |&dy| {
        let tap = &ytaps[dy];
        let r0 = &horiz_rows[tap.idx[0]];
        let r1 = &horiz_rows[tap.idx[1]];
        let r2 = &horiz_rows[tap.idx[2]];
        let r3 = &horiz_rows[tap.idx[3]];
        let mut out_row = Vec::with_capacity(dst_w);
        for x in 0..dst_w {
            let v = r0[x] * tap.w[0] + r1[x] * tap.w[1] + r2[x] * tap.w[2] + r3[x] * tap.w[3];
            out_row.push(v.round().clamp(0.0, 255.0) as u8);
        }
        out_row
    });

    let mut out = Vec::with_capacity(dst_w * dst_h);
    for row in vert_rows {
        out.extend_from_slice(&row);
    }
    out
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
    let dy = upscale_plane_bicubic(topo, y, src_w, src_h, dst_w, dst_h);
    let du = upscale_plane_bicubic(topo, u, src_w / 2, src_h / 2, dst_w / 2, dst_h / 2);
    let dv = upscale_plane_bicubic(topo, v, src_w / 2, src_h / 2, dst_w / 2, dst_h / 2);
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
}
