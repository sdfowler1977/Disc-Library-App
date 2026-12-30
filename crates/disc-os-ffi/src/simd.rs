//! Runtime-dispatched CPU SIMD kernels (Arm64 NEON, x86_64 AVX2/SSE2) with
//! bit-exact deterministic scalar fallbacks for RGB8 comparison reductions,
//! float motion-cost reductions, byte absdiff, and RGB24->BGRA32 row conversion.
//!
//! All unsafe SIMD intrinsics are isolated in `disc-os-ffi` with explicit
//! runtime feature detection and slice-bounds invariants.

/// Exact RGB8 difference reduction accumulator (scaled to 16-bit full range
/// via the exact `257` factor so 8-bit and 16-bit metrics share one unit).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Rgb8Reduction {
    pub squared: [u128; 3],
    pub absolute: [u128; 3],
    pub peak: u16,
    pub worst: usize,
    pub changed: usize,
}

/// Active hardware SIMD instruction set selected at runtime for this CPU.
pub fn active_simd_isa() -> &'static str {
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            return "aarch64-neon";
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            return "x86_64-avx2";
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            return "x86_64-sse2";
        }
    }
    "scalar"
}

/// Deterministic scalar reference reduction for RGB8 pixel bands.
pub fn reduce_rgb8_scalar(a: &[u8], b: &[u8], base_pixel: usize, acc: &mut Rgb8Reduction) {
    let pixels = a.len().min(b.len()) / 3;
    let mut sq = [0u64; 3];
    let mut ab = [0u64; 3];
    let mut peak8 = (acc.peak / 257) as u8;
    let mut worst = acc.worst;
    let mut changed = 0usize;
    for i in 0..pixels {
        let off = i * 3;
        let dr = a[off].abs_diff(b[off]);
        let dg = a[off + 1].abs_diff(b[off + 1]);
        let db = a[off + 2].abs_diff(b[off + 2]);
        ab[0] += u64::from(dr);
        ab[1] += u64::from(dg);
        ab[2] += u64::from(db);
        sq[0] += u64::from(dr) * u64::from(dr);
        sq[1] += u64::from(dg) * u64::from(dg);
        sq[2] += u64::from(db) * u64::from(db);
        let p = dr.max(dg).max(db);
        if p != 0 {
            changed += 1;
            if p > peak8 {
                peak8 = p;
                worst = base_pixel + i;
            }
        }
    }
    for c in 0..3 {
        acc.absolute[c] += u128::from(ab[c]) * 257u128;
        acc.squared[c] += u128::from(sq[c]) * (257u128 * 257u128);
    }
    let peak16 = u16::from(peak8) * 257;
    if peak16 > acc.peak {
        acc.peak = peak16;
        acc.worst = worst;
    }
    acc.changed += changed;
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn reduce_rgb8_neon(a: &[u8], b: &[u8], base_pixel: usize, acc: &mut Rgb8Reduction) {
    use std::arch::aarch64::*;
    let pixels = a.len().min(b.len()) / 3;
    let chunks = pixels / 16;
    let mut sq = [0u64; 3];
    let mut ab = [0u64; 3];
    let mut peak8 = (acc.peak / 257) as u8;
    let mut worst = acc.worst;
    let mut changed = 0usize;
    let zero = vdupq_n_u8(0);
    let ones = vdupq_n_u8(1);

    let ap = a.as_ptr();
    let bp = b.as_ptr();
    for chunk in 0..chunks {
        let off = chunk * 48;
        let va = vld3q_u8(ap.add(off));
        let vb = vld3q_u8(bp.add(off));
        let dr = vabdq_u8(va.0, vb.0);
        let dg = vabdq_u8(va.1, vb.1);
        let db = vabdq_u8(va.2, vb.2);

        let diffs = [dr, dg, db];
        for (c, &d) in diffs.iter().enumerate() {
            let s16 = vpaddlq_u8(d);
            let s32 = vpaddlq_u16(s16);
            let s64 = vpaddlq_u32(s32);
            ab[c] += vgetq_lane_u64(s64, 0) + vgetq_lane_u64(s64, 1);

            let lo = vget_low_u8(d);
            let hi = vget_high_u8(d);
            let sq_lo = vmull_u8(lo, lo);
            let sq_hi = vmull_u8(hi, hi);
            let sq32 = vaddq_u32(vpaddlq_u16(sq_lo), vpaddlq_u16(sq_hi));
            let sq64 = vpaddlq_u32(sq32);
            sq[c] += vgetq_lane_u64(sq64, 0) + vgetq_lane_u64(sq64, 1);
        }

        let max_c = vmaxq_u8(vmaxq_u8(dr, dg), db);
        let nz_mask = vcgtq_u8(max_c, zero);
        let nz_count = vaddvq_u8(vandq_u8(nz_mask, ones)) as usize;
        changed += nz_count;

        let v_peak = vmaxvq_u8(max_c);
        if v_peak > peak8 {
            let mut lanes = [0u8; 16];
            vst1q_u8(lanes.as_mut_ptr(), max_c);
            for (lane, &val) in lanes.iter().enumerate() {
                if val > peak8 {
                    peak8 = val;
                    worst = base_pixel + chunk * 16 + lane;
                }
            }
        }
    }

    for c in 0..3 {
        acc.absolute[c] += u128::from(ab[c]) * 257u128;
        acc.squared[c] += u128::from(sq[c]) * (257u128 * 257u128);
    }
    let peak16 = u16::from(peak8) * 257;
    if peak16 > acc.peak {
        acc.peak = peak16;
        acc.worst = worst;
    }
    acc.changed += changed;

    let tail_px = chunks * 16;
    if tail_px < pixels {
        reduce_rgb8_scalar(
            &a[tail_px * 3..],
            &b[tail_px * 3..],
            base_pixel + tail_px,
            acc,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn reduce_rgb8_sse2(a: &[u8], b: &[u8], base_pixel: usize, acc: &mut Rgb8Reduction) {
    use std::arch::x86_64::*;
    let pixels = a.len().min(b.len()) / 3;
    let chunks = pixels / 16;
    let mut sq = [0u64; 3];
    let mut ab = [0u64; 3];
    let mut peak8 = (acc.peak / 257) as u8;
    let mut worst = acc.worst;
    let mut changed = 0usize;
    let mut diff_buf = [0u8; 48];

    let ap = a.as_ptr();
    let bp = b.as_ptr();
    for chunk in 0..chunks {
        let off = chunk * 48;
        let mut any_nz = 0i32;
        for blk in 0..3 {
            let va = _mm_loadu_si128(ap.add(off + blk * 16) as *const __m128i);
            let vb = _mm_loadu_si128(bp.add(off + blk * 16) as *const __m128i);
            let vmax = _mm_max_epu8(va, vb);
            let vmin = _mm_min_epu8(va, vb);
            let vd = _mm_sub_epi8(vmax, vmin);
            _mm_storeu_si128(diff_buf.as_mut_ptr().add(blk * 16) as *mut __m128i, vd);
            let eq0 = _mm_cmpeq_epi8(vd, _mm_setzero_si128());
            any_nz |= !_mm_movemask_epi8(eq0) & 0xFFFF;
        }
        if any_nz == 0 {
            continue;
        }
        for i in 0..16 {
            let dr = diff_buf[i * 3];
            let dg = diff_buf[i * 3 + 1];
            let db = diff_buf[i * 3 + 2];
            ab[0] += u64::from(dr);
            ab[1] += u64::from(dg);
            ab[2] += u64::from(db);
            sq[0] += u64::from(dr) * u64::from(dr);
            sq[1] += u64::from(dg) * u64::from(dg);
            sq[2] += u64::from(db) * u64::from(db);
            let p = dr.max(dg).max(db);
            if p != 0 {
                changed += 1;
                if p > peak8 {
                    peak8 = p;
                    worst = base_pixel + chunk * 16 + i;
                }
            }
        }
    }

    for c in 0..3 {
        acc.absolute[c] += u128::from(ab[c]) * 257u128;
        acc.squared[c] += u128::from(sq[c]) * (257u128 * 257u128);
    }
    let peak16 = u16::from(peak8) * 257;
    if peak16 > acc.peak {
        acc.peak = peak16;
        acc.worst = worst;
    }
    acc.changed += changed;

    let tail_px = chunks * 16;
    if tail_px < pixels {
        reduce_rgb8_scalar(
            &a[tail_px * 3..],
            &b[tail_px * 3..],
            base_pixel + tail_px,
            acc,
        );
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn reduce_rgb8_avx2(a: &[u8], b: &[u8], base_pixel: usize, acc: &mut Rgb8Reduction) {
    use std::arch::x86_64::*;
    let pixels = a.len().min(b.len()) / 3;
    let chunks = pixels / 32;
    let mut sq = [0u64; 3];
    let mut ab = [0u64; 3];
    let mut peak8 = (acc.peak / 257) as u8;
    let mut worst = acc.worst;
    let mut changed = 0usize;
    let mut diff_buf = [0u8; 96];

    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let zero = _mm256_setzero_si256();
    for chunk in 0..chunks {
        let off = chunk * 96;
        let mut any_nz = 0i32;
        for blk in 0..3 {
            let va = _mm256_loadu_si256(ap.add(off + blk * 32) as *const __m256i);
            let vb = _mm256_loadu_si256(bp.add(off + blk * 32) as *const __m256i);
            let vmax = _mm256_max_epu8(va, vb);
            let vmin = _mm256_min_epu8(va, vb);
            let vd = _mm256_sub_epi8(vmax, vmin);
            _mm256_storeu_si256(diff_buf.as_mut_ptr().add(blk * 32) as *mut __m256i, vd);
            let eq0 = _mm256_cmpeq_epi8(vd, zero);
            any_nz |= !_mm256_movemask_epi8(eq0);
        }
        if any_nz == 0 {
            continue;
        }
        for i in 0..32 {
            let dr = diff_buf[i * 3];
            let dg = diff_buf[i * 3 + 1];
            let db = diff_buf[i * 3 + 2];
            ab[0] += u64::from(dr);
            ab[1] += u64::from(dg);
            ab[2] += u64::from(db);
            sq[0] += u64::from(dr) * u64::from(dr);
            sq[1] += u64::from(dg) * u64::from(dg);
            sq[2] += u64::from(db) * u64::from(db);
            let p = dr.max(dg).max(db);
            if p != 0 {
                changed += 1;
                if p > peak8 {
                    peak8 = p;
                    worst = base_pixel + chunk * 32 + i;
                }
            }
        }
    }

    for c in 0..3 {
        acc.absolute[c] += u128::from(ab[c]) * 257u128;
        acc.squared[c] += u128::from(sq[c]) * (257u128 * 257u128);
    }
    let peak16 = u16::from(peak8) * 257;
    if peak16 > acc.peak {
        acc.peak = peak16;
        acc.worst = worst;
    }
    acc.changed += changed;

    let tail_px = chunks * 32;
    if tail_px < pixels {
        reduce_rgb8_scalar(
            &a[tail_px * 3..],
            &b[tail_px * 3..],
            base_pixel + tail_px,
            acc,
        );
    }
}

/// Runtime-dispatched RGB8 comparison reduction with bit-exact scalar fallback.
pub fn reduce_rgb8_band(a: &[u8], b: &[u8], base_pixel: usize, acc: &mut Rgb8Reduction) {
    debug_assert_eq!(a.len(), b.len());
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") {
            // SAFETY: runtime feature check proved Arm NEON is enabled; slice bounds are verified.
            unsafe {
                reduce_rgb8_neon(a, b, base_pixel, acc);
            }
            return;
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: runtime feature check proved AVX2 is enabled; slice bounds are verified.
            unsafe {
                reduce_rgb8_avx2(a, b, base_pixel, acc);
            }
            return;
        }
        if std::arch::is_x86_feature_detected!("sse2") {
            // SAFETY: runtime feature check proved SSE2 is enabled; slice bounds are verified.
            unsafe {
                reduce_rgb8_sse2(a, b, base_pixel, acc);
            }
            return;
        }
    }
    reduce_rgb8_scalar(a, b, base_pixel, acc);
}

/// Runtime-dispatched RGB24 -> BGRA32 row conversion with opaque alpha (255).
pub fn rgb24_to_bgra_row(src_rgb: &[u8], dst_bgra: &mut [u8]) {
    let pixels = (src_rgb.len() / 3).min(dst_bgra.len() / 4);
    #[cfg(target_arch = "aarch64")]
    let done = {
        let mut done = 0usize;
        if std::arch::is_aarch64_feature_detected!("neon") && pixels >= 16 {
            // SAFETY: NEON detected at runtime; `chunks * 48 <= src_rgb.len()` and `chunks * 64 <= dst_bgra.len()`.
            unsafe {
                use std::arch::aarch64::*;
                let chunks = pixels / 16;
                let alpha = vdupq_n_u8(255);
                let sp = src_rgb.as_ptr();
                let dp = dst_bgra.as_mut_ptr();
                for c in 0..chunks {
                    let rgb = vld3q_u8(sp.add(c * 48));
                    let bgra = uint8x16x4_t(rgb.2, rgb.1, rgb.0, alpha);
                    vst4q_u8(dp.add(c * 64), bgra);
                }
                done = chunks * 16;
            }
        }
        done
    };
    #[cfg(not(target_arch = "aarch64"))]
    let done = 0usize;
    for x in done..pixels {
        dst_bgra[x * 4] = src_rgb[x * 3 + 2];
        dst_bgra[x * 4 + 1] = src_rgb[x * 3 + 1];
        dst_bgra[x * 4 + 2] = src_rgb[x * 3];
        dst_bgra[x * 4 + 3] = 255;
    }
}

/// Runtime-dispatched exact byte absdiff (`|a - b|`) for unit-gain RGB8 difference rows.
pub fn absdiff_bytes_row(a: &[u8], b: &[u8], dst: &mut [u8]) {
    let n = a.len().min(b.len()).min(dst.len());
    let mut done = 0usize;
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") && n >= 16 {
            // SAFETY: NEON detected at runtime; pointer ranges stay within `n`.
            unsafe {
                use std::arch::aarch64::*;
                let chunks = n / 16;
                for c in 0..chunks {
                    let off = c * 16;
                    let va = vld1q_u8(a.as_ptr().add(off));
                    let vb = vld1q_u8(b.as_ptr().add(off));
                    vst1q_u8(dst.as_mut_ptr().add(off), vabdq_u8(va, vb));
                }
                done = chunks * 16;
            }
        }
    }
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && n >= 32 {
            // SAFETY: AVX2 detected at runtime; pointer ranges stay within `n`.
            unsafe {
                use std::arch::x86_64::*;
                let chunks = n / 32;
                for c in 0..chunks {
                    let off = c * 32;
                    let va = _mm256_loadu_si256(a.as_ptr().add(off) as *const __m256i);
                    let vb = _mm256_loadu_si256(b.as_ptr().add(off) as *const __m256i);
                    let vd = _mm256_sub_epi8(_mm256_max_epu8(va, vb), _mm256_min_epu8(va, vb));
                    _mm256_storeu_si256(dst.as_mut_ptr().add(off) as *mut __m256i, vd);
                }
                done = chunks * 32;
            }
        } else if std::arch::is_x86_feature_detected!("sse2") && n >= 16 {
            // SAFETY: SSE2 detected at runtime; pointer ranges stay within `n`.
            unsafe {
                use std::arch::x86_64::*;
                let chunks = n / 16;
                for c in 0..chunks {
                    let off = c * 16;
                    let va = _mm_loadu_si128(a.as_ptr().add(off) as *const __m128i);
                    let vb = _mm_loadu_si128(b.as_ptr().add(off) as *const __m128i);
                    let vd = _mm_sub_epi8(_mm_max_epu8(va, vb), _mm_min_epu8(va, vb));
                    _mm_storeu_si128(dst.as_mut_ptr().add(off) as *mut __m128i, vd);
                }
                done = chunks * 16;
            }
        }
    }
    for i in done..n {
        dst[i] = a[i].abs_diff(b[i]);
    }
}

/// Sum corresponding floating point absolute differences in source order.
///
/// Runtime-dispatched SIMD computes each group of differences in parallel,
/// then adds those lanes in the same order as the scalar path. Motion-search
/// tie breaking therefore stays bit-for-bit deterministic across CPU ISAs.
pub fn sum_abs_diff_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let (a, b) = (&a[..n], &b[..n]);
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && n >= 8 {
            // SAFETY: AVX2 is enabled by the runtime feature check; the kernel
            // only loads complete 8-value chunks and handles the remaining tail.
            return unsafe { sum_abs_diff_f32_avx2(a, b) };
        }
        if std::arch::is_x86_feature_detected!("sse2") && n >= 4 {
            // SAFETY: SSE2 is enabled by the runtime feature check; the kernel
            // only loads complete 4-value chunks and handles the remaining tail.
            return unsafe { sum_abs_diff_f32_sse2(a, b) };
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("neon") && n >= 4 {
            // SAFETY: NEON is enabled by the runtime feature check; the kernel
            // only loads complete 4-value chunks and handles the remaining tail.
            return unsafe { sum_abs_diff_f32_neon(a, b) };
        }
    }
    a.iter()
        .zip(b)
        .fold(0.0, |sum, (&x, &y)| sum + (x - y).abs())
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sum_abs_diff_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut sum = 0.0f32;
    let mut i = 0;
    let sign = _mm256_set1_ps(-0.0);
    let mut lanes = [0.0f32; 8];
    while i + 8 <= a.len() {
        let x = _mm256_loadu_ps(a.as_ptr().add(i));
        let y = _mm256_loadu_ps(b.as_ptr().add(i));
        let diff = _mm256_andnot_ps(sign, _mm256_sub_ps(x, y));
        _mm256_storeu_ps(lanes.as_mut_ptr(), diff);
        for value in lanes {
            sum += value;
        }
        i += 8;
    }
    while i < a.len() {
        sum += (a[i] - b[i]).abs();
        i += 1;
    }
    sum
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse2")]
unsafe fn sum_abs_diff_f32_sse2(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let mut sum = 0.0f32;
    let mut i = 0;
    let sign = _mm_set1_ps(-0.0);
    let mut lanes = [0.0f32; 4];
    while i + 4 <= a.len() {
        let x = _mm_loadu_ps(a.as_ptr().add(i));
        let y = _mm_loadu_ps(b.as_ptr().add(i));
        let diff = _mm_andnot_ps(sign, _mm_sub_ps(x, y));
        _mm_storeu_ps(lanes.as_mut_ptr(), diff);
        for value in lanes {
            sum += value;
        }
        i += 4;
    }
    while i < a.len() {
        sum += (a[i] - b[i]).abs();
        i += 1;
    }
    sum
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sum_abs_diff_f32_neon(a: &[f32], b: &[f32]) -> f32 {
    use std::arch::aarch64::*;
    let mut sum = 0.0f32;
    let mut i = 0;
    let mut lanes = [0.0f32; 4];
    while i + 4 <= a.len() {
        let x = vld1q_f32(a.as_ptr().add(i));
        let y = vld1q_f32(b.as_ptr().add(i));
        vst1q_f32(lanes.as_mut_ptr(), vabsq_f32(vsubq_f32(x, y)));
        for value in lanes {
            sum += value;
        }
        i += 4;
    }
    while i < a.len() {
        sum += (a[i] - b[i]).abs();
        i += 1;
    }
    sum
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn simd_kernels_match_scalar_bit_exact() {
        for pixels in [1usize, 3, 7, 15, 16, 17, 31, 32, 33, 64, 129, 257] {
            let mut a = Vec::with_capacity(pixels * 3);
            let mut b = Vec::with_capacity(pixels * 3);
            for i in 0..pixels * 3 {
                a.push(((i * 37 + 11) % 256) as u8);
                b.push(((i * 53 + 7) % 256) as u8);
            }
            let mut scalar = Rgb8Reduction::default();
            let mut simd = Rgb8Reduction::default();
            reduce_rgb8_scalar(&a, &b, 100, &mut scalar);
            reduce_rgb8_band(&a, &b, 100, &mut simd);
            assert_eq!(simd, scalar, "mismatch at pixels={pixels}");

            let mut bgra = vec![0u8; pixels * 4];
            rgb24_to_bgra_row(&a, &mut bgra);
            for x in 0..pixels {
                assert_eq!(bgra[x * 4], a[x * 3 + 2]);
                assert_eq!(bgra[x * 4 + 1], a[x * 3 + 1]);
                assert_eq!(bgra[x * 4 + 2], a[x * 3]);
                assert_eq!(bgra[x * 4 + 3], 255);
            }

            let mut diff = vec![0u8; pixels * 3];
            absdiff_bytes_row(&a, &b, &mut diff);
            for i in 0..pixels * 3 {
                assert_eq!(diff[i], a[i].abs_diff(b[i]));
            }
        }
    }

    #[test]
    fn motion_cost_simd_matches_scalar_bit_exact_for_each_row_length() {
        for len in 0usize..=257 {
            let a = (0..len)
                .map(|i| (((i * 37 + 11) % 2048) as f32) / 31.0)
                .collect::<Vec<_>>();
            let b = (0..len)
                .map(|i| (((i * 53 + 7) % 2048) as f32) / 29.0)
                .collect::<Vec<_>>();
            let expected = a
                .iter()
                .zip(&b)
                .fold(0.0, |sum, (&x, &y)| sum + (x - y).abs());
            assert_eq!(sum_abs_diff_f32(&a, &b), expected, "len={len}");
        }
        assert!(matches!(
            active_simd_isa(),
            "aarch64-neon" | "x86_64-avx2" | "x86_64-sse2" | "scalar"
        ));
    }
}
